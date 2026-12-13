"""Vector store — embedding + similarity search using LanceDB, with FastEmbed reranker.

Embeddings are generated locally (默认 MLX 加载 nomic-embed-text-v1.5；也可切
FastEmbed/ONNX）——无 API server 依赖。Reranking uses FastEmbed's TextCrossEncoder
(bge-reranker-v2-m3)，与 embedding 同栈、无 torch/FlagEmbedding 依赖。

向量编码（入库与查询共用同一条链路，见 ``_prepare_vector_for_index``）：
  1. 支持 Matryoshka 的模型（nomic-embed-text 系列、jina-embeddings-v3 等）：
     按配置维度（128/256/512，由 rag_embedding_dims 指定，开关 rag_matryoshka_enabled
     控制是否启用）截取前 N 维；不支持或关闭则保留原始维度；
  2. **重新归一化**（截断后必须重做，否则 L2 距离不再等价余弦）；
  3. 量化到 int8 网格 [-127,127]。
LanceDB 0.40 无法检索真正的 int8 向量列，故 int8 量化值以 float16 列存储
（float16 可精确表示该范围整数，且可被检索、比 float32 省一半空间）。
"""
from __future__ import annotations

import functools
import hashlib
import inspect
import logging
import math
import os
import queue
import re
import sqlite3
import threading
import time
import warnings
from collections import OrderedDict
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

logger = logging.getLogger(__name__)

# Default embedding model — quantized nomic-embed-text-v1.5 via FastEmbed (ONNX Runtime).
# Using the -Q variant: model_quantized.onnx (~137MB) instead of model.onnx (~548MB).
# Same 768-dim embeddings, same quality, 4x smaller download.
DEFAULT_EMBEDDING_MODEL = "nomic-ai/nomic-embed-text-v1.5-Q"
# 重排序走 fastembed TextCrossEncoder（ONNX，无 PyTorch 依赖）。选官方 INT8
# 量化版：~570MB（fp32 全量 2.3GB 的一半不到），且 v2-m3 的多语种/中文精排
# 能力优于 bge-reranker-base。旧配置里的 bge-reranker-base 仍被 fastembed
# 支持（fp32 onnx ~1.1GB），无需迁移。
DEFAULT_RERANK_MODEL = "BAAI/bge-reranker-v2-m3-int8"

# ---- 向量量化 / Matryoshka（俄罗斯套娃）----
# 支持 Matryoshka 表示学习的 embedding 模型（nomic-embed-text-v1.5、
# jina-embeddings-v3 等）：截断到前 N 维后**重新归一化**仍保留绝大部分语义
# （官方推荐 64/128/256/512）。入库与查询同步执行「截断 → 重新 L2 归一化 →
# int8 量化」，详见 _prepare_vector_for_index。
# 默认 128（配 v5-nano）：最小体积/最快，实测检索无损；256 均衡、512 质量最高。
# 维度由 config.rag_embedding_dims 经 set_matryoshka_dims() 覆盖；<= 0 表示不截断
# （保留模型原始维度）。是否启用由 config.rag_matryoshka_enabled 经
# set_matryoshka_enabled() 控制（关闭则即便模型支持也不裁剪）。
_DEFAULT_MATRYOSHKA_DIMS = 128
_MATRYOSHKA_DIMS = _DEFAULT_MATRYOSHKA_DIMS
_MATRYOSHKA_ENABLED = True
# int8 量化比例：归一化后分量 ∈ [-1,1]，乘 127 取整映射到 int8 网格
# [-127,127]（对称，不用 -128）。
# 为什么以 float16 列存储：LanceDB 0.40 无法检索真正的 int8 向量列（建索引用
# 报 "cannot be created on FixedSizeList(Int8)"，查询向量也被强制转 float32）。
# float16 能**精确**表示 [-127,127] 内的整数，故存的就是 int8 量化值本身，
# 既可被 LanceDB 检索、又比 float32 省一半空间。
_INT8_SCALE = 127.0
_INT8_MAX = 127
# 向量编码版本：参与 embedding 指纹。旧库（float32 单位向量、未做 int8 量化/
# Matryoshka 截断）与本版本不在同一表示空间，必须清空重建，否则新旧向量混检
# 会静默污染检索结果。
_VECTOR_CODEC_TAG = "int8q127-f16"

_TABLE_NAME = "knowledge_base"

# 文档元数据表：存储每个文档的缩略版本（目录结构 + 章节标题）与完整 Markdown，
# 用于 Meta-context + Targeted RAG（先返回全文档结构概览，再按需检索细节）。
_DOCUMENTS_TABLE_NAME = "documents"

# Embedding 指纹表：记录每个向量表由哪个 embedding 模型（``ef.name()``）、
# 多少维建成。换模型后打开旧库时据此拒绝 add/search——不同模型的向量不在
# 同一语义空间，维度不同时 LanceDB 只会抛难懂的 Arrow 字节长度错误，维度
# 相同时更是静默混用、检索质量劣化而无任何告警。行按 table_name 区分，
# 与同库其它表（knowledge_base / documents）互不干扰。
_META_TABLE_NAME = "_embedding_meta"

# 任务前缀策略已统一收敛到 local/embedding.py 的族表（_FAMILY_TASK_PREFIXES），
# fastembed 路径经 resolve_task_prefixes() 取同一份数据，不再各自硬编码。

# BM25 全文检索的预分词列名（jieba 分词后空格连接，供原生 FTS 的 simple
# tokenizer 按空格切分索引，解决中文无空格无法分词的问题）。
_FTS_COLUMN = "text_fts"

# 二值量化粗筛列（两段式检索第一阶段）：量化向量的 sign 位打包（uint8 定长
# list，每 8 维压成 1 字节，128 维 → 16 字节）。与 int8 向量同行存储，天然
# 维护「二进制向量 ↔ 原文 ↔ int8 向量」的关系。粗筛不走 LanceDB ANN（hamming
# 不是其支持的度量），而是全表列投影 + NumPy 位运算（XOR + Popcount 查表），
# 百万行 16 字节 ≈ 16MB 数据量级扫描仅几十 ms。
_BIN_COLUMN = "vector_bin"

# Popcount 查表（0..255 的置位数）：NumPy 无跨版本稳定的 popcount 内建
# （np.bitwise_count 需要 numpy>=2.0），256 项 uint16 查表对任意版本都快。
_POPCOUNT_LUT = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint16)

# jieba 分词器缓存（进程级单例，避免每次调用重复初始化词典）。
_jieba = None
_jieba_lock = threading.Lock()
_jieba_tried = False


def _stable_sigmoid(x: float) -> float:
    """数值稳定的 sigmoid。

    ``1/(1+exp(-x))`` 在 x 为很大的负数时 ``exp(-x)`` 会 OverflowError
    （reranker 的原始 logits 完全可能到 -30 以下），异常被上层 except 吞掉后
    会静默回退到向量排序 —— 精排看起来"生效"了其实一次都没用。分支写法在两个
    方向上都只算一次 exp，不会溢出。
    """
    if x >= 0:
        return 1.0 / (1.0 + math.exp(-x))
    e = math.exp(x)
    return e / (1.0 + e)


def _get_jieba():
    """Lazily import and return jieba, or None if unavailable."""
    global _jieba, _jieba_tried
    if _jieba_tried:
        return _jieba
    with _jieba_lock:
        if _jieba_tried:
            return _jieba
        _jieba_tried = True
        try:
            import jieba
            _jieba = jieba
            logger.debug("jieba 分词器已加载（用于 BM25 中文全文检索）")
        except ImportError:
            _jieba = None
            logger.info("jieba 未安装，BM25 中文分词退化为空白切分")
    return _jieba


def _tokenize_for_fts(text: str) -> str:
    """Tokenize text for the BM25 full-text index.

    Uses jieba for CJK word segmentation, then joins tokens with spaces so the
    native FTS ``simple`` tokenizer can index each word.  English words are
    kept intact (jieba segments them on whitespace/punctuation).  When jieba
    is unavailable, returns the original text (English still works via
    whitespace; CJK degrades to whole-sentence tokens).
    """
    jieba = _get_jieba()
    if jieba is None or not text:
        return text or ""
    tokens = [t.strip() for t in jieba.cut(text) if t.strip()]
    return " ".join(tokens)


# ---------------------------------------------------------------------------
# FastEmbed-based embedding function (local ONNX Runtime, no API needed)
# ---------------------------------------------------------------------------


class FastEmbedEmbeddingFunction:
    """Embedding function using FastEmbed (ONNX Runtime) for local inference.

    Loads nomic-ai/nomic-embed-text-v1.5 via ONNX Runtime — no GPU, no
    HuggingFace network calls, no PyTorch dependency. The model is cached
    after first download (~130MB quantized).

    Thread-safety: ONNX Runtime InferenceSession.run() is thread-safe,
    so a single instance can be shared across RAG, graph_memory, etc.
    Use get_or_create_embedding_function() to get a shared singleton.
    """

    def __init__(self, model_name: str = DEFAULT_EMBEDDING_MODEL):
        self._model_name = model_name
        self._model = None  # lazy-init
        # 任务前缀与本地路径同源：按模型族统一判断（local/embedding.py）
        from ..local.embedding import resolve_task_prefixes
        self._prefixes = resolve_task_prefixes(model_name)

    def _ensure_model(self):
        if self._model is not None:
            return
        with _MODEL_LOAD_LOCK:
            if self._model is not None:  # double-check：并发方可能刚加载完
                return
            from fastembed import TextEmbedding
            logger.info("  🔧 正在加载嵌入模型: %s (首次加载, 约 130MB)...", self._model_name)
            import time as _time
            _time.sleep(0.01)  # 释放 GIL 让 UI 更新
            try:
                # Use a persistent cache dir instead of the default system
                # temp dir (/var/folders/.../T/) which macOS cleans regularly.
                # This prevents the model from being re-downloaded after
                # every system cleanup.
                cache_dir = os.path.join(
                    os.path.expanduser("~"),
                    ".cache",
                    "fastembed",
                )
                os.makedirs(cache_dir, exist_ok=True)
                # Suppress FastEmbed's "model has been updated on HuggingFace"
                # UserWarning — it fires on every instantiation and is not
                # actionable for the user.
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", UserWarning)
                    model = TextEmbedding(
                        model_name=self._model_name,
                        cache_dir=cache_dir,
                        # ORT intra-op 线程数：默认值在本机实测与 4 相当
                        # （57 vs 63 tok/s），留一半核心给 OCR/解析 worker。
                        # 嵌入吞吐的主要杠杆是长度分桶（见 _embed_chunks），
                        # 线程数影响很小（#122）。
                        threads=4,
                        # **显式强制 CPU-only**（见 _cpu_only_kwargs 注释）：
                        # 不传时 FastEmbed 的 ``cuda=Device.AUTO`` 只在该
                        # 环境没有 CUDAExecutionProvider 时才回退 CPU，装了
                        # onnxruntime-gpu 的机器上会静默切到 CUDA。
                        **_cpu_only_kwargs(TextEmbedding),
                    )
                self._model = model
            except Exception as e:
                # 模型加载失败最常见的原因是首次使用时需要从 HuggingFace
                # 下载 ONNX 模型文件（约 130MB），但网络无法访问 huggingface.co。
                # 给用户提供明确的错误信息和解决方案。
                msg = (
                    f"无法加载嵌入模型 '{self._model_name}'：{e}\n\n"
                    f"可能原因及解决方案：\n"
                    f"1. 首次使用需从 HuggingFace 下载模型（~130MB），网络无法访问\n"
                    f"   → 设置镜像站: export HF_ENDPOINT=https://hf-mirror.com\n"
                    f"2. 新版 huggingface_hub 默认使用 Xet 传输，镜像站可能不支持\n"
                    f"   → 禁用 Xet: export HF_HUB_DISABLE_XET=1\n"
                    f"3. 模型缓存目录权限不足\n"
                    f"   → 检查 ~/.cache/huggingface/ 目录权限\n"
                    f"4. 也可手动下载模型到本地缓存：\n"
                    f"   HF_ENDPOINT=https://hf-mirror.com HF_HUB_DISABLE_XET=1 \\\n"
                    f"     python3 -c \"from huggingface_hub import snapshot_download; \\\n"
                    f"     snapshot_download('nomic-ai/nomic-embed-text-v1.5')\"\n\n"
                    f"原始错误: {type(e).__name__}: {e}"
                )
                logger.error(msg)
                raise RuntimeError(msg) from e
            logger.info("  ✅ 嵌入模型加载完成: %s", self._model_name)
            _time.sleep(0.01)  # 释放 GIL 让 UI 更新

    def __call__(self, input: List[str]) -> List[List[float]]:
        """Embed a list of document texts. Returns a list of embedding vectors."""
        if not input:
            return []
        self._ensure_model()
        # Add document prefix per model family (unified prefix strategy)
        doc_prefix = self._prefixes.get("doc", "")
        prefixed = [doc_prefix + t if doc_prefix and not t.startswith(doc_prefix) else t
                    for t in input]
        embeddings = list(self._model.embed(prefixed))
        return [e.tolist() for e in embeddings]

    def embed_query(self, text: str) -> List[float]:
        """Embed a single query text with the query prefix."""
        self._ensure_model()
        query_prefix = self._prefixes.get("query", "")
        prefixed = (query_prefix + text if query_prefix and not text.startswith(query_prefix)
                    else text)
        embeddings = list(self._model.embed([prefixed]))
        return embeddings[0].tolist()

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        """Embed a list of document texts (with document prefix).

        Batched: a single ONNX forward pass for the whole list, much faster
        than calling embed_query() per text.
        """
        return self(texts)

    def name(self) -> str:
        return f"fastembed:{self._model_name}"

    def close(self) -> None:
        """释放 FastEmbed TextEmbedding（ONNX session ~137MB）。

        单例淘汰（embedding 模型配置变更）走这里显式释放；只摘字典引用
        的话要等 GC 才析构 C++ session，切换配置瞬间内存双份并存。
        """
        self._model = None


# ---------------------------------------------------------------------------
# Process-level embedding function singleton
# ---------------------------------------------------------------------------

_EF_SINGLETONS: Dict[str, "FastEmbedEmbeddingFunction"] = {}
_EF_SINGLETONS_LOCK = threading.Lock()

# 保护「检查表不存在 → create_table」的 check-then-act：两个 VectorStore 实例
# 共享同一 persist_dir（如 SyncKnowledgeWorker 与 agent 引擎交叠）时，无锁会让
# 第二个线程的 create_table 抛 "Table already exists"，该批次数据丢失。
_TABLE_CREATE_LOCK = threading.Lock()
# FTS 建索引的跨实例互斥（见 _ensure_fts_index 内注释）。
_FTS_CREATE_LOCK = threading.Lock()
# 向量 ANN 索引的跨实例互斥（与 FTS 同理：写入侧与检索侧不同实例共享同一磁盘
# 表，并发建/重建索引需互斥，否则报错或索引不一致；建索引是低频操作，全局锁无
# 吞吐影响）。
_VECTOR_INDEX_CREATE_LOCK = threading.Lock()
# 向量 ANN 索引低于该阈值不建：行太少时 IVF 分区无意义、lancedb 可能拒绝建索引，
# 且行少时 flat 精确检索本身足够快。超过阈值才建，避免小库白烧建索引时间。
_VECTOR_INDEX_MIN_ROWS = 256
# embedding 指纹表的读改写互斥（读→比对→采用回写必须原子，否则两个并发
# search 都看到「无指纹」时会产生交替的 delete/add，可能残留重复行）。
# 用 RLock：_check_embedding_compat 持锁调用 _write_stored_fingerprint（内部
# 也要拿锁），非可重入 Lock 会自锁。
_META_TABLE_LOCK = threading.RLock()


def _store_op(func):
    """装饰 VectorStore 的公开方法：登记在途操作，与 clear()/close() 互斥。

    不装饰内部方法（``_*``）：它们由已登记的操作调用，重复计数会让
    clear() 永远等不到排空（自己等自己）。
    """

    @functools.wraps(func)
    def wrapper(self, *args, **kwargs):
        self._begin_op()
        try:
            return func(self, *args, **kwargs)
        finally:
            self._end_op()

    return wrapper


# ---------------------------------------------------------------------------
# 自适应嵌入子批大小控制器
# ---------------------------------------------------------------------------

# 子批大小探索范围与步长（#125，#126/#127/#128 生产验证后修订）：真实
# 切片上的实测是「吞吐与内存都随子批增大单调变差」——激活工作集 ∝ 子批
# ×批内最长序列，超出 CPU 缓存后被内存带宽卡死，「大批次摊薄开销」在此
# 不成立。真实 200 切片实测：size2 = 2071 tok/s @ 1.28GB，size4 = 1864 @
# 2.14GB，size12 = 1163 @ 4.99GB。调优范围按用户规格改为 [2, 64]，步进 2，
# 初始 16：下限 2 仍避开「单条最省内存」的过碎批，上限放开给长切片/高带宽
# 机器爬升空间，爬山步长 2 在更宽区间内更快收敛。
_SUBBATCH_MIN = 4  # 下限（最小子批）；抬高到 4 防 RSS 墙等异常降档路径仍把吞吐打到地板 2
_SUBBATCH_MAX = 64
_SUBBATCH_START = 16
_SUBBATCH_STEP = 2
# RSS 软墙（#129 修订为「相对基线 + 余量」）：内存偶尔冲高是正常的（OCR
# 缓存、压缩计费），只要求「超墙时降档避让、回墙下即停」——无闩锁。旧 5GB
# 闩锁版会在真实同步基线（6-10GB）下首个子批就触发且永不解除，是「降到 1
# 再也不回去」的根因之一。注意：wall 只影响运行中的进程，改这里不会让
# 已启动的应用生效，需要完全重启。
#
# 修订（#本任务）：旧绝对阈值 8GB 落在同进程 docling 转换器（~7-9GB）+ MLX
# 主/辅 LLM + LanceDB 的稳定基线（6-10GB，#129 注释自陈）区间内 → 每个子批
# 都触发 force_down、把子批钉死在最小 2；而缩小子批**并不能**降低 docling/LLM
# 占用的 RSS（嵌入激活已被 _SUBBATCH_SHAPE_BUDGET 钳死 ~2GB），于是永远回不到
# 墙下 → 永久卡死在 2（与旧 5GB 闩锁版同形）。改为相对基线（见
# _SubBatchTuner.rss_over_limit）：首测 RSS 记基线（高水位，吸收同步中后加载的
# 常驻内存），仅当 RSS 高出 _SUBBATCH_RSS_HEADROOM（嵌入激活预算）才降档。
# docling/LLM 的内存是基线一部分，其波动不触发降档；嵌入循环自身只贡献被形状
# 预算限制的激活，正常不会越过「基线+余量」，墙退化为「仅对真正异常的 RSS 尖峰」
# 报警。_SUBBATCH_RSS_LIMIT 保留为绝对应急地板（16GB 机器临近 OOM 的硬红线），
# 日常不生效。
_SUBBATCH_RSS_LIMIT = 13.0  # GB（绝对应急地板；日常由相对基线接管）
_SUBBATCH_RSS_HEADROOM = 2.5  # GB：嵌入激活预算（被形状预算钳死，故正常不越线）
# 恢复阈值（#129）：monitor 下速率回到历史最优 95% 且当前尺寸低于最优
# 尺寸时，回到最优尺寸重新爬升——消除「降档单向棘轮」（降需连续 2 窗口
# <75%，回却需 >110%，一次短暂内存尖峰会永久降档）。低于 100% 是安全
# 的：回到最优尺寸后 probe 会重新验证，验证不过自然回退。
_SUBBATCH_RECOVER = 0.95
# 形状预算（#126 修订）：嵌入激活 ∝ 子批条数 × 批内最长序列²（attention 项
# 主导）。基准标定：size8 × 1311² ≈ 13.75M 单位 ≈ 4.7GB 激活（≈0.34GB/M
# 单位）——预算 6M 单位把瞬时激活压在 ~2GB。不用绝对 RSS 阈值：真实同步
# 进程基线本就有 6-10GB（OCR 原生缓存、LanceDB 等），绝对阈值会在首个子批
# 就触发降档并永久卡死在下限（实测「子批很快降到 1」的根因）。形状预算
# 只对超长文本钳制条数，与进程里其它组件的内存正交。
_SUBBATCH_SHAPE_BUDGET = 6_000_000  # 条 × 字符²


def _shape_cap_size(size: int, max_len: int) -> int:
    """按形状预算收缩子批条数：超长文本下自动变小，短文本不受影响。"""
    if max_len <= 0:
        return size
    budget = _SUBBATCH_SHAPE_BUDGET // (max_len * max_len)
    return max(1, min(size, budget))


# 窗口闭合策略（#125 修订）：原按固定子批数（2）闭合窗口，快模型（bge-small 等）
# 单子批耗时可低至微秒级、甚至被计时器量化成 0——逐子批 ``max(dt, 1e-6)`` 兜底会
# 注入巨分，相邻窗口比率被噪声主导 → 误判「变慢」一路下探到最小子批 2。改为
# 「累计真实耗时达阈值（保证比率估计有稳定时间基准）或子批数达上限」才闭合窗口。
#   · _SUBBATCH_MIN_WINDOW_DT：窗口累计耗时下限，低于此值比率估计噪声过大；
#     20ms 对 ≥10ms/子批 的慢模型仍保持「2 子批/窗口」原行为，对快模型则累积更多
#     子批直到时间基准稳定。
#   · _SUBBATCH_MAX_WINDOW：极端快模型（单子批 dt 恒为 0）的最后兜底，避免无限累积。
_SUBBATCH_MIN_WINDOW_DT = 0.02   # 20ms
_SUBBATCH_MAX_WINDOW = 32
# 爬升判定：候选子批的算力速率需比基线高 3% 才采纳——低于该阈值的波动
# 视为噪声，避免在吞吐平坦段来回抖动。
_SUBBATCH_IMPROVE = 1.03
# 降档判定：连续 2 个窗口的速率低于历史最优的 75% 视为环境劣化（OCR
# worker 抢占 CPU、热降频等），降 1 档避让，直到下限 1。
_SUBBATCH_DEGRADE = 0.75
_SUBBATCH_DEGRADE_STREAK = 2
# 历史最优速率的逐窗口衰减：环境永久变慢后旧纪录缓慢失效，不至于永远
# 拿旧峰值当标尺。
_SUBBATCH_BEST_DECAY = 0.999
# 重新爬升判定：monitor 阶段实测速率比历史最优高出 10%（如 OCR worker
# 结束、CPU 空出来）→ 环境已变，重新从小尺寸向上爬山，否则会永远停在
# 忙时降下来的小尺寸上。
_SUBBATCH_RE_CLIMB = 1.10


class _SubBatchTuner:
    """在 [2, 64] 内自动寻找吞吐最优的嵌入子批大小（爬山 + 降档）。

    度量：不用原始 tok/s——长度分桶后各批序列长度天然不同，直接比
    tok/s 有系统性偏差。改用算力速率 ``ops/s = n × max_len² / dt``（以
    字符数近似 token 数，单调代理即可），对批大小与批内最长长度同时
    归一，跨窗口、跨尺寸可比。

    状态机（#125 用户规格，#126/#127/#128 生产验证修订）：
      climb   初始 2：基线窗口（2 子批）→ 试探 +1 → 更快（≥3%）则采纳并
              继续上调，变慢则回退到上一个数字，进入 monitor。起步即落
              在实测最优区，步长 1 在吞吐平坦段也能精细寻优；
      monitor 持续盯速率：连续 2 窗口低于历史最优 75% → 降 1 避让（下限
              1），速率恢复即停；速率回到历史最优 95% 且尺寸低于最优尺寸 →
              尖峰已过去，回到最优尺寸重新爬升（#129，消除降档单向棘轮）；
              实测速率比历史最优高 10% → 环境变快，重新爬升。

    内存安全双保险（#126/#129）：
      ① 形状预算：_embed_chunks 组装每个子批时按 ``_shape_cap_size`` 钳制
         条数（激活 ∝ 条数 × 批内最长序列²），超长文本自动变小。绝对 RSS
         阈值在真实同步进程（基线 6-10GB）必然误触发，曾导致永久卡死。
      ② RSS 软墙 8GB（无闩锁）：超墙每子批 force_down 降 1 档，回墙下即
         停，恢复交给 monitor 恢复分支——旧 5GB 闩锁版是「降到 1 再也不
         回去」的根因。调优器 report() 收到的是钳制后的实际条数，状态机
         在可行域内正常爬山。

    预热丢弃（#126 修订）：首个完整窗口包含模型加载 / ONNX 会话初始化
    （可达 10s+），会把爬升基线拉到虚低，让热身的试探窗口显得「暴涨」
    被误采纳——第一个窗口只用于预热，丢弃不计入判定。

    线程安全：内部状态由锁保护（add() 与 add_streaming() 可能来自不同
    线程，窗口聚合不会交错损坏）。
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.size = max(_SUBBATCH_MIN, min(_SUBBATCH_MAX, _SUBBATCH_START))
        self._phase = "climb"  # climb | monitor
        self._climb_state = "baseline"  # baseline | probe
        self._prev_size = self.size  # 爬升失败时回退到此处
        self._baseline_score: Optional[float] = None
        self._win_ops = 0.0
        self._win_dt = 0.0
        self._win_n = 0
        self._ema: Optional[float] = None
        self._best: Optional[float] = None
        # 历史最优速率对应的尺寸（#129）：恢复判定的参照——降档棘轮的解药
        self._best_size = self.size
        self._degrade_streak = 0
        self._warmed = False  # 预热窗口是否已丢弃
        self._rss_baseline = None  # RSS 软墙相对基线（高水位，见 rss_over_limit）

    def propose(self) -> int:
        """返回下一个子批应使用的大小。"""
        with self._lock:
            return self.size

    def report(self, n: int, max_len: int, dt: float) -> None:
        """上报一个子批的实测结果（条数、批内最长字符数、耗时）。

        窗口闭合用「累计真实耗时达阈值 或 子批数达上限」而非固定子批数：快模型
        单子批 dt≈0（被计时器量化成 0）时，原来的 ``max(dt, 1e-6)`` 逐子批兜底会注入
        巨分、且相邻窗口比率被噪声主导 → 误判「变慢」一路下探到最小子批 2。现改为
        累加**真实** dt（不在此处 floor），窗口级才做最后兜底；窗口累计耗时足够稳定
        （≥ ``_SUBBATCH_MIN_WINDOW_DT``）或子批数到上限（``_SUBBATCH_MAX_WINDOW``，极端
        快模型的最后兜底）才闭合，保证比率估计有稳定时间基准。
        """
        ops = float(n) * float(max(max_len, 1)) ** 2
        with self._lock:
            self._win_ops += ops
            self._win_dt += dt  # 真实 dt 累加，不在逐子批 floor
            self._win_n += 1
            # 窗口闭合：累计真实耗时达到稳定阈值，或子批数到上限（快模型 dt 恒为 0 时）。
            if self._win_dt < _SUBBATCH_MIN_WINDOW_DT and self._win_n < _SUBBATCH_MAX_WINDOW:
                return
            # 窗口级兜底：正常累计 dt 已 ≥ 阈值不会触发；仅极端快模型 dt 恒为 0 时，
            # 此时各窗口 score 同样巨大且一致，比率估计不会噪声化（ratio≈子批条数比）。
            score = self._win_ops / max(self._win_dt, 1e-9)
            self._win_ops = 0.0
            self._win_dt = 0.0
            self._win_n = 0
            if not self._warmed:
                # 预热窗口丢弃：含模型加载/会话初始化，基线会虚低
                self._warmed = True
                return
            if self._phase == "climb":
                self._on_climb_window(score)
            else:
                self._on_monitor_window(score)

    def _on_climb_window(self, score: float) -> None:
        """爬升阶段窗口结果。调用时已持锁。"""
        if self._climb_state == "baseline":
            self._baseline_score = score
            nxt = self.size + _SUBBATCH_STEP
            if nxt > _SUBBATCH_MAX:
                self._phase = "monitor"
                self._best_size = self.size  # 操作点已重新验证（#129）
                return
            self._prev_size = self.size
            self.size = nxt
            self._climb_state = "probe"
            logger.info(
                "  ├─ 子批自适应: %d → %d (试探吞吐)", self._prev_size, nxt
            )
            return
        # probe 窗口结果：与基线比较
        assert self._baseline_score is not None
        ratio = score / self._baseline_score
        if ratio >= _SUBBATCH_IMPROVE:
            logger.info(
                "  ├─ 子批自适应: %d 吞吐 %+.0f%%, 采纳并继续上调",
                self.size, (ratio - 1) * 100,
            )
            self._baseline_score = score
            self._best_size = self.size  # 采纳 = 已验证（#129）
            nxt = self.size + _SUBBATCH_STEP
            if nxt > _SUBBATCH_MAX:
                self._phase = "monitor"
            else:
                self._prev_size = self.size
                self.size = nxt
        else:
            logger.info(
                "  ├─ 子批自适应: %d 吞吐 %+.0f%%, 回退到 %d",
                self.size, (ratio - 1) * 100, self._prev_size,
            )
            self.size = self._prev_size
            self._phase = "monitor"
            # 回退 = 大尺寸被否决，操作点锚在此处，防止恢复循环（#129）
            self._best_size = self.size

    def _on_monitor_window(self, score: float) -> None:
        """监控阶段窗口结果：盯劣化降档，盯变快重新爬升。调用时已持锁。"""
        self._ema = score if self._ema is None else self._ema * 0.5 + score * 0.5
        prev_best = self._best
        # 恢复（#129）：当前尺寸低于最优尺寸、且速率回到历史最优 95% →
        # 尖峰（内存压力 / 抢 CPU）已过去，直接回到最优尺寸（不走路爬山：
        # plateau 上试探必然持平 <3% 被回退，回退锚会把最优尺寸永久改小，
        # 恰好复现「降到 1 再也不回去」）。留在 monitor：若最优尺寸在新
        # 环境下确实过慢，降档路径会再次接管，自校正无循环。放在 best
        # 更新之前，避免恢复窗口把 best/best_size 就地改写成小尺寸。
        if (
            prev_best is not None
            and prev_best > 0
            and self._ema is not None
            and self.size < self._best_size
            and self._ema >= prev_best * _SUBBATCH_RECOVER
        ):
            logger.info(
                "  ├─ 子批自适应: 速率恢复到最优的 %.0f%%, %d → %d 回到最优尺寸",
                self._ema / prev_best * 100, self.size, self._best_size,
            )
            self.size = self._best_size
            self._ema = None
            self._degrade_streak = 0
            return
        if self._best is None or self._ema > self._best:
            self._best = self._ema
        else:
            self._best *= _SUBBATCH_BEST_DECAY
        # 环境明显变快（新 EMA 比旧纪录高 10%）→ 重新爬升
        if (
            prev_best is not None
            and self._ema is not None
            and prev_best > 0
            and self._ema >= prev_best * _SUBBATCH_RE_CLIMB
        ):
            logger.info(
                "  ├─ 子批自适应: 速率比历史最优高 %.0f%%, 环境变快, 重新爬升",
                (self._ema / prev_best - 1) * 100,
            )
            self._phase = "climb"
            self._climb_state = "baseline"
            self._baseline_score = None
            self._ema = None
            self._degrade_streak = 0
            return
        if self._ema is not None and self._best and self._ema < self._best * _SUBBATCH_DEGRADE:
            self._degrade_streak += 1
        else:
            self._degrade_streak = 0
        if self._degrade_streak >= _SUBBATCH_DEGRADE_STREAK and self.size > _SUBBATCH_MIN:
            new_size = max(_SUBBATCH_MIN, self.size - _SUBBATCH_STEP)
            logger.info(
                "  ├─ 子批自适应: 吞吐降至最优的 %.0f%%, %d → %d 避让",
                self._ema / self._best * 100, self.size, new_size,
            )
            self.size = new_size
            self._ema = None
            self._degrade_streak = 0

    def force_down(self) -> None:
        """RSS 软墙（#129）：降 1 档并丢弃半满窗口。

        与速率状态机独立，**无闩锁**：超墙时每个子批调一次（激活随之变小、
        RSS 自然回落），回墙下即停，之后由恢复分支 / 重爬把尺寸带回来。
        旧 5GB 闩锁版（mem_pressed 永不解除）会在真实同步基线 6-10GB 下
        首个子批就触发并永久卡死在下限，是「降到 1 再也不回去」的根因。
        现 RSS 判定改为相对基线（见 rss_over_limit），docling/LLM 常驻内存
        属基线、不再误触发。
        """
        with self._lock:
            self._win_ops = 0.0
            self._win_dt = 0.0
            self._win_n = 0
            if self.size <= _SUBBATCH_MIN:
                return
            new_size = max(_SUBBATCH_MIN, self.size - _SUBBATCH_STEP)
            logger.info(
                "  ├─ 子批自适应: RSS 超软墙(相对基线), %d → %d 降档避让",
                self.size, new_size,
            )
            self.size = new_size
            self._phase = "monitor"
            self._ema = None
            self._degrade_streak = 0

    def rss_over_limit(self, rss_gb: float) -> bool:
        """RSS 软墙判定（#129 修订为相对基线）。

        旧实现用绝对阈值 8GB，但同进程内 docling 转换器（~7-9GB）+ MLX 主/辅
        LLM + LanceDB 的稳定基线本就在 6-10GB（#129 注释自陈），绝对阈值落在
        基线区间内 → 每个子批都触发 force_down、把子批钉死在最小 2；而缩小子批
        **并不能**降低 docling/LLM 占用的 RSS（嵌入激活已被 ``_SUBBATCH_SHAPE_BUDGET``
        钳死在 ~2GB），于是永远回不到墙下 → 永久卡死在 2，与旧 5GB 闩锁版同形。

        改为相对基线：首次观测到的 RSS 记为基线（**高水位**，只升不降，吸收同步中
        后加载的 docling/LLM 等常驻内存——避免「先嵌入后加载」使基线偏低、加载后
        误触发）。仅当 RSS 高出基线 ``_SUBBATCH_RSS_HEADROOM``（嵌入激活预算）才判
        超墙。docling/LLM 的内存是基线一部分，其波动不触发降档；嵌入循环自身只
        贡献被形状预算限制的激活，正常不会越过「基线+余量」，故墙退化为「仅对真正
        异常的 RSS 尖峰」报警，不再误钉子批。绝对地板 ``_SUBBATCH_RSS_LIMIT`` 仅在
        临近 OOM 时兜底。
        """
        if self._rss_baseline is None:
            self._rss_baseline = rss_gb
            return False
        # 先用「旧基线」算有效上限并判定，再把基线抬到高水位——若先抬后比，
        # 任何观测值都会变成新基线、上限随之抬升，导致永远不触发（判定失效）。
        effective = max(_SUBBATCH_RSS_LIMIT,
                        self._rss_baseline + _SUBBATCH_RSS_HEADROOM)
        over = rss_gb > effective
        if rss_gb > self._rss_baseline:
            self._rss_baseline = rss_gb  # 高水位：吸收后加载的常驻内存
        return over


# ---------------------------------------------------------------------------
# 本地模型 provider 开关：embedding / reranker 可切换为「应用内加载本地权重」。
# 由 local.factory.configure_local_models(config) 在初始化时写入一次。
# ---------------------------------------------------------------------------
_EMBED_PROVIDER: Dict[str, Any] = {"provider": "api", "path": "", "backend": "mlx"}
_RERANK_PROVIDER: Dict[str, Any] = {"provider": "api", "path": "", "backend": "mlx"}

# embedding 实例：统一使用 self._ef 单例（进程级共享，见 get_or_create_embedding_function），
# 不再维护多实例并行池——MLX / ONNX 均无法从多实例受益，反而引入死锁/线程安全风险。





def _evict_local_singletons(key_prefix: str) -> int:
    """淘汰并释放某一类本地模型单例（provider 配置变更时调用）。

    ``set_*_provider`` 改变进程级开关后，旧 path/backend 对应的本地实例
    （ONNX InferenceSession ~137MB / MLX 权重 GB 级）会永久滞留
    ``_EF_SINGLETONS`` 直到进程退出——旧实现如此，用户每次在「应用配置」
    里换 embedding/reranker 模型就泄漏一份权重。本地单例语义上是「当前
    配置」的进程级共享实例，配置变更即应全部淘汰。
    """
    with _EF_SINGLETONS_LOCK:
        keys = [k for k in list(_EF_SINGLETONS)
                if isinstance(k, tuple) and k and k[0] == key_prefix]
        for k in keys:
            obj = _EF_SINGLETONS.pop(k, None)
            closer = getattr(obj, "close", None)
            if callable(closer):
                try:
                    closer()
                except Exception:
                    pass
    return len(keys)


def set_embedding_provider(provider: str, path: str = "", backend: str = "mlx") -> None:
    """配置 embedding provider：``api``（fastembed 网络）或 ``local``（本地权重）。"""
    new = {"provider": provider or "api", "path": path or "", "backend": backend or "mlx"}
    if new != _EMBED_PROVIDER:
        # 配置真的变了 → 旧本地单例（GB 级权重）立即淘汰，不留给进程退出
        _evict_local_singletons("__local_embed__")
    _EMBED_PROVIDER.update(new)


def set_matryoshka_dims(dims: int) -> None:
    """配置 Matryoshka 截断维度（``<= 0`` 表示不截断）。

    对所有支持 Matryoshka 的模型（nomic-embed-text 系列、jina-embeddings-v3
    等）生效，由 ``local.factory.configure_local_models`` 从
    ``config.rag_embedding_dims`` 同步过来。维度参与 embedding 指纹，改动后
    旧向量库会因维度/指纹不一致被拒绝，需清空重建。
    """
    global _MATRYOSHKA_DIMS
    try:
        d = int(dims)
    except (TypeError, ValueError):
        d = _DEFAULT_MATRYOSHKA_DIMS
    _MATRYOSHKA_DIMS = d if d > 0 else 0


def set_matryoshka_enabled(enabled: bool) -> None:
    """配置是否对支持 Matryoshka 的模型启用维度裁剪。

    由 ``local.factory.configure_local_models`` 从 ``config.rag_matryoshka_enabled``
    同步过来。为 False 时即便模型支持 Matryoshka 也不裁剪，保留原始维度
    （仍做 int8 量化）。维度指纹随之变化，旧库会被拒绝，需清空重建。
    """
    global _MATRYOSHKA_ENABLED
    _MATRYOSHKA_ENABLED = bool(enabled)


def set_reranker_provider(provider: str, path: str = "", backend: str = "mlx") -> None:
    """配置 reranker provider：``api``（fastembed cross-encoder）或 ``local``。"""
    new = {"provider": provider or "api", "path": path or "", "backend": backend or "mlx"}
    if new != _RERANK_PROVIDER:
        _evict_local_singletons("__local_rerank__")
    _RERANK_PROVIDER.update(new)


# rerank 结果相似度下限（绝对语义阈值），由 config.rag_rerank_min_similarity 经
# set_rerank_min_similarity() 覆盖。<= 0 表示不过滤。
_RERANK_MIN_SIMILARITY = 0.5


def set_rerank_min_similarity(value: float) -> None:
    """配置 rerank 结果相似度下限（绝对语义阈值）。``<= 0`` 表示不过滤。"""
    global _RERANK_MIN_SIMILARITY
    try:
        v = float(value)
    except (TypeError, ValueError):
        return
    _RERANK_MIN_SIMILARITY = max(0.0, v)


# ---- 二值量化粗筛（两段式检索第一阶段，默认关闭）----
# 开启后 search_with_rerank 走「汉明粗筛 top N → 候选集内余弦+BM25 → rerank」
# 两段式；关闭则维持原「ANN + 全表 FTS → RRF → rerank」流程。由
# config.rag_binary_prefilter_enabled / rag_binary_prefilter_top 经
# local.factory.configure_local_models 同步过来。
_BINARY_PREFILTER_ENABLED = False
_DEFAULT_BINARY_PREFILTER_TOP = 200
_BINARY_PREFILTER_TOP = _DEFAULT_BINARY_PREFILTER_TOP


def set_binary_prefilter(enabled: bool, top: int = _DEFAULT_BINARY_PREFILTER_TOP) -> None:
    """配置二值量化粗筛开关与粗筛候选数（top <= 0 时回退默认 200）。"""
    global _BINARY_PREFILTER_ENABLED, _BINARY_PREFILTER_TOP
    _BINARY_PREFILTER_ENABLED = bool(enabled)
    try:
        t = int(top)
    except (TypeError, ValueError):
        t = _DEFAULT_BINARY_PREFILTER_TOP
    _BINARY_PREFILTER_TOP = t if t > 0 else _DEFAULT_BINARY_PREFILTER_TOP


def reset_local_providers() -> None:
    """把 embedding / reranker provider 复位到默认（``api``）。

    ``set_*_provider`` 写的是**进程级模块状态**：GUI 初始化（或任何调用
    ``configure_local_models`` 的代码路径）一旦切到 ``local``，后续所有
    ``VectorStore`` 实例——包括测试里显式用 fastembed 的实例——都会拿到
    ``LocalEmbeddingFunction`` / ``LocalReranker``。本函数供测试夹具与
    「恢复默认配置」路径调用，避免全局开关跨上下文泄漏。
    """
    global _MATRYOSHKA_DIMS, _MATRYOSHKA_ENABLED
    global _BINARY_PREFILTER_ENABLED, _BINARY_PREFILTER_TOP
    _EMBED_PROVIDER.update(provider="api", path="", backend="mlx")
    _RERANK_PROVIDER.update(provider="api", path="", backend="mlx")
    _MATRYOSHKA_DIMS = _DEFAULT_MATRYOSHKA_DIMS
    _MATRYOSHKA_ENABLED = True
    _RERANK_MIN_SIMILARITY = 0.5
    _BINARY_PREFILTER_ENABLED = False
    _BINARY_PREFILTER_TOP = _DEFAULT_BINARY_PREFILTER_TOP


def get_or_create_embedding_function(
    model_name: str = DEFAULT_EMBEDDING_MODEL,
) -> Any:
    """Return a process-wide shared embedding function.

    当 ``_EMBED_PROVIDER["provider"] == "local"`` 时返回本地加载的
    ``LocalEmbeddingFunction``（与 ``FastEmbedEmbeddingFunction`` 同接口）；否则
    走原有 fastembed 路径。两者都以 ``model_name`` 为键缓存单例，避免重复加载
    ~GB 级权重。

    The ONNX model (~137MB) is loaded once and shared across all callers
    (RAG VectorStore, graph_memory GraphMemoryStore, etc.).  ONNX Runtime
    InferenceSession.run() is thread-safe, so concurrent callers can share
    a single model instance without locking on inference.

    This avoids loading multiple copies of the same ~137MB model when both
    RAG and graph_memory are active (which previously cost ~274MB).
    """
    if _EMBED_PROVIDER["provider"] == "local":
        key = ("__local_embed__", _EMBED_PROVIDER["path"] or "default",
               _EMBED_PROVIDER["backend"])
        with _EF_SINGLETONS_LOCK:
            ef = _EF_SINGLETONS.get(key)
            if ef is None:
                from ..local.embedding import LocalEmbeddingFunction
                from ..local import registry
                path = registry.resolve_model_path("embedding", _EMBED_PROVIDER["path"])
                ef = LocalEmbeddingFunction(path, backend=_EMBED_PROVIDER["backend"])
                _EF_SINGLETONS[key] = ef
            return ef
    with _EF_SINGLETONS_LOCK:
        ef = _EF_SINGLETONS.get(model_name)
        if ef is None:
            ef = FastEmbedEmbeddingFunction(model_name=model_name)
            _EF_SINGLETONS[model_name] = ef
        return ef


def get_or_create_reranker() -> Any:
    """返回与 fastembed ``TextCrossEncoder`` 同接口（``.rerank(query, docs)``）的精排器。

    当 provider 为 ``local`` 时返回进程级单例 ``LocalReranker``；否则返回 None，
    交由 ``VectorStore._get_reranker`` 走原有 fastembed 后台加载流程。
    """
    if _RERANK_PROVIDER["provider"] != "local":
        return None
    key = ("__local_rerank__", _RERANK_PROVIDER["path"] or "default",
           _RERANK_PROVIDER["backend"])
    with _EF_SINGLETONS_LOCK:
        rk = _EF_SINGLETONS.get(key)
        if rk is None:
            from ..local.reranker import LocalReranker
            from ..local import registry
            path = registry.resolve_model_path("reranker", _RERANK_PROVIDER["path"])
            rk = LocalReranker(path, backend=_RERANK_PROVIDER["backend"])
            _EF_SINGLETONS[key] = rk
        return rk


# 懒加载互斥：_ensure_model 的「if self._model is None → TextEmbedding(...)」
# 之间无锁，ingest worker / 主线程 add_streaming / agent 检索 / graph_memory /
# skill_retriever 首次并发调用会各自加载一份 ~137MB ONNX 模型（后写者覆盖
# 实例属性，先加载那份纯泄漏）。加载完成前的 GIL 释放点（_time.sleep）正好
# 放大这个窗口。进程级锁 + 双重检查。
_MODEL_LOAD_LOCK = threading.Lock()


def _cpu_only_kwargs(cls) -> Dict[str, Any]:
    """返回强制 CPU-only 所需的构造参数（当前 fastembed 不支持时返回 {}）。

    显式传 ``providers=["CPUExecutionProvider"]`` 让 ONNX Runtime 的 EP 选择
    不依赖 FastEmbed 的默认回退——否则一旦环境里装了 onnxruntime-gpu，
    ``cuda=Device.AUTO`` 会静默切到 CUDA，与 OCR/解析全程 CPU 的设计不符，
    同一向量库在不同机器上的数值行为也会漂移。

    ``providers`` 参数在较老的 fastembed 上不存在（poetry.lock 仍锁 0.8.0，
    而 pyproject 已要求 >=0.9.0）。用签名探测而不是 try/except TypeError：
    加载失败的原因很多，把「参数不支持」和「模型下载失败」混在同一个异常
    分支里会让错误信息误导用户。探测不到就退化为不传（旧版本行为不变）。
    """
    try:
        import inspect
        params = inspect.signature(cls.__init__).parameters
    except (TypeError, ValueError):  # pragma: no cover - 内置/C 实现类
        return {}
    if "providers" not in params:
        return {}
    return {"providers": ["CPUExecutionProvider"]}


# ---------------------------------------------------------------------------
# Vector store backed by LanceDB
# ---------------------------------------------------------------------------


def _call_on_batch(on_batch, n_added: int, total: int,
                   dt_embed: float, dt_store: float) -> None:
    """回调批次进度：**兼容两种签名**。

    新签名 ``on_batch(n_added, total, timing)`` 能拿到本批的向量化（embed）
    与入库（table.add）耗时——同步日志靠它按文件分摊出「哪一段最慢」；旧的
    两参数回调继续按原样调用（第三方/旧调用方零影响）。
    """
    if on_batch is None:
        return
    try:
        if len(inspect.signature(on_batch).parameters) >= 3:
            on_batch(n_added, total, {"embed": dt_embed, "store": dt_store})
            return
    except (TypeError, ValueError):
        pass
    on_batch(n_added, total)


def _embedding_model_name(ef: Any) -> str:
    """从 embedding 函数提取稳定的模型标识（embedding 指纹）。

    FastEmbed / 本地实现都提供 ``name()``（如 ``fastembed:nomic-...`` /
    ``local:mlx:bge-small-zh-v1.5-mlx``）。测试注入的假 ef 可能没有
    ``name()`` —— 用类限定名兜底（跨实例稳定，同类两次注入视为同一模型）。
    """
    name = getattr(ef, "name", None)
    if callable(name):
        try:
            s = name()
            if isinstance(s, str) and s.strip():
                return s.strip()
        except Exception:
            pass
    return f"{type(ef).__module__}.{type(ef).__qualname__}"


def _table_vector_dim(table: Any) -> Optional[int]:
    """读取向量表 schema 中 vector 列的 fixed_size_list 维度；读不到返回 None。"""
    try:
        for field in table.schema:
            if field.name == "vector":
                size = int(getattr(field.type, "list_size", 0) or 0)
                return size or None
    except Exception:
        pass
    return None


# ---------------------------------------------------------------------------
# RRF（Reciprocal Rank Fusion）——混合检索的粗排与兜底融合
# ---------------------------------------------------------------------------

# RRF 常数：工业界默认 60（rank 越靠前贡献越大，但单一通道的头部不垄断排序）。
_RRF_K = 60
# Weighted RRF 通道权重：score = Σ w_i / (k + rank)。语义召回（向量）是混合
# 检索的主通道（同义改写/跨语言），BM25 只补关键词精确命中（专名/书名/错误码），
# 故向量 0.7、BM25 0.3——避免关键词字面巧合把弱语义候选抬进头部。
_RRF_VEC_WEIGHT = 0.7
_RRF_FTS_WEIGHT = 0.3
# 送入 cross-encoder 精排的候选上限（RRF 粗排后截断）。默认池 = 2 × top_k × 4，
# top_k=5 时仅 40 条不会触发；top_k 调大或候选倍率调大时防止精排候选爆炸。
_RERANK_MAX_CANDIDATES = 60


def _rrf_fuse(
    rankings: List[List[Dict[str, Any]]],
    key_fn: Any,
    k: int = _RRF_K,
    weights: Optional[List[float]] = None,
) -> List[Tuple[Dict[str, Any], float]]:
    """Weighted Reciprocal Rank Fusion：score = Σ w_i / (k + rank)。

    ``rankings`` 为多路「已按相关度降序」的候选列表（rank 从 1 计）；
    ``weights`` 为每路的通道权重（缺省全 1 = 标准 RRF）。同一候选
    （``key_fn`` 相同）在多路出现时加权分数累加——这正是 RRF 的价值：
    两路都靠前的候选显著胜出，权重则控制各路的相对话语权。返回
    ``[(候选, 融合分)]`` 按融合分降序。
    """
    if weights is None:
        weights = [1.0] * len(rankings)
    scores: Dict[Any, float] = {}
    items: Dict[Any, Dict[str, Any]] = {}
    for ranking, weight in zip(rankings, weights):
        for rank, item in enumerate(ranking, start=1):
            kk = key_fn(item)
            scores[kk] = scores.get(kk, 0.0) + weight / (k + rank)
            if kk not in items:
                items[kk] = item
    ordered = sorted(scores.keys(), key=lambda kk: scores[kk], reverse=True)
    return [(items[kk], scores[kk]) for kk in ordered]


# ---------------------------------------------------------------------------
# 查询缓存（TTL + 表版本失效）
# ---------------------------------------------------------------------------

# 查询缓存 TTL（秒）与容量（条）。主失效机制是 LanceDB 表版本号（任何写入/
# 删除都会递增，跨进程共享同一磁盘表时也能感知对方写入），TTL 只是兜底；
# clear() 会 drop 重建表（版本号从 1 重新开始），由 _query_cache_gen 代际号
# 兜住这种重置。
_QUERY_CACHE_TTL = 600.0
_QUERY_CACHE_MAX = 256


def _table_state_token(table: Any) -> int:
    """表的「数据版本」令牌：优先 LanceDB version（任何写操作都递增），
    退化用 count_rows。用于查询缓存的跨进程失效感知。"""
    try:
        return int(table.version)
    except Exception:
        pass
    try:
        return int(table.count_rows())
    except Exception:
        return -1


# ---------------------------------------------------------------------------
# 嵌入缓存：按「模型标识 + 文本内容 hash」复用向量
# ---------------------------------------------------------------------------

# 磁盘缓存用 sqlite（标准库）而非 LanceDB 表：这是**精确键 KV 查找**（不需要
# 向量索引），sqlite 的 PRIMARY KEY 点查 O(log n) 且无 schema/维度问题；向量
# 按 float16 blob 存储（int8 量化下游远比 float16 粗糙，精度无损感知）。
_EMBED_CACHE_DB = "embedding_cache.sqlite"
# 保护 _get_embed_cache 的惰性初始化（多实例并发首次调用）
_EMBED_CACHE_INIT_LOCK = threading.Lock()
# 内存 LRU 上限（条）。768 维 float16 ≈ 1.5KB/条 → 16k 条 ≈ 25MB。
_EMBED_CACHE_MEM_MAX = 16384
# 磁盘行数上限：超过按 created_at 淘汰最旧的一半（内容寻址缓存，淘汰无损
# 正确性、只损命中率）。
_EMBED_CACHE_DISK_MAX_ROWS = 500_000


class _EmbeddingCache:
    """嵌入向量缓存（内存 LRU + sqlite 磁盘层），线程安全、失败自动降级。

    收益来源：① 重同步时「已变更文件内未变化的切片」不再重嵌（manifest 只按
    整文件跳过，文件内改动历来是整文件重算）；② 跨文件的重复内容（样板文字、
    目录页等）。任何缓存层出错都自动降级为直连嵌入，绝不影响 ingest 正确性。
    key = sha256(模型标识 + 原始文本)——换 embedding 模型后旧条目天然不命中，
    且缓存存模型**原始输出**（非 int8 量化结果），Matryoshka 维度配置变更
    不影响命中率，截断/归一化/量化在命中后照常走 _prepare_stored_vector。
    """

    def __init__(self, dir_path: str, namespace: str):
        self._dir = dir_path
        self._ns = namespace
        self._mem: "OrderedDict[str, List[float]]" = OrderedDict()
        self._lock = threading.RLock()
        self._con: Optional[Any] = None
        self._failed = False        # 整体不可用（初始化/store 失败）
        self._disk_ok = True        # 仅磁盘层不可用（内存缓存继续生效）

    def _key(self, text: str) -> str:
        return hashlib.sha256(f"{self._ns}\x00{text}".encode("utf-8")).hexdigest()

    def _fail(self, why: str, e: Exception) -> None:
        self._failed = True
        logger.warning("  ⚠ 嵌入缓存不可用（本次进程内直连嵌入）: %s: %s", why, e)

    def lookup(self, texts: List[str]) -> List[Optional[List[float]]]:
        """批量查询：返回与 ``texts`` 等长的列表，命中为向量、未命中为 None。"""
        out: List[Optional[List[float]]] = [None] * len(texts)
        if self._failed:
            return out
        try:
            with self._lock:
                misses: List[int] = []
                keys: List[str] = []
                for i, t in enumerate(texts):
                    k = self._key(t)
                    keys.append(k)
                    v = self._mem.get(k)
                    if v is not None:
                        self._mem.move_to_end(k)
                        out[i] = v
                    else:
                        misses.append(i)
                if misses and self._disk_ok:
                    try:
                        disk = self._disk_lookup([keys[i] for i in misses])
                        for i in misses:
                            v = disk.get(keys[i])
                            if v is not None:
                                out[i] = v
                                self._mem_put(keys[i], v)
                    except Exception as e:
                        # 磁盘层坏了只降级磁盘（内存缓存继续），不整体报废。
                        self._disk_ok = False
                        logger.warning("  ⚠ 嵌入缓存磁盘查询失败（降级内存缓存）: %s", e)
            return out
        except Exception as e:
            self._fail("lookup", e)
            return [None] * len(texts)

    def store(self, texts: List[str], vectors: List[List[float]]) -> None:
        if self._failed or not texts or len(texts) != len(vectors):
            return
        try:
            with self._lock:
                keys = [self._key(t) for t in texts]
                for k, v in zip(keys, vectors):
                    self._mem_put(k, list(v))
                if self._disk_ok:
                    try:
                        self._disk_store(keys, vectors)
                    except Exception as e:
                        self._disk_ok = False
                        logger.warning("  ⚠ 嵌入缓存磁盘写入失败（降级内存缓存）: %s", e)
        except Exception as e:
            self._fail("store", e)

    def release(self) -> None:
        """释放内存缓存并关闭磁盘连接（close 时调用；磁盘文件保留，
        下次打开继续命中）。"""
        with self._lock:
            self._mem.clear()
            if self._con is not None:
                try:
                    self._con.close()
                except Exception:
                    pass
                self._con = None

    def _mem_put(self, k: str, v: List[float]) -> None:
        self._mem[k] = v
        self._mem.move_to_end(k)
        while len(self._mem) > _EMBED_CACHE_MEM_MAX:
            self._mem.popitem(last=False)

    def _open_disk(self) -> None:
        if self._con is not None:
            return
        con = sqlite3.connect(
            os.path.join(self._dir, _EMBED_CACHE_DB), check_same_thread=False)
        con.execute("PRAGMA journal_mode=WAL")
        # agent 引擎与 UI 同步 worker 会各开一个连接到同一份缓存 DB：
        # 没有 busy_timeout 时一次写锁竞争即抛 "database is locked"，该实例
        # 的磁盘缓存会被永久关闭。
        con.execute("PRAGMA busy_timeout=5000")
        con.execute(
            "CREATE TABLE IF NOT EXISTS cache ("
            "key TEXT PRIMARY KEY, dim INTEGER, vec BLOB, created_at REAL)")
        # 淘汰路径按 created_at 排序；50 万行时无索引的全表排序会造成
        # 明显的同步期 I/O 抖动。
        con.execute("CREATE INDEX IF NOT EXISTS idx_cache_created_at "
                    "ON cache(created_at)")
        con.commit()
        self._con = con

    def _disk_lookup(self, keys: List[str]) -> Dict[str, List[float]]:
        """按 key 集合点查磁盘缓存。key 为 sha256 hex，参数化查询无注入风险。"""
        self._open_disk()
        found: Dict[str, List[float]] = {}
        for i in range(0, len(keys), 256):
            batch = keys[i:i + 256]
            sql = ("SELECT key, vec FROM cache WHERE key IN (%s)"
                   % ",".join("?" * len(batch)))
            for k, blob in self._con.execute(sql, batch):
                # float16 blob → float32 list（float16 精度远粗于 int8 量化
                # 下游，且 array 模块的 'e' typecode 在部分平台缺失，统一走
                # numpy——lancedb/pyarrow 链路必带）。
                found[k] = np.frombuffer(blob, dtype=np.float16).astype(
                    np.float32).tolist()
        return found

    def _disk_store(self, keys: List[str], vectors: List[List[float]]) -> None:
        self._open_disk()
        rows = []
        for k, v in zip(keys, vectors):
            rows.append((k, len(v),
                         np.asarray(v, dtype=np.float16).tobytes(),
                         time.time()))
        self._con.executemany(
            "INSERT OR REPLACE INTO cache (key, dim, vec, created_at) "
            "VALUES (?, ?, ?, ?)", rows)
        self._con.commit()
        try:
            n = self._con.execute("SELECT COUNT(*) FROM cache").fetchone()[0]
            if n > _EMBED_CACHE_DISK_MAX_ROWS:
                # 淘汰最旧的一半：内容寻址缓存，淘汰只损命中率不损正确性。
                self._con.execute(
                    "DELETE FROM cache WHERE key IN ("
                    "SELECT key FROM cache ORDER BY created_at LIMIT ?)",
                    (n - _EMBED_CACHE_DISK_MAX_ROWS // 2,))
                self._con.commit()
                logger.info("  ├─ 嵌入缓存磁盘超上限，已淘汰最旧条目 (%d → %d)",
                            n, _EMBED_CACHE_DISK_MAX_ROWS // 2)
        except Exception:
            pass


class VectorStore:
    """Local vector store backed by LanceDB with FastEmbed embeddings.

    Uses nomic-ai/nomic-embed-text-v1.5 via ONNX Runtime for local inference.
    Supports optional FastEmbed reranker (bge-reranker-v2-m3) for precise
    post-retrieval scoring.
    """

    def __init__(
        self,
        persist_dir: str,
        embedding_model: str = DEFAULT_EMBEDDING_MODEL,
        rerank_model: str = DEFAULT_RERANK_MODEL,
        embedding_function: Optional[Any] = None,
    ):
        self._persist_dir = persist_dir
        self._embedding_model = embedding_model
        self._rerank_model = rerank_model
        self._custom_ef = embedding_function  # for testing injection
        self._db = None
        self._table = None
        self._documents_table = None  # 文档元数据表（缩略版本 + markdown）
        # 保护 documents 表懒创建 + 写操作。用 RLock：upsert_document /
        # delete_document 会「持锁后再调用 _ensure_documents_table()」，普通
        # Lock 会在此自锁死（见 _ensure_documents_table 的注释）。
        self._documents_lock = threading.RLock()
        # 保护整个 store 的懒初始化（连接/建表/schema 迁移只允许一次）。
        self._init_lock = threading.RLock()
        # Matryoshka 判定缓存（依赖当前 _ef，初始化/换 provider 时复位）。
        self._matryoshka_cache: Optional[bool] = None
        # 二值粗筛列可用性（开关开启 + 表含 vector_bin 列），按实例缓存；
        # _ensure_initialized / 迁移 / clear 后复位。
        self._bin_ready_cache: Optional[bool] = None
        # 保护 reranker 状态机（避免并发加载两份 ~500MB 模型）。
        self._reranker_lock = threading.RLock()
        # reranker 输出是否为原始 logits（需 sigmoid 归一化）。首次打分时探测
        # 一次并缓存，之后按模型固定处理 —— 见 rerank() 内注释。
        self._reranker_is_logits: Optional[bool] = None
        # close() 后置位：后台加载线程完成时不得把模型写回本实例。
        self._closed = False
        # ---- 在途操作计数：与 clear()/close() 互斥 ----
        # clear() 会 drop_table、close() 会把 _db 置 None，二者若与在途的
        # add/search 并发，在途操作会打到已删除的表或 None 连接上（表现是
        # 随机 AttributeError / 检索到已删数据）。这里用在途计数 + 条件变量：
        # 业务操作进出各记一次，clear/close 先排空在途操作再动手。
        self._op_cv = threading.Condition(threading.Lock())
        self._inflight = 0
        self._closing = False
        # documents 表内容缓存：避免 get_document_digest / list_documents 每次
        # 都全表 to_pylist()（表内含完整 markdown，反复全量扫描既慢又占内存）。
        # 写入（upsert/delete/clear）时置 None 失效，下次读取时重新加载。
        self._documents_cache: Optional[List[Dict[str, Any]]] = None
        self._ef = None  # embedding function
        self._subbatch_tuner = _SubBatchTuner()  # 自适应子批大小（#125）
        # 后台向量回填线程状态必须在 __init__ 就绪：engine 启动恢复钩子在
        # 懒初始化（_initialize_locked）之前就会调 start_backfill()。
        self._backfill_thread: Optional[threading.Thread] = None
        self._backfill_stop = threading.Event()
        self._backfill_lock = threading.Lock()
        self._initialized = False
        self._table_checked = False  # 是否已检查过 table_names（避免重复磁盘扫描）
        self._fts_ready = False  # BM25 全文索引是否已就绪
        self._fts_checked = False  # 是否已尝试创建过 FTS 索引
        self._fts_failed = False  # 建索引曾失败 → 不再重试（见 _ensure_fts_index）
        self._vec_index_ready = False  # 向量 ANN 索引是否已就绪（仅日志/探测用）
        self._vec_index_failed = False  # 建索引曾失败 → 不再重试（回退 flat 检索）
        # 嵌入缓存（内容 hash → 向量；内存 LRU + 磁盘表），惰性初始化。
        self._embed_cache: Optional[_EmbeddingCache] = None
        # 查询缓存：key=(kind, query, top_k, where) → (过期时间, 表版本, 代际, 结果)。
        # 主失效机制 = LanceDB 表版本（写入即递增，跨进程感知）；gen 兜住 clear()
        # drop 重建表导致的版本号重置。
        self._query_cache: "OrderedDict[Any, Tuple[float, int, int, List[Dict[str, Any]]]]" = OrderedDict()
        self._query_cache_gen = 0
        self._query_cache_lock = threading.Lock()
        # rerank 是否走了回退路径（RRF/向量排序）：回退结果不进查询缓存，
        # 避免「reranker 加载失败期间的降级排序」被缓存 10 分钟。
        self._last_rerank_used_fallback = False
        # 降级标记必须是「每次调用」的局部状态：rag_search 在内核的并行白名单
        # 里，多个检索并发共享同一 VectorStore，实例属性会互相串味（A 读到 B
        # 的降级结果，甚至把降级排序写进 10 分钟查询缓存）。
        self._rerank_tls = threading.local()
        # 当前打开的表是否已通过 embedding 指纹校验（通过后不再重复读 meta 表）。
        # 建表 / 表被 clear 或 close 后复位，下次 add/search 重新校验。
        self._fingerprint_checked = False

    # ------------------------------------------------------------------
    # lifecycle
    # ------------------------------------------------------------------

    # ------------------------------------------------------------------
    # 在途操作计数（与 clear/close 互斥）
    # ------------------------------------------------------------------

    def _begin_op(self) -> None:
        """登记一次在途操作。store 已关闭/正在关闭时抛明确的错误。

        ``_closing`` 必须一起检查：``clear()`` 排空完在途操作后会执行
        drop_table，若此时新操作仍能进来，就正好撞上这次改动想消除的竞态
        （读到/写到一张已被删除的表）。旧实现只检查 ``_closed``，漏了它。
        """
        with self._op_cv:
            if self._closed:
                raise RuntimeError("VectorStore is closed")
            if self._closing:
                raise RuntimeError("VectorStore is shutting down (clear in progress)")
            self._inflight += 1

    def _end_op(self) -> None:
        with self._op_cv:
            self._inflight = max(0, self._inflight - 1)
            if self._inflight == 0:
                self._op_cv.notify_all()

    def _drain_ops(self, timeout: float = 10.0) -> bool:
        """排空在途操作，期间拒绝新的操作。返回 True 表示已排空。

        超时后仍会继续：关闭/清空不能因为某个卡住的操作（例如慢 embedding）
        而永久挂起，宁可冒一次竞态也不能把 UI 卡死。
        """
        deadline = time.monotonic() + timeout
        with self._op_cv:
            self._closing = True
            while self._inflight > 0:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    logger.warning(
                        "VectorStore: %d 个在途操作未在 %.0fs 内结束，将继续关闭",
                        self._inflight, timeout,
                    )
                    return False
                self._op_cv.wait(remaining)
            return True

    def _resume_ops(self) -> None:
        """clear() 结束后解除「拒绝新操作」状态。"""
        with self._op_cv:
            self._closing = False
            self._op_cv.notify_all()

    def _ensure_initialized(self) -> None:
        if self._initialized:
            return
        # ingest 的 4 个 worker 会并发走到这里（upsert_document / add_streaming
        # 都会触发），若不加锁，多个线程会同时执行 lancedb.connect /
        # create_table / schema 迁移，轻则重复建表报错，重则 schema 迁移互相
        # 覆盖。与 _ensure_documents_table 相同的双重检查模式。
        with self._init_lock:
            if self._initialized:
                return
            self._initialize_locked()

    def _initialize_locked(self) -> None:
        """``_ensure_initialized`` 的实现，调用方必须已持有 _init_lock。"""
        logger.info("  正在初始化向量库...")
        try:
            import lancedb
        except ImportError:
            raise ImportError(
                "lancedb is required for RAG vector storage. pip install lancedb"
            )

        os.makedirs(self._persist_dir, exist_ok=True)

        logger.info("  连接 LanceDB: %s", self._persist_dir)
        self._db = lancedb.connect(self._persist_dir)
        # 实例可以被 close() 之后重新初始化（_initialized 会被置回 False）。
        # 不复位 _closed 的话，后台 reranker 加载线程一看到它就丢弃模型并
        # return —— 重排对该实例永久失效，且没有任何日志。
        self._closed = False
        # _closing 同理：close() 的 _drain_ops() 会把它置 True 且不再复位
        # （close 后本应永久拒绝新操作）。但本引擎的实例支持复活重连，
        # 不复位会让复活后的实例被 _begin_op 永久拒绝（「clear in progress」）。
        self._closing = False
        # 重新初始化后表句柄会重新打开，指纹校验必须重跑（当前 ef 可能已变）。
        self._fingerprint_checked = False
        # 当前 ef 可能已换（provider/路径变更），Matryoshka 判定需重算。
        self._matryoshka_cache = None
        self._bin_ready_cache = None
        # 两段式检索的「内存矩阵缓存」（二值/int8 向量/分词/原文等），按表行数
        # 失效；add/delete/clear/迁移会复位。避免每查询走 LanceDB 扫盘/回读。
        self._bin_cache = None
        # 后台向量回填线程（defer 异步填充模式）：单写者 daemon，stop Event
        # 由 close()/stop_backfill() 置位；恢复（重启/同步后）由
        # start_backfill() 幂等拉起。
        self._backfill_thread: Optional[threading.Thread] = None
        self._backfill_stop = threading.Event()
        self._backfill_lock = threading.Lock()

        # Use injected embedding function (for testing) or create FastEmbed one
        if self._custom_ef is not None:
            self._ef = self._custom_ef
        else:
            # Use the process-wide shared singleton to avoid loading
            # multiple copies of the ~137MB ONNX model (RAG + graph_memory).
            self._ef = get_or_create_embedding_function(self._embedding_model)

        # Open existing table or defer creation until first add
        if _TABLE_NAME in self._db.table_names():
            self._table = self._db.open_table(_TABLE_NAME)
            self._check_schema_migration()

        # Open the documents metadata table (if it already exists).
        if _DOCUMENTS_TABLE_NAME in self._db.table_names():
            self._documents_table = self._db.open_table(_DOCUMENTS_TABLE_NAME)
            self._migrate_documents_schema()

        self._initialized = True
        count = self._table.count_rows() if self._table is not None else 0
        logger.info("  向量库初始化完成: 当前存储 %d 条向量记录", count)

    def _check_schema_migration(self) -> None:
        """Migrate an existing table to include the ``text_fts``/``vector_bin`` columns.

        The BM25 full-text index lives on a pre-tokenized ``text_fts`` column;
        the binary prefilter scans the ``vector_bin`` column (二值量化粗筛).
        Tables created before these features lack the columns; since LanceDB
        schemas are immutable, we rebuild the table (data survives — it is
        re-read from the old table and re-written with the new columns).
        """
        if self._table is None:
            return
        try:
            schema = self._table.schema
            names = schema.names
            missing = [c for c in (_FTS_COLUMN, _BIN_COLUMN, "embedded")
                       if c not in names]
            if not missing:
                return
        except Exception:
            return

        logger.info("  ⚙ 检测到旧版向量表（缺少 %s 列），自动迁移...",
                    " / ".join(missing))
        try:
            # Read all existing rows via PyArrow (无 pandas 依赖)。
            arrow_table = self._table.to_arrow()
            records = []
            for row in arrow_table.to_pylist():
                rec = {
                    "id": row["id"],
                    "text": row["text"],
                    "vector": row["vector"],
                    "source": row["source"],
                    "chunk_index": row["chunk_index"],
                }
                if _FTS_COLUMN in missing:
                    rec[_FTS_COLUMN] = _tokenize_for_fts(rec["text"])
                elif _FTS_COLUMN in row:
                    # 旧表已有该列时必须原样带回：重建记录的列集合必须与
                    # 新 schema 完全一致（缺列会让 create_table 直接抛
                    # "different number of columns"）。
                    rec[_FTS_COLUMN] = row[_FTS_COLUMN]
                if _BIN_COLUMN in missing:
                    # 二进制向量从已存的量化向量派生（sign 位打包）——与新增行
                    # 的派生来源一致（见 _binarize_quantized），无需重嵌。
                    rec[_BIN_COLUMN] = _binarize_quantized(rec["vector"])
                if "embedded" in missing:
                    # 存量行的向量都是真实嵌入结果（defer 是新特性），默认 True。
                    rec["embedded"] = True
                records.append(rec)

            # LanceDB OSS 无 rename_table，只能 drop 后重建。数据已在内存
            # 的 records 中，drop 旧表后 create 失败可再次尝试；即使最终
            # 失败，RAG 数据也可从源文件重新同步恢复（幂等）。
            self._db.drop_table(_TABLE_NAME)
            self._table = None
            if records:
                _dim = len(records[0]["vector"])
                self._table = self._db.create_table(
                    _TABLE_NAME, records, schema=_vector_table_schema(_dim))
                # drop 重建会丢掉 ANN / FTS 索引，立即重建（原实现留待下次
                # add 时懒建，期间检索/粗筛走无索引路径）。
                self._fts_ready = False
                self._ensure_fts_index(self._table)
                self._ensure_vector_index(self._table)
                self._invalidate_bin_cache()
            self._table_checked = True
            self._bin_ready_cache = None
            logger.info("  ⚙ 向量表迁移完成（新增 %s 列，%d 条记录）",
                        " / ".join(missing), len(records))
        except Exception as e:
            logger.warning("  ⚠ 向量表迁移失败（BM25 索引将不可用）: %s", e)
            self._table = None
            self._table_checked = False

    def _ensure_table(self) -> Optional[Any]:
        """Open existing table if it exists, return None if not yet created.

        Re-checks ``table_names()`` on every call when ``_table`` is None,
        because the table may have been created by another RAGEngine instance
        (e.g. SyncKnowledgeWorker) after this VectorStore was first initialized.
        Caching "table doesn't exist" was a premature optimization that caused
        a real bug: after sync wrote data via a separate engine, this engine's
        search() still returned empty because it never re-checked.

        LanceDB's ``table_names()`` is cheap (directory listing), so the
        per-call cost is acceptable for correctness.
        """
        if self._table is not None:
            return self._table
        if _TABLE_NAME in self._db.table_names():
            self._table = self._db.open_table(_TABLE_NAME)
            self._table_checked = True
        return self._table

    def _create_or_open_table(self, first_records: List[Dict[str, Any]]):
        """竞态安全的建表：返回 ``(table, created)``。

        锁内重查 —— 另一实例/线程可能已建好；竞争失败时打开已存在的表并返回
        ``created=False``，让调用方改走 upsert 路径，而不是抛异常丢数据。
        """
        with _TABLE_CREATE_LOCK:
            table = self._ensure_table()
            if table is not None:
                return table, False
            try:
                # 显式 schema：vector 列用 float16 精确承载 int8 量化值（LanceDB
                # 无法检索真 int8 列）。维度取首条记录（nomic 截断后为 256）。
                _dim = len(first_records[0]["vector"]) if first_records else 0
                self._table = self._db.create_table(
                    _TABLE_NAME, first_records,
                    schema=_vector_table_schema(_dim) if _dim else None,
                )
                self._table_checked = True
                # 建表即记录 embedding 指纹（模型 + 维度）：换模型后打开旧库
                # 时据此拒绝 add/search，而不是静默混用或抛 Arrow 字节长度错误。
                self._write_stored_fingerprint(
                    self._get_fingerprint(),
                    len(first_records[0]["vector"]) if first_records else None,
                )
                return self._table, True
            except Exception as e:
                if "exist" in str(e).lower():
                    try:
                        self._table = self._db.open_table(_TABLE_NAME)
                        self._table_checked = True
                        return self._table, False
                    except Exception:
                        pass
                raise

    # ------------------------------------------------------------------
    # embedding 指纹校验（换模型后防止旧库静默混用 / 维度不匹配）
    # ------------------------------------------------------------------

    def _is_matryoshka(self) -> bool:
        """当前 embedding 是否走 Matryoshka 截断。

        需同时满足：① 全局开关 ``_MATRYOSHKA_ENABLED``（由 config.
        rag_matryoshka_enabled 同步）开启；② 实际加载的 ef 是支持 Matryoshka
        的模型（nomic-embed-text 系列 / jina-embeddings-v3 等，按子串判定，
        覆盖本地与 fastembed 两条路径）。
        """
        if not _MATRYOSHKA_ENABLED:
            return False
        if self._matryoshka_cache is None:
            # 只依据**实际加载的** ef 名称判定：self._embedding_model 是
            # fastembed 模型 id，local 模式下可能与真正加载的本地权重不一致
            # （例如本地选 bge、而配置里仍留着 nomic 的 fastembed 名），用它
            # 会误把非 nomic 模型当成 nomic 而错误截断维度。
            self._matryoshka_cache = _is_matryoshka_model(
                _embedding_model_name(self._ef)
            )
        return self._matryoshka_cache

    def _prepare_stored_vector(self, vec: List[float]) -> List[float]:
        """原始 FP32 向量 → 入库/查询用的 int8 量化向量（两条路径唯一收口）。

        截断维度取模块级 ``_MATRYOSHKA_DIMS``（由 config.rag_embedding_dims
        经 ``set_matryoshka_dims`` 同步，默认 128；<=0 不截断）；是否截断还受
        全局开关 ``_MATRYOSHKA_ENABLED``（config.rag_matryoshka_enabled）节制。
        """
        return _prepare_vector_for_index(
            vec, self._is_matryoshka(), self._effective_matryoshka_dims())

    def _effective_matryoshka_dims(self) -> int:
        """当前模型实际 Matryoshka 截断维度（统一取配置维度，<=0 表示不截断）。"""
        return _matryoshka_dims_for(_embedding_model_name(self._ef), _MATRYOSHKA_DIMS)

    def _get_fingerprint(self) -> str:
        """当前 embedding 函数的模型指纹（含向量编码版本/截断维度）。"""
        dims = self._effective_matryoshka_dims() if self._is_matryoshka() else 0
        return f"{_embedding_model_name(self._ef)}|{_VECTOR_CODEC_TAG}|m{dims}"

    def _read_stored_fingerprint(self) -> Optional[Tuple[str, Optional[int]]]:
        """读取主表的 embedding 指纹，返回 ``(model, dim)``；无记录返回 None。

        指纹存放在同库的 ``_embedding_meta`` 表里（按 table_name 区分行）。
        表不存在 / 行缺失 / 内容损坏都按 None（老库语义）处理。
        调用方须已完成 ``_ensure_initialized()``。
        """
        try:
            if _META_TABLE_NAME not in self._db.table_names():
                return None
            meta = self._db.open_table(_META_TABLE_NAME)
            for row in meta.to_arrow().to_pylist():
                if row.get("table_name") != _TABLE_NAME:
                    continue
                model = str(row.get("model") or "").strip()
                if not model:
                    return None
                dim = int(row.get("dim") or 0)
                return model, (dim or None)
        except Exception as e:
            logger.warning("VectorStore: 读取 embedding 指纹失败（按无指纹处理）: %s", e)
        return None

    def _write_stored_fingerprint(self, model: str, dim: Optional[int] = None) -> None:
        """写入/覆盖主表的 embedding 指纹。调用方须已完成 ``_ensure_initialized()``。

        写失败只记日志降级——指纹缺失的下轮打开会重新「采用」，不能因为它
        阻塞正常的业务写入。
        """
        row = {"table_name": _TABLE_NAME, "model": model, "dim": int(dim or 0)}
        with _META_TABLE_LOCK:
            try:
                if _META_TABLE_NAME in self._db.table_names():
                    meta = self._db.open_table(_META_TABLE_NAME)
                    meta.delete(f"table_name = '{_TABLE_NAME}'")
                    meta.add([row])
                else:
                    self._db.create_table(_META_TABLE_NAME, [row])
            except Exception as e:
                logger.warning("VectorStore: 写入 embedding 指纹失败: %s", e)

    def _check_embedding_compat(self, table: Any) -> None:
        """库与当前 embedding 模型的指纹校验，不匹配抛 RuntimeError。

        - 指纹一致 → 通过（结果按实例缓存，add/search 不再重复读 meta 表）。
        - 无指纹（老版本建的库，历史模型无从得知）→ 采用当前模型为基线并回写。
        - 指纹不一致 → 明确报错，给出「清空重建 / 切回原模型」两条出路。

        注意：**不在初始化时抛错** —— 否则 ``clear()`` 也会被拦住，用户失去
        自愈通道；只在真正读写向量的路径（add / search）拦截。
        """
        if self._fingerprint_checked:
            return
        fp = self._get_fingerprint()
        with _META_TABLE_LOCK:
            stored = self._read_stored_fingerprint()
            if stored is None:
                # 老库（无指纹）：历史模型无从得知，采用当前模型为基线；
                # 维度从表 schema 读出一并记录（后续不匹配的报错可显示真实值）。
                self._write_stored_fingerprint(fp, _table_vector_dim(table))
                logger.info(
                    "VectorStore: 向量库无 embedding 指纹（旧版本数据），"
                    "已按当前模型 %s 建立基线", fp)
                self._fingerprint_checked = True
                return
            stored_model, stored_dim = stored
            if stored_model == fp:
                self._fingerprint_checked = True
                return
        dim_txt = f"{stored_dim} 维" if stored_dim else "维度未知"
        raise RuntimeError(
            "向量库与当前 embedding 模型不匹配，已拒绝操作：\n"
            f"  库内向量由 {stored_model!r}（{dim_txt}）生成，当前模型为 {fp!r}。\n"
            "不同模型的向量不在同一语义空间，混用会静默污染检索结果；"
            "维度不同时也无法写入。\n"
            "处理方式（二选一）：\n"
            "  1. 清空知识库后重新同步（设置界面「清空知识库」，全部文档将用"
            "当前模型重新嵌入）；\n"
            "  2. 在配置中切回原模型。"
        )

    def _check_vector_dim(self, table: Any, vector_len: int) -> None:
        """实际向量长度 vs 表 schema 维度校验。

        兜底场景：老库（无指纹）被当前模型「采用」后，若两者维度不同，指纹
        校验发现不了——这里用 schema 里真实的 list_size 拦下，给出可读的
        错误（否则 LanceDB 抛的是 Arrow 字节长度错误，用户无从下手）。
        """
        expected = _table_vector_dim(table)
        if not expected or not vector_len or vector_len == expected:
            return
        raise RuntimeError(
            f"向量维度不匹配：向量库列为 {expected} 维，当前 embedding 模型产出 "
            f"{vector_len} 维。向量库很可能是用旧模型建的——请清空知识库后重新"
            "同步，或在配置中切回原模型。"
        )

    def _validate_existing_table(self, table: Any, sample_vector=None) -> None:
        """对已存在的向量表做一致性校验：指纹 +（可选）首个向量的维度。"""
        self._check_embedding_compat(table)
        if sample_vector is not None:
            self._check_vector_dim(table, len(sample_vector))

    # ------------------------------------------------------------------
    # CRUD
    # ------------------------------------------------------------------

    @_store_op
    def add(
        self,
        chunks: List[Dict[str, Any]],
        batch_size: int = 100,
    ) -> int:
        """Add document chunks to the vector store. Returns number of chunks added.

        Upsert 语义：先按 source 删除该来源的全部旧记录（处理文档缩减后
        残留旧 chunks 的情况），再插入新记录。embedding 分批进行以避免 OOM。
        """
        self._ensure_initialized()
        if not chunks:
            return 0

        # 库已存在时先校验 embedding 指纹（fail fast）：模型不匹配就别浪费
        # 嵌入——大库一批嵌入可达数分钟，嵌完才发现不匹配纯属白烧。
        table = self._ensure_table()
        if table is not None:
            self._check_embedding_compat(table)

        # Build records (embed in batches to avoid OOM on large knowledge bases)
        records: List[Dict[str, Any]] = []
        for i in range(0, len(chunks), batch_size):
            batch_chunks = chunks[i:i + batch_size]
            texts = [c["text"] for c in batch_chunks]
            # 嵌入缓存：命中直接回填，只对未命中条目调模型（与 _embed_chunks
            # 同一套机制，保证 add / add_streaming 两条写入路径命中率一致）。
            vectors: List[Optional[List[float]]] = [None] * len(texts)
            cache = self._get_embed_cache()
            miss_idx: List[int] = list(range(len(texts)))
            if cache is not None:
                hits = cache.lookup(texts)
                miss_idx = [j for j, v in enumerate(hits) if v is None]
                for j, v in enumerate(hits):
                    if v is not None:
                        vectors[j] = v
            if miss_idx:
                miss_vectors = self._ef([texts[j] for j in miss_idx])
                for j, v in zip(miss_idx, miss_vectors):
                    vectors[j] = v
                if cache is not None:
                    try:
                        cache.store([texts[j] for j in miss_idx],
                                    [vectors[j] for j in miss_idx])
                    except Exception:
                        pass
            for j, chunk in enumerate(batch_chunks):
                idx = i + j
                source = chunk.get("source", "unknown")
                chunk_idx = chunk.get("chunk_index", idx)
                chunk_id = f"{_hash_source(source)}_{chunk_idx}"
                prepared = self._prepare_stored_vector(vectors[j])
                records.append({
                    "id": chunk_id,
                    "text": chunk["text"],
                    "vector": prepared,
                    _BIN_COLUMN: _binarize_quantized(prepared),
                    "source": source,
                    "chunk_index": chunk_idx,
                    _FTS_COLUMN: _tokenize_for_fts(chunk["text"]),
                    "embedded": True,
                })

        created = False
        if table is None:
            # First add: create table (race-safe — another instance may have won)
            table, created = self._create_or_open_table(records)
        if not created:
            # 已有表（含嵌入期间被其它实例建好的竞态）：校验指纹与首个向量
            # 维度，把不匹配拦在写入之前，而不是让 LanceDB 抛 Arrow 字节长度
            # 错误或（同维度时）静默混用。
            self._validate_existing_table(table, records[0]["vector"])
        if created:
            logger.info("LanceDB table '%s' created with %d records", _TABLE_NAME, len(records))
            # 首次建表：写完即建 BM25 + 向量 ANN 索引（与 add_streaming 的建表分支
            # 一致）。否则首同步的数据要等到第二次 add 才会被索引，首同步期间检索
            # 只能走 flat（正确但不加速）。
            self._fts_ready = False
            self._ensure_fts_index(self._table)
            self._ensure_vector_index(self._table)
            return len(records)

        # Upsert: 按 source 删除该来源的全部旧记录。
        # 用 source 的 md5 hash 作为 LIKE 模式（hash 是 hex 字符串，无 SQL 注入风险），
        # 既能覆盖 chunk_index 0..N 的所有旧记录，也能清理文档缩减后多出的旧 chunks。
        sources_to_replace = sorted({c.get("source", "unknown") for c in chunks})
        for source in sources_to_replace:
            h = _hash_source(source)
            try:
                # id 格式为 "{hash}_{chunk_index}"，LIKE '{hash}_%' 匹配该 source 的所有 chunk
                table.delete(f"id LIKE '{h}_%'")
            except Exception as e:
                logger.debug("VectorStore: delete by source '%s' failed: %s", source, e)

        # Add records in batches（单批失败不中断，最大限度保留数据）
        total = 0
        failed_batches = 0
        for i in range(0, len(records), batch_size):
            batch = records[i:i + batch_size]
            try:
                table.add(batch)
                total += len(batch)
            except Exception as e:
                failed_batches += 1
                logger.error(
                    "VectorStore: add batch %d/%d failed: %s",
                    i // batch_size + 1, (len(records) + batch_size - 1) // batch_size, e,
                )
                if failed_batches >= 3:
                    # 连续失败太多，可能系统性问题，中断避免持续报错
                    raise
        if failed_batches > 0:
            logger.warning("VectorStore: %d batch(es) failed during add", failed_batches)

        # 数据写入后重建 BM25 全文索引，覆盖新增的行。
        self._fts_ready = False
        self._ensure_fts_index(self._table)
        self._ensure_vector_index(self._table)
        # 行数变化 → 二值内存矩阵缓存失效（下次查询重建）。
        self._invalidate_bin_cache()

        logger.info("VectorStore: added %d chunks", total)
        return total

    @_store_op
    def delete_by_source(self, source: str) -> int:
        """删除指定 source 的全部记录。返回删除的记录数（无法统计时为 1/0）。

        用于 force 重新 ingest 时清理已从知识库中删除的文件对应的旧向量。
        旧实现 docstring 声称返回删除前记录数，实际恒返回 1 —— 与语义不符。
        LanceDB 的 delete 不返回行数，无法精确统计；用前后 count 差值尽力
        估计（并发写入时可能不准），失败为 0。
        """
        self._ensure_initialized()
        table = self._ensure_table()
        if table is None:
            return 0
        h = _hash_source(source)
        try:
            try:
                before = table.count_rows()
            except Exception:
                before = None
            table.delete(f"id LIKE '{h}_%'")
            # 向量删了，但 BM25 倒排索引里的 term 还在——必须失效索引，
            # 否则已删除文档的内容仍会被关键词检索召回并返回给 LLM。
            self._fts_ready = False
            # 向量 ANN 索引同理：删源后索引里仍残留已删行的分区，必须重建
            # （向量检索没有像 search_fts 那样的懒重建自愈通道），否则已删
            # 文档的内容会被 ANN 检索静默召回。低于阈值时 _ensure_vector_index
            # 会自动 drop 残留旧索引，回退 flat 检索。
            self._ensure_vector_index(self._table)
            self._invalidate_bin_cache()
            logger.info("VectorStore: deleted records for source '%s'", source)
            if before is None:
                return 1
            try:
                after = table.count_rows()
            except Exception:
                return 1
            return max(0, before - after)
        except Exception as e:
            # 删除失败必须抛出而不是吞掉：engine._cleanup_deleted_files 依赖
            # 「无异常 = 删除成功」决定是否从 manifest 移除条目——吞掉异常会让
            # 失败文件被无条件 pop，向量永久残留且下次同步没有重试机会。
            logger.warning("VectorStore: delete_by_source '%s' failed: %s", source, e)
            raise

    @_store_op
    def deduplicate_vectors(
        self,
        order_key: Optional[Any] = None,
        progress_callback: Optional[Any] = None,
    ) -> Dict[str, int]:
        """清理内容完全相同的重复向量：每组只保留一份，其余删除。

        分组键 = 归一化文本（strip + 内部空白折叠）的 sha256——**内容一字
        不差**才算重复（不同文档里的相同样板文字，如纯「目录」页，同样只留
        一份，降低检索噪声）；近似重复不处理，避免误删。

        组内胜者由 ``order_key(record)`` 取最小决定：引擎侧传入
        「markdown 缓存 mtime → source → chunk_index」，即保留**入库时间早**
        的一份；order_key 缺省时按 (source, chunk_index) 字典序兜底。

        Args:
            order_key: 可选 ``record -> tuple``，值越小越优先保留。
            progress_callback: 可选 ``(cur, total, msg) -> None`` 扫描进度。

        Returns:
            ``{"scanned": 扫描条数, "groups": 有重复的组数, "removed": 删除条数}``
        """
        self._ensure_initialized()
        table = self._ensure_table()
        if table is None:
            return {"scanned": 0, "groups": 0, "removed": 0}
        try:
            total = table.count_rows()
        except Exception:
            total = 0
        if total == 0:
            return {"scanned": 0, "groups": 0, "removed": 0}
        # key -> [best_order, best_id, 所有见过的 id]。胜者可能后出现（入库
        # 更早的文档扫描序不保证在前），所以每组记住全部 id，最后统一删。
        groups: Dict[str, list] = {}
        _BATCH = 2000
        _COLS = ["id", "text", "source", "chunk_index"]
        scanned = 0
        while scanned < total:
            # 只投影四列（不加载 768 维向量）：search(None) 是全表扫描，
            # select 做列裁剪，limit/offset 分页（lancedb 0.40 的
            # to_arrow() 不接受任何参数，只能走 query builder）。
            rows = table.search(None).select(_COLS).limit(_BATCH).offset(
                scanned).to_arrow().to_pylist()
            if not rows:
                break
            for r in rows:
                text = re.sub(r"\s+", " ", (r.get("text") or "")).strip()
                if not text:
                    continue
                key = hashlib.sha256(text.encode("utf-8")).hexdigest()
                ok = (order_key(r) if order_key is not None
                      else (r.get("source") or "", r.get("chunk_index") or 0))
                g = groups.get(key)
                if g is None:
                    groups[key] = [ok, r["id"], [r["id"]]]
                else:
                    g[2].append(r["id"])
                    if ok < g[0]:
                        g[0], g[1] = ok, r["id"]
            scanned += len(rows)
            if progress_callback is not None:
                try:
                    progress_callback(scanned, total,
                                      f"已扫描 {scanned}/{total} 条向量")
                except Exception as e:
                    logger.warning("VectorStore: dedup progress error: %s", e)
        to_delete: List[str] = []
        dup_groups = 0
        for g in groups.values():
            if len(g[2]) > 1:
                dup_groups += 1
                to_delete.extend(i for i in g[2] if i != g[1])
        removed = 0
        if to_delete:
            # 分批 IN 删除。id 形如 "{md5}_{idx}"（十六进制+下划线+数字），
            # 无引号注入面；只做单引号翻倍，**不能**用 _escape_like（它会转义
            # 下划线，在 IN 列表里反而匹配不上）。
            def _lit(x: Any) -> str:
                return "'" + str(x).replace("'", "''") + "'"

            for i in range(0, len(to_delete), 500):
                batch = to_delete[i:i + 500]
                table.delete("id IN (" + ", ".join(_lit(x) for x in batch) + ")")
                removed += len(batch)
            # BM25 倒排索引里的 term 还在——失效重建，否则已删内容仍会被
            # 关键词检索召回（与 delete_by_source 同一理由）。
            self._fts_ready = False
            self._ensure_fts_index(self._table)
            self._ensure_vector_index(self._table)
            self._invalidate_bin_cache()
            logger.info("VectorStore: 向量去重完成: %d 组重复, 删除 %d 条",
                        dup_groups, removed)
        else:
            self._invalidate_bin_cache()
        return {"scanned": scanned, "groups": dup_groups, "removed": removed}

    @_store_op
    def add_streaming(  # noqa: C901 - 分批写入的控制流较长，保持线性可读
        self,
        chunk_iter,
        batch_size: int = 100,
        on_batch: Optional[Any] = None,
        is_cancelled: Optional[Any] = None,
        defer_embeddings: bool = False,
    ) -> int:
        """流式增量写入：接受 chunk 迭代器，每批 embed 完立即写入并释放。

        用于大知识库 ingest，避免 H3 隐患（全部 records 含 vector 同时在内存）。
        内存占用 = O(batch_size) 而非 O(总 chunks 数)。

        ``defer_embeddings=True``（异步填充模式）：跳过同步嵌入，切片文本立即
        写库（vector/vector_bin 全零占位、embedded=False），BM25/FTS 立即可
        用；调用方在写完后再 ``start_backfill()`` 由后台线程分批回填向量。
        ANN 索引不在写入时建（pending 行会毒化 IVF_PQ 质心），回填结束重建。

        Args:
            chunk_iter: 产出 chunk dict 的迭代器（必须有 source / chunk_index / text）
            batch_size: 每批 embed + 写入的 chunk 数
            on_batch: 可选回调 (batch_added, total_added) -> None
            is_cancelled: 可选回调 () -> bool，返回 True 时中断写入并返回当前计数
            defer_embeddings: 文本先行入库，嵌入交给后台回填线程

        Returns:
            成功写入的 chunk 总数（取消时返回已写入数）
        """
        self._ensure_initialized()

        # 第一批特殊处理：用于判断是否需要 create_table
        first_batch: List[Dict[str, Any]] = []
        exhausted = False
        for _ in range(batch_size):
            try:
                first_batch.append(next(chunk_iter))
            except StopIteration:
                exhausted = True
                break

        if not first_batch:
            logger.info("  向量化写入: 无切片需要写入（空迭代器）")
            return 0

        # 第一批处理前检查取消标志
        if is_cancelled is not None and is_cancelled():
            return 0

        # 库已存在时先校验 embedding 指纹（fail fast）：模型不匹配就别把整批
        # 嵌入完才报错。
        table = self._ensure_table()
        if table is not None:
            self._check_embedding_compat(table)
        if defer_embeddings:
            return self._add_streaming_deferred(
                chunk_iter, first_batch, exhausted, batch_size, on_batch,
                is_cancelled, table)

        # Embed 第一批
        logger.info("  ├─ 向量化: 首批 %d 个切片正在嵌入...", len(first_batch))
        _t_emb0 = time.monotonic()
        first_records = self._embed_chunks(first_batch, 0)
        _dt_emb0 = time.monotonic() - _t_emb0
        logger.info("  ├─ 向量化完成: 首批 %d 个切片", len(first_records))

        if table is None:
            # 嵌入期间可能已被其它实例建好，重查一次。
            table = self._ensure_table()
        # 跟踪已删除过旧数据的 source，避免后续批次重复写入时新旧数据共存。
        sources_seen: set = set()
        created = False
        if table is None:
            # 首次：创建表（用第一批 records），无需删除旧数据。竞态安全：
            # 若另一实例已建好，created=False，改走下面的「已有表」删除+写入。
            table, created = self._create_or_open_table(first_records)
        if not created:
            # 已有表：校验指纹与首个向量维度（覆盖老库被采用后维度不同的场景）。
            self._validate_existing_table(table, first_records[0]["vector"])
        if created:
            logger.info("  ├─ 向量库: 新建 LanceDB 表 '%s', 写入 %d 条记录", _TABLE_NAME, len(first_records))
            total = len(first_records)
            sources_seen = {r["source"] for r in first_records}
            if on_batch:
                # 建表即写入，embed 单独计时、store 计入建表耗时
                _call_on_batch(on_batch, len(first_records), total,
                               _dt_emb0, time.monotonic() - _t_emb0 - _dt_emb0)
            if exhausted:
                logger.info("  └─ 向量化写入完成: 共 %d 个切片 (仅一批)", total)
                self._fts_ready = False
                self._ensure_fts_index(self._table)
                self._ensure_vector_index(self._table)
                return total
        else:
            # 已有表（或并发竞争后打开）：先按 source 删除旧记录
            existing_count = table.count_rows()
            sources_seen = {r["source"] for r in first_records}
            logger.info(
                "  ├─ 向量库: 已有表 (%d 行), 将替换 %d 个来源的旧数据",
                existing_count, len(sources_seen),
            )
            for source in sources_seen:
                h = _hash_source(source)
                try:
                    table.delete(f"id LIKE '{h}_%'")
                except Exception as e:
                    logger.debug("VectorStore: delete by source '%s' failed: %s", source, e)
            # 写入第一批
            try:
                _t_add = time.monotonic()
                table.add(first_records)
                _dt_add = time.monotonic() - _t_add
                total = len(first_records)
                logger.info("  ├─ 向量库写入: 首批 %d 条记录", total)
                if on_batch:
                    _call_on_batch(on_batch, len(first_records), total,
                                   _dt_emb0, _dt_add)
            except Exception as e:
                logger.error("  向量库写入失败(首批): %s", e)
                self._fts_ready = False
                raise
            if exhausted:
                logger.info("  └─ 向量化写入完成: 共 %d 个切片 (仅一批)", total)
                # 单批写入也要重建 BM25 索引——否则这批新数据永远查不到，
                # 混合检索会静默退化成纯向量检索（无报错）。
                self._fts_ready = False
                self._ensure_fts_index(self._table)
                self._ensure_vector_index(self._table)
                return total

        # 后续批次：**流水线并行**——嵌入移到后台线程预取（embed 第 N+1 批与
        # 第 N 批的删旧/写库并发），本线程只做删旧 + 写库 + 进度回调。整体
        # 管线变为 解析(worker) ‖ 嵌入(后台单线程) ‖ 写库(本线程) 三段重叠；
        # 嵌入仍保持单线程串行（MLX/ONNX 模型不做并发争抢，与 semantic_chunker
        # 处的约束一致），收益是「嵌入与写库/解析重叠」+ 本线程不再被嵌入
        # 长任务占死（进度回调、取消响应更及时）。
        chunk_idx = len(first_batch)
        batch_num = 1
        deleted_sources: set = sources_seen.copy() if table is not None else set()

        _PIPE_DONE = object()           # 生产端完成哨兵
        stop_embed = threading.Event()  # 消费端退出时置位，生产端立即停止拉取/投递

        def _put_pipe(pq: "queue.Queue[Any]", item: Any) -> bool:
            """带超时的投递循环；消费端已退出（stop_embed 置位）返回 False。"""
            while not stop_embed.is_set():
                try:
                    pq.put(item, timeout=1.0)
                    return True
                except queue.Full:
                    continue
            return False

        def _embed_producer(pq: "queue.Queue[Any]") -> None:
            """后台嵌入线程：从 chunk_iter 拉批 → 嵌入 → 投递 (records, 耗时)。

            嵌入异常必须传回消费端（保持旧行为：add_streaming 向上抛 →
            engine 记入 errors 并 write_failed），不能静默吞掉。
            """
            try:
                buf: List[Dict[str, Any]] = []
                local_idx = chunk_idx
                for chunk in chunk_iter:
                    if stop_embed.is_set():
                        return
                    buf.append(chunk)
                    if len(buf) >= batch_size:
                        _t0 = time.monotonic()
                        recs = self._embed_chunks(buf, local_idx)
                        _dt = time.monotonic() - _t0
                        if not _put_pipe(pq, (recs, _dt)):
                            return
                        local_idx += len(buf)
                        buf = []
                if buf and not stop_embed.is_set():
                    _t0 = time.monotonic()
                    recs = self._embed_chunks(buf, local_idx)
                    _dt = time.monotonic() - _t0
                    if not _put_pipe(pq, (recs, _dt)):
                        return
                if not _put_pipe(pq, _PIPE_DONE):
                    return
            except Exception as e:
                logger.error("  向量化(后台嵌入线程)失败: %s", e)
                try:
                    pq.put(("__embed_error__", e), timeout=5.0)
                except Exception:
                    pass

        _pq: "queue.Queue[Any]" = queue.Queue(maxsize=2)
        _producer_t = threading.Thread(
            target=_embed_producer, args=(_pq,), daemon=True,
            name="rag-embed-producer")
        _producer_t.start()
        try:
            while True:
                try:
                    item = _pq.get(timeout=0.5)
                except queue.Empty:
                    if is_cancelled is not None and is_cancelled():
                        # 已 delete 旧数据/写入部分新数据，BM25 索引却是旧快照：
                        # 置失效让下次 search_fts 自愈重建，否则新数据在 BM25
                        # 通道静默不可见。
                        self._fts_ready = False
                        return total
                    continue
                if item is _PIPE_DONE:
                    break
                if isinstance(item, tuple) and item and item[0] == "__embed_error__":
                    self._fts_ready = False
                    raise item[1]
                records, dt_e = item
                if is_cancelled is not None and is_cancelled():
                    self._fts_ready = False
                    return total
                batch_num += 1
                logger.info(
                    "  ├─ 向量化: 第 %d 批 (%d 切片) 已由后台线程嵌入",
                    batch_num, len(records),
                )
                # 先 delete 再 add 背靠背（与旧实现同窗口）：嵌入已由后台提前
                # 完成，该 source 在库里被删空的窗口仍是一次 table.add 耗时。
                if table is not None:
                    new_sources = {r["source"] for r in records} - deleted_sources
                    if new_sources:
                        for source in new_sources:
                            h = _hash_source(source)
                            try:
                                table.delete(f"id LIKE '{h}_%'")
                            except Exception:
                                pass
                        deleted_sources.update(new_sources)
                try:
                    _t_a = time.monotonic()
                    table.add(records)
                    _dt_a = time.monotonic() - _t_a
                    total += len(records)
                    logger.info("  ├─ 向量库写入: 第 %d 批 %d 条 (累计 %d)", batch_num, len(records), total)
                    if on_batch:
                        _call_on_batch(on_batch, len(records), total, dt_e, _dt_a)
                except Exception as e:
                    logger.error("  向量库写入失败(第 %d 批): %s", batch_num, e)
                    self._fts_ready = False
                    raise
        finally:
            # 任何退出路径（取消/异常/正常完成）都停掉生产端并回收线程，
            # 否则后台线程会继续拉取 chunk_iter 嵌入已经没人要的数据。
            stop_embed.set()
            _producer_t.join(timeout=10.0)

        logger.info("  └─ 向量化写入完成: 共 %d 个切片 (%d 批次)", total, batch_num)

        # 数据写入后重建 BM25 全文索引，覆盖新增的行。
        # 注：LanceDB 的 FTS 索引不会在 add() 后自动增量更新，
        # 必须用 replace=True 重建才能检索到新写入的切片。
        self._fts_ready = False
        self._ensure_fts_index(self._table)
        self._ensure_vector_index(self._table)
        self._invalidate_bin_cache()

        return total


    def _get_embed_cache(self) -> Optional[_EmbeddingCache]:
        """惰性创建嵌入缓存。按 embedding 模型标识隔离命名空间（换模型后
        旧缓存天然不命中）；任何初始化失败返回 None（直连嵌入）。"""
        if self._embed_cache is not None:
            return self._embed_cache
        if self._db is None or self._ef is None:
            return None
        # 双检锁：两个实例并发首次调用时，无锁版本会各建一个 sqlite 连接，
        # 其中一个成为泄漏的孤儿连接。初始化本身极便宜，串行无性能损失。
        with _EMBED_CACHE_INIT_LOCK:
            if self._embed_cache is not None:
                return self._embed_cache
            try:
                self._embed_cache = _EmbeddingCache(
                    self._persist_dir, _embedding_model_name(self._ef))
                return self._embed_cache
            except Exception as e:
                logger.warning("  ⚠ 嵌入缓存初始化失败（直连嵌入）: %s", e)
                return None

    def _embed_chunks(
        self, chunks: List[Dict[str, Any]], start_idx: int, ef=None,
    ) -> List[Dict[str, Any]]:
        """Embed 一批 chunks，返回 records（含 vector）。内部辅助方法。

        将每批拆分为更小的子批次进行 embedding，每个子批次完成后主动
        time.sleep() 释放 GIL，让主线程有机会处理 Qt 事件（日志渲染、进度
        更新）。ONNX Runtime 的 embed() 在 C++ 计算期间持有 GIL，整批一次
        性嵌入会导致 UI 长时间冻结。

        子批大小不固定（历史值 5/12）：由 :class:`_SubBatchTuner` 在 [2, 64]
        内自适应（用户规格：最小 2 / 最大 64 / 初始 16 / 步进 2）。真实切片上
        吞吐与内存随子批增大单调变差，调优器会自动在 2~最优区间收敛；下限 2
        避开单条过碎批，上限放开给长切片/高带宽机器爬升。长度分桶后 padding 已归零。

        形状预算（#126 修订）：每个子批组装时按 ``_shape_cap_size`` 钳制
        条数（激活 ∝ 条数 × 批内最长序列²），超长文本自动变小，把瞬时激活
        压在 ~2GB。不再使用绝对 RSS 阈值——真实同步进程基线 6-10GB，绝对
        阈值会误触发并永久卡死在下限。

        关键优化：**按文本长度排序分桶**（#122）。fastembed 的批内所有序列
        padding 到批内最长——长度混杂的批 padding 浪费 2-4 倍算力（实测
        32 条混杂批 309s ≈ 40 tok/s，而同模型「长度排序 + 8-12 条/批」
        ~2000 tok/s，差 30 倍）。排序后每批长度相近、padding 归零，向量按
        原顺序回填，结果与混杂批完全一致。
        """
        # 让出 GIL 的累计耗时阈值：不是「每子批都 sleep」，而是累计占用 GIL
        # 超过 50ms 才让出一次，保证 UI 响应又不为 sleep 付出固定开销。
        _YIELD_INTERVAL = 0.05
        texts = [c["text"] for c in chunks]
        # ef：保留参数，单实例模式下恒为 None，统一走 self._ef 单例（进程级共享）。
        efn = ef or self._ef
        # 嵌入缓存：仅默认单例路径启用（显式传入 ef 的并行路径语义由调用方
        # 决定，不缓存）。命中的条目直接回填，只对未命中条目走真实子批嵌入。
        cache = None if ef is not None else self._get_embed_cache()
        vectors_by_idx: List[Optional[List[float]]] = [None] * len(texts)
        pending = list(range(len(texts)))
        if cache is not None:
            hits = cache.lookup(texts)
            pending = [i for i, v in enumerate(hits) if v is None]
            for i, v in enumerate(hits):
                if v is not None:
                    vectors_by_idx[i] = v
            if len(pending) < len(texts):
                logger.info(
                    "  ├─ 嵌入缓存: %d/%d 条命中, 实际嵌入 %d 条",
                    len(texts) - len(pending), len(texts), len(pending),
                )
        # 长度降序分桶：批内长度相近，padding 浪费最小（降序让最长批最先
        # 出现，提早把激活水位顶到峰值，后续批更轻）。只对未命中条目分桶。
        order = sorted(pending, key=lambda i: -len(texts[i]))
        # 并行路径（传入独立 ef）用独立调优器，避免多个并发嵌入线程共享
        # self._subbatch_tuner 造成竞态；串行/默认路径复用实例级调优器。
        tuner = self._subbatch_tuner if ef is None else _SubBatchTuner()
        _last_yield = time.monotonic()
        _t_embed = time.monotonic()
        sub_idx = 0
        sub_start = 0
        while sub_start < len(order):
            size = tuner.propose()
            # 形状预算钳制（#126 修订）：激活 ∝ 条数 × 批内最长序列²，对
            # 超长文本收缩本子批条数，把瞬时激活压在 ~2GB（常量注释含标定）。
            # 降序分桶下切片首条即批内最长，钳制后 report() 收到实际条数。
            size = _shape_cap_size(size, len(texts[order[sub_start]]))
            idxs = order[sub_start:sub_start + size]
            _t_sub = time.monotonic()
            sub_vectors = efn([texts[i] for i in idxs])
            _dt = time.monotonic() - _t_sub
            for i, v in zip(idxs, sub_vectors):
                vectors_by_idx[i] = v
            sub_idx += 1
            sub_start += len(idxs)
            # 子批级进度日志：嵌入一个子批要数十秒且中间完全静默，用户会
            # 误判为「卡死」（#122）。每个子批一条，给出速率与当前子批大小。
            n_chars = sum(len(texts[i]) for i in idxs)
            logger.info(
                "  ├─ 嵌入子批 #%d [size=%d]: %d 条 %.1fk字符, %.1fs (%.0f k字符/s, 累计 %.0fs)",
                sub_idx, size, len(idxs), n_chars / 1000, _dt,
                n_chars / max(_dt, 1e-6) / 1000,
                time.monotonic() - _t_embed,
            )
            tuner.report(len(idxs), max(len(texts[i]) for i in idxs), _dt)
            # RSS 软墙（#129 修订：相对基线）：内存偶尔冲高是正常波动，超墙只要求
            # 降档避让——每子批检查一次，降 1 档、激活变小、RSS 自然回落，回墙下即
            # 停。无闩锁（旧 5GB 闩锁版是「卡死在 1」的根因）。判定改为相对基线：
            # docling/LLM 等常驻内存属基线，其波动不再触发降档，避免把子批钉死在
            # 最小 2（见 rss_over_limit 注释）。psutil 缺失时静默跳过。
            try:
                import psutil as _psutil

                _rss_gb = _psutil.Process().memory_info().rss / 1024**3
                if tuner.rss_over_limit(_rss_gb):
                    tuner.force_down()
            except Exception:
                pass
            # 主动释放 GIL，让 Qt 事件循环有机会处理排队的日志/进度信号。
            # 这是关键：ONNX Runtime 在 embed() 期间持有 GIL，只有在 Python
            # 层主动 sleep 时才释放。
            if time.monotonic() - _last_yield >= _YIELD_INTERVAL:
                time.sleep(0.01)
                _last_yield = time.monotonic()
        # 新嵌入的条目写回缓存（含磁盘层），下次同步/同内容切片直接命中。
        if cache is not None and pending:
            try:
                cache.store([texts[i] for i in pending],
                            [vectors_by_idx[i] for i in pending])
            except Exception as e:
                logger.debug("嵌入缓存写回失败（不影响本次结果）: %s", e)
        vectors = vectors_by_idx
        records: List[Dict[str, Any]] = []
        # 一批 chunk 通常来源相同 → 缓存 source→hash 映射，避免每个 chunk
        # 都重算一次 md5（写入侧纯浪费）。
        _hash_cache: Dict[str, str] = {}
        # FTS 分词循环是纯 Python（jieba 全程持 GIL）：书籍切片动辄几千字，
        # 200 个切片连跑数秒 UI 线程完全拿不到 GIL——表现为「嵌入子批之间
        # 阶段性卡住不动」（#131）。每 32 条主动让出一次 GIL。
        for j, chunk in enumerate(chunks):
            if j and j % 32 == 0:
                time.sleep(0.01)
            idx = start_idx + j
            source = chunk.get("source", "unknown")
            chunk_idx = chunk.get("chunk_index", idx)
            h = _hash_cache.get(source)
            if h is None:
                h = _hash_source(source)
                _hash_cache[source] = h
            chunk_id = f"{h}_{chunk_idx}"
            prepared = self._prepare_stored_vector(vectors[j])
            records.append({
                "id": chunk_id,
                "text": chunk["text"],
                "vector": prepared,
                _BIN_COLUMN: _binarize_quantized(prepared),
                "source": source,
                "chunk_index": chunk_idx,
                _FTS_COLUMN: _tokenize_for_fts(chunk["text"]),
                "embedded": True,
            })
        return records

    def _make_pending_records(self, chunks: List[Dict[str, Any]],
                              start_idx: int, dim: int
                              ) -> List[Dict[str, Any]]:
        """构造「待嵌入」占位行（defer 异步填充模式）。

        文本/分词/指纹/id 与正式行完全同构（BM25、删除、按 source 替换
        全部立即可用），vector/vector_bin 为全零占位、embedded=False。
        维度由调用方提供：已有表取 schema，新表先嵌入 1 条样本探测。
        """
        dim = int(dim)
        zero_vec = [0.0] * dim
        zero_bin = [0] * _bin_bytes_for_dim(dim)
        records: List[Dict[str, Any]] = []
        _hash_cache: Dict[str, str] = {}
        for j, chunk in enumerate(chunks):
            idx = start_idx + j
            source = chunk.get("source", "unknown")
            chunk_idx = chunk.get("chunk_index", idx)
            h = _hash_cache.get(source)
            if h is None:
                h = _hash_source(source)
                _hash_cache[source] = h
            records.append({
                "id": f"{h}_{chunk_idx}",
                "text": chunk["text"],
                "vector": zero_vec,
                _BIN_COLUMN: zero_bin,
                "source": source,
                "chunk_index": chunk_idx,
                _FTS_COLUMN: _tokenize_for_fts(chunk["text"]),
                "embedded": False,
            })
        return records

    def _add_streaming_deferred(self, chunk_iter, first_batch, exhausted,
                                batch_size, on_batch, is_cancelled,
                                table) -> int:
        """defer 模式写入循环：切片文本占位行直接入库，嵌入交后台回填线程。

        与同步嵌入路径同构（按 source 替换旧数据、分批写入、进度回调、
        取消检查），唯一区别是不做任何嵌入、不建 ANN。FTS 索引照常重建——
        文本已在库中，BM25/混合检索的全文通道立即可用。
        """
        _t0 = time.monotonic()
        dim = _table_vector_dim(table) if table is not None else 0
        if not dim:
            # 新表（或维度未知）：先嵌入 1 条样本探测维度（顺带预热模型）。
            # 嵌入失败直接抛错——没有维度无法建表，宁可不写也不写坏。
            probe = self._ef([first_batch[0]["text"]])[0]
            dim = len(self._prepare_stored_vector(probe))
        records = self._make_pending_records(first_batch, 0, dim)

        sources_seen = {r["source"] for r in records}
        created = False
        if table is None:
            table, created = self._create_or_open_table(records)
        if not created and table is not None:
            # 已有表：先按 source 删除旧记录（与同步嵌入路径一致）。
            for source in sources_seen:
                h = _hash_source(source)
                try:
                    table.delete(f"id LIKE '{h}_%'")
                except Exception as e:
                    logger.debug(
                        "VectorStore: delete by source '%s' failed: %s",
                        source, e)
        total = 0
        if created:
            # _create_or_open_table 建表时已随首批记录写入，不能重复 add。
            total = len(records)
        else:
            try:
                table.add(records)
                total = len(records)
            except Exception as e:
                logger.error("  向量库写入失败(defer 首批): %s", e)
                self._fts_ready = False
                raise
        if on_batch:
            _call_on_batch(on_batch, len(records), total, 0.0,
                           time.monotonic() - _t0)

        chunk_idx = len(first_batch)
        while not exhausted:
            if is_cancelled is not None and is_cancelled():
                break
            batch: List[Dict[str, Any]] = []
            for _ in range(batch_size):
                try:
                    batch.append(next(chunk_iter))
                except StopIteration:
                    exhausted = True
                    break
            if not batch:
                break
            recs = self._make_pending_records(batch, chunk_idx, dim)
            chunk_idx += len(batch)
            new_sources = {r["source"] for r in recs} - sources_seen
            sources_seen |= new_sources
            for source in new_sources:
                h = _hash_source(source)
                try:
                    table.delete(f"id LIKE '{h}_%'")
                except Exception as e:
                    logger.debug(
                        "VectorStore: delete by source '%s' failed: %s",
                        source, e)
            try:
                table.add(recs)
            except Exception as e:
                logger.error("  向量库写入失败(defer 批次): %s", e)
                raise
            total += len(recs)
            if on_batch:
                _call_on_batch(on_batch, len(recs), total, 0.0,
                               time.monotonic() - _t0)

        self._invalidate_bin_cache()
        self._fts_ready = False
        self._ensure_fts_index(table)
        # 不建 ANN：pending 行是全零占位向量，会毒化 IVF_PQ 质心；
        # 由后台回填线程在全部填充结束后统一重建。
        logger.info(
            "  └─ 异步填充写入完成: 共 %d 个切片入库（向量由后台线程回填）",
            total)
        return total

    # ------------------------------------------------------------------
    # 后台向量回填（defer 异步填充模式的消费端）
    # ------------------------------------------------------------------

    def count_pending(self, table: Any = None) -> int:
        """尚未嵌入的占位行数（embedded=false）。表不存在返回 0。

        恢复钩子在引擎 ``__init__`` 期间就会调到这里——store 尚未懒初始化
        （``_db`` 为 None），必须先 ``_ensure_initialized()`` 再取表，否则
        ``_ensure_table`` 撞上 None 连接抛 AttributeError 被 except 吞成 0，
        pending 永远检不出来。
        """
        try:
            if table is None:
                self._ensure_initialized()
                table = self._ensure_table()
        except Exception:
            return 0
        if table is None:
            return 0
        try:
            return int(table.count_rows(filter="embedded = false"))
        except Exception:
            # count_rows(filter=) 旧版不支持时兜底：全表列投影数一遍。
            try:
                arrow = (table.search().select(["id"])
                         .where("embedded = false", prefilter=True)
                         .to_arrow())
                return arrow.num_rows
            except Exception:
                return 0

    def has_pending(self) -> bool:
        return self.count_pending() > 0

    def start_backfill(self, log_cb: Optional[Any] = None) -> bool:
        """启动后台向量回填线程（幂等：已有线程在跑或无 pending 时跳过）。

        Returns:
            是否真正启动了新线程。
        """
        with self._backfill_lock:
            if (self._backfill_thread is not None
                    and self._backfill_thread.is_alive()):
                return False
            if not self.has_pending():
                return False
            self._backfill_stop = threading.Event()
            self._backfill_thread = threading.Thread(
                target=self._backfill_loop,
                kwargs={"log_cb": log_cb, "stop": self._backfill_stop},
                daemon=True, name="rag-vector-backfill")
            self._backfill_thread.start()
            return True

    def stop_backfill(self, join_timeout: float = 1.0) -> None:
        """请求停止回填线程（协作式：当前批完成后退出，不等待重置）。

        停止后剩余 pending 行保持 embedded=false，下次同步结束或引擎
        启动（恢复钩子）时由 start_backfill 续填——向量列全零占位不影响
        正确性，检索侧始终过滤 embedded=true。
        """
        self._backfill_stop.set()
        thread = self._backfill_thread
        if thread is not None and thread.is_alive() and join_timeout > 0:
            thread.join(timeout=join_timeout)

    def _fetch_pending_rows(self, table: Any, batch: int) -> List[Dict[str, Any]]:
        """取一批待嵌入的占位行（仅文本类列，不加载向量列）。"""
        arrow = (table.search()
                 .select(["id", "text", "source", "chunk_index"])
                 .where("embedded = false", prefilter=True)
                 .limit(batch)
                 .to_arrow())
        return arrow.to_pylist()

    def _backfill_loop(self, log_cb: Optional[Any] = None,
                       stop: Optional[threading.Event] = None) -> None:
        """后台回填主循环：分批嵌入占位行并重写（embedded=true）。

        每批经 ``_begin_op``/``_end_op`` 登记在途操作——close()/clear() 排空
        时会等到本批完成或拒绝进入，避免对已释放连接/已删表继续写。
        写入顺序是「先 add 已嵌入副本、后删 pending 占位行」：占位行与副本
        同 id 共存期间检索侧只看 embedded=true（不可见）；若先删后写，两步
        之间崩溃会整批丢文本。此顺序下崩溃最多残留占位行，下一轮幂等重做。
        全部完成后重建 FTS + ANN 索引。异常时安全中止：剩余 pending 行保留，
        恢复钩子或下次同步续填。
        """
        _BACKFILL_BATCH = 500   # 偏大：每批失效 bin cache，批越大检索侧重建矩阵越少

        def _log(msg: str, *args: Any) -> None:
            logger.info(msg, *args)
            if log_cb:
                try:
                    log_cb(msg % args if args else msg)
                except Exception:
                    pass

        try:
            table = self._ensure_table()
            if table is None:
                return
            total = self.count_pending(table)
            if total <= 0:
                return
            _log("⏳ 后台向量填充启动: %d 个切片待嵌入", total)
            done = 0
            while True:
                if stop is not None and stop.is_set():
                    _log("⏳ 后台向量填充暂停: 已填充 %d/%d（剩余下次续填）",
                         done, total)
                    return
                rows = self._fetch_pending_rows(table, _BACKFILL_BATCH)
                if not rows:
                    break
                chunks = [{"text": r["text"], "source": r["source"],
                           "chunk_index": r["chunk_index"]} for r in rows]
                records = self._embed_chunks(chunks, 0)
                ids = [r["id"] for r in rows]
                try:
                    self._begin_op()
                except RuntimeError:
                    # close()/clear() 正在排空——安静退出，剩余 pending 留给
                    # 恢复钩子续填。
                    _log("⏳ 后台向量填充中止: store 正在关闭（已填充 %d/%d）",
                         done, total)
                    return
                try:
                    table.add(records)
                    self._delete_pending_ids(table, ids)
                except Exception as e:
                    logger.warning("后台向量填充批次失败（保留 pending 下轮重试）: %s", e)
                    break
                finally:
                    self._end_op()
                self._invalidate_bin_cache()
                done += len(rows)
                _log("⏳ 后台向量填充进度: %d/%d", done, total)
            # 全部填充完成：重建 BM25 与 ANN 索引（写入期间被 guard 跳过）。
            self._fts_ready = False
            self._ensure_fts_index(table)
            self._vec_index_ready = False
            self._ensure_vector_index(table)
            _log("✅ 后台向量填充完成: 共 %d 个切片，向量检索完全生效", done)
        except Exception as e:
            logger.warning("后台向量填充异常中止（剩余 pending 下次续填）: %s", e)

    def _delete_pending_ids(self, table: Any, ids: Sequence[str]) -> None:
        """按 id 删除 pending 占位行（embedded=false 限定）。

        同 id 的已嵌入副本共存是回填的正常中间态，删除表达式必须带
        ``embedded = false``，否则会把刚写入的真向量一并删掉。
        """
        quoted = ",".join(f"'{i}'" for i in ids)
        try:
            table.delete(f"embedded = false AND id IN ({quoted})")
        except Exception:
            # IN 语法不被支持时逐条删（低频路径）。
            for i in ids:
                table.delete(f"embedded = false AND id = '{i}'")

    # ------------------------------------------------------------------
    # BM25 full-text search (hybrid retrieval)
    # ------------------------------------------------------------------

    def _ensure_fts_index(self, table) -> bool:
        """Ensure a BM25 full-text index exists on the ``text_fts`` column.

        Creates the index on first use and after each ingest (the index must
        be refreshed to cover newly written rows).  The ``text_fts`` column is
        pre-tokenized with jieba (space-joined).  We use LanceDB's *native*
        FTS (Tantivy support was removed in lancedb 0.37); the native ``simple``
        tokenizer splits on whitespace, so each space-separated jieba token is
        indexed as its own term — sidestepping the lack of a compiled CJK
        tokenizer in the native FTS backend.

        Returns True if the index is available for querying.
        """
        if self._fts_ready:
            return True
        # 建索引失败过就不再重试：旧实现只把 _fts_checked 置 True，而
        # _fts_checked 全项目没有任何读取点 —— 于是每次检索都会重跑一遍
        # 昂贵的全库建索引，然后再次失败。
        if getattr(self, "_fts_failed", False):
            return False

        # 原生 FTS 配置（两种 lancedb 版本共用同一语义）：
        #  - simple base tokenizer 按空格/标点切分，配合 jieba 预分词列，
        #    每个空格分隔的 jieba token 即为一个独立 term；
        #  - ascii_folding=False 保留 CJK 码点；
        #  - stem=False / remove_stop_words=False 避免破坏中文词形。
        fts_kwargs = dict(
            base_tokenizer="simple",
            lower_case=True,
            stem=False,
            remove_stop_words=False,
            ascii_folding=False,
            with_position=True,
        )

        # lancedb >= 0.37：create_index(config=FTS(...))（Tantivy 已移除）。
        # lancedb 0.25.x：create_fts_index(use_tantivy=False, ...)。
        #
        # 必须持**模块级**锁：写入侧（SyncKnowledgeWorker 的引擎实例）与检索
        # 侧（agent 的引擎实例）是不同的 VectorStore 实例、同一张磁盘表，双方
        # _fts_ready 都为 False 时会对同一张表并发 replace 建索引（同步中用户
        # 同时检索即可触发），可能报错或索引不一致。建索引是低频操作，全局
        # 锁没有吞吐影响。
        #
        # 注意：ImportError 必须单独捕获——0.25.x 上根本没有 lancedb.index.FTS
        # 这个模块，裸 import 会抛 ImportError；若掉进通用 except Exception 分支，
        # _fts_failed 被置 True 后 0.25.x 的回退路径就永远走不到了（BM25 永久禁用）。
        try:
            from lancedb.index import FTS
        except ImportError:
            FTS = None
        with _FTS_CREATE_LOCK:
            try:
                if FTS is not None:
                    table.create_index(
                        _FTS_COLUMN,
                        config=FTS(**fts_kwargs),
                        replace=True,
                    )
                else:
                    raise TypeError  # 走 0.25.x 回退分支
            except TypeError:
                # 0.25.x 的 create_index 无 config 参数（或 FTS 不可用），回退到
                # create_fts_index。
                try:
                    table.create_fts_index(
                        _FTS_COLUMN,
                        use_tantivy=False,
                        replace=True,
                        **fts_kwargs,
                    )
                except Exception as e:
                    logger.warning("  ⚠ BM25 全文索引创建失败 (回退纯向量检索): %s", e)
                    self._fts_checked = True
                    self._fts_ready = False
                    self._fts_failed = True
                    return False
            except Exception as e:
                # 并发对方刚建好 → 本方报「已存在」类错误时按成功处理，
                # 索引在磁盘上已可用，没必要回退纯向量检索。
                msg = str(e).lower()
                if "exist" in msg or "already" in msg:
                    logger.debug("  BM25 索引已由并发方创建: %s", e)
                else:
                    logger.warning("  ⚠ BM25 全文索引创建失败 (回退纯向量检索): %s", e)
                    self._fts_checked = True
                    self._fts_ready = False
                    self._fts_failed = True
                    return False

        self._fts_ready = True
        self._fts_checked = True
        logger.info("  ├─ BM25 全文索引已创建 (原生 FTS simple tokenizer + jieba 预分词)")
        return True

    def _ensure_vector_index(self, table) -> bool:
        """为 vector 列建/重建 ANN 索引（IVF_PQ, metric=l2），加速大规模向量检索。

        与 BM25 同理：LanceDB 的 ANN 索引不会在 add() 后自动纳入新行，必须在每次
        写入后 replace=True 重建，否则新增切片在 ANN 检索下静默不可见。建索引是低频
        操作（每次同步结束时一次），用模块级锁防并发实例重复重建。

        ⚠️ 必须用 metric="l2"：search() 下游把 _distance 当作「平方 L2」按
        1 - d²/(2·127²) 还原余弦；若改 cosine 度量，_distance 变成 1-cos 会被错误
        换算，污染相似度分数与召回排序。

        行数低于 _VECTOR_INDEX_MIN_ROWS 时跳过建索引、并清理可能残留的旧索引
        （回退 flat 精确检索——行少时更快且 IVF 分区无意义）。建索引失败不致命：
        置 _vec_index_failed 回退 flat 检索，不影响可用性。
        """
        if getattr(self, "_vec_index_failed", False):
            return False
        try:
            row_count = table.count_rows()
        except Exception:
            return False
        dim = _table_vector_dim(table) or 0
        if dim <= 0:
            return False
        # defer 异步填充：未嵌入行是全零占位向量，拿去训 IVF_PQ 质心会把
        # 索引整体毒化——pending>0 时暂缓，由回填线程在结束后统一重建。
        # 放在行数/维度的廉价短路之后：count_pending(filter=) 是一次全表
        # 过滤扫描，小库每次写入都付一次不划算（行数 < 建索引下限时根本
        # 不会建 ANN）。
        pending = self.count_pending(table)
        if pending > 0:
            logger.info(
                "  ⚠ 仍有 %d 条切片待后台嵌入，暂缓 ANN 索引重建", pending)
            return False
        if row_count < _VECTOR_INDEX_MIN_ROWS:
            # 行太少：不建索引；若磁盘上残留旧索引（例如表被删减后变小），清掉它，
            # 避免 ANN 检索在过期索引上跑（可能漏召回或踩到已删除行）。
            try:
                table.drop_index()
            except Exception:
                pass
            self._vec_index_ready = False
            return False
        # IVF_PQ 的 PQ 子向量数：必须整除维度。取 dim//16
        #（256→16, 768→48, 1024→64；nomic/jina 与 Matryoshka 各档均整除）。
        num_sub_vectors = max(1, dim // 16)
        while dim % num_sub_vectors != 0 and num_sub_vectors > 1:
            num_sub_vectors -= 1
        # 分区数随数据量增长，但封顶 1024；lancedb 在行不足时会自动少训分区，不报错。
        num_partitions = max(1, min(1024, row_count // 256))
        with _VECTOR_INDEX_CREATE_LOCK:
            try:
                table.create_index(
                    metric="l2",
                    vector_column_name="vector",
                    num_partitions=num_partitions,
                    num_sub_vectors=num_sub_vectors,
                )
            except Exception as e:
                msg = str(e).lower()
                # 并发对方刚建好 → 按成功处理（索引在磁盘上已可用）。
                if "exist" in msg or "already" in msg:
                    logger.debug("  向量 ANN 索引已由并发方创建: %s", e)
                else:
                    logger.warning(
                        "  ⚠ 向量 ANN 索引创建失败 (回退 flat 精确检索): %s", e)
                    self._vec_index_failed = True
                    self._vec_index_ready = False
                    return False
        self._vec_index_ready = True
        logger.info(
            "  ├─ 向量 ANN 索引已重建 (IVF_PQ, metric=l2, dim=%d, partitions=%d)",
            dim, num_partitions,
        )
        return True

    @_store_op
    # ------------------------------------------------------------------
    # 查询缓存（TTL + LanceDB 表版本失效 + clear 代际失效）
    # ------------------------------------------------------------------

    def _query_cache_get(self, kind: str, query: str, top_k: int,
                         where: Optional[str]) -> Optional[List[Dict[str, Any]]]:
        table = self._table
        if table is None:
            return None
        key = (kind, query, top_k, where or "")
        now = time.monotonic()
        ver = _table_state_token(table)
        with self._query_cache_lock:
            entry = self._query_cache.get(key)
            if entry is None:
                return None
            expires, ever, egen, results = entry
            if now > expires or ever != ver or egen != self._query_cache_gen:
                self._query_cache.pop(key, None)
                return None
            self._query_cache.move_to_end(key)
            # 逐条浅拷贝，防下游原地修改污染缓存条目。
            return [dict(c) for c in results]

    def _query_cache_put(self, kind: str, query: str, top_k: int,
                         where: Optional[str],
                         results: List[Dict[str, Any]]) -> None:
        table = self._table
        if table is None or not isinstance(results, list):
            return
        key = (kind, query, top_k, where or "")
        with self._query_cache_lock:
            self._query_cache[key] = (
                time.monotonic() + _QUERY_CACHE_TTL,
                _table_state_token(table),
                self._query_cache_gen,
                list(results),
            )
            self._query_cache.move_to_end(key)
            while len(self._query_cache) > _QUERY_CACHE_MAX:
                self._query_cache.popitem(last=False)

    def _invalidate_query_cache(self) -> None:
        """代际失效：clear() drop 重建表后 LanceDB 版本号从 1 重新开始，
        仅靠版本比对无法感知，需要 gen 兜底。"""
        with self._query_cache_lock:
            self._query_cache_gen += 1
            self._query_cache.clear()

    def search_fts(
        self,
        query: str,
        top_k: int = 5,
        where: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """Keyword (BM25) full-text search over the ``text_fts`` column.

        Returns list of {text, source, chunk_index, score, fts_score} dicts,
        where ``score`` is the BM25 score (higher is better).  Used together
        with vector search for hybrid retrieval.

        ``where`` is an optional SQL filter (e.g. ``source LIKE '%book.md'``)
        applied to the FTS search as well, so targeted retrieval restricts both
        channels consistently.
        """
        self._ensure_initialized()
        # 空查询直接短路：否则会白白触发一次全库 FTS 建索引 + 一次空查询。
        if not (query or "").strip():
            return []
        table = self._ensure_table()
        if table is None:
            return []

        cached = self._query_cache_get("fts", query, top_k, where)
        if cached is not None:
            logger.info("  BM25 检索: 查询缓存命中 (%d 条)", len(cached))
            return cached

        if not self._ensure_fts_index(table):
            return []

        try:
            # Tokenize the query the same way as the indexed text.
            tokenized_query = _tokenize_for_fts(query)
            q = (
                table.search(tokenized_query, query_type="fts", fts_columns=[_FTS_COLUMN])
            )
            if where:
                q = q.where(where)
            results = q.limit(top_k).to_list()
        except Exception as e:
            logger.warning("  ⚠ BM25 全文检索失败: %s", e)
            return []

        output: List[Dict[str, Any]] = []
        for r in results:
            # Tantivy/原生 FTS 返回的 BM25 分在 `_score`（越大越好），是无上界
            # 的原始分（常见 5~30+）。绝不能把它直接塞进 `score`：
            # `score` 在有向量候选的场合被当作 [0,1] 余弦相似度使用，
            # _rerank_fallback 会对其做 `1 - s²/2` 换算 —— BM25=15 会被算成
            # 1-112.5 → clamp 到 0.0，纯关键词候选集体排到末尾，混合检索
            # 在 reranker 不可用时静默退化成纯向量检索。
            # 这里用 s/(1+s) 归一化到 [0,1)，原始分另存 fts_score。
            raw = float(r.get("_score", 0.0))
            norm = raw / (1.0 + raw) if raw > 0 else 0.0
            output.append({
                "text": r.get("text", ""),
                "source": r.get("source", ""),
                "chunk_index": r.get("chunk_index", 0),
                "score": norm,
                "fts_score": raw,
            })
        self._query_cache_put("fts", query, top_k, where, output)
        return output

    @_store_op
    def search(
        self,
        query: str,
        top_k: int = 5,
        where: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """Search the vector store for relevant chunks.

        Returns list of {text, source, chunk_index, score} dicts.
        """
        self._ensure_initialized()
        table = self._ensure_table()
        if table is None:
            logger.info("  向量检索: 向量表不存在 (查询=%r)", query[:60])
            return []
        row_count = table.count_rows()
        if row_count == 0:
            logger.info("  向量检索: 向量表为空 (查询=%r)", query[:60])
            return []

        # 指纹校验放在 row_count 之后：空库直接返回空结果（换模型后尚未重建
        # 的空库不该报错，下一次 add 会用新模型重建指纹）。用当前模型查询
        # 旧模型的库会静默污染结果，必须拦下。
        self._check_embedding_compat(table)

        # 查询缓存：同 (query, top_k, where) + 表版本未变 → 直接复用上次结果，
        # 省掉查询向量化 + ANN + （hybrid 路径的）BM25 + 重排整条链路。
        cached = self._query_cache_get("vec", query, top_k, where)
        if cached is not None:
            logger.info("  向量检索: 查询缓存命中 (%d 条)", len(cached))
            return cached

        # Embed query (use embed_query for proper prefix handling)
        logger.info("  ├─ 查询向量化: 将查询文本转为向量...")
        # 与入库**完全相同的变换**：Matryoshka 截断(配置维度) → 重新归一化 → int8
        # 量化。两条路径必须严格一致，否则查询向量与库内向量不在同一量化空间。
        if hasattr(self._ef, 'embed_query'):
            query_vec = self._prepare_stored_vector(self._ef.embed_query(query))
        else:
            query_vec = self._prepare_stored_vector(self._ef([query])[0])
        # 维度兜底校验（覆盖老库被采用后维度不同的场景）。
        self._check_vector_dim(table, len(query_vec))

        # Vector search
        logger.info("  ├─ 向量相似度搜索: 在 %d 条向量中检索 top %d...", row_count, top_k)
        # defer 异步填充模式下未嵌入行是全零占位向量，必须排除——否则
        # 余弦换算出的假相似度会混进结果。
        if where:
            where = f"({where}) AND embedded = true"
        else:
            where = "embedded = true"
        search = table.search(query_vec).limit(top_k)
        if where:
            # prefilter=True：先按条件过滤再做 ANN。默认的后置过滤是「先取
            # ANN top-k 再过滤」，定向检索（rag_search(source=...)）下候选
            # 会被先截断再筛，可能漏召回甚至返回空。
            try:
                search = search.where(where, prefilter=True)
            except TypeError:
                # 旧版 lancedb 的 where() 不接受 prefilter 关键字。
                search = search.where(where)
        results = search.to_list()
        logger.info("  ├─ 向量检索完成: 获得 %d 个候选切片", len(results))

        output: List[Dict[str, Any]] = []
        for r in results:
            # LanceDB 返回 _distance（L2 距离，越小越相似）。
            # 转换为相似度分数 [0,1]（越高越相似），统一下游接口语义。
            if "_distance" in r:
                distance_sq = float(r["_distance"])
                # 入库/查询向量均为「单位向量 × 127」的 int8 量化值，LanceDB
                # 返回的是**平方 L2 距离** d²（已在 lancedb 0.40 实测确认）。
                # 还原到单位向量空间：cos = 1 - (d²/127²)/2。
                similarity = max(
                    0.0,
                    1.0 - distance_sq / (2.0 * _INT8_SCALE * _INT8_SCALE),
                )
            else:
                # _distance 字段缺失（罕见：表 schema 不兼容或旧表迁移）。
                # 这些结果没有可信相似度，按「最低优先级」处理（0.0）而非伪造
                # 中等分 0.5，避免把无法验证的命中排到有效结果中间；升级为
                # warning 以便发现 schema 兼容问题。
                logger.warning(
                    "VectorStore.search: _distance field missing for result, "
                    "scoring as 0.0 (schema/compat issue)")
                similarity = 0.0
            output.append({
                "text": r.get("text", ""),
                "source": r.get("source", ""),
                "chunk_index": r.get("chunk_index", 0),
                "score": similarity,
            })

        self._query_cache_put("vec", query, top_k, where, output)
        return output

    # ------------------------------------------------------------------
    # reranking with FastEmbed
    # ------------------------------------------------------------------

    def _get_reranker(self):
        """Lazy-load the reranker model (FastEmbed TextCrossEncoder) with timeout protection.

        Returns the reranker instance, or None if loading fails (network
        timeout, missing dependency, etc.). Callers must handle None by
        falling back to distance-based ranking.

        Uses ``_reranker_state`` to track loading state so concurrent callers
        don't each spawn their own load thread (which would leak the model
        weights per extra thread).  On timeout, the background thread
        is NOT abandoned — when it eventually finishes it stores the result
        (or error) on ``self`` so a later call can pick it up without reloading.
        """
        # close() 之后的实例不允许再拉起 reranker：后台加载线程看到 _closed
        # 会直接 return（状态置 failed），避免状态机卡死或「复活」持有权重。
        if getattr(self, "_closed", False):
            return None
        # 本地 reranker 优先：单例、懒加载，直接复用，不走 fastembed 后台状态机。
        if _RERANK_PROVIDER["provider"] == "local":
            return get_or_create_reranker()
        state = getattr(self, "_reranker_state", "idle")
        if state == "done":
            return self._reranker
        if state in ("failed", "loading"):
            # failed → 不可用；loading → 另一个线程已在加载，本次调用回退到
            # 距离排序，加载完成后的调用自然能拿到模型。
            return None

        # 状态转换必须串行：import fastembed + 构造 TextCrossEncoder 可触发模型
        # 下载/加载（v2-m3 约 2.3GB），耗时数秒到数分钟。旧实现从「读到 idle」
        # 到「写入 loading」之间没有任何锁，两个并发调用方都会各自起一个加载
        # 线程——各加载一份模型，后写者覆盖前者，先建的那份成为纯泄漏。
        with self._reranker_lock:
            state = getattr(self, "_reranker_state", "idle")
            if state == "done":
                return self._reranker
            if state in ("failed", "loading"):
                return None

            # FastEmbed 的 TextCrossEncoder 基于 ONNX Runtime（与 embedding 同源），
            # 不依赖 torch / FlagEmbedding，因此在 numpy 2.x 下也能正常工作——
            # 旧实现需要 torch 探测 + FlagEmbedding，正是 numpy 2.x 不兼容的根源。
            try:
                from fastembed.rerank.cross_encoder import TextCrossEncoder
            except ImportError:
                logger.warning(
                    "  ⚠ fastembed.rerank 不可用, 重排序功能不可用. "
                    "请升级 fastembed: pip install 'fastembed>=0.9.0'"
                )
                self._reranker = None
                self._reranker_state = "failed"
                return None

            logger.info("  🔧 正在加载 Reranker 模型: %s (首次加载)...", self._rerank_model)
            import time as _time
            _time.sleep(0.01)  # 释放 GIL 让 UI 更新

            def _load():
                try:
                    cache_dir = os.path.join(
                        os.path.expanduser("~"), ".cache", "fastembed",
                    )
                    os.makedirs(cache_dir, exist_ok=True)
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore", UserWarning)
                        reranker = TextCrossEncoder(
                            model_name=self._rerank_model,
                            cache_dir=cache_dir,
                            # 与嵌入模型同款：显式强制 CPU-only，不依赖 FastEmbed
                            # 的默认回退（见 _cpu_only_kwargs 注释）。
                            **_cpu_only_kwargs(TextCrossEncoder),
                        )
                    # 写回实例必须持 _reranker_lock 并在锁内复查 _closed：
                    # 旧实现裸写 _reranker/_reranker_state，与 close() 的裸清
                    # 交错时，已 close 的实例会「复活」持有模型权重，且
                    # state 变成 done 后下次还会再起加载线程。
                    with self._reranker_lock:
                        if getattr(self, "_closed", False):
                            # close() 已经执行：不要再把模型写回实例
                            # （旧实现会让 close 之后的实例「复活」持有权重）。
                            del reranker
                            # 必须把状态机从 "loading" 里救出来：旧实现直接
                            # return，状态永远停在 loading → 之后所有 rerank()
                            # 都命中 loading 分支永久返回 None，重排序静默失效
                            # 且无日志。
                            self._reranker_state = "failed"
                            return
                        self._reranker = reranker
                        self._reranker_state = "done"
                    logger.info("  ✅ Reranker 加载完成: %s", self._rerank_model)
                except Exception as e:
                    logger.warning("  ⚠ Reranker 加载失败: %s", e)
                    with self._reranker_lock:
                        self._reranker = None
                        self._reranker_state = "failed"

            # 先置 loading 再启动线程，并发的其他调用方看到 loading 即返回。
            self._reranker_state = "loading"
            t = threading.Thread(target=_load, daemon=True)
            t.start()

        # join 放在锁外：避免其他调用方为等这个 join 阻塞。
        try:
            t.join(timeout=180)  # 3 分钟超时（v2-m3 约 2.3GB，网络慢时更久）
            if t.is_alive():
                # 加载仍在后台进行（网络慢）。不丢弃结果——后台线程完成时会
                # 写入 self._reranker/_reranker_state，后续调用直接复用。
                logger.warning(
                    "  ⚠ Reranker 加载超时 (3 分钟) — 仍在后台下载中。"
                    " 本次重排序回退到向量距离排序；加载完成后自动启用。"
                )
        except Exception as e:
            logger.warning("  ⚠ Reranker 加载失败: %s", e)
            with self._reranker_lock:
                self._reranker = None
                self._reranker_state = "failed"

        with self._reranker_lock:
            return self._reranker if getattr(self, "_reranker_state", "idle") == "done" else None

    def _rerank_fallback(
        self,
        candidates: List[Dict[str, Any]],
        top_k: int,
    ) -> List[Dict[str, Any]]:
        """Fall back to vector-distance ranking when the reranker is unavailable.

        candidates 的 score 已由 search() 转换为相似度 [0,1]（越高越好）。
        回退模式下分数是余弦距离的近似（非 reranker 语义分），因此不做
        0.5 阈值过滤——阈值仅对 reranker 的语义分数有意义。
        """
        # 供 search_with_rerank 感知「本结果是降级排序」——降级结果不进查询
        # 缓存（reranker 恢复后不应继续命中旧降级结果）。
        # 实例属性保留供外部观测/既有测试读取；内部判定改用线程局部值。
        self._last_rerank_used_fallback = True
        self._rerank_tls.used_fallback = True
        logger.info("  ├─ 重排序: Reranker 不可用, 使用向量距离排序 (回退模式)")
        for c in candidates:
            try:
                s = float(c.get("score", 0.0))
            except (TypeError, ValueError):
                c["score"] = 0.0
                continue
            if s > 1.0:
                c["score"] = max(0.0, 1.0 - (s * s) / 2.0)
            else:
                c["score"] = s
        candidates.sort(key=lambda x: x.get("score", 0.0), reverse=True)
        result = candidates[:top_k]
        logger.info("  ├─ 重排序完成(回退): %d → %d 条结果", len(candidates), len(result))
        return result

    def _rrf_fallback(
        self,
        vec_candidates: List[Dict[str, Any]],
        fts_candidates: List[Dict[str, Any]],
        top_k: int,
    ) -> List[Dict[str, Any]]:
        """reranker 不可用 / 严格过滤后无结果时的**RRF 融合兜底**。

        旧实现纯按向量余弦排序——BM25 通道的排名贡献完全丢失，混合检索在
        reranker 故障时静默退化成纯向量检索。RRF 按两路排名融合（两路都
        靠前的候选显著胜出），无 reranker 时也能得到合理的混合排序。

        分数保留各路原始语义（向量=余弦[0,1]，BM25=s/(1+s)），融合分另存
        ``rrf_score``；不做 0.5 阈值过滤（阈值仅对 reranker 语义分有意义）。
        """
        key_fn = lambda c: (c.get("source", ""), c.get("chunk_index", 0))  # noqa: E731
        fused = _rrf_fuse([vec_candidates, fts_candidates], key_fn,
                          weights=[_RRF_VEC_WEIGHT, _RRF_FTS_WEIGHT])
        out: List[Dict[str, Any]] = []
        for c, rrf in fused[:top_k]:
            d = dict(c)
            d["rrf_score"] = rrf
            out.append(d)
        return out

    @_store_op
    def rerank(
        self,
        query: str,
        candidates: List[Dict[str, Any]],
        top_k: int = 5,
        min_similarity: Optional[float] = None,
    ) -> List[Dict[str, Any]]:
        """Re-rank candidates using FastEmbed reranker for precise scoring.

        Falls back to distance-based similarity scoring when the reranker
        is unavailable. In both cases scores are normalized to [0, 1]
        (higher is better) and results are returned sorted descending.

        Results whose final score is below ``min_similarity`` are dropped
        (they are not semantically relevant enough to send to the LLM), so
        the returned list may be shorter than ``top_k``. ``None`` (默认) 取
        模块级 ``_RERANK_MIN_SIMILARITY``（由 config.rag_rerank_min_similarity
        经 ``set_rerank_min_similarity`` 配置）。
        """
        if min_similarity is None:
            min_similarity = _RERANK_MIN_SIMILARITY
        if not candidates:
            return []

        # 使用注入的自定义 embedding（如测试的 FakeEmbeddingFunction）时，
        # 向量空间与 reranker 的语义空间不一致，rerank 打分无意义，
        # 直接回退到向量距离排序。
        if self._custom_ef is not None:
            return self._rerank_fallback(candidates, top_k)

        reranker = self._get_reranker()
        if reranker is None:
            return self._rerank_fallback(candidates, top_k)

        docs = [c["text"] for c in candidates]
        logger.info("  ├─ FastEmbed Reranker 精排: 对 %d 个候选进行交叉编码打分...", len(candidates))
        try:
            # fastembed 直接返回模型输出（与输入顺序一一对应）。不同 ONNX 导出
            # 可能是原始 logits 或已 sigmoid 归一化的概率。
            #
            # 归一化按**模型固定**（首次探测一次并缓存结论），不再按「本批候选」
            # 自适应：旧实现用 any(abs(s) > 1.0) 决定是否对整个 batch 做 sigmoid，
            # 同一个 chunk 在不同查询下可能走/不走归一化，绝对值之间不可比，而
            # min_similarity=0.5 是绝对语义的阈值 —— 语义会随查询漂移。
            #
            # 数值稳定 sigmoid：s 为很大负数时 1/(1+e^-s) 会 OverflowError
            # （被外层 except 吞掉后静默回退到向量排序，精排形同失效）。
            raw_scores = [float(s) for s in reranker.rerank(query, docs)]
            if self._reranker_is_logits is None:
                self._reranker_is_logits = any(abs(s) > 1.0 for s in raw_scores)
                logger.info(
                    "  ├─ Reranker 输出探测: %s",
                    "原始 logits（将做 sigmoid 归一化）" if self._reranker_is_logits
                    else "已归一化概率（直接使用）",
                )
            if self._reranker_is_logits:
                scores = [_stable_sigmoid(s) for s in raw_scores]
            else:
                scores = raw_scores
        except Exception as e:
            logger.warning(
                "  ⚠ Reranker 打分失败, 回退到向量距离排序: %s", e,
            )
            # 标记不可用，后续直接走回退分支。必须同步置 failed，否则
            # _reranker_state 长期停在 "done" 而模型为 None（状态机失真）。
            # 持锁写回：与 close() / 后台加载线程的持锁写回互斥。
            with self._reranker_lock:
                self._reranker = None
                self._reranker_state = "failed"
            return self._rerank_fallback(candidates, top_k)

        # 防御：分数数量与候选数不一致（异常），回退避免错位。
        if len(scores) != len(candidates):
            logger.warning(
                "  ⚠ Reranker 返回分数数量(%d)与候选数(%d)不一致, 回退到向量距离排序",
                len(scores), len(candidates),
            )
            with self._reranker_lock:
                self._reranker = None
                self._reranker_state = "failed"
            return self._rerank_fallback(candidates, top_k)

        # Attach rerank scores and sort (higher is better)
        for i, score in enumerate(scores):
            candidates[i]["rerank_score"] = float(score)

        candidates.sort(key=lambda x: x.get("rerank_score", 0), reverse=True)

        # Return top_k, mapping rerank_score to score for downstream
        results = candidates[:top_k]
        for r in results:
            r["score"] = r.get("rerank_score", r.get("score", 0))

        # 输出重排序前后的分数变化
        if results:
            logger.info("  ├─ Reranker 重排序完成: %d → %d 条结果", len(candidates), len(results))
            for i, r in enumerate(results[:3]):
                source = os.path.basename(r.get("source", ""))
                logger.info("  │   [%d] %s (重排序分: %.4f)", i + 1, source, r["score"])

        return self._filter_by_similarity(results, min_similarity)

    def _filter_by_similarity(
        self,
        results: List[Dict[str, Any]],
        min_similarity: float,
    ) -> List[Dict[str, Any]]:
        """Drop results whose final score is below ``min_similarity``.

        A rerank score (BGE sigmoid, or cosine-similarity fallback) below the
        threshold means the chunk is not semantically close enough to the
        query to be worth sending to the LLM.

        兜底：若全部候选都低于阈值（如中文短查询下 reranker 绝对分普遍偏低），
        仍保留得分最高的一条（``results`` 已按分数降序），保证下游始终有可用
        上下文，不会因阈值过严而把结果全部丢弃。
        """
        if not results or min_similarity <= 0:
            return results
        kept = [r for r in results if r.get("score", 0.0) >= min_similarity]
        if not kept:
            logger.info(
                "  ├─ 相似度过滤: 全部 %d 条均 < %.2f，兜底保留得分最高 1 条",
                len(results), min_similarity,
            )
            return [results[0]]
        if len(kept) < len(results):
            dropped = len(results) - len(kept)
            logger.info(
                "  ├─ 相似度过滤: 丢弃 %d 条 < %.2f 的结果, 保留 %d 条",
                dropped, min_similarity, len(kept),
            )
        return kept

    @_store_op
    # ------------------------------------------------------------------
    # 二值量化粗筛（两段式检索第一阶段）
    # ------------------------------------------------------------------

    def _binary_prefilter_ready(self, table: Any) -> bool:
        """二值粗筛是否可用：全局开关开启 **且** 表含 ``vector_bin`` 列。

        列可用性按实例缓存（表句柄级别稳定）；迁移/清库会复位缓存。
        任一条件不满足时调用方应走原检索流程（粗筛是纯加速项，缺失不降正确性）。
        """
        if not _BINARY_PREFILTER_ENABLED:
            return False
        if self._bin_ready_cache is None:
            try:
                self._bin_ready_cache = _BIN_COLUMN in table.schema.names
            except Exception:
                self._bin_ready_cache = False
        return self._bin_ready_cache

    def _invalidate_bin_cache(self) -> None:
        """两段式缓存随数据变化失效。"""
        self._bin_cache = None

    def _src_filter_where(self, where: Optional[str], table: Any):
        """识别『按 source 定向检索』这类常见 where，直接在内存矩阵上过滤，避免
        每次查询走 LanceDB 扫盘。无法识别的 where 返回 None（走 LanceDB 原路径）。

        覆盖 `rag_search(source=...)` 生成的 `source LIKE '%name%'` / `source = 'name'`。
        """
        if not where:
            return None
        m = (re.match(r"^\s*source\s+LIKE\s+'([^']*)'\s*(ESCAPE\s+'\\\\')?\s*$",
                     where, re.IGNORECASE)
             or re.match(r"^\s*source\s*=\s*'([^']*)'\s*$", where, re.IGNORECASE))
        if not m:
            return None
        # 剥掉 LIKE 模式首尾的 % 通配符得到子串；无通配时即等值匹配。
        needle = m.group(1)
        if needle.startswith("%"):
            needle = needle[1:]
        if needle.endswith("%"):
            needle = needle[:-1]
        ids, bin_mat, vec_mat, tokens, texts, sources, chunk_indices = self._get_bin_cache(table)
        if not needle:
            return ids, bin_mat, vec_mat, tokens, texts, sources, chunk_indices
        mask = np.array([needle in s for s in sources])
        idx = np.where(mask)[0]
        if idx.size == 0:
            return (np.array([], dtype=object), bin_mat[:0], vec_mat[:0],
                    [], [], [], np.array([], dtype=np.int64))
        return (np.array(ids)[idx], bin_mat[idx], vec_mat[idx],
                [tokens[i] for i in idx], [texts[i] for i in idx],
                [sources[i] for i in idx], [chunk_indices[i] for i in idx])

    def _decode_bin_arrow(self, arrow):
        """把一次列投影结果解码为内存矩阵（无 where 缓存 / where 子集共用）。"""
        ids = arrow.column("id").to_pylist()
        n = len(ids)
        bin_mat = (arrow.column(_BIN_COLUMN).combine_chunks().flatten()
                   .to_numpy(zero_copy_only=False).reshape(n, -1).astype(np.uint8))
        # 库中 vector 为 f16，但值本身是 int8 范围（截断→归一化→×127 量化），
        # f16 对 [-127,127] 精确，读回转 int8 即与入库量化向量逐位一致。
        vec_mat = np.asarray(
            arrow.column("vector").combine_chunks().flatten()
            .to_numpy(zero_copy_only=False), dtype=np.int8).reshape(n, -1)
        tokens = [(t or "").split() for t in arrow.column(_FTS_COLUMN).to_pylist()]
        texts = arrow.column("text").to_pylist()
        sources = arrow.column("source").to_pylist()
        chunk_indices = arrow.column("chunk_index").to_pylist()
        return ids, bin_mat, vec_mat, tokens, texts, sources, chunk_indices

    def _get_bin_cache(self, table: Any):
        """返回 (ids, bin_mat, vec_mat, tokens, texts, sources, chunk_indices)。

        按表行数缓存整表矩阵于内存：粗筛（汉明扫描）与精筛（候选集内余弦 /
        BM25）全程纯 numpy，彻底去掉每查询的 LanceDB 扫盘与回读——否则两段式
        会比走 ANN 索引的原流程更慢。行数变化（add/delete）即失效重建。

        仅加载 embedded=true 的行：defer 异步填充模式的占位行是全零向量，
        混进粗筛矩阵会以假汉明距离挤掉真实候选；回填线程每批显式调
        _invalidate_bin_cache()，避免 delete+add（行数不变）时缓存 stale。
        """
        if self._bin_cache is not None and self._bin_cache[0] == table.count_rows():
            return self._bin_cache[1:]
        arrow = (table.search()
                 .select(["id", "vector", _BIN_COLUMN, _FTS_COLUMN,
                          "text", "source", "chunk_index"])
                 .where("embedded = true", prefilter=True)
                 .to_arrow())
        self._bin_cache = (table.count_rows(),) + self._decode_bin_arrow(arrow)
        return self._bin_cache[1:]

    def _search_two_stage(
        self,
        table: Any,
        query: str,
        n_candidates: int,
        where: Optional[str],
    ) -> Optional[Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]]:
        """两段式检索：二进制向量极速粗筛 + 候选集内余弦/BM25 精筛。

        阶段一（极速粗筛）：查询向量 sign 二值化 + 位打包后，对全表
        ``vector_bin`` 列做列投影扫描，XOR + Popcount 计算汉明距离，取
        ``_BINARY_PREFILTER_TOP``（默认 200）个最近候选。百万行 × 16 字节的
        位运算是内存带宽级的，远快于逐条 float 比较。

        阶段二（精准筛选）：批量取回候选的 int8 向量重算余弦相似度（与
        ``search()`` 同一换算公式），并用 ``id IN (...)`` 把 BM25 全文检索
        限定在候选集内，返回 ``(向量候选, BM25 候选)`` 两路排名——与原流程
        同构地交给上层 RRF 融合 + reranker 精排。

        Returns:
            两路候选列表；粗筛不可用（列投影/where 不被支持、无候选行等）
            返回 ``None``，调用方回退原检索流程。
        """
        row_count = table.count_rows()
        if row_count == 0:
            return None
        self._check_embedding_compat(table)

        # 查询向量：与入库完全相同的变换（截断 → 归一化 → int8），再 sign
        # 二值化 + 位打包成与 vector_bin 同构的字节串。
        if hasattr(self._ef, 'embed_query'):
            raw = self._ef.embed_query(query)
        else:
            raw = self._ef([query])[0]
        query_vec = self._prepare_stored_vector(raw)
        self._check_vector_dim(table, len(query_vec))
        qbin = np.asarray(_binarize_quantized(query_vec), dtype=np.uint8)
        nbytes = qbin.shape[0]
        q8 = np.asarray(query_vec, dtype=np.float32)

        # 取全表（或 where 过滤子集）矩阵，缓存于内存：粗筛/精筛全程纯 numpy，
        # 避免每查询多次走 LanceDB 扫盘/回读（那会让两段式比原流程更慢）。
        try:
            if where:
                ram = self._src_filter_where(where, table)
                if ram is not None:
                    (ids, bin_mat, vec_mat, tokens, texts, sources,
                     chunk_indices) = ram
                else:
                    # _src_filter_where 未识别的 where：兜底直接取数，但必须
                    # 合并 embedded=true——pending 占位行的全零向量会以假汉明
                    # 距离挤占粗筛 top、以假相似度混进精筛（defer 异步填充）。
                    merged = f"({where}) AND embedded = true"
                    arrow = (table.search()
                             .select(["id", "vector", _BIN_COLUMN, _FTS_COLUMN,
                                      "text", "source", "chunk_index"])
                             .where(merged, prefilter=True)
                             .to_arrow())
                    (ids, bin_mat, vec_mat, tokens, texts, sources,
                     chunk_indices) = self._decode_bin_arrow(arrow)
            else:
                (ids, bin_mat, vec_mat, tokens, texts, sources,
                 chunk_indices) = self._get_bin_cache(table)
        except Exception as e:
            # 取数 / 列投影 / where 不被当前 LanceDB 版本支持 → 粗筛不可用，
            # 调用方回退原流程（绝不让加速项破坏检索正确性）。
            logger.info("  ⚠ 二值粗筛取数失败，回退原检索流程: %s", e)
            return None

        n = len(ids)
        if n == 0:
            return None
        if bin_mat.shape[1] != nbytes:
            # 维度不一致（老库被采用等）→ 粗筛前提不成立，回退。
            logger.info("  ⚠ vector_bin 维度不一致，回退原检索流程")
            return None

        # ---- 阶段一：汉明距离扫描（纯 numpy，内存带宽级）----
        ham = _POPCOUNT_LUT[np.bitwise_xor(bin_mat, qbin)].sum(axis=1)
        top = min(_BINARY_PREFILTER_TOP, n)
        sel = np.argpartition(ham, top - 1)[:top]
        sel = sel[np.argsort(ham[sel], kind="stable")]
        cand_pos = [int(i) for i in sel]
        logger.info(
            "  ├─ 二值粗筛: XOR+Popcount 扫描 %d 条 → 汉明距离 top %d",
            n, len(cand_pos))

        # ---- 阶段二 a：候选集内余弦（直接读内存矩阵，无需回读）----
        vec_candidates: List[Dict[str, Any]] = []
        for i in cand_pos:
            v = vec_mat[i].astype(np.float32)
            diff = q8 - v
            d2 = float(np.dot(diff, diff))
            # 与 search() 同一换算：入库/查询向量均为「单位向量 × 127」，
            # 平方 L2 距离 d² → cos = 1 - (d²/127²)/2，保证分数语义一致。
            sim = max(0.0, 1.0 - d2 / (2.0 * _INT8_SCALE * _INT8_SCALE))
            vec_candidates.append({
                "text": texts[i],
                "source": sources[i],
                "chunk_index": chunk_indices[i],
                "score": sim,
            })
        vec_candidates.sort(key=lambda c: c["score"], reverse=True)

        # ---- 阶段二 b：BM25 限定候选集内打分（内存分词交集，无需走 LanceDB）----
        q_tokens = set(_tokenize_for_fts(query).split())
        fts_candidates: List[Dict[str, Any]] = []
        if q_tokens:
            for i in cand_pos:
                toks = tokens[i]
                if not toks:
                    continue
                tset = set(toks)
                overlap = sum(1 for t in q_tokens if t in tset)
                if overlap == 0:
                    continue
                # 与 search_fts 同量级归一化：重叠词数 / 查询词数 ∈ (0,1]。
                fts_candidates.append({
                    "text": texts[i],
                    "source": sources[i],
                    "chunk_index": chunk_indices[i],
                    "score": overlap / len(q_tokens),
                    "fts_score": overlap,
                })

        logger.info(
            "  ├─ 精筛: 候选集内余弦 %d 条 + BM25 %d 条 → RRF 融合",
            len(vec_candidates), len(fts_candidates))
        return vec_candidates, fts_candidates

    def search_with_rerank(
        self,
        query: str,
        top_k: int = 5,
        candidate_multiplier: int = 4,
        where: Optional[str] = None,
        min_similarity: Optional[float] = None,
        use_reranker: bool = True,
    ) -> List[Dict[str, Any]]:
        """Hybrid retrieval: vector similarity + BM25 keyword, then BGE rerank.

        ``use_reranker=False`` 时跳过精排，但仍保留向量 + BM25 两路 RRF 融合
        （而不是退化成纯向量检索）。

        Pipeline:
          0. （可选，rag_binary_prefilter_enabled）两段式检索：查询向量二值化
             后 XOR+Popcount 汉明距离全表极速粗筛 top 200 → 候选集内重算
             int8 余弦相似度 + 候选集内 BM25，两路交给后续同一融合管线。
          1. Vector search: top_k * candidate_multiplier candidates.
          2. BM25 keyword search: top_k * candidate_multiplier candidates.
          3. Merge & dedupe by (source, chunk_index).
          4. BGE rerank the merged candidate set.
          5. Drop任何 rerank 分数 < min_similarity 的结果；**全部低于阈值时也
             保留得分最高的一条**兜底，保证始终有可用上下文返回。
          6. Return up to top_k results.

        Args:
            query: Search query.
            top_k: Final number of results to return.
            candidate_multiplier: Candidates per retrieval channel = top_k × N.
            where: Optional SQL filter (applied to vector search only).
            min_similarity: Reject rerank results below this score. ``None``
                (默认) 取模块级 ``_RERANK_MIN_SIMILARITY``（config.rag_rerank_min_similarity）。
        """
        # 阈值必须在算缓存 key 之前解析：旧实现到第 4 步才取全局值，缓存
        # key 不含它，改 rag_rerank_min_similarity 后最长 600s 仍命中旧结果。
        if min_similarity is None:
            min_similarity = _RERANK_MIN_SIMILARITY
        n_candidates = top_k * candidate_multiplier
        # 分阶段耗时打点：向量 / BM25 / 两段式 / 重排，返回前输出一行汇总；
        # 各阶段累计之和与总耗时之差即合并去重 / RRF 融合 / 缓存读写等开销。
        _t_all = time.monotonic()
        _dt_vec = _dt_fts = _dt_two = _dt_rerank = 0.0

        # 二值粗筛模式判定（决定缓存 kind：两段式与原流程结果可能不同，
        # 分开缓存避免运行时切换开关后命中另一模式的旧结果）。
        table = self._ensure_table()
        bin_mode = (table is not None
                    and self._binary_prefilter_ready(table))
        kind = "hybrid_bin" if bin_mode else "hybrid"
        # 阈值 + 是否精排一起进 key：否则「改阈值」「关闭 rerank」都会命中
        # 之前那套排序，配置看起来完全不生效。
        kind = f"{kind}|s{float(min_similarity):.3f}|r{int(bool(use_reranker))}"

        # 0. 查询缓存：hybrid 全链路（向量 + BM25 + 重排）结果复用，命中时
        #    省掉查询向量化 + ANN + FTS + cross-encoder 打分整条链路。
        cached = self._query_cache_get(kind, query, top_k, where)
        if cached is not None:
            logger.info(
                "VectorStore.search_with_rerank: 查询缓存命中 (%d 条, 耗时 %.3fs)",
                len(cached), time.monotonic() - _t_all)
            return cached

        if bin_mode:
            _t = time.monotonic()
            two = self._search_two_stage(table, query, n_candidates, where)
            _dt_two = time.monotonic() - _t
            if two is not None:
                vec_candidates, fts_candidates = two
                logger.info(
                    "VectorStore.search_with_rerank: 两段式检索 "
                    "(向量 %d + BM25 %d, 粗筛候选集)", len(vec_candidates),
                    len(fts_candidates))
            else:
                # 粗筛不可用（扫描/回读失败等）→ 透明回退原流程。
                bin_mode = False
        if not bin_mode:
            # 1. Vector similarity search.
            _t = time.monotonic()
            vec_candidates = self.search(query, top_k=n_candidates, where=where)
            _dt_vec = time.monotonic() - _t
            logger.info(
                "VectorStore.search_with_rerank: 向量检索 %d 条候选",
                len(vec_candidates),
            )

            # 2. BM25 keyword search (同样的 where 过滤，保证定向检索一致)。
            _t = time.monotonic()
            fts_candidates = self.search_fts(
                query, top_k=n_candidates, where=where)
            _dt_fts = time.monotonic() - _t
        logger.info(
            "VectorStore.search_with_rerank: BM25 检索 %d 条候选", len(fts_candidates),
        )

        # 3. Merge & dedupe by (source, chunk_index), keeping vector candidate
        #    first (its score is a cosine similarity in [0,1]).
        merged: List[Dict[str, Any]] = []
        seen: set = set()
        for c in vec_candidates + fts_candidates:
            key = (c.get("source", ""), c.get("chunk_index", 0))
            if key in seen:
                continue
            seen.add(key)
            merged.append(c)

        if not merged:
            logger.info(
                "VectorStore.search_with_rerank: 混合检索无候选 (耗时 %.3fs)",
                time.monotonic() - _t_all)
            return []

        logger.info(
            "VectorStore.search_with_rerank: 混合候选 %d 条 (向量 %d + BM25 %d, 去重后 %d)",
            len(merged), len(vec_candidates), len(fts_candidates), len(merged),
        )

        # 3.5 Weighted RRF 粗排：按「向量排名×0.7 + BM25 排名×0.3」融合
        #    （score = Σ w_i/(60+rank)），两路都靠前的候选显著胜出，语义主通道
        #    权重更高；取前 _RERANK_MAX_CANDIDATES 条送精排——top_k/候选倍率
        #    调大时防止 cross-encoder 候选爆炸。
        key_fn = lambda c: (c.get("source", ""), c.get("chunk_index", 0))  # noqa: E731
        fused = _rrf_fuse([vec_candidates, fts_candidates], key_fn,
                          weights=[_RRF_VEC_WEIGHT, _RRF_FTS_WEIGHT])
        rerank_input = [it for it, _s in fused[:_RERANK_MAX_CANDIDATES]]

        # 4. BGE rerank + 5. min_similarity filter.
        self._last_rerank_used_fallback = False  # 保留供外部观测/既有测试读取
        self._rerank_tls.used_fallback = False   # 本次调用的线程局部真值
        results: List[Dict[str, Any]] = []
        all_below = False
        if use_reranker:
            _t = time.monotonic()
            results = self.rerank(query, rerank_input, top_k=top_k,
                                  min_similarity=min_similarity)
            _dt_rerank = time.monotonic() - _t
            logger.info(
                "VectorStore.search_with_rerank: %d 候选 → %d 条 (rerank + 相似度≥%.2f 过滤)",
                len(rerank_input), len(results), min_similarity,
            )
            # _filter_by_similarity 在全部候选低于阈值时会「至少保留 1 条」，
            # 使原先的 `not results` 兜底分支成为死代码。识别这种情形，让
            # BM25 高分但 reranker 语义分低的候选也能经 RRF 融合进来。
            try:
                top_score = float(results[0].get("score") or 0) if results else 0.0
            except (TypeError, ValueError):
                top_score = 0.0
            all_below = len(results) == 1 and top_score < min_similarity
        used_fallback = bool(getattr(self._rerank_tls, "used_fallback", False))

        # 6. 兜底：reranker 不可用 / 全部低于阈值 / 配置关闭重排 / 过滤后无结果
        #    时，用 RRF 融合两路排名返回 top_k 条。旧的纯向量距离排序会把
        #    BM25 通道的贡献完全丢掉；关闭 rerank 时也不该退化成纯向量。
        if used_fallback or all_below or not use_reranker or (not results and fused):
            reason = ("reranker 不可用" if used_fallback else
                      "全部候选低于阈值" if all_below else
                      "重排已在配置中关闭" if not use_reranker else
                      "rerank 过滤后无结果")
            logger.info("VectorStore.search_with_rerank: %s, 使用 RRF 融合排序", reason)
            results = self._rrf_fallback(vec_candidates, fts_candidates, top_k)
            used_fallback = True
            self._last_rerank_used_fallback = True
        # 只有 reranker 真实参与的排序结果才进查询缓存；降级排序不缓存
        # （否则 reranker 恢复后仍会命中 10 分钟前的降级结果）。
        if not used_fallback:
            self._query_cache_put(kind, query, top_k, where, results)
        logger.info(
            "⏱ 检索耗时: 总 %.3fs | 向量 %.3fs | BM25 %.3fs | 两段式 %.3fs | "
            "重排 %.3fs (候选 %d → 返回 %d)",
            time.monotonic() - _t_all, _dt_vec, _dt_fts, _dt_two, _dt_rerank,
            len(rerank_input), len(results))
        return results

    def _clear_locked(self) -> None:
        """Delete all documents from the store.

        调用方必须已排空在途操作（见 ``clear``）：drop_table 与在途的
        add/search 并发，会让后者打到一张已被删除的表上。
        """
        self._ensure_initialized()
        # 指纹表一并删除：清空后库是空的，下次 add 会用当前模型重建指纹。
        # 必须放在「主表不存在就提前返回」之前——否则残留的旧指纹会把下一次
        # 换模型后的写入挡在门外（库明明是空的）。
        if _META_TABLE_NAME in self._db.table_names():
            self._db.drop_table(_META_TABLE_NAME)
        self._fingerprint_checked = False
        table = self._ensure_table()
        if table is None:
            return
        count = table.count_rows()
        if count > 0:
            # Drop and recreate empty table
            self._db.drop_table(_TABLE_NAME)
            self._table = None
            self._table_checked = False  # 重置标记，允许下次 add 重新创建表
            self._bin_ready_cache = None  # 表句柄已废弃，二值列可用性重判
            self._invalidate_bin_cache()  # 整表清空，内存矩阵缓存一并废
            # 必须同时重置 FTS 三标记（与 close() 同款）：漏掉的话 _fts_ready
            # 仍为 True，add() 重建新表时会跳过建索引，search_fts 也认为索引
            # 就绪 → 在未索引列上跑 FTS 抛异常被吞掉 → BM25 通道从此永久
            # 静默返回空，无任何告警。
            self._fts_ready = False
            self._fts_checked = False
            self._fts_failed = False
            self._vec_index_ready = False
            self._vec_index_failed = False
            # drop 重建后 LanceDB 表版本号从 1 重新开始，仅靠版本比对无法
            # 感知清空——必须代际失效查询缓存（嵌入缓存是内容寻址的，不受
            # 清空影响，保留可让重新 ingest 几乎瞬时完成）。
            self._invalidate_query_cache()
            logger.info("VectorStore: cleared %d documents", count)
        # 同步清空文档元数据表。
        if _DOCUMENTS_TABLE_NAME in self._db.table_names():
            self._db.drop_table(_DOCUMENTS_TABLE_NAME)
        # documents 表**不存在**时也要清缓存/句柄：否则残留的旧缓存会让
        # get_document_digest 继续返回已删除文档的 digest。清缓存必须与
        # _load_documents 一样持 _documents_lock。
        with self._documents_lock:
            self._documents_table = None
            self._documents_cache = None
            logger.info("VectorStore: cleared documents metadata table")

    def clear(self) -> None:
        """清空向量库与文档元数据。

        真正实现在 ``_clear_locked``：``clear`` 需要在拿到在途操作排空权之后
        再动手——drop_table 与在途的 add/search 并发会让后者打到已删除的表上。
        注意这里**不能**加 ``@_store_op``：它会先把自己登记为在途操作，随后
        ``_drain_ops()`` 就会等自己结束（自锁）。
        """
        self._drain_ops()
        try:
            self._clear_locked()
        finally:
            self._resume_ops()

    @_store_op
    def count(self) -> int:
        self._ensure_initialized()
        table = self._ensure_table()
        if table is None:
            return 0
        return table.count_rows()

    # ------------------------------------------------------------------
    # 知识图谱构建支持（rag/kg/）：切片遍历与按 id 反查
    # ------------------------------------------------------------------

    @property
    def embedding_function(self) -> Any:
        """当前生效的 embedding 函数（KG 向量化与查询向量共用同一实例）。"""
        self._ensure_initialized()
        return self._ef

    def iter_all_chunks(self) -> List[Dict[str, Any]]:
        """返回全部切片（id/text/source/chunk_index），供 KG 实体关系抽取遍历。"""
        self._ensure_initialized()
        table = self._ensure_table()
        if table is None:
            return []
        arrow = table.to_arrow()
        cols = {"id": "id", "text": "text", "source": "source",
                "chunk_index": "chunk_index"}
        out: List[Dict[str, Any]] = []
        names = set(arrow.column_names)
        n = arrow.num_rows
        arrays = {k: (arrow.column(c).to_pylist() if c in names else [None] * n)
                  for k, c in cols.items()}
        for i in range(n):
            out.append({
                "id": arrays["id"][i],
                "text": arrays["text"][i],
                "source": arrays["source"][i],
                "chunk_index": arrays["chunk_index"][i],
            })
        return out

    def get_chunks_by_ids(self, chunk_ids: List[str]) -> List[Dict[str, Any]]:
        """按 chunk id 批量反查切片（KG 实体/关系溯源回链，保序去重）。"""
        if not chunk_ids:
            return []
        self._ensure_initialized()
        table = self._ensure_table()
        if table is None:
            return []
        uniq = list(dict.fromkeys(chunk_ids))
        found: Dict[str, Dict[str, Any]] = {}
        # LanceDB SQL in-list 上限保守分批（每批 100）。
        for s in range(0, len(uniq), 100):
            batch = uniq[s:s + 100]
            clauses = ", ".join("'" + str(c).replace("'", "''") + "'"
                                for c in batch)
            try:
                arrow = table.search().where(
                    f"id IN ({clauses})", prefilter=True
                ).select(["id", "text", "source", "chunk_index"]).limit(
                    len(batch)).to_arrow()
            except Exception as e:
                logger.warning("VectorStore: get_chunks_by_ids 失败: %s", e)
                continue
            for row in arrow.to_pylist():
                found[row.get("id")] = row
        return [found[c] for c in uniq if c in found]

    @_store_op
    def get_chunks_by_source(
        self, source: str, limit: int = 200,
    ) -> List[Dict[str, Any]]:
        """按原始文档 source 取全部切片（wiki 词条溯源用）。

        返回按 chunk_index 升序排列的 ``{id,text,source,chunk_index}``；
        ``limit`` 防止异常文档把构建期拖死。
        """
        if not source:
            return []
        self._ensure_initialized()
        table = self._ensure_table()
        if table is None:
            return []
        esc = str(source).replace("'", "''")
        cap = max(1, min(int(limit or 200), 1000))
        try:
            arrow = table.search().where(
                f"source = '{esc}'", prefilter=True
            ).select(["id", "text", "source", "chunk_index"]).limit(cap).to_arrow()
        except Exception as e:
            logger.warning("VectorStore: get_chunks_by_source 失败: %s", e)
            return []
        rows = arrow.to_pylist()
        for row in rows:
            try:
                row["chunk_index"] = int(row.get("chunk_index"))
            except (TypeError, ValueError):
                row["chunk_index"] = 0
        return sorted(rows, key=lambda r: int(r.get("chunk_index") or 0))

    @_store_op
    def get_chunks_by_sources(
        self, sources: List[str], limit: int = 2000,
    ) -> Dict[str, List[Dict[str, Any]]]:
        """批量按 source 取切片（wiki 构建期一次性建立溯源索引）。"""
        out: Dict[str, List[Dict[str, Any]]] = {}
        unique = list(dict.fromkeys(str(s) for s in sources if s))
        if not unique:
            return out
        self._ensure_initialized()
        table = self._ensure_table()
        if table is None:
            return out
        # limit 的语义是「每个 source 最多多少片」。此前把它作用在整批
        # IN 查询上，多文档时后面的文档会被静默截断，导致溯源/气泡缺失。
        cap = max(1, min(int(limit or 2000), 20000))
        for src in unique:
            clause = "source = '" + src.replace("'", "''") + "'"
            try:
                arrow = table.search().where(
                    clause, prefilter=True
                ).select(["id", "text", "source", "chunk_index"]).limit(
                    cap).to_arrow()
            except Exception as e:
                logger.warning("VectorStore: get_chunks_by_sources 失败 %s: %s",
                               src, e)
                continue
            rows = []
            for row in arrow.to_pylist():
                try:
                    row["chunk_index"] = int(row.get("chunk_index") or 0)
                except (TypeError, ValueError):
                    row["chunk_index"] = 0
                rows.append(row)
            rows.sort(key=lambda r: int(r.get("chunk_index") or 0))
            out[src] = rows
        for rows in out.values():
            rows.sort(key=lambda r: int(r.get("chunk_index") or 0))
        return out

    @_store_op
    def get_chunks_by_source_indices(
        self, source: str, indices: List[int],
    ) -> Dict[int, Dict[str, Any]]:
        """按（source, chunk_index）取切片 —— 切片阅读器前后翻页用。

        返回 ``{chunk_index: {id, text, source, chunk_index}}``；缺失的序号
        不出现在结果里（文档首/末片时相邻片不存在）。
        """
        if not source or not indices:
            return {}
        wanted: List[int] = []
        for i in indices:
            try:
                v = int(i)
            except (TypeError, ValueError):
                continue
            if v >= 0:
                wanted.append(v)
        wanted = sorted(set(wanted))
        if not wanted:
            return {}
        self._ensure_initialized()
        table = self._ensure_table()
        if table is None:
            return {}
        esc = str(source).replace("'", "''")
        idx_list = ", ".join(str(i) for i in wanted)
        where = f"source = '{esc}' AND chunk_index IN ({idx_list})"
        try:
            arrow = table.search().where(where, prefilter=True).select(
                ["id", "text", "source", "chunk_index"]).limit(
                len(wanted) + 1).to_arrow()
        except Exception as e:
            logger.warning("VectorStore: get_chunks_by_source_indices 失败: %s", e)
            return {}
        out: Dict[int, Dict[str, Any]] = {}
        for row in arrow.to_pylist():
            try:
                out[int(row.get("chunk_index"))] = row
            except (TypeError, ValueError):
                continue
        return out

    def close(self) -> None:
        """Release heavy resources (LanceDB connection, embedding model, reranker).

        After close(), the VectorStore cannot be used; create a new instance to
        access the same data (LanceDB persists to disk, so data survives).

        Important: FastEmbed's embedding and reranker ONNX Runtime sessions
        hold significant C++ heap memory (~130MB + ~570MB INT8). Python's GC may
        not reclaim these promptly when the Python object is dropped — explicitly
        nulling the references here ensures the C++ destructors run as soon
        as possible, which is critical when SyncKnowledgeWorker creates a fresh
        RAGEngine per sync run.

        Waits for in-flight ``add``/``search`` operations to finish first:
        tearing down the LanceDB connection underneath them produces random
        AttributeErrors (``self._db`` is None) or silently wrong results.
        """
        # 先停后台回填线程（协作式，短暂 join 当前批），再排空 I/O——
        # 否则回填线程会在 _db 被置 None 后继续写库。
        self.stop_backfill(join_timeout=2.0)
        # 先排空并**保持**排空态：若此时正有 add/search 在跑，它们会撞上被置
        # None 的 _db 或已被 drop 的表。这里不能像 clear() 那样 _resume_ops()——
        # close() 之后本实例永久不可用，_closing 保持 True 正好与
        # _begin_op() 的检查一致（close 后新操作一律被拒）。
        self._drain_ops()
        # Try to explicitly release the ONNX InferenceSession held by
        # FastEmbed's OnnxEmbeddings. FastEmbed wraps the model in a
        # `model` attribute (ort.InferenceSession). Calling .release() on
        # the session frees the C++ memory immediately instead of waiting
        # for Python's cyclic GC to eventually notice the dead reference.
        # This is best-effort: if the attribute layout changes in a future
        # FastEmbed version, the AttributeError is swallowed and we fall
        # back to simply dropping the Python reference.
        # 先标记关闭：后台 reranker 加载线程完成时看到 _closed 就不再把模型
        # 写回本实例（否则 close 之后的实例会「复活」持有 ~500MB 权重）。
        # 注意 _closed 必须在重新初始化时复位（见 _initialize_locked）：
        # 该实例可以被复活重连，若标志一直为真，reranker 会对它永久失效。
        self._closed = True
        self._table = None
        self._db = None
        # documents 表也必须一起置空：它指向旧 lancedb.connect() 打开的表，
        # 而 LanceDB table 持有打开时的版本快照。只置空 _table/_db 会让
        # 复活的实例（_initialize_locked 支持 close 后重连）继续往旧连接上写，
        # upsert_document 对新连接不可见甚至直接失败。
        self._documents_table = None
        self._documents_cache = None
        if self._ef is not None:
            # Only release the ONNX session if this VectorStore owns a
            # private (non-shared) embedding function.  When using the
            # process-wide singleton (get_or_create_embedding_function),
            # the session may still be in use by graph_memory or another
            # VectorStore — releasing it would crash those callers.
            is_shared = self._ef in _EF_SINGLETONS.values()
            if not is_shared:
                try:
                    inner = getattr(self._ef, "model", None) or getattr(self._ef, "_model", None)
                    if inner is not None:
                        session = getattr(inner, "session", None) or getattr(inner, "_session", None)
                        if session is not None and hasattr(session, "release"):
                            try:
                                session.release()
                            except Exception:
                                pass
                except Exception:
                    pass
            self._ef = None
        if hasattr(self, "_reranker"):
            # FastEmbed reranker 是 ONNX 模型（无 torch/PyTorch 张量），del 后
            # 由 Python GC 回收 C++ 堆内存。必须持 _reranker_lock：与后台加载
            # 线程的写回（同样持锁）互斥，否则 close 交错会把已清空的实例
            # 「复活」持有模型权重。
            # 旧实现这里还对 reranker.model 调 .cpu() —— TextCrossEncoder 的
            # model 是 ONNX 封装，没有 cpu()，属死代码（异常还被吞掉）。
            with self._reranker_lock:
                self._reranker = None
                self._reranker_state = "idle"
        self._initialized = False
        self._table_checked = False
        # 表句柄已丢弃，重连后打开的是「另一张」表（可能被 clear()/迁移重建
        # 过）。不重置 FTS 标记的话，_ensure_fts_index() 会直接返回 True，
        # 于是 BM25 检索静默失效（新表上没有索引）。
        self._fts_ready = False
        self._fts_checked = False
        # close() 后可以重新 open：失败标记必须一并复位，否则新建的实例会
        # 永久跳过全文索引 / 向量索引。
        self._fts_failed = False
        self._vec_index_failed = False
        # 释放缓存占用的内存：嵌入缓存只清内存层（磁盘表保留，下次打开继续
        # 命中）；查询缓存整表清空。实例置 None 让下次使用时惰性重建。
        if self._embed_cache is not None:
            try:
                self._embed_cache.release()
            except Exception:
                pass
            self._embed_cache = None
        with self._query_cache_lock:
            self._query_cache.clear()
        logger.info("VectorStore: resources released")

    def reload(self) -> None:
        """Drop the cached table handle so the next operation re-opens it.

        LanceDB table objects hold a version snapshot at open time. When another
        VectorStore instance (e.g. SyncKnowledgeWorker's) writes new rows to the
        same table, this instance's cached table object won't see them —
        count_rows() and search() still return the old snapshot's data.

        Call this after a sync completes to ensure the agent's VectorStore sees
        the freshly written data on its next search.

        与 clear()/close() 一样先排空在途操作：``_table = None`` 与在途的
        search() 并发时，后者可能正持有旧句柄做查询，行为未定义。
        """
        self._drain_ops()
        try:
            self._reload_locked()
        finally:
            self._resume_ops()

    def _reload_locked(self) -> None:
        """``reload()`` 的实现，调用方必须已排空在途操作。"""
        self._table = None
        self._table_checked = False
        # documents 元数据表与其缓存同样持有打开时的快照：同步新增/更新了
        # 文档后，agent 侧的 rag_outline 必须丢弃旧句柄与旧缓存才能看到
        # 新 digest。
        with self._documents_lock:
            self._documents_table = None
            self._documents_cache = None
        # FTS 标志：reload 只丢弃**内存句柄快照**，磁盘上的索引与数据都没动。
        # 旧实现把 _fts_ready/_fts_checked 一并清 False → 下次检索走
        # _ensure_fts_index 的 replace=True 全库重建（秒级到分钟级），而索引
        # 其实早在磁盘上、本就可用。这里探测一次磁盘索引是否仍在：在就在
        # _fts_ready=True（检索直接用），不在才回落到重建路径。
        # _fts_failed 保留旧值：曾经建失败的实例，reload 也不该自愈（避免
        # 每次检索都重试一次必败的建索引）。
        self._fts_checked = False
        self._fts_ready = False
        try:
            tbl = self._ensure_table()
            if tbl is not None:
                indices = tbl.list_indices()
                names = set()
                for it in indices:
                    n = getattr(it, "name", None) or (it.get("name") if isinstance(it, dict) else None)
                    if n:
                        names.add(str(n))
                # 命中已知列名或任意 FTS 索引名（不同 lancedb 版本命名不同）。
                if _FTS_COLUMN in names or any("fts" in n.lower() for n in names):
                    self._fts_ready = True
                    self._fts_checked = True
                    logger.debug("VectorStore: reload 探测到磁盘 FTS 索引，跳过重建")
        except Exception as e:
            logger.debug("VectorStore: reload FTS 探测失败，回落到重建: %s", e)
        logger.debug("VectorStore: table handles dropped for reload")

    @_store_op
    def list_sources(self) -> List[str]:
        """Return unique source filenames in the store."""
        self._ensure_initialized()
        table = self._ensure_table()
        if table is None or table.count_rows() == 0:
            return []
        # 只投影 source 列：lancedb 0.25（pyproject 锁 <0.26）的
        # ``Table.to_arrow()`` 签名就是 ``(self)``，**不接受 columns 参数**，
        # 旧实现两次调用都抛 TypeError 后回退到 ``to_arrow().to_pylist()``
        # —— 把全部行 × 全部列（含 768 维向量）转成 Python 对象。实测 2 万
        # 切片 7.5s、内存峰值 GB 级，而它每轮对话都被 _system_prompt() 调一次。
        try:
            n = table.count_rows()
            rows = (
                table.search()
                .limit(max(n, 1))
                .select(["source"])
                .to_arrow()
                .to_pylist()
            )
            return sorted({r.get("source", "") for r in rows if r and r.get("source")})
        except Exception as e:
            logger.debug("VectorStore: list_sources 列投影不可用，回退 Arrow 去重: %s", e)
        # Fallback: Arrow 层去重（不转 Python 对象）；再不行才整表物化。
        try:
            import pyarrow.compute as pc
            unique_sources = pc.unique(table.to_arrow()["source"]).to_pylist()
            return sorted([s for s in unique_sources if s])
        except Exception as e:
            logger.debug("VectorStore: list_sources Arrow 去重失败，回退全表: %s", e)
        try:
            all_data = table.to_arrow().to_pylist()
            sources = sorted({r.get("source", "") for r in all_data if r and r.get("source")})
            return sources
        except Exception as e:
            logger.warning("VectorStore: list_sources failed: %s", e)
            return []

    # ------------------------------------------------------------------
    # documents metadata table (Meta-context + Targeted RAG)
    # ------------------------------------------------------------------

    def _ensure_documents_table(self):
        """Open or create the documents metadata table (thread-safe).

        用双重检查锁保护：ingest 的多 worker 并行调用 upsert_document 时，
        首次创建表会并发竞争——若不加锁，第二个 worker 会在 create_table 时报
        "Table already exists"。锁内再次检查后，创建或打开由唯一一个线程完成。

        注意：调用方（upsert_document / delete_document）通常已经持有
        ``_documents_lock``。锁现在是 RLock，所以这里再次 acquire 是安全的；
        但真正的首次建表路径过去是 **死锁**：upsert_document 持锁 →
        调用本函数 → 再次 acquire 同一个非可重入 Lock → 永久阻塞。第一次同步
        （documents 表尚不存在）会卡死整个 ingest，UI 一直停在「同步中」。
        """
        if self._documents_table is not None:
            return self._documents_table
        with self._documents_lock:
            return self._ensure_documents_table_locked()

    def _migrate_documents_schema(self) -> None:
        """旧 schema 迁移（#131）：补 md_path 列。

        早期版本的 documents 表没有 md_path 列，而新代码的 delete 过滤
        （``md_path != ...``）和 upsert 写入都引用它——不补列会报
        ``field 'md_path' does not exist in table schema``，每个文件的
        缩略版本（digest）写入都失败。add_columns 补空串默认值即可，
        老行的 md_path 为空串、下次重解析时自然被 upsert 覆盖。
        """
        try:
            col_names = [f.name for f in self._documents_table.schema]
            if "md_path" not in col_names:
                logger.info("documents 表缺 md_path 列，补列（schema 迁移）")
                self._documents_table.add_columns({"md_path": "''"})
        except Exception as e:
            logger.warning("documents 表 md_path 迁移失败: %s", e)

    def _ensure_documents_table_locked(self):
        """``_ensure_documents_table`` 的实现，调用方必须已持有 _documents_lock。"""
        if self._documents_table is not None:
            return self._documents_table
        self._ensure_initialized()
        if _DOCUMENTS_TABLE_NAME in self._db.table_names():
            self._documents_table = self._db.open_table(_DOCUMENTS_TABLE_NAME)
            self._migrate_documents_schema()
        else:
            # 首次创建：空表（含占位空记录，后续 upsert 时清理）。
            # 注意：不建 markdown 列——全文已落在 rag/documents/*.md 缓存里，
            # 表内再存一份是纯浪费（且会被 _documents_cache 全量载入内存）。
            self._documents_table = self._db.create_table(
                _DOCUMENTS_TABLE_NAME,
                data=[{
                    "doc_id": "",
                    "doc_name": "",
                    "digest": "",
                    "chapters": "",
                    "md_path": "",
                }],
            )
        return self._documents_table

    @_store_op
    def upsert_document(
        self,
        doc_name: str,
        digest: str,
        markdown: str = "",
        chapters: str = "",
        md_path: str = "",
    ) -> None:
        """Store or update a document's digest (缩略版本) + chapter list.

        ``doc_id`` is a stable md5 of ``md_path`` (falling back to ``doc_name``)
        so re-ingesting the same document overwrites the previous entry (upsert
        semantics).  Keying on the basename would collide for same-named files
        in different subdirectories.

        The full markdown is **not** stored in this table: it already lives on
        disk in ``rag/documents/*.md`` (the ingest cache), and no consumer
        reads it from here — only ``digest`` is used (by ``rag_outline``).
        Keeping it would duplicate the whole corpus a third time on disk and
        load it entirely into memory via ``_documents_cache``.  We persist
        ``md_path`` instead so a consumer can read it on demand.

        The delete+add pair is serialized under ``_documents_lock`` because
        ingest workers call this concurrently (one per file). LanceDB table
        writes are not thread-safe, and interleaving delete/add from multiple
        threads could corrupt rows or raise "Table already exists"-style races.
        """
        self._ensure_initialized()
        with self._documents_lock:
            # 已在锁内 → 用不重复加锁的版本，避免嵌套 acquire。
            table = self._ensure_documents_table_locked()
            # doc_id 用 md_path（每篇文档的缓存路径唯一）而不是 basename：
            # 知识库里不同子目录的同名文件（a/report.pdf 与 b/report.pdf）
            # basename 相同，旧实现它们的 doc_id 相同 → upsert 互相覆盖、
            # delete 误删另一文件的元数据，rag_outline 可能返回错误文档的目录。
            doc_id = _hash_source(md_path or doc_name)

            # Delete any previous entry (and the placeholder row), then add the new one.
            try:
                table.delete(f"doc_id = '{doc_id}'")
                table.delete("doc_id = ''")
                # 兼容旧数据：历史版本 doc_id = hash(basename)，同名的旧行
                # doc_id 不同、不会被上面删掉，会成为影子行（同名匹配时可能
                # 返回过期 digest）。按 doc_name + md_path 不匹配清掉它们。
                if md_path:
                    safe_name = doc_name.replace("'", "''")
                    safe_md = md_path.replace("'", "''")
                    table.delete(
                        f"doc_name = '{safe_name}' AND md_path != '{safe_md}'"
                    )
            except Exception:
                pass
            table.add([{
                "doc_id": doc_id,
                "doc_name": doc_name,
                "digest": digest,
                "chapters": chapters,
                "md_path": md_path,
            }])
            logger.info("  ├─ 文档元数据已写入: %s (digest %d 字符)", doc_name, len(digest))
            # 写入后失效缓存，下次读取时重新加载。
            self._documents_cache = None

    def _load_documents(self) -> List[Dict[str, Any]]:
        """Load (and cache) all non-placeholder document rows.

        Returns a list of dicts, filtered to drop the placeholder row
        (``doc_name`` empty).  Cached in ``_documents_cache``.

        Only the lightweight columns are read — the (now unused) ``markdown``
        column must never be pulled into the cache, otherwise the whole corpus
        is duplicated in memory for the process lifetime.
        """
        with self._documents_lock:
            if self._documents_cache is not None:
                return self._documents_cache
            table = self._ensure_documents_table_locked()
            if table is None:
                return []
            try:
                cols = ["doc_id", "doc_name", "digest", "chapters", "md_path"]
                try:
                    rows = table.to_arrow(columns=cols).to_pylist()
                except Exception:
                    # 旧表没有 md_path 列（lancedb 0.25 的 to_arrow 也不支持
                    # columns 参数）→ 用存储层列裁剪，绝不能全表物化：
                    # 旧 schema 里还有完整 markdown 列，全读 = 整份语料进内存。
                    # 按 schema 实际存在的列投影（markdown 永不读取）。
                    avail = [c for c in getattr(table.schema, "names", []) if c != "markdown"]
                    pick = [c for c in cols if c in avail] or avail
                    n = table.count_rows()
                    rows = (
                        table.search()
                        .limit(max(n, 1))
                        .select(pick)
                        .to_arrow()
                        .to_pylist()
                    )
            except Exception as e:
                logger.warning("读取文档元数据失败: %s", e)
                return []
            rows = [r for r in rows if r.get("doc_name")]
            for r in rows:
                r.pop("markdown", None)  # 兼容旧数据：绝不缓存 markdown
            self._documents_cache = rows
            return rows

    @_store_op
    def get_document_digest(self, doc_name: str) -> Optional[Dict[str, Any]]:
        """Return {doc_name, digest, markdown, chapters} for a document by name.

        Matches by exact basename or by substring (so the model can reference
        a book by a partial title).  Returns None if not found.
        """
        self._ensure_initialized()
        rows = self._load_documents()
        if not rows:
            return None

        # 1. Exact match (case-insensitive) on doc_name or basename.
        target = doc_name.strip().lower()
        for r in rows:
            name = (r.get("doc_name") or "").lower()
            if name == target or os.path.basename(name) == target:
                return {
                    "doc_name": r.get("doc_name", ""),
                    "digest": r.get("digest", ""),
                    "chapters": r.get("chapters", ""),
                    "md_path": r.get("md_path", ""),
                }
        # 2. Substring match (partial title).
        for r in rows:
            name = (r.get("doc_name") or "").lower()
            if target and (target in name or name in target):
                return {
                    "doc_name": r.get("doc_name", ""),
                    "digest": r.get("digest", ""),
                    "chapters": r.get("chapters", ""),
                    "md_path": r.get("md_path", ""),
                }
        return None

    @_store_op
    def list_documents(self) -> List[str]:
        """Return the list of stored document names (for the outline tool)."""
        self._ensure_initialized()
        rows = self._load_documents()
        return sorted({r.get("doc_name", "") for r in rows if r.get("doc_name")})

    @_store_op
    def all_document_rows(self) -> List[Dict[str, Any]]:
        """返回 documents 表全部行的**浅拷贝**（按列读取，不含 markdown）。

        供「按 md_path/doc_name 批量对账」的调用方一次性快照 —— 逐个调
        ``get_document_by_md_path`` 会让每次写入失效缓存后重新全表加载，
        大知识库下退化成 O(N) 次全表物化。浅拷贝避免调用方改到缓存。
        """
        self._ensure_initialized()
        return [dict(r) for r in self._load_documents()]

    @_store_op
    def delete_document(self, doc_name: str) -> None:
        """Remove a document's metadata entry.

        按**两种键**删：``doc_id``（= md5(doc_name)）与 ``doc_name`` 字面量。
        ``upsert_document`` 的 doc_id 在传入 ``md_path`` 时取 md5(md_path)、
        没传时取 md5(doc_name)——只按 doc_id 删会漏掉后一类（以及历史上按
        basename 建键的旧行），留下永远不会被清理的孤儿元数据。
        """
        self._ensure_initialized()
        with self._documents_lock:
            table = self._ensure_documents_table_locked()
            if table is None:
                return
            doc_id = _hash_source(doc_name or "")
            safe_name = (doc_name or "").replace("'", "''")
            try:
                table.delete(f"doc_id = '{doc_id}' OR doc_name = '{safe_name}'")
            except Exception as e:
                logger.warning("删除文档元数据失败: %s", e)
            self._documents_cache = None

    @_store_op
    def get_document_by_md_path(self, md_path: str) -> Optional[Dict[str, Any]]:
        """按 markdown 缓存路径精确查找文档元数据。

        缓存文件名经过 ``_safe_filename`` 清洗（空格、括号、中文标点都被丢
        掉），从文件名反推 doc_name 必然失真 —— 于是「Chapter 1.pdf」的缓存
        被认成「Chapter1.pdf」，每轮同步都被判为缺记录并写入一条重复行。
        ``md_path`` 是入库时原样记录的，用它匹配才可靠。
        """
        if not md_path:
            return None
        self._ensure_initialized()
        target = os.path.abspath(md_path)
        for r in self._load_documents():
            stored = str(r.get("md_path") or "")
            if stored and os.path.abspath(stored) == target:
                return {
                    "doc_name": r.get("doc_name", ""),
                    "digest": r.get("digest", ""),
                    "chapters": r.get("chapters", ""),
                    "md_path": stored,
                }
        return None

    @_store_op
    def delete_document_by_md_path(self, md_path: str) -> bool:
        """删除指定 markdown 缓存对应的元数据行。"""
        if not md_path:
            return False
        self._ensure_initialized()
        with self._documents_lock:
            table = self._ensure_documents_table_locked()
            if table is None:
                return False
            target = os.path.abspath(md_path)
            safe = target.replace("'", "''")
            try:
                table.delete(f"md_path = '{safe}'")
            except Exception as e:
                logger.warning("按 md_path 删除文档元数据失败: %s", e)
                return False
            self._documents_cache = None
            return True


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _hash_source(source: str) -> str:
    """Create a short stable hash for a source path."""
    import hashlib
    return hashlib.md5(source.encode()).hexdigest()[:12]


def _normalize(vec: List[float]) -> List[float]:
    """Normalize a vector to unit length for cosine similarity via L2 distance."""
    norm = math.sqrt(sum(x * x for x in vec))
    if norm == 0:
        return vec
    return [x / norm for x in vec]


def _is_matryoshka_model(name: str) -> bool:
    """是否为支持 Matryoshka 截断的模型（nomic-embed-text / jina-embeddings-v3）。"""
    n = (name or "").lower()
    return "nomic-embed-text" in n or "jina-embeddings" in n


def _matryoshka_dims_for(name: str, configured: int) -> int:
    """模型实际 Matryoshka 截断维度（由配置统一指定，``<= 0`` 不截断）。

    不再按模型名特判维度：nomic-embed-text 系列、jina-embeddings-v3 等支持
    Matryoshka 的模型都统一使用 ``config.rag_embedding_dims``（128/256/512），
    由调用方 ``_effective_matryoshka_dims`` 透传。
    """
    return configured


def _quantize_int8(vec: List[float]) -> List[int]:
    """把归一化后的 FP32 向量量化到 int8 对称网格 [-127, 127]。"""
    out: List[int] = []
    for x in vec:
        q = int(round(float(x) * _INT8_SCALE))
        if q > _INT8_MAX:
            q = _INT8_MAX
        elif q < -_INT8_MAX:
            q = -_INT8_MAX
        out.append(q)
    return out


def _bin_bytes_for_dim(dim: int) -> int:
    """二进制向量的字节数：每 8 维打包成 1 字节（128 维 → 16 字节）。

    维度非 8 的倍数时向上取整，``np.packbits`` 在尾部补零位——查询侧按同一
    规则补齐，补零位两侧恒为 0，XOR 后不产生汉明距离贡献。
    """
    d = int(dim)
    return (d + 7) // 8 if d > 0 else 0


def _binarize_quantized(vec: Any) -> List[int]:
    """量化向量 → 二值量化 + 位打包（Binary Quantization + Bit Packing）。

    sign 量化：分量 > 0 → 1，否则 → 0；``np.packbits`` 位打包后每 8 维压成
    1 字节（uint8）。返回 list[int]（0..255），入库存入 ``vector_bin`` 列。

    为什么从**量化后**向量派生而不是归一化浮点向量：``int8 = round(x·127)``
    与 x 同号（仅 |x| < 1/255 的近零分量可能取整到 0，边界差异对汉明距离的
    影响可忽略）。统一从量化向量派生可保证「新增行」与「旧表迁移行」（迁移
    时只有已存的量化向量可用）的二进制表示**完全一致**，两条写入路径同源。
    """
    arr = np.asarray(list(vec), dtype=np.float32)
    return np.packbits(arr > 0).tolist()


def _prepare_vector_for_index(
    vec: List[float], matryoshka: bool, dims: int,
) -> List[int]:
    """入库与查询**共用**的向量变换：Matryoshka 截断 → 重新归一化 → int8 量化。

    归一化必须在截断之后**重新做一次**：截断会改变向量模长，不重新归一化的话
    L2 距离就不再等价于余弦相似度，检索排序会被系统性带偏。
    ``dims <= 0`` 表示不截断（保留模型原始维度）；nomic 之外的模型恒不截断，
    但仍统一归一化后量化到 int8。
    """
    v = list(vec)
    target = int(dims or 0)
    if matryoshka and target > 0:
        if len(v) > target:
            v = v[:target]
        elif len(v) < target:
            logger.warning(
                "VectorStore: embedding 只有 %d 维（< Matryoshka 目标 %d 维），"
                "按原维度量化、不截断", len(v), target)
    v = _normalize(v)
    return _quantize_int8(v)


def _vector_table_schema(dim: int):
    """向量表 schema：vector 列以 float16 精确承载 int8 量化值（可被 LanceDB 检索）。

    ``vector_bin`` 为二值量化粗筛列：量化向量 sign 位打包后的 uint8 定长字节
    （每 8 维 1 字节），与 int8 向量同行存储（同一 id 即维护三者关系）。
    """
    import pyarrow as pa

    dim = int(dim)
    return pa.schema([
        pa.field("id", pa.string()),
        pa.field("text", pa.string()),
        pa.field("vector", pa.list_(pa.float16(), dim)),
        pa.field("source", pa.string()),
        pa.field("chunk_index", pa.int64()),
        pa.field(_FTS_COLUMN, pa.string()),
        pa.field(_BIN_COLUMN, pa.list_(pa.uint8(), _bin_bytes_for_dim(dim))),
        # 异步填充标志：defer 模式下文本先行入库（vector/vector_bin 全零占位、
        # embedded=False），后台回填线程算完向量后 delete+重写置 True。检索
        # 侧（向量通道/两段式粗筛）一律过滤 embedded=true，未填充行只参与
        # BM25/FTS 与文本类操作。
        pa.field("embedded", pa.bool_()),
    ])
