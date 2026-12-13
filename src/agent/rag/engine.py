"""RAG engine — orchestrates document ingestion, chunking, embedding, and retrieval."""
from __future__ import annotations

import hashlib
import json
import logging
from contextlib import contextmanager
import os
import queue
import shutil
import threading
import time
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, List, Optional, Tuple

from .parsers import extract_text, SUPPORTED_EXTENSIONS
from .cleaner import clean_text, clean_docling_markdown, normalize_markdown
from .chunker import (
    chunk_documents, estimate_tokens, configure_tokenizer, merge_adjacent_chunks,
)
from .document_outline import (
    build_digest,
    has_markdown_headings,
    plain_text_to_markdown,
)
from .vector_store import DEFAULT_RERANK_MODEL, VectorStore
from .decision_search import decision_search
from .simhash import SimHashIndex
from ..atomic_io import atomic_write_json

logger = logging.getLogger(__name__)


def _is_stale_digest(old_digest: str) -> bool:
    """判断 documents 表中已存的 digest 是否为旧格式、需要重刷。

    旧格式特征（任一即判定为 stale）：
      * 含「# 章节摘要」段 —— 历史版本会生成逐章摘要，已废弃；
      * 含「# 目录」但后面只有空白（目录为空）—— 说明标题提取失败。
    """
    if "# 章节摘要" in old_digest:
        return True
    # 目录为空的旧记录：`# 目录\n` 后紧跟空白，无任何标题行。
    if "# 目录" in old_digest:
        body = old_digest.split("# 目录", 1)[1].strip()
        if not body:
            return True
    return False

# Default number of worker threads for parallel ingestion. Tuned for typical
# local-disk + CPU-bound parsing workloads (PDF OCR, docx parsing, etc.).
# Embedding/vector-store writes stay serial because LanceDB's table lock is
# not thread-safe and the embedding model instance can't be shared across threads.
# 4 → 2（本地模式内存实测修订）：每个并行 worker 都持有完整解析结果（大
# PDF/电子书可达数百 MB），叠加进程内常驻的本地模型（主 LLM 2.2GB + 辅助
# 1.6GB + OCR 0.6GB + 嵌入 0.3GB），4 路并发在 16GB 机器上峰值逼近系统上限，
# 长同步触发 macOS 内存压力（系统级卡死/崩溃）。解析是子进程/CPU 密集型，
# 2 路已足够喂饱串行嵌入。
DEFAULT_PARALLEL_WORKERS = 2


def configure_mlx_memory_limits(cache_bytes: int = 2_000_000_000) -> None:
    """给 MLX 显式设 Metal 缓冲缓存上限（#131：同步 8→18GB 的根因）。

    MLX 0.32 在 macOS 上默认 ``cache_limit = recommendedMaxWorkingSetSize``
    （统一内存的 ~75%）——空闲后的 Metal buffer 不归还系统，而是留在池里
    一直涨到这个上限。16GB 机器上意味着缓存 alone 可到 ~12GB；再叠加
    docling converter（torch + 布局模型，~4.6GB）驻留，进程 phys_footprint
    冲到 19GB（实测 2026-10-20），系统开始疯狂 swap。

    只限缓存：``clear_cache`` 后的空闲缓冲超过 cache_bytes 就立即归还系统。
    活跃内存（模型权重 + 推理激活）不受影响，不设 memory_limit 以免干扰
    同进程的 aux LLM 长上下文推理。同步开始时调用一次即可。

    默认 2GB（而非 1GB）：在控制 idle 内存暴涨的前提下，给 embedding/LLM
    编译后的核更宽松的缓存，减少核被挤出后重复编译的开销（实测对重复
    embedding 吞吐有小幅正向作用）。上限可调：调大省重编译、调小省内存。
    """
    try:
        import mlx.core as mx
        # mlx 新 API：mx.set_cache_limit（旧 mx.metal.set_cache_limit 已标记
        # deprecated 并将在未来版本移除）。探测式调用，老版本回退旧路径。
        setter = getattr(mx, "set_cache_limit", None)
        if callable(setter):
            setter(cache_bytes)
        else:
            mx.metal.set_cache_limit(cache_bytes)
        logger.info("MLX cache limit set to %.1f GB", cache_bytes / 1e9)
    except Exception as e:
        logger.debug("MLX cache limit not set: %s", e)


def release_mlx_pool() -> None:
    """把 MLX 统一内存池的空闲缓冲与解析器产生的引用循环还给系统。

    MLX 的 buffer pool 只借不还：嵌入/OCR 的瞬时激活在池里留下碎片后 RSS
    只升不降；marker/docling 等解析器会制造引用循环，仅靠引用计数不释放。
    长知识库同步里两者叠加，RSS 单调爬升直到触发 macOS 内存压力（系统卡死
    /崩溃）。在消费线程每处理完一个文件调用一次（串行、有界队列节拍）。
    """
    try:
        import gc
        gc.collect()
    except Exception:
        pass
    try:
        import mlx.core as mx
        mx.clear_cache()
    except Exception:
        pass
    # torch 侧（docling / marker）的 MPS caching allocator 同理：权重摘引用后
    # 空闲块仍留在自己的池里，必须显式 empty_cache 才还给系统。仅在 torch 已经
    # 被解析器加载过时才碰它——为清理而 import torch 会白搭 1~2GB。
    try:
        import sys
        if "torch" in sys.modules:
            import torch
            if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
                torch.mps.empty_cache()
    except Exception:
        pass

# worker→主线程队列容量：限制 worker 最多超前产出多少文件的 chunks，
# 超过后 worker 阻塞（背压），避免大知识库时 chunks 在内存堆积。
_QUEUE_CAPACITY_FACTOR = 2  # = parallel_workers * 2

# 哨兵：worker 全部完成后投递到队列，主线程据此退出消费循环
_SENTINEL = object()

# 向量库写入批大小。LanceDB 每次 add 都会产生新 fragment，批太小会在大库上
# 留下海量碎片，检索退化为逐段扫描；批太大则单次失败要重做的量变多。
_WRITE_BATCH_SIZE = 200


def _md_meta_path(md_path: str) -> str:
    """Markdown 缓存的 sidecar 路径：保存「缓存文件名 → 原始文档名」映射。"""
    return md_path + ".meta.json"


def _write_md_meta(md_path: str, payload: Dict[str, Any]) -> None:
    """写 sidecar。失败只告警——它只是加速/纠错的辅助数据，不影响主流程。"""
    try:
        with open(_md_meta_path(md_path), "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False)
    except OSError as e:
        logger.warning("Markdown meta 写入失败: %s: %s", md_path, e)


def _read_md_meta(md_path: str) -> Optional[Dict[str, Any]]:
    """读 sidecar；不存在或损坏返回 None。"""
    try:
        with open(_md_meta_path(md_path), "r", encoding="utf-8") as f:
            data = json.load(f)
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


# ---------------------------------------------------------------------------
# ingest 互斥锁（跨实例，按 rag_dir 键控）
#
# UI 的 SyncKnowledgeWorker 与 agent 的 rag_ingest 工具各自持有**不同的**
# RAGEngine 实例，但 workspace 相同 → rag_dir 相同 → 底层是同一份 LanceDB
# 表与 manifest.json。实例级锁对这两条真实并发路径无效，因此锁提升到模块
# 级并按 rag_dir 索引：同一工作区的任何两条 ingest 都真正互斥。
# ---------------------------------------------------------------------------

_INGEST_LOCKS: Dict[str, threading.Lock] = {}
_INGEST_LOCKS_GUARD = threading.Lock()


def _ingest_lock_for(rag_dir: str) -> threading.Lock:
    with _INGEST_LOCKS_GUARD:
        lock = _INGEST_LOCKS.get(rag_dir)
        if lock is None:
            lock = threading.Lock()
            _INGEST_LOCKS[rag_dir] = lock
        return lock


# ---------------------------------------------------------------------------
# Manifest — tracks which documents have been processed so incremental syncs
# can skip unchanged files entirely (no chunk, no embed, no upsert).
# ---------------------------------------------------------------------------

def _manifest_path(rag_dir: str) -> str:
    """Path to the incremental-sync manifest inside the RAG directory."""
    return os.path.join(rag_dir, "manifest.json")


# 进程内的 manifest 串行化（跨进程由 _ManifestLock 的 flock 保证）。
#
# 必须是**不可重入**的 Lock，并且与 flock 的重入计数解耦：flock 绑定在 open
# file description 上，同一线程对同一文件再 open 一次拿到的 fd 与已有的
# LOCK_EX **互斥**（不区分同进程）。若这里用 RLock，嵌套进入就会让线程第二次
# flock 自己等自己 → 永久挂起。用普通 Lock 时嵌套会立刻在线程锁上暴露。
_MANIFEST_THREAD_LOCK = threading.Lock()
# 线程本地的重入深度：同一线程嵌套进入只加计数，不再重复 flock。
_MANIFEST_TLS = threading.local()


def _manifest_lock_path(rag_dir: str) -> str:
    """Path to the manifest lock file (cross-process advisory lock)."""
    return os.path.join(rag_dir, "manifest.lock")


def _load_manifest_unlocked(rag_dir: str) -> Dict[str, Dict[str, Any]]:
    """``_load_manifest`` 的实现（不加锁，供持锁路径内部调用）。"""
    path = _manifest_path(rag_dir)
    if not os.path.exists(path):
        logger.debug("RAG: manifest not found at %s (first sync)", path)
        return {}
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        if isinstance(data, dict) and isinstance(data.get("files"), dict):
            logger.debug("RAG: loaded manifest with %d entries from %s", len(data["files"]), path)
            return data["files"]
        logger.warning("RAG: manifest has unexpected format, ignoring")
        return {}
    except (OSError, json.JSONDecodeError) as e:
        logger.warning("RAG: failed to load manifest: %s", e)
        return {}


def _load_manifest(rag_dir: str) -> Dict[str, Dict[str, Any]]:
    """Load the document manifest (加锁读，避免读到写入一半的状态）。"""
    with _ManifestLock(rag_dir):
        return _load_manifest_unlocked(rag_dir)


class _ManifestLock:
    """manifest 的跨进程/跨实例互斥锁（fcntl.flock advisory lock）。

    同步可能由多个入口并发触发：UI 的「同步知识库」用一个 RAGEngine，agent
    侧的自动 ingest 用另一个，二者各持一份内存中的 manifest 快照。旧实现
    ``_save_manifest`` 是**全量覆盖写**——后写者会用自己那份旧快照抹掉前者
    刚写入的条目，于是「已同步」的文件被判定为「未同步」，下次全量重跑。

    Windows 上没有 fcntl：退化为「只加线程锁 + 直接写」（该平台不支持多进程
    同步场景，且不会比现状更差）。
    """

    _HAVE_FCNTL = True
    try:
        import fcntl  # noqa: F401
    except ImportError:  # pragma: no cover - Windows
        _HAVE_FCNTL = False

    def __init__(self, rag_dir: str):
        self._rag_dir = rag_dir
        self._fh = None
        self._thread_lock = _MANIFEST_THREAD_LOCK
        # 本次 __enter__ 是否真的拿到了 flock（嵌套时不重复加锁/解锁）。
        self._acquired = False

    def __enter__(self):
        depth = getattr(_MANIFEST_TLS, "depth", 0)
        if depth > 0:
            # 同一线程重入：只加深计数，不再 flock（否则会等自己）。
            _MANIFEST_TLS.depth = depth + 1
            return self
        self._thread_lock.acquire()
        _MANIFEST_TLS.depth = 1
        self._acquired = True
        if self._HAVE_FCNTL:
            try:
                import fcntl
                os.makedirs(self._rag_dir, exist_ok=True)
                self._fh = open(_manifest_lock_path(self._rag_dir), "a+")
                fcntl.flock(self._fh.fileno(), fcntl.LOCK_EX)
            except Exception as e:
                logger.debug("RAG: manifest 文件锁不可用 (%s)，退化为仅线程锁", e)
                if self._fh is not None:
                    try:
                        self._fh.close()
                    except Exception:
                        pass
                    self._fh = None
        return self

    def __exit__(self, *exc):
        depth = getattr(_MANIFEST_TLS, "depth", 0)
        if depth > 1:
            _MANIFEST_TLS.depth = depth - 1
            return False
        _MANIFEST_TLS.depth = 0
        if self._fh is not None:
            try:
                import fcntl
                fcntl.flock(self._fh.fileno(), fcntl.LOCK_UN)
            except Exception:
                pass
            try:
                self._fh.close()
            except Exception:
                pass
            self._fh = None
        if self._acquired:
            self._acquired = False
            self._thread_lock.release()
        return False


def _save_manifest(
    rag_dir: str,
    files: Dict[str, Dict[str, Any]],
    removed: Optional[set] = None,
) -> None:
    """Persist the manifest atomically (unique tmp + os.replace), **读改写合并**。

    不再全量覆盖：写入前重新读一次磁盘上的最新内容，把本次调用没碰过的条目
    保留下来。否则两个并发的同步（UI 一个、agent 一个）会互相抹掉对方的
    记录。

    ``removed`` 是**本次有意删除**的 source 集合：这些键即使在磁盘版本里
    存在也必须删掉（否则「别的实例刚写入的条目」和「我刚删掉的条目」无法
    区分，删除会被合并逻辑复活）。
    """
    os.makedirs(rag_dir, exist_ok=True)
    with _ManifestLock(rag_dir):
        merged = dict(_load_manifest_unlocked(rag_dir))
        for key in removed or ():
            merged.pop(key, None)
        merged.update(files)
        atomic_write_json(_manifest_path(rag_dir), {"files": merged})


def _file_signature(filepath: str) -> Optional[Dict[str, Any]]:
    """Compute the lightweight signature of a file (no content read).

    Used to decide whether a file needs reprocessing without parsing it.
    返回 None 表示 stat 失败（文件在扫描后被删 / 权限变化 / 网络挂载抖动）——
    调用方应跳过该文件并计入 errors，而不是让整轮同步中断。
    """
    try:
        st = os.stat(filepath)
    except OSError:
        return None
    return {"mtime": st.st_mtime, "size": st.st_size}


def _content_hash(text: str) -> str:
    """Stable hash of cleaned text content.

    Stored in the manifest so manual inspection is traceable.  Note this is
    the hash of the *parsed* text — too expensive to compute at scan time,
    so change detection uses :func:`_source_fingerprint` (raw bytes) instead.
    """
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


# 超过这个体积就改用「头+中+尾」取样指纹：全量哈希要读整个文件，
# 而指纹在「本来要跳过」的路径上逐文件调用 —— 10GB 知识库每次同步固定
# 10GB 读盘，机械盘/网络盘上直接把同步拖到几分钟。
_FULL_HASH_MAX_BYTES = 4 * 1024 * 1024
_SAMPLE_BYTES = 64 * 1024


def _source_fingerprint(path: str, size: Optional[int] = None) -> str:
    """Cheap fingerprint of the **raw file bytes** (not the parsed text).

    Only called when mtime+size already match, i.e. on the would-skip path.
    Reading the bytes is orders of magnitude cheaper than re-parsing and
    re-embedding, and it catches the `cp -p` / zip-extract / cloud-sync
    rollback cases where mtime and size are preserved but content differs.

    小文件（≤4MB）全量哈希；大文件取「头 + 中 + 尾」三段各 64KB。三段采样
    已覆盖绝大多数「内容被换掉」的情形（改写头部/中部/尾部/追加），同时把
    单文件读盘量从 size 降到固定 192KB。
    """
    try:
        if size is None:
            size = os.path.getsize(path)
        h = hashlib.sha256()
        h.update(str(size).encode())
        with open(path, "rb") as f:
            if size <= _FULL_HASH_MAX_BYTES:
                for chunk in iter(lambda: f.read(1 << 20), b""):
                    h.update(chunk)
            else:
                h.update(f.read(_SAMPLE_BYTES))
                mid = max(0, size // 2 - _SAMPLE_BYTES // 2)
                f.seek(mid)
                h.update(f.read(_SAMPLE_BYTES))
                f.seek(max(0, size - _SAMPLE_BYTES))
                h.update(f.read(_SAMPLE_BYTES))
        return h.hexdigest()[:16]
    except OSError:
        return ""


def _safe_text_value(value: Any) -> str:
    return "" if value is None else str(value)


def _escape_like(s: str) -> str:
    """Escape a value used inside a SQL ``LIKE`` literal (with ``ESCAPE '\\'``).

    1. SQL 字符串字面量：单引号翻倍，否则文件名含 ``'``（如 ``it's.pdf``）
       会拼出畸形 SQL / 注入。
    2. LIKE 通配符：``%`` ``_`` ``\\`` 前面加反斜杠。LanceDB 的 LIKE 默认
       不带 ESCAPE 子句，必须在使用处显式写 ``ESCAPE '\\'``，否则 ``\\%``
       不会被当作字面量，含 ``%``/``_`` 的文件名会匹配到所有文档。
    """
    s = s.replace("\\", "\\\\")
    for ch in ("%", "_"):
        s = s.replace(ch, "\\" + ch)
    return s.replace("'", "''")


# 统一 PDF/office 解析引擎（"docling" | "marker" | "ovis"）。经 set_pdf_engine
# 注入，默认 docling——与 rag_pdf_engine 配置项的默认值保持一致。
_pdf_engine = "docling"

# pandoc 优先的格式集合（与 ebook_parser.PANDOC_EXTENSIONS 一致，模块级导入
# 失败时的兜底副本——ebook_parser 导入本身无重依赖，直接复用）。
from .ebook_parser import PANDOC_EXTENSIONS as _PANDOC_FORMAT_EXTENSIONS  # noqa: E402
from .ebook_parser import EBOOK_EXTENSIONS as _EBOOK_FORMAT_EXTENSIONS  # noqa: E402

# 入库前的「碎片垃圾」门槛：抽取失败遗留的残渣、或本身就是图片/附件上的零散
# 信息，整篇清洗后正文不超过该字数（汉字计字符）基本无检索价值——直接丢弃
# 整个文件，不切片、不建 digest、不写向量。覆盖通用解析路径与电子书快速路径。
_MIN_DOC_CHARS_FOR_INGEST = 100


def set_pdf_engine(engine: str) -> None:
    """注入 rag_pdf_engine 配置（同 parsers.set_ocr_config 的模块级注入模式）。

    SyncKnowledgeWorker / agent 工具同进程运行，MainWindow 初始化时注入一次
    即对两条路径生效。非法值回退 "docling"（保守默认）。
    """
    global _pdf_engine
    _pdf_engine = engine if engine in ("docling", "marker", "ovis") else "docling"
    # 一次性提示（#133）：marker / ovis 是重依赖，不进 deps.py 的自动安装
    # 列表（auto_install 会装全部 optional，marker-pdf 拖 torch+1.4GB VLM）。
    # 用户手选却没装时回退链会静默落到 docling——这里显式告警。
    if _pdf_engine in ("marker", "ovis"):
        try:
            import importlib.util
            pkg = "marker" if _pdf_engine == "marker" else "mlx_vlm"
            pip_name = "marker-pdf" if _pdf_engine == "marker" else "mlx-vlm"
            if importlib.util.find_spec(pkg) is None:
                logger.warning(
                    "rag_pdf_engine=%s 但 %s 未安装，将回退 docling"
                    "（如需启用：pip install %s）",
                    _pdf_engine, pkg, pip_name,
                )
        except Exception:
            pass


def set_ovis_model_config(engine: str, name: str, path: str,
                          mmproj: str = "", tokenizer: str = "") -> None:
    """注入 OvisOCR2 模型配置（rag_ocr_engine/name/path/mmproj/tokenizer）到 ovis 解析器。"""
    try:
        from .ovis_ocr_parser import set_ovis_model_config as _set
        _set(engine, name, path, mmproj, tokenizer)
    except Exception:
        pass


# 回退链引擎的连续失败熔断（2026-10-23）：主引擎**系统性**失败（docling 版本
# 不兼容、权重损坏等）时，回退链会把下一棒引擎逐个拉起来试——marker ~3GB /
# ovis ~0.9GB 的权重常驻到同步结束，与 docling 的 4.6GB 叠加；且每次失败要
# 实跑数分钟。同一引擎连续失败 _ENGINE_FAIL_LIMIT 次即本轮同步内停用，并
# **显式释放其已加载的单例**（峰值从「全部叠加」降为「一次一个」）。
# 只对**异常**计数：返回 None 多为「格式不适用」（如 txt 对 docling），熔断
# 它会把本该由它解析的 PDF 悄悄降级到纯文本。
_ENGINE_FAIL_LIMIT = 3
_engine_fail_streak: Dict[str, int] = {}
_engine_fail_lock = threading.Lock()


def reset_engine_fail_streak() -> None:
    """复位回退链熔断计数（每轮 ingest 开始时调用）。"""
    global _engine_fail_streak
    with _engine_fail_lock:
        _engine_fail_streak = {}


def _note_engine_failure(engine: str) -> bool:
    """记录一次引擎失败；返回 True 表示该引擎已触发熔断。"""
    with _engine_fail_lock:
        n = _engine_fail_streak.get(engine, 0) + 1
        _engine_fail_streak[engine] = n
    return n >= _ENGINE_FAIL_LIMIT


def _release_engine_singleton(engine: str) -> None:
    """释放指定引擎的进程级单例（熔断时调用，回收其权重内存）。"""
    try:
        if engine == "marker":
            from .marker_parser import release_converter as _release
        elif engine == "ovis":
            from .ovis_ocr_parser import release_model as _release
        else:
            from .docling_parser import release_converter as _release
        _release()
    except Exception as e:
        logger.debug("RAG: release engine %s failed: %s", engine, e)


def _extract_with_docling(filepath: str) -> tuple:
    """Extract text, preferring the configured unified parser (Markdown output).

    Returns ``(text, is_markdown)`` where ``is_markdown`` is True when the
    text came from docling/marker and is already well-formed Markdown (so the
    caller can skip clean/normalize).  When the preferred engine is unavailable
    or unsuitable for the format, falls back to the other unified parser and
    then to the per-format parsers.

    引擎选择：``rag_pdf_engine`` 配置（经 :func:`set_pdf_engine` 注入）。
    默认 "docling"；"marker" 时 marker-pdf 优先；"ovis" 时 OvisOCR2 VLM
    优先（#133，PyMuPDF 取页/裁表 → VLM）。三者构成回退链，最后落到
    PyMuPDF 纯文本兜底。

    例外：html/docx/tex 等 pandoc 支持格式优先走 pandoc（输出更干净的
    Markdown 且速度快一个量级），pandoc 不可用才回落 docling/按格式解析器。
    """
    ext = os.path.splitext(filepath)[1].lower()
    if ext in _PANDOC_FORMAT_EXTENSIONS:
        from .ebook_parser import pandoc_to_markdown, clean_ebook_markdown
        md = pandoc_to_markdown(filepath)
        if md is not None:
            # pandoc gfm 会保留 raw HTML（pandoc 输出未清洗直接 return 是
            # 入库文本带 HTML 标签的另一条泄漏路径）；统一过 ebook 清洗。
            cleaned = clean_ebook_markdown(md)
            if cleaned:
                return cleaned, True
    # 回退链（#131/#133 用户定版）：主引擎（rag_pdf_engine 配置，默认 docling）
    # → 其余统一引擎（marker/docling）→ ovis（OvisOCR2 VLM，#133 起取代
    # PyMuPDF+RapidOCR 成为第三选项/兜底——输出带版面的 Markdown 而非纯文本）
    # → PyMuPDF 纯文本（最后手段）。ovis 不可用/失败则静默落到纯文本。
    order: List[str] = []
    for e in (_pdf_engine, "docling", "marker", "ovis"):
        if e and e not in order:
            order.append(e)
    for engine in order:
        if _engine_fail_streak.get(engine, 0) >= _ENGINE_FAIL_LIMIT:
            logger.debug("RAG: 引擎 %s 已熔断（连续失败 %d 次），本轮同步跳过",
                         engine, _ENGINE_FAIL_LIMIT)
            continue
        try:
            if engine == "marker":
                from .marker_parser import extract_markdown
            elif engine == "ovis":
                from .ovis_ocr_parser import extract_markdown
            else:
                from .docling_parser import extract_markdown
            markdown = extract_markdown(filepath)
            if markdown is not None:
                with _engine_fail_lock:
                    _engine_fail_streak[engine] = 0
                return markdown, True
        except Exception as e:
            # 不再静默吞掉：2026-10-22 docling 的 NameError（池化改造误删
            # 模块级 _converter_unavailable）就是被这里吞掉的，症状是「PDF
            # 全部静默降级 marker、docling 毫无报错」，极难定位。debug 级
            # 记录引擎名 + 异常类型 + 信息，日志窗口开 debug 即可见。
            logger.debug("RAG: 解析引擎 %s 失败（走下一棒）: %s: %s",
                         engine, type(e).__name__, e)
            if _note_engine_failure(engine):
                logger.warning(
                    "RAG: 解析引擎 %s 连续失败 %d 次，本轮同步内停用并释放其"
                    "模型（后续文件走下一棒；若这是误判请检查该引擎依赖）",
                    engine, _ENGINE_FAIL_LIMIT,
                )
                _release_engine_singleton(engine)
    return extract_text(filepath), False


def _shard_files_balanced(files: List[str], num_workers: int) -> List[List[str]]:
    """把文件列表分片给 worker：按大小降序 + 贪心最轻负载（LPT 调度）。

    旧实现按 ``ceil(n/workers)`` 连续切片：n=9、workers=4 时第 4 片为空
    （3×3=9 已分完），第 4 个 worker 领空启动即退；且慢文件（扫描书要
    逐页 OCR）按文件名顺序扎在同一片时，其余 worker 早早干完长时空转，
    同步尾延迟被拉长。

    现按文件大小降序，每次把文件分给当前累计字节数最小、并列时当前
    已分配文件数最少的 worker：最大的 ``num_workers`` 个文件必然分属
    不同的 worker，n ≥ workers 时空片不可能出现，慢书自动摊开。大小
    只是处理时长的近似（扫描书按页数 OCR、文本书直读），但显著优于
    随机顺序的连续切片。
    """
    if num_workers <= 1:
        return [list(files)]
    sized: List[List[int]] = []
    for f in files:
        try:
            sized.append([os.path.getsize(f), 0, 0])
        except OSError:
            # 扫描后文件消失（TOCTOU）：按 0 处理，worker 内再行隔离
            sized.append([0, 0, 0])
    # 大小降序（并列时按原序号稳定），随后贪心分配
    order = sorted(range(len(files)),
                   key=lambda i: (-sized[i][0], i))
    shards: List[List[str]] = [[] for _ in range(num_workers)]
    totals = [0] * num_workers
    counts = [0] * num_workers
    for i in order:
        # 负载键：累计字节 → 已分配文件数 → worker 序号（保证确定性）
        k = min(range(num_workers), key=lambda w: (totals[w], counts[w], w))
        shards[k].append(files[i])
        totals[k] += sized[i][0]
        counts[k] += 1
    return shards


def _clamp_chunk_size_to_model_window(chunk_size: int, embedding_model: str) -> int:
    """把切片预算夹紧到 embedding 模型的上下文窗口（-2 留给 [CLS]/[SEP]）。

    切片预算超过模型窗口时，切片会在嵌入阶段被静默截断（bge-small-zh 仅 512
    token）——这正是之前 GUI 同步路径用引擎默认 1000 时发生的。nomic 等 RoPE
    模型窗口达 8K，无需收紧。本地模型目录读 ``config.json`` 取真实上限；fastembed
    的 hub 模型名在本地无 config.json，回退 8192（RoPE 默认）。
    """
    if chunk_size <= 0:
        return chunk_size
    try:
        from ..local import registry
        path = registry.resolve_model_path("embedding", embedding_model)
        window = registry.resolve_model_max_length(path)  # 无本地 config.json → 8192
    except Exception:
        window = 8192
    if window and window > 2:
        return min(chunk_size, window - 2)
    return chunk_size


def _reading_model_signature(model_dir: str = "") -> str:
    """检索阅读模式 ColBERT 模型身份（目录 + 权重体积）。

    失败时返回固定串而不是抛异常：签名只用于 manifest 的「是否需要重索引」
    判定，模型暂时缺失也应让同步流程按原有路径给出可读错误。
    """
    try:
        from .colbert_runtime import model_signature
        return model_signature(model_dir)
    except Exception:
        return "unknown"


def effective_embedding_model(config) -> str:
    """实际生效的 embedding 模型标识（供切片窗口夹紧使用）。

    local 模式下真正加载的是 ``local_embedding_model``；``rag_embedding_model``
    可能只是 fastembed 的 hub id 或历史遗留值（例如 bge 的本地目录名）。拿它去
    解析窗口会把 800 token 的预算误夹到 bge 的 512 窗口（510）——表现为「明明把
    切片设成 800，日志里仍是 500/510」。故 local 模式优先用本地模型。
    """
    provider = str(getattr(config, "embedding_provider", "local") or "local").strip().lower()
    if provider == "local":
        local = getattr(config, "local_embedding_model", "") or ""
        if local:
            return local
    return getattr(config, "rag_embedding_model", "") or ""


class RAGEngine:
    """Local knowledge base engine.

    Ingests documents from a knowledge base directory, extracts text,
    cleans it, chunks it, embeds it, and stores vectors for retrieval.

    The per-document pipeline (parse → clean → write markdown → chunk) runs
    in a thread pool to parallelize CPU-bound parsing (esp. PDF OCR). Vector
    store writes remain serial for thread safety.
    """

    def __init__(
        self,
        workspace: str,
        knowledge_base: str = "",
        embedding_model: str = "",
        embedding_function: Any = None,
        chunk_size: int = 1000,
        chunk_overlap: int = 50,
        min_chunk_size: int = 100,
        overlap_percent: float = 0.05,
        semantic_threshold: float = 0.55,
        use_semantic: bool = True,
        rerank_model: str = DEFAULT_RERANK_MODEL,
        rerank_enabled: bool = True,
        parallel_workers: int = DEFAULT_PARALLEL_WORKERS,
        clamp_model: str = "",
        min_similarity: Optional[float] = None,
        kg_strategy: str = "naive",
        kg_extractor: str = "llm_raw",
        kg_max_entities: int = 20,
        kg_max_relations: int = 50,
        kg_max_description_chars: int = 100,
        kg_glean: bool = True,
        kg_raw_json: bool = False,
        kg_constrained: bool = True,
        kg_raw_constrained_json: bool = True,
        kg_raw_constrained_delim: bool = False,
        # ---- 检索阅读模式（ColBERT 旁路）----
        reading_mode: bool = False,
        reading_quant_bits: int = 4,
        reading_coarse_k: int = 50,
        reading_top_n: int = 3,
        reading_min_score: float = 0.61,
        reading_use_ann: bool = False,
        reading_model_dir: str = "",
        reading_chunk_max: int = 3000,
        reading_chunk_min: int = 2500,
        reading_semantic_threshold: float = 0.55,
        embed_background: bool = True,
        # ---- 决策判定模式（rag_mode="decision" 时生效）----
        rag_mode: str = "vector",
        # ---- Knowledge Wiki 模式（rag_mode="wiki" 时生效）----
        rag_wiki_dir: str = "",
        wiki_two_stage: bool = True,
        wiki_refine_delay_seconds: float = 2.0,
        wiki_refine_batch: int = 10,
        wiki_dream_enabled: bool = True,
        wiki_dream_interval_hours: float = 24.0,
        wiki_dream_sample_size: int = 5,
        wiki_dream_max_patches: int = 10,
        wiki_aux_llm_getter=None,
        wiki_main_llm_getter=None,
        rag_decision_model_backend: str = "mlx-vlm",
        rag_decision_model_path: str = "",
        rag_decision_coarse_k: int = 50,
        rag_decision_use_core_sentences: bool = True,
        rag_decision_core_top: int = 3,
        rag_decision_top_n: int = 5,
        # ---- 多知识分区（JSON 数组字符串，见 config.rag_partitions）----
        rag_partitions: str = "",
        # 多库联合检索使用判定模式（vector/fast 模式下生效，见
        # config.rag_multi_decision_mode）
        rag_multi_decision_mode: bool = False,
    ):
        self._workspace = workspace
        self._knowledge_base = knowledge_base
        self._rag_dir = os.path.join(workspace, "rag")
        self._markdown_dir = os.path.join(self._rag_dir, "documents")
        self._vector_dir = os.path.join(self._rag_dir, "vectors")
        # ---- 多知识分区 ----
        # 默认分区沿用 workspace/rag 旧布局（老数据零迁移）；其余分区各自
        # 独立于 workspace/rag/partitions/<slug>/（manifest/markdown/向量全隔离）。
        # self._rag_dir/_markdown_dir/_vector_dir/_knowledge_base 指向「当前活动
        # 分区」（ingest/dedup 循环时重绑，结束恢复默认），全部既有管线代码
        # 无需感知分区。
        self._partitions = self._parse_partitions(rag_partitions)
        # 多库联合检索判定模式开关（vector/fast 模式）：开 = 路由选库 +
        # 融合后决策模型判定取 top3；关 = 全库粗筛融合后按各模式原精排取 top3。
        self._multi_decision_mode = bool(rag_multi_decision_mode)
        self._default_rag_dir = self._rag_dir
        self._default_markdown_dir = self._markdown_dir
        self._default_vector_dir = self._vector_dir
        self._default_knowledge_base = self._knowledge_base
        self._active_partition: Optional[Dict[str, Any]] = None
        self._stores: Dict[str, VectorStore] = {}  # slug → 独立 VectorStore
        # SimHash 全局相似去重索引（ingest 期间指向活动分区的索引实例）
        self._simhash_index: Optional[SimHashIndex] = None
        self._embedding_model = embedding_model or "nomic-ai/nomic-embed-text-v1.5-Q"
        self._custom_ef = embedding_function  # for testing injection
        # 模型窗口硬上限：切片预算超过 embedding 模型上下文窗口时，切片会在嵌入
        # 阶段被静默截断（bge-small-zh 仅 512 token）。nomic 等 RoPE 模型窗口
        # 达 8K 不受限。与指纹机制联动——换模型后窗口随之变化。
        # 夹紧用「实际生效模型」：local 模式传 clamp_model（本地模型路径），
        # 避免用 rag_embedding_model 的遗留值（如 bge 目录名）把 800 夹成 510。
        self._chunk_size = _clamp_chunk_size_to_model_window(
            chunk_size, clamp_model or self._embedding_model)
        # 切片预算按**真实 token** 计：绑定生效 embedding 模型的 tokenizer.json。
        # fastembed hub 模型名 / 精简权重目录没有该文件时自动退回字符类别启发式
        # （不报错）。与窗口夹紧用同一个模型标识，避免两边看不同的模型。
        try:
            configure_tokenizer(clamp_model or self._embedding_model)
        except Exception:  # pragma: no cover - 绑定失败不应影响引擎可用性
            logger.warning("RAG: 绑定切片分词器失败，退回启发式估算", exc_info=True)
        self._chunk_overlap = chunk_overlap
        self._min_chunk_size = min_chunk_size
        self._overlap_percent = overlap_percent
        try:
            threshold = float(semantic_threshold)
        except (TypeError, ValueError):
            threshold = 0.55
        self._semantic_threshold = min(0.55, max(0.15, threshold))
        # 语义切片总开关：False 时 chunk_documents 直接走确定性递归分片，不加载
        # 任何嵌入模型（离线 / 追求确定性 / 不希望语义切片场景）。
        self._use_semantic = bool(use_semantic)
        # 异步填充开关（普通向量模式）：True 时同步只写切片文本占位行，嵌入
        # 由 VectorStore 后台线程回填；False 回退同步嵌入。
        self._embed_background = bool(embed_background)
        self._rerank_model = rerank_model
        # 重排序总开关。config.rag_rerank_enabled 此前从未被读取——用户在配置里
        # 关掉重排序或换模型都完全无效（README / 设计文档却宣称可用）。这里接线：
        # 关闭时 search 直接走向量+BM25 混合排序，不加载 ~2.3GB 的 reranker。
        self._rerank_enabled = bool(rerank_enabled)
        # 相似度阈值由 config 显式注入（不依赖 configure_local_models 的模块级
        # 全局；脚本/嵌入式/直接构造 Agent 的路径从没走过那个 UI 初始化）。
        # None 时由 VectorStore 退回自身的默认 0.5。
        try:
            self._min_similarity = (float(min_similarity)
                                    if min_similarity is not None else None)
        except (TypeError, ValueError):
            self._min_similarity = None
        self._parallel_workers = max(1, int(parallel_workers))
        self._store: Optional[VectorStore] = None
        self._store_lock = threading.Lock()  # 保护 _store 懒初始化的线程安全
        self._cancelled = threading.Event()  # 取消标志，cancel() 设置后各阶段检查退出
        # ingest 互斥：**跨实例**。UI 的 SyncKnowledgeWorker 与 agent 的
        # rag_ingest 工具各自 new 一个 RAGEngine（workspace 相同 → rag_dir
        # 相同 → 底层是同一份 LanceDB 表与 manifest 文件）。实例级锁对两条
        # 真实并发路径完全无效：两路 ingest 会同时写同一张表、同时
        # _save_manifest（temp+replace 后者覆盖），manifest 合并状态互相踩。
        # 改用模块级、按 rag_dir 键控的锁才能真正互斥。
        self._ingest_lock = _ingest_lock_for(self._rag_dir)
        # 知识图谱（rag/kg/）：检索策略（naive=无图谱的原始实现，spec 第八步）。
        # 非 naive 策略要求图谱已构建（「构建知识图谱」按钮），否则检索自动
        # 回退 naive 并告警。查询期的关键词抽取用辅助模型（set_aux_llm 注入；
        # 未注入时回退原始 query 向量，三路召回退化为单路）。
        self._kg_strategy = str(kg_strategy or "naive").lower()
        # 三元组抽取方案（llm_raw / llm_pydantic / gliner，与构建期共用配置）：
        # 决定查询期 extract_keywords 用辅助模型还是 GLiNER。
        self._kg_extractor_scheme = str(kg_extractor or "llm_raw").lower()
        # 单片抽取上限（配置项 rag_kg_max_*）：渲染 prompt 与入库兜底共用。
        self._kg_max_entities = max(1, int(kg_max_entities))
        self._kg_max_relations = max(0, int(kg_max_relations))
        self._kg_max_description_chars = max(1, int(kg_max_description_chars))
        # 补漏轮开关（首轮漏抽/截断时再抽一次，仅 LLM 方案生效）。
        self._kg_glean = bool(kg_glean)
        # llm_raw 方案的 JSON 输出开关（不涉及 llm_pydantic）。
        self._kg_raw_json = bool(kg_raw_json)
        self._kg_constrained = bool(kg_constrained)
        self._kg_raw_constrained_json = bool(kg_raw_constrained_json)
        self._kg_raw_constrained_delim = bool(kg_raw_constrained_delim)
        self._aux_llm: Any = None
        self._kg_retriever: Optional[Any] = None
        # 检索阅读模式：解析出 Markdown 后旁路原有切片/embedding/向量库/reranker，
        # 改用 doc_chunker + ColBERT 三表。是否生效由 rag_mode 决定（fast =
        # 极速检索模式，固定使用阅读模式）；reading_mode 形参保留给直接构造
        # 引擎的调用方，但与 rag_mode 不一致时以 rag_mode 为准，避免「选了
        # 向量检索却因为旧配置里的开关 true 而静默进入阅读模式」。
        self._reading_mode = False
        self._reading_quant_bits = int(reading_quant_bits)
        if self._reading_quant_bits not in (2, 4):
            self._reading_quant_bits = 4
        self._reading_coarse_k = int(reading_coarse_k)
        if self._reading_coarse_k not in (10, 20, 50, 100):
            self._reading_coarse_k = 50
        self._reading_top_n = int(reading_top_n)
        if self._reading_top_n not in (1, 3, 5):
            self._reading_top_n = 3
        # 相关度门限（MaxSim ÷ 查询 token 数）：0 = 不过滤。默认 0 让直接构造
        # 引擎的测试/旁路不改变行为，应用侧由配置显式传入。
        try:
            min_score = float(reading_min_score)
        except (TypeError, ValueError):
            min_score = 0.0
        self._reading_min_score = min(0.95, max(0.0, min_score))
        self._reading_use_ann = bool(reading_use_ann)
        self._reading_model_dir = (reading_model_dir or "").strip()
        self._reading_chunk_max = max(500, int(reading_chunk_max))
        self._reading_chunk_min = min(
            max(100, int(reading_chunk_min)), self._reading_chunk_max)
        try:
            threshold = float(reading_semantic_threshold)
        except (TypeError, ValueError):
            threshold = 0.55
        self._reading_semantic_threshold = min(0.55, max(0.15, threshold))
        self._reading_store: Optional[Any] = None
        self._reading_stores: Dict[str, Any] = {}
        self._reading_store_lock = threading.Lock()
        # 可注入的切片编码器（测试用；生产默认惰性取 model2vec）。
        self._reading_chunk_encoder: Any = None
        # 决策判定模式参数（rag_mode="decision" 时 search 走 BM25 粗筛 + 核心
        # 句 + 决策模型判定）。在此夹紧，防止手改 config 越界。
        self._rag_mode = str(rag_mode or "vector").strip().lower()
        if self._rag_mode not in ("vector", "fast", "decision", "wiki"):
            self._rag_mode = "vector"
        # Wiki 词条目录与模型 getter：辅助模型优先，主模型用隔离 KV 兜底。
        self._rag_wiki_dir = (str(rag_wiki_dir or "").strip()
                              or os.path.join(workspace, "wiki"))
        self._wiki_two_stage = bool(wiki_two_stage)
        self._wiki_refine_delay_seconds = float(
            wiki_refine_delay_seconds or 0)
        self._wiki_refine_batch = max(1, int(wiki_refine_batch or 10))
        self._wiki_dream_enabled = bool(wiki_dream_enabled)
        self._wiki_dream_interval_hours = float(wiki_dream_interval_hours or 0)
        self._wiki_dream_sample_size = int(wiki_dream_sample_size or 0)
        self._wiki_dream_max_patches = int(wiki_dream_max_patches or 0)
        # wiki 溯源/调度状态按分区隔离；键为 slug（默认分区用空串）。
        self._wiki_source_chunks_index: Dict[str, Dict[str, List[Dict[str, Any]]]] = {}
        self._wiki_refine_lock = threading.Lock()
        self._wiki_refine_threads: Dict[str, threading.Thread] = {}
        self._wiki_last_refresh: Dict[str, float] = {}
        self._wiki_aux_llm_getter = wiki_aux_llm_getter
        self._wiki_main_llm_getter = wiki_main_llm_getter
        # 阅读模式与检索模式强绑定：fast（极速检索）固定走 ColBERT 阅读模式；
        # vector/decision 即使旧配置里 rag_reading_mode_enabled=True 也不生效。
        self._reading_mode = bool(reading_mode) and self._rag_mode == "fast"
        if reading_mode and not self._reading_mode:
            logger.warning(
                "RAG: rag_reading_mode_enabled=True 但 rag_mode=%s，"
                "按所选检索模式关闭阅读模式（阅读模式仅随极速检索模式启用）",
                self._rag_mode)
        self._decision_backend = str(rag_decision_model_backend or "mlx-vlm")
        self._decision_model_path = (rag_decision_model_path or "").strip()
        self._decision_coarse_k = int(rag_decision_coarse_k)
        if self._decision_coarse_k not in (20, 50, 100):
            self._decision_coarse_k = 50
        self._decision_use_core = bool(rag_decision_use_core_sentences)
        self._decision_core_top = int(rag_decision_core_top)
        if self._decision_core_top not in (3, 5):
            self._decision_core_top = 3
        self._decision_top_n = int(rag_decision_top_n)
        if self._decision_top_n not in (3, 5, 10):
            self._decision_top_n = 5
        # 崩溃/停止恢复：defer 异步填充模式下库中若有未嵌入占位行（上次
        # 同步后应用退出/回填被停），启动引擎时自动续填。幂等：无 pending
        # 或线程已运行时不动作。
        if (not self._reading_mode and self._rag_mode != "wiki"
                and self._embed_background):
            try:
                self._get_store().start_backfill()
            except Exception as e:
                logger.debug("RAG: 后台向量填充恢复检查失败: %s", e)

    # ------------------------------------------------------------------
    # properties
    # ------------------------------------------------------------------

    @property
    def rag_dir(self) -> str:
        return self._rag_dir

    @property
    def markdown_dir(self) -> str:
        return self._markdown_dir

    @property
    def knowledge_base(self) -> str:
        return self._knowledge_base

    @knowledge_base.setter
    def knowledge_base(self, value: str) -> None:
        self._knowledge_base = value

    @property
    def reading_mode(self) -> bool:
        return self._reading_mode

    @property
    def rag_mode(self) -> str:
        """当前检索模式（vector / fast / decision / wiki）。"""
        return self._rag_mode

    def _pipeline_signature(self) -> str:
        """入库管线签名：模式/量化/切片参数/模型/预处理版本变化时强制重跑。

        决策判定模式的入库管线与 normal 完全一致（token 切片 + FTS 索引，
        不需要向量列），签名沿用 "normal"，不触发向量库重建。
        """
        if not self._reading_mode:
            return "normal"
        return (f"reading:p2:q{self._reading_quant_bits}:"
                f"{self._reading_chunk_min}-{self._reading_chunk_max}:"
                f"th{self._reading_semantic_threshold:.4f}:"
                f"m{_reading_model_signature(self._reading_model_dir)}")

    def _get_reading_store(self, force: bool = False,
                           partition: Optional[str] = None):
        """检索阅读模式的 ColBERT 三表 store（与 doc_search_tool 共享实例）。

        ``force=True`` 供模式切换迁移使用：普通模式下也要拿到 store 以
        清理旧数据（删除/迁移不清 ColBERT 会永久残留可检索的旧副本）。
        """
        if not self._reading_mode and not force:
            return None
        if partition:
            # 分区 fast 库独立存放：避免多库 ColBERT 切片混在一个 workspace 库。
            key = self._partition_slug(partition)
            with self._reading_store_lock:
                store = self._reading_stores.get(key)
                if store is None:
                    from .colbert_store import get_store_for_workspace
                    store = get_store_for_workspace(
                        self._workspace, model_dir=self._reading_model_dir,
                        state_dir=self._rag_dir_for(partition))
                    self._reading_stores[key] = store
                return store
        if self._reading_store is None:
            with self._reading_store_lock:
                if self._reading_store is None:
                    from .colbert_store import get_store_for_workspace
                    self._reading_store = get_store_for_workspace(
                        self._workspace, model_dir=self._reading_model_dir)
        return self._reading_store

    def _reading_chunks(self, text: str, source: str, title: str
                        ) -> List[Dict[str, Any]]:
        """用 doc_chunker 生成 2500~3000 字切片（章节优先、小节尽量不切，
        引擎侧已解析出 Markdown）。"""
        from .doc_chunker import chunk_document
        # 语义低谷用 model2vec 静态句向量（与普通 RAG 语义切片同一后端），
        # 不用 ColBERT：切片只需相对相似度，静态嵌入更快且不加载 587MB 模型。
        encoder = getattr(self, "_reading_chunk_encoder", None)
        if encoder is None:
            from .semantic_chunker import get_chunking_encoder
            encoder = get_chunking_encoder()
        chunks = chunk_document(
            text, title=title, encoder=encoder,
            max_chars=self._reading_chunk_max,
            min_chars=self._reading_chunk_min,
            overlap_ratio=0.05,
            semantic_threshold=self._reading_semantic_threshold)
        return [{"source": source, "chunk_index": i, "text": c.content}
                for i, c in enumerate(chunks) if c.content.strip()]

    def _reading_add_streaming(self, chunks: Iterator[Dict[str, Any]],
                               on_batch=None,
                               is_cancelled=None) -> int:
        """按文件分组把切片写入 ColBERT 三表（不经过 VectorStore embedding）。"""
        active = self._active_partition.get("name") if self._active_partition else None
        store = (self._get_reading_store(partition=active) if active
                 else self._get_reading_store())
        if store is None:
            raise RuntimeError("检索阅读模式 store 不可用")
        total_added = 0
        group: List[Dict[str, Any]] = []
        source = ""
        aborted = False

        def _flush() -> None:
            nonlocal total_added, group, source
            if not group:
                return
            started = time.monotonic()
            texts = [c.get("text") or "" for c in group]
            title = os.path.splitext(os.path.basename(source))[0] or "Untitled"
            n = store.add_chunks(
                title, source, texts,
                quant_bits=self._reading_quant_bits, overwrite=True)
            total_added += n
            if on_batch is not None:
                on_batch(n, total_added, {
                    "embed": time.monotonic() - started, "store": 0.0})
            group = []

        for chunk in chunks:
            if is_cancelled is not None and is_cancelled():
                # 取消时不能 flush 当前 group：它可能只是某文件的一部分，
                # 写完会让 manifest 误记「整文件已入库」，下次同步跳过缺失片。
                aborted = True
                break
            src = str(chunk.get("source") or "")
            if src and src != source:
                _flush()
                source = src
            group.append(chunk)
        if not aborted:
            _flush()
        return total_added

    def _migrate_stale_mode_data(self, filepath: str,
                                 prev_mode: Any = None) -> None:
        """模式切换迁移：文件改按当前模式重索引前，清掉旧模式 store 的旧数据。

        ``add_chunks`` / ``add_streaming`` 的 overwrite 只清**本库**；换模式
        重索引不清旧库会永久残留一份可检索的旧副本（向量+digest 元数据）。
        放在写入前执行：若同步中途取消，该文件签名仍失配、下次同步会再次
        重跑补齐，不会出现「两库都无数据」的永久丢失。
        """
        if prev_mode is None or bool(prev_mode) == bool(self._reading_mode):
            return
        try:
            if prev_mode:      # 旧条目 = 阅读模式 → 清 ColBERT 三表
                rs = self._get_reading_store(force=True)
                if rs is not None:
                    rs.delete(source=filepath)
                old_kind = "ColBERT"
            else:              # 旧条目 = 普通模式 → 清普通向量库
                self._get_store().delete_by_source(filepath)
                old_kind = "普通向量"
            logger.info("RAG: 模式切换迁移 %s: 已清理%s库旧数据",
                        os.path.basename(filepath), old_kind)
        except Exception as e:
            logger.warning("RAG: 模式切换迁移清理失败 %s: %s", filepath, e)

    # ------------------------------------------------------------------
    # 知识图谱（rag/kg/）
    # ------------------------------------------------------------------

    def set_aux_llm(self, client: Any) -> None:
        """注入辅助模型客户端（查询关键词抽取 / KG 构建）。

        agent 侧由 ToolRegistry 的 aux_llm_getter 接线；UI 侧由配置面板传入。
        """
        self._aux_llm = client
        if self._kg_retriever is not None:
            self._kg_retriever._extractor.set_client(client)

    def set_kg_strategy(self, strategy: str) -> None:
        """切换检索策略（naive/local/global/hybrid/mix）。"""
        self._kg_strategy = str(strategy or "naive").lower()

    def set_kg_extractor(self, scheme: str) -> None:
        """切换三元组抽取方案（llm_raw / llm_pydantic / gliner）。

        检索器已存在时重建其 extractor（方案切换即时生效）。
        """
        self._kg_extractor_scheme = str(scheme or "llm_raw").lower()
        if self._kg_retriever is not None:
            from .kg.extractor import create_extractor
            self._kg_retriever._extractor = create_extractor(
                self._kg_extractor_scheme, self._aux_llm,
                constrained=self._kg_constrained,
                raw_constrained_json=self._kg_raw_constrained_json,
                raw_constrained_delim=self._kg_raw_constrained_delim)

    def kg_ready(self) -> bool:
        """图谱是否已构建（entities 表非空且有向量）。"""
        try:
            from .kg.builder import kg_dir_for
            from .kg.storage import KGStore
            kg = KGStore(kg_dir_for(self._rag_dir))
            try:
                counts = kg.counts()
            finally:
                kg.close()
            return counts["entities"] > 0 and counts["vectors"] > 0
        except Exception as e:
            logger.debug("KG: 图谱可用性检查失败: %s", e)
            return False

    def _get_kg_retriever(self):
        if self._kg_retriever is None:
            from .kg.extractor import create_extractor
            from .kg.retriever import KGRetriever
            from .chunker import estimate_tokens
            extractor = create_extractor(
                self._kg_extractor_scheme, self._aux_llm,
                max_entities=self._kg_max_entities,
                max_relations=self._kg_max_relations,
                max_desc_chars=self._kg_max_description_chars,
                glean=self._kg_glean, raw_json=self._kg_raw_json,
                constrained=self._kg_constrained,
                raw_constrained_json=self._kg_raw_constrained_json,
                raw_constrained_delim=self._kg_raw_constrained_delim)
            self._kg_retriever = KGRetriever(
                self._rag_dir, self._get_store(), extractor,
                estimate_tokens=estimate_tokens,
                chunk_lookup=self._lookup_chunks_across_partitions)
        return self._kg_retriever

    def _lookup_chunks_across_partitions(self, ids: List[str]) -> List[Dict[str, Any]]:
        """按 chunk id 在全部启用分区中反查切片（图谱证据溯源用）。

        多分区图谱是统一构建的，证据 id 可能来自任一分区；单库时只有
        默认 store，行为与旧实现一致。
        """
        out: List[Dict[str, Any]] = []
        seen: set = set()
        for p in (self._enabled_partitions() or [None]):
            name = p["name"] if p else None
            try:
                store = self._get_store(name)
                rows = store.get_chunks_by_ids(ids) or []
            except Exception as e:
                logger.debug("KG: 分区 %r 反查切片失败: %s", name, e)
                continue
            for r in rows:
                rid = r.get("id") or ""
                if rid and rid in seen:
                    continue
                if rid:
                    seen.add(rid)
                out.append(r)
        return out

    def _kg_search(self, query: str, strategy: str,
                   top_k: int = 5,
                   source: Optional[str] = None) -> Optional[List[Dict[str, Any]]]:
        """知识图谱检索路径；图谱未构建或无召回时返回 None（回退基线检索）。

        对所有 RAG 模式生效：mix 策略的原文 chunk 直召回走 ``_base_search``，
        因此极速检索（二值两段式）、决策判定（BM25 粗筛 + 判定）与多分区
        联合检索的候选都会与图谱实体/关系融合；rerank 仅在向量检索模式且
        精排开启时使用交叉编码（极速/判定/多分区保持各自的原精排方案）。
        """
        try:
            retriever = self._get_kg_retriever()
            if not retriever.graph_ready():
                logger.warning("KG: 策略 %s 需要知识图谱（尚未构建），回退基线检索。"
                               "请在配置面板点击「构建知识图谱」", strategy)
                return None
            if not self._any_partition_has_data():
                logger.info("KG: 各分区均无切片，回退基线检索")
                return None
            store = self._get_store()

            def _chunk_recall(q: str, k: int) -> List[Dict[str, Any]]:
                # 融合各模式的候选：极速=二值两段式；判定=粗筛+判定；
                # 多分区=各库粗筛 RRF 融合；向量=混合检索 + reranker。
                return self._base_search(q, top_k=k, source=source)

            def _rerank(q: str, cands: List[Dict[str, Any]], top_k: int = 10):
                # retriever 以 rerank(q, cands, top_k=n) 关键字形式回调。
                # 仅向量模式且精排开启时跑交叉编码；其它模式保持各自排序，
                # 避免与「屏蔽 reranker」的极速/多库设计冲突。
                if self._rag_mode == "vector" and self._rerank_enabled:
                    return store.rerank(q, cands, top_k=top_k,
                                        min_similarity=self._min_similarity)
                return list(cands)[:top_k]

            results = retriever.search(query, strategy,
                                       chunk_recall=_chunk_recall,
                                       rerank=_rerank)
            # KG 策略的结果量由 token 预算控制（实体 6000 / 关系 8000 /
            # 总 30000，spec 第七步），不按 top_k 截断——top_k 是 naive 原文
            # 检索的最终条数语义。
            return results or None
        except Exception as e:
            logger.warning("KG: 图谱检索失败，回退基线检索: %s", e, exc_info=True)
            return None

    def _any_partition_has_data(self) -> bool:
        """任一启用分区（或单库）有切片——图谱检索/构建的可用性判据。"""
        for p in (self._enabled_partitions() or [None]):
            try:
                store = self._get_store(p["name"] if p else None)
                if store.count() > 0:
                    return True
            except Exception:
                continue
        return False

    # ------------------------------------------------------------------
    # 知识图谱 MCP 工具路径（rag_mcp_server 的 9 个 kg 工具薄封装调用）
    # ------------------------------------------------------------------

    def _kg_store_open(self):
        from .kg.builder import kg_dir_for
        from .kg.storage import KGStore
        return KGStore(kg_dir_for(self._rag_dir))

    def _kg_refresh_snapshot(self) -> None:
        """实体/关系变更后：增量向量化 → 重建内存图 → 落快照 → 失效检索器。"""
        from .kg.builder import snapshot_path_for, vectorize_pending_rows
        from .kg.embedding import KGEmbedder
        from .kg.graph import KnowledgeGraph
        kg = self._kg_store_open()
        try:
            store = self._get_store()
            if store.embedding_function is not None:
                n = vectorize_pending_rows(kg, KGEmbedder(store.embedding_function))
                if n:
                    logger.info("KG: MCP 变更后增量向量化 %d 条", n)
            graph = KnowledgeGraph()
            graph.rebuild_from_store(kg)
            graph.save_snapshot(snapshot_path_for(self._rag_dir))
        finally:
            kg.close()
        if self._kg_retriever is not None:
            self._kg_retriever.close()
            self._kg_retriever = None

    def _resolve_kg_entity(self, kg, entity: str) -> Optional[Dict[str, Any]]:
        """实体标识解析：id → 精确名 → 别名（MCP 用户可能传任意一种写法）。"""
        from .kg.storage import normalize_name
        ent = kg.get_entity(entity)
        if ent is not None:
            return ent
        ent = kg.get_entity_by_key(normalize_name(entity))
        if ent is not None:
            return ent
        from .kg.entity_resolver import canonical_forms
        for form in canonical_forms(entity):
            ent = kg.find_entity_by_alias(form)
            if ent is not None:
                return ent
            ent = kg.get_entity_by_key(form)
            if ent is not None:
                return ent
        return None

    def kg_ingest(self, doc_name: str = "",
                  rebuild: bool = False) -> Dict[str, Any]:
        """构建知识图谱（MCP ``ingest_knowledge``）。

        doc_name 非空时只抽取 source 路径包含该子串的文档切片（先清该文档
        旧证据再重抽，幂等）；为空则对知识库全部切片构建。rebuild=True 时
        先清空全部图谱数据再重建（切换抽取方案/旧数据污染后的自愈）。
        抽取方案沿用 ``rag_kg_extractor`` 配置；LLM 方案需要辅助模型已加载
        （set_aux_llm）。
        """
        from .kg.builder import KGBuilder
        from .kg.extractor import create_extractor
        store = self._get_store()
        # 多知识分区：各分区（含极速检索模式使用的库）的切片一并抽取，
        # 统一进同一张图谱（实体按名聚合即融合）。全部分区为空才报错。
        stores: List[tuple] = []
        for p in (self._enabled_partitions() or [None]):
            name = p["name"] if p else ""
            try:
                s = self._get_store(name or None)
                if s.count() > 0:
                    stores.append((name, s))
            except Exception as e:
                logger.warning("KG: 分区 %r 切片检查失败: %s", name, e)
        if not stores:
            raise RuntimeError("知识库为空：请先入库文档再构建知识图谱")
        if len(stores) > 1:
            logger.info("KG: 多分区统一抽取 %d 个库: %s", len(stores),
                        ", ".join(n or "默认" for n, _ in stores))
        extractor = create_extractor(
            self._kg_extractor_scheme, self._aux_llm,
            max_entities=self._kg_max_entities,
            max_relations=self._kg_max_relations,
            max_desc_chars=self._kg_max_description_chars,
            glean=self._kg_glean, raw_json=self._kg_raw_json,
            constrained=self._kg_constrained,
            raw_constrained_json=self._kg_raw_constrained_json,
            raw_constrained_delim=self._kg_raw_constrained_delim)
        if not extractor.available:
            raise RuntimeError(getattr(extractor, "unavailable_reason", "")
                               or "抽取器不可用")
        builder = KGBuilder(self._rag_dir, store, extractor, stores=stores)
        try:
            stats = builder.build(doc_filter=doc_name or None, rebuild=rebuild)
        finally:
            builder.close()
        self._kg_refresh_snapshot()
        return stats

    def kg_add_entity(self, name: str, etype: str = "UNKNOWN",
                      description: str = "") -> Dict[str, Any]:
        """手工加实体（MCP ``add_entity``）：经消歧器合并，重复写法不新增行。"""
        from .kg.entity_resolver import EntityResolver
        name = (name or "").strip()
        if not name:
            raise ValueError("实体名不能为空")
        kg = self._kg_store_open()
        try:
            resolver = EntityResolver(kg)
            canonical, created, _merged = resolver.merge_or_create(
                name, etype or "UNKNOWN", description or "", "mcp", source="mcp")
        finally:
            kg.close()
        self._kg_refresh_snapshot()
        return {"name": canonical, "created": created}

    def kg_add_relationship(self, source: str, target: str,
                            relation: str, description: str = "") -> Dict[str, Any]:
        """手工加关系（MCP ``add_relationship``）：端点实体缺失时自动建
        UNKNOWN 实体；同对关系重复调用会聚合进同一行（weight 累加）。"""
        source, target = (source or "").strip(), (target or "").strip()
        relation = (relation or "").strip()
        if not source or not target:
            raise ValueError("关系的两端实体名不能为空")
        if not relation:
            raise ValueError("关系类型（relation）不能为空")
        kg = self._kg_store_open()
        try:
            from .kg.entity_resolver import EntityResolver
            resolver = EntityResolver(kg)
            src_c, _, _ = resolver.merge_or_create(
                source, "UNKNOWN", "", "mcp", source="mcp")
            dst_c, _, _ = resolver.merge_or_create(
                target, "UNKNOWN", "", "mcp", source="mcp")
            rid, created = kg.upsert_relationship(
                src_c, dst_c, relation, description or "", "mcp", file_path="mcp")
        finally:
            kg.close()
        self._kg_refresh_snapshot()
        return {"id": rid, "source": src_c, "target": dst_c,
                "relation": relation, "created": created}

    def kg_get_entity(self, entity: str) -> Dict[str, Any]:
        """实体详情（MCP ``get_entity``）：属性 + 关联边 + 别名。"""
        kg = self._kg_store_open()
        try:
            ent = self._resolve_kg_entity(kg, entity)
            if ent is None:
                raise KeyError(f"实体不存在: {entity}")
            rels = kg.relationships_of_entity(ent["name_key"])
            for r in rels:
                r["direction"] = ("out" if r["src_entity"] == ent["name"]
                                  else "in" if r["dst_entity"] == ent["name"]
                                  else "self")
            ent = dict(ent)
            ent["relationships"] = rels
            ent["aliases"] = kg.aliases_of(ent["id"])
        finally:
            kg.close()
        return ent

    def kg_delete_entity(self, entity: str) -> Dict[str, Any]:
        """删除实体及其全部关联边（MCP ``delete_entity``），并重建快照。"""
        kg = self._kg_store_open()
        try:
            ent = self._resolve_kg_entity(kg, entity)
            if ent is None:
                raise KeyError(f"实体不存在: {entity}")
            stats = kg.delete_entity_cascade(ent["id"])
        finally:
            kg.close()
        self._kg_refresh_snapshot()
        return {"deleted": ent["name"], **stats}

    def kg_get_path(self, entity_a: str, entity_b: str,
                    algorithm: str = "bfs") -> Dict[str, Any]:
        """两实体间寻路（MCP ``get_path``）：bfs / dfs / dijkstra（weight 越大
        关系越强，dijkstra 距离取 1/weight 优先走强边）。"""
        algo = str(algorithm or "bfs").lower()
        if algo not in ("bfs", "dfs", "dijkstra"):
            raise ValueError(f"不支持的寻路算法: {algorithm}（可选 bfs/dfs/dijkstra）")
        from .kg.builder import load_or_rebuild_graph
        graph = load_or_rebuild_graph(self._rag_dir, self._get_store())
        if graph is None:
            raise RuntimeError("知识图谱尚未构建（先调用 ingest_knowledge）")
        kg = self._kg_store_open()
        try:
            a = self._resolve_kg_entity(kg, entity_a)
            b = self._resolve_kg_entity(kg, entity_b)
        finally:
            kg.close()
        if a is None:
            raise KeyError(f"实体不存在: {entity_a}")
        if b is None:
            raise KeyError(f"实体不存在: {entity_b}")
        result = graph.find_path(a["name_key"], b["name_key"], algo)
        if result is None:
            return {"found": False, "algorithm": algo,
                    "message": f"「{a['name']}」与「{b['name']}」之间无可达路径"}
        result["found"] = True
        return result

    def kg_get_neighbors(self, entity: str) -> Dict[str, Any]:
        """一跳邻居（MCP ``get_neighbors``）：邻边 + 相邻实体详情。"""
        from .kg.builder import load_or_rebuild_graph
        graph = load_or_rebuild_graph(self._rag_dir, self._get_store())
        if graph is None:
            raise RuntimeError("知识图谱尚未构建（先调用 ingest_knowledge）")
        kg = self._kg_store_open()
        try:
            ent = self._resolve_kg_entity(kg, entity)
        finally:
            kg.close()
        if ent is None:
            raise KeyError(f"实体不存在: {entity}")
        key = ent["name_key"]
        edges = graph.neighbor_edges(key)
        neighbors = []
        for e in edges:
            other = e["dst"] if e["src"] == key else e["src"]
            node = graph.get_node(other)
            neighbors.append({
                "name_key": other,
                "name": (node or {}).get("name", other),
                "type": (node or {}).get("type", "UNKNOWN"),
                "description": (node or {}).get("description", ""),
                "via": {"relation_type": e.get("relation_type", ""),
                        "keywords": e.get("keywords", ""),
                        "weight": e.get("weight", 1)},
            })
        return {"entity": ent["name"], "name_key": key, "degree": len(edges),
                "neighbors": neighbors}

    def kg_get_subgraph(self, root: str, depth: int = 1,
                        edge_types: Optional[List[str]] = None) -> Dict[str, Any]:
        """子图提取（MCP ``get_subgraph``）：root 出发 BFS depth 跳，可按
        edge_types（关系类型/关键词子串列表）过滤边。"""
        from .kg.builder import load_or_rebuild_graph
        graph = load_or_rebuild_graph(self._rag_dir, self._get_store())
        if graph is None:
            raise RuntimeError("知识图谱尚未构建（先调用 ingest_knowledge）")
        kg = self._kg_store_open()
        try:
            ent = self._resolve_kg_entity(kg, root)
        finally:
            kg.close()
        if ent is None:
            raise KeyError(f"实体不存在: {root}")
        result = graph.extract_subgraph(ent["name_key"], depth, edge_types)
        if result is None:  # pragma: no cover - 实体已确认存在
            raise KeyError(f"实体不在图中: {root}")
        return result

    def kg_semantic_consolidate(self, progress_callback=None,
                                cancel_event=None) -> Dict[str, Any]:
        """存量语义向量消歧（MCP/配置面板「实体消歧」按钮）。

        对库内现有实体按向量相似度做对齐与合并（不新增实体），合并后重建
        图快照。规则消歧（构建期）之外的深层语义对齐入口。
        """
        from .kg.entity_resolver import semantic_consolidate
        store = self._get_store()
        kg = self._kg_store_open()
        try:
            stats = semantic_consolidate(
                kg, store.embedding_function,
                progress_callback=progress_callback, cancel_event=cancel_event)
        finally:
            kg.close()
        self._kg_refresh_snapshot()
        return stats

    def kg_search_graph(self, query: str, mode: str = "hybrid") -> List[Dict[str, Any]]:
        """图谱语义检索（MCP ``search_graph``）：mode ∈ local/global/hybrid/mix。

        local：命中实体拉邻边与关联实体，适合问具体细节；global：命中关系
        反查两端实体与度数，适合跨文档宏观主题/总结；hybrid：实体+关系两路
        交织合并；mix：实体+关系+原文 chunk 全做（原始片段兜底）。
        """
        mode = str(mode or "hybrid").lower()
        valid = {"local", "global", "hybrid", "mix"}
        if mode not in valid:
            raise ValueError(f"不支持的检索模式: {mode}（可选 {'/'.join(sorted(valid))}）")
        retriever = self._get_kg_retriever()
        if not retriever.graph_ready():
            raise RuntimeError("知识图谱尚未构建（先调用 ingest_knowledge）")
        store = self._get_store()

        def _chunk_recall(q: str, k: int) -> List[Dict[str, Any]]:
            return store.search_with_rerank(
                q, top_k=k, min_similarity=self._min_similarity,
                use_reranker=self._rerank_enabled)

        def _rerank(q: str, cands, top_k: int = 10):
            # retriever 以 rerank(q, cands, top_k=n) 关键字形式回调。
            return store.rerank(q, cands, top_k=top_k,
                                min_similarity=self._min_similarity)

        results = retriever.search(query, mode,
                                   chunk_recall=_chunk_recall, rerank=_rerank)
        return results or []

    # ------------------------------------------------------------------
    # ingestion pipeline (流式：worker 并行解析+chunk，主线程增量 embed+store)
    # ------------------------------------------------------------------

    def cancel(self) -> None:
        """请求取消正在进行的 ingest。各阶段检查 _cancelled 后提前退出。"""
        logger.info("RAG: cancel requested")
        self._cancelled.set()

    def _reset_cancel(self) -> None:
        self._cancelled.clear()

    def _is_cancelled(self) -> bool:
        return self._cancelled.is_set()

    def _dedup_manifest_by_content(
        self, manifest: Dict[str, Dict[str, Any]]
    ) -> int:
        """按 content_hash 清理重复副本的向量（B 方案后半程，2026-10-22 定版）。

        覆盖两类存量问题：
        1. 去重功能上线**前**，不同目录的同一本书已各自入库（两套向量、
           documents 表两行）——检索时同段内容双倍召回；
        2. 预扫描阶段漏掉的（如同一同步里两个副本都未变、走了跳过路径，
           或历史 manifest 条目没有 source_hash 没进 seen 表）。

        每组同 content_hash 保留一个 owner（无 duplicate_of 且路径字典序
        最小，确定性选择），其余副本：删除向量 + documents 表记录（rel_path /
        basename / 完整路径三种 id 都删，兼容旧版），manifest 条目标记
        ``duplicate_of=owner``——下次同步直接走跳过路径，不重新解析。
        已标记过的副本幂等跳过。另外把 owner 缺失/解析失败（无 content_hash）
        的僵尸副本提升为正常条目，下轮同步重新入库。返回删除向量的副本数。
        """
        # 1) 僵尸副本提升：duplicate_of 指向的条目没了/没入库成功。
        # 判据是**向量是否还在**（chunk_count），而不是有没有 content_hash：
        # 第 2 步清理副本时会删掉向量但保留 content_hash，此时若只摘标记，
        # 下轮会因 mtime/size/指纹未变被判「未修改」跳过 —— 向量已删且不会
        # 重新入库，内容永久检索不到。
        promoted = []
        for _fp, entry in manifest.items():
            owner = entry.get("duplicate_of")
            if not owner:
                continue
            owner_entry = manifest.get(owner)
            if owner_entry is None or not owner_entry.get("content_hash"):
                if entry.get("chunk_count"):
                    entry.pop("duplicate_of", None)   # 向量还在 → 摘标记转正
                else:
                    promoted.append(_fp)      # 迭代后删（避免边遍历边删）
        for _fp in promoted:
            manifest.pop(_fp, None)
        # 2) 按 content_hash 分组清理。**包含已标记条目**——它可能还带着
        # 旧向量（force 模式下字典序在前的副本被重解析、另一个被标记时，
        # 或历史 manifest 里两个副本都入过库），不能只按「无标记」分组，
        # 否则这批旧向量永远清理不掉、检索继续双倍召回。
        groups: Dict[str, List[str]] = {}
        for fp, entry in manifest.items():
            ch = entry.get("content_hash")
            if ch:
                groups.setdefault(ch, []).append(fp)
        removed = 0
        store = None
        for _ch, paths in groups.items():
            if len(paths) < 2:
                continue
            # owner：优先无 duplicate_of 标记的，其次字典序最小（确定性）。
            unmarked = [p for p in paths if not manifest[p].get("duplicate_of")]
            owner = sorted(unmarked)[0] if unmarked else sorted(paths)[0]
            for dup_path in paths:
                if dup_path == owner:
                    continue
                entry = manifest[dup_path]
                if (entry.get("duplicate_of") == owner
                        and not entry.get("chunk_count")):
                    continue                  # 上轮已清理（幂等）
                if entry.get("chunk_count"):
                    # 有旧向量才动 store（从未入库的副本无向量可删）
                    if store is None:
                        store = self._get_store()
                    try:
                        store.delete_by_source(dup_path)
                        # documents 表同样清（三种 id 兼容，见 _cleanup_deleted_files）
                        store.delete_document(
                            os.path.relpath(dup_path, self._knowledge_base))
                        store.delete_document(os.path.basename(dup_path))
                        # 阅读模式的重复副本同样要从 ColBERT 三表移除。
                        # 无条件双删：普通模式下也可能有此前以阅读模式入库
                        # 的残留，不删会跨模式遗留可检索的旧副本。
                        rs = self._get_reading_store(force=True)
                        if rs is not None:
                            rs.delete(source=dup_path)
                    except Exception as e:
                        logger.warning("RAG: 清理副本向量失败 %s: %s", dup_path, e)
                        # 删除失败不要标记 duplicate_of/chunk_count=0，否则
                        # 下轮会误判「已清理」而留下普通/ColBERT 残留向量。
                        continue
                    # Markdown 缓存 + digest 行必须一起清：否则紧接着的 Step 7
                    # （ensure_digests_for_cached_documents）看到「有缓存、无
                    # 记录」会用旧缓存重新生成一条 digest → documents 表出现
                    # 「有目录、无向量」的孤儿行，rag_outline 持续列出一个
                    # 检索不到的文档（与 _cleanup_deleted_files 保持自洽）。
                    md_path = self._cache_md_path(dup_path)
                    try:
                        store.delete_document_by_md_path(md_path)
                    except Exception as e:
                        logger.debug("RAG: 清理副本 digest 失败 %s: %s", dup_path, e)
                    try:
                        if os.path.isfile(md_path):
                            os.remove(md_path)
                        sidecar = _md_meta_path(md_path)
                        if os.path.isfile(sidecar):
                            os.remove(sidecar)
                    except OSError as e:
                        logger.warning("RAG: 删除副本 Markdown 缓存失败 %s: %s",
                                       md_path, e)
                entry["duplicate_of"] = owner
                entry["chunk_count"] = 0       # 向量已删，计数归零（幂等依据）
                removed += 1
        if promoted or removed:
            logger.info(
                "RAG: 内容去重清理: %d 个副本向量已删, %d 个僵尸副本已处理",
                removed, len(promoted),
            )
        return removed

    def dedup_vectors(
        self,
        progress_callback: Optional[Callable[[int, int, str], None]] = None,
        partition: str = "",
    ) -> Dict[str, int]:
        """对启用分区清理重复向量（各分区库相互独立）。

        ``partition`` 非空时只处理该分区（名称或 slug，找不到返回 error）；
        为空则遍历所有启用分区。无分区配置时等价于原单库行为。返回原统计
        dict；多分区时各分区计数累加并附 per-partition 明细。"""
        partitions = self._enabled_partitions()
        if partition:
            slug = self._partition_slug_of(partition)
            partitions = [p for p in partitions
                          if self._partition_slug(p["name"]) == slug]
            if not partitions:
                return {"error": f"分区不存在或未启用: {partition}"}
        if not partitions:
            return self._dedup_vectors_one(progress_callback)
        total_removed, detail = 0, {}
        for p in partitions:
            self._set_active_partition(p)
            try:
                part_stats = self._dedup_vectors_one(progress_callback)
            finally:
                self._reset_active_partition()
            name = p.get("name") or ""
            detail[f"partition:{name}"] = part_stats
            # _dedup_vectors_one 返回 {"scanned","groups","removed"} dict，
            # 旧实现直接 `total_removed += removed` 会在多分区时 TypeError。
            total_removed += int(part_stats.get("removed", 0) or 0)
        detail["removed"] = total_removed
        return detail

    def _dedup_vectors_one(
        self,
        progress_callback: Optional[Callable[[int, int, str], None]] = None,
    ) -> Dict[str, int]:
        """排查并清理向量库内内容完全相同的重复向量（保留每组最早入库的一份）。

        「入库时间」以 markdown 缓存文件的 mtime 为代理——缓存写入时刻即
        解析入库时刻（ingest 处理后立即写盘）；无缓存的源（缓存被清/文档
        已删）记 0，按 (source, chunk_index) 字典序兜底，保证结果确定性。

        内容一字不差才算重复（归一化空白后哈希）；不同文档的相同样板文字
        （如纯「目录」页）同样只留一份——降低检索噪声。近似重复不处理。
        """
        # 缓存：同一 source 的数千个切片共用一个 stat（旧实现**每行一次**
        # os.path.getmtime，全表 N 行 N 次系统调用且完全重复）。
        _ts_cache: Dict[str, float] = {}

        def _order_key(rec: Dict[str, Any]) -> tuple:
            src = rec.get("source") or ""
            ts = _ts_cache.get(src)
            if ts is None:
                try:
                    rel = os.path.relpath(src, self._knowledge_base)
                    md_path = os.path.join(
                        self._markdown_dir, _safe_filename(rel) + ".md")
                    ts = os.path.getmtime(md_path)
                except OSError:
                    ts = 0.0
                _ts_cache[src] = ts
            return (ts, src, rec.get("chunk_index") or 0)

        store = self._get_store()
        # defer 异步填充进行中（pending 占位行）跳过去重：回填线程 delete+重写
        # 会复活去重已删除的行，等填充完成后的下次同步再做。
        try:
            if store.has_pending():
                logger.info("RAG: 后台向量填充进行中，本次跳过去重")
                return 0
        except Exception:
            pass
        return store.deduplicate_vectors(order_key=_order_key,
                                         progress_callback=progress_callback)

    def ingest(
        self,
        force: bool = False,
        progress_callback: Optional[Callable[[int, int, str], None]] = None,
        log_callback: Optional[Callable[[str], None]] = None,
        partition: str = "",
    ) -> Dict[str, Any]:
        """Ingest entry point — mutually exclusive (see ``_ingest_lock``).

        多知识分区：无 ``partition`` 参数时按顺序同步**所有启用分区**（每分区
        独立 manifest/markdown/向量库）；传分区名（或 slug）只同步该分区。
        返回统计 dict（多分区时附 ``partitions`` 明细），或 ``{"error": ...}``
        表示本次请求被拒绝（已有同步在跑）。
        """
        if not self._ingest_lock.acquire(blocking=False):
            # 不阻塞等待：UI 同步与 agent 的 rag_ingest 是两条独立线程，排队
            # 等一次完整同步（可能几分钟）只会让调用方看起来卡死。
            logger.info("RAG ingest: another sync is already running; ignoring request")
            return {"error": "另一次同步正在进行，已忽略本次请求"}
        try:
            partitions = self._enabled_partitions()
            if partition:
                slug = self._partition_slug_of(partition)
                partitions = [p for p in partitions
                              if self._partition_slug(p["name"]) == slug]
                if not partitions:
                    return {"error": f"分区不存在或未启用: {partition}"}
            if not partitions:
                return self._ingest_locked(force, progress_callback, log_callback)
            # 多分区：逐分区切换活动目录后复用同一套管线；单分区时也走此
            # 循环（只有 1 个元素），行为与旧单库路径一致。
            aggregate: Dict[str, Any] = {}
            details: Dict[str, Any] = {}
            for p in partitions:
                name = p.get("name") or ""
                self._set_active_partition(p)
                try:
                    if log_callback is not None:
                        log_callback(f"[{name}] 开始同步分区（源: {p.get('path')}）")
                    stat = self._ingest_locked(force, progress_callback,
                                               log_callback)
                finally:
                    self._reset_active_partition()
                details[name] = stat
                if stat.get("error"):
                    aggregate.setdefault("errors", []).append({name: stat["error"]})
                    continue
                for k, v in stat.items():
                    if isinstance(v, (int, float)):
                        aggregate[k] = aggregate.get(k, 0) + v
            aggregate["partitions"] = details
            return aggregate
        finally:
            # 切片已变化：下次 wiki 构建必须重取溯源索引，并立即允许重建 wiki。
            self._wiki_source_chunks_index.clear()
            self._wiki_last_refresh.clear()
            # 无论正常结束/取消/异常/提前 return 都要释放解析单例：agent 的
            # rag_ingest 工具路径不会调 close()（引擎长期持有），不释放会让
            # docling 池 + OCR + ovis 常驻到会话结束（数 GB）。
            try:
                self.release_parsers()
            except Exception as e:
                logger.debug("RAG: release_parsers error: %s", e)
            self._ingest_lock.release()

    def _ingest_locked(
        self,
        force: bool = False,
        progress_callback: Optional[Callable[[int, int, str], None]] = None,
        log_callback: Optional[Callable[[str], None]] = None,
    ) -> Dict[str, Any]:
        """Run the ingestion pipeline on the knowledge base directory.

        增量同步：通过 manifest.json 记录每个已处理文档的签名（mtime+size）。
        - 未修改文件：完全跳过（不 parse、不 chunk、不 embed、不 upsert）
        - 新增/修改文件：完整处理（parse → clean → chunk → embed → upsert）
        - 已删除文件：清理对应向量和 manifest 条目（无论 force 与否）
        - 中途取消：已完整入库的文件记入 manifest（下次跳过，不重做解析/
          清洗/切片/嵌入）；进行中或只入库一半的文件不记录，下次同步从断点
          续传（幂等 upsert，不留「记录完成却只入库一半」的永久缺失）

        流式架构：worker 池并行解析+chunk，主线程通过有界队列消费并增量写入
        vector store。内存占用 = O(parallel_workers * 单文件 chunks) + O(batch_size)，
        不再随知识库总规模线性增长。

        Args:
            force: 强制重新处理所有文件（忽略 manifest，仍走 upsert，不清库）
            progress_callback: 回调 (done, total, current_file) -> None

        Returns:
            统计 dict
        """
        self._reset_cancel()
        # 辅助函数：写入日志。当提供 log_callback（UI 同步场景）时，只走
        # callback——否则会与临时 logging handler 捕获的 logger.info 重复，
        # 导致同一条消息在 UI 日志面板出现两遍。无 callback 时（命令行/测试
        # 直接调用 ingest）走 logger.info 输出到终端。
        def _log(msg: str, *args) -> None:
            if args:
                msg = msg % args
            if log_callback is not None:
                # 回调是调用方（UI / 测试）的代码，可能抛异常。_progress 系列
                # 调用都包了 try/except，唯独这里没有 —— 一旦抛出，异常会穿出
                # ingest()，finally 里的 _abort.set() 就不执行，4 个 worker
                # 会永久阻塞在 q.put(timeout=2.0) 上，连同各自的切片内存一起
                # 泄漏。日志失败绝不该拖垮整条同步。
                try:
                    log_callback(msg)
                except Exception as e:  # pragma: no cover - 防御
                    logger.warning("RAG log_callback error: %s", e)
                return
            logger.info(msg)

        if not self._knowledge_base or not os.path.isdir(self._knowledge_base):
            logger.warning("RAG ingest: knowledge base dir not found: %s", self._knowledge_base)
            return {"error": f"Knowledge base directory not found: {self._knowledge_base}"}

        # 内存护栏前置到引擎层（覆盖**所有**调用方）：UI 同步路径在 worker 里
        # 调过，但 agent 的 rag_ingest 工具路径不会——那时主/辅 LLM（~4GB）+
        # KV 缓存常驻，MLX 缓存默认上限是统一内存的 ~75%（16GB 机器 ~12GB），
        # 再叠加 docling 4.6GB 直接爆。只设上限**不清缓存**：清缓存会把 agent
        # 预热好的系统提示 KV 一并 evict（UI 路径已卸载模型，清而无害）。
        configure_mlx_memory_limits()
        # 回退链熔断计数随每轮同步复位（见 _extract_with_docling）。
        reset_engine_fail_streak()

        t_start = time.monotonic()
        os.makedirs(self._rag_dir, exist_ok=True)
        os.makedirs(self._markdown_dir, exist_ok=True)

        # SimHash 全局相似去重索引（按分区持久化：<rag_dir>/simhash_index.json）。
        # worker 在「转 Markdown 后、切片入库前」调用 check_and_insert（线程安全）；
        # 删除清理用它移除已删文件的指纹。simhash_dups 收集本轮判重的文件，
        # Step 6 统一按 duplicate_of 语义记入 manifest。
        simhash_index = SimHashIndex.load(
            os.path.join(self._rag_dir, "simhash_index.json"),
            md_dir=self._markdown_dir)
        self._simhash_index = simhash_index
        simhash_dups: List[Tuple[str, str, int]] = []  # (filepath, owner, dist)

        stats: Dict[str, Any] = {
            "knowledge_base": self._knowledge_base,
            "files_found": 0,
            "files_extracted": 0,
            "files_skipped": 0,
            "files_deleted": 0,
            "files_duplicated": 0,
            "total_chars": 0,
            "chunks": 0,
            "errors": [],
            "cancelled": False,
        }
        stats_lock = threading.Lock()

        # Step 1: 扫描知识库目录
        _log("━━━ Step 1/6: 扫描知识库目录 ━━━")
        _log("  正在扫描: %s", self._knowledge_base)
        root = Path(self._knowledge_base)
        all_files: List[str] = []
        ext_counts: Dict[str, int] = {}
        for fp in root.rglob("*"):
            if (fp.is_file()
                    and fp.suffix.lower() in SUPPORTED_EXTENSIONS
                    and not fp.name.startswith(".")):
                all_files.append(str(fp))
                ext = fp.suffix.lower()
                ext_counts[ext] = ext_counts.get(ext, 0) + 1
        total_files = len(all_files)
        stats["files_found"] = total_files
        # 排序让全管线确定性：内容去重的 owner（首个副本）、worker 分片、
        # 日志顺序都不再随文件系统 inode 顺序波动。
        all_files.sort()
        # 指纹索引修剪：已不在知识库的文件（被删除/移走）的指纹条目必须在
        # worker 判重**之前**移除——判重发生在 Step 5 删除清理之前，若不修剪，
        # 与已删文件近重复的内容会被判为「已删文件的副本」而永不入库。
        if len(simhash_index) > 0:
            _current_paths = set(all_files)
            for _doc in list(simhash_index.docs):
                _dp = str(_doc.get("path") or "")
                if _dp and _dp not in _current_paths:
                    simhash_index.remove_path(_dp)
        ext_summary = ", ".join(f"{ext}({cnt})" for ext, cnt in sorted(ext_counts.items()))
        _log("  扫描完成: 共发现 %d 个文件 [%s]", total_files, ext_summary if ext_summary else "无")
        if progress_callback is not None:
            try:
                progress_callback(-1, 0, f"扫描完成: {total_files} 个文件")
            except Exception:
                pass
        if total_files == 0:
            # Even with no files, clean up manifest entries for deleted sources
            # and save the (now empty) manifest so the deletion persists.
            new_manifest = _load_manifest(self._rag_dir)
            removed = self._cleanup_deleted_files(all_files, stats, stats_lock,
                                                  old_manifest=dict(new_manifest),
                                                  new_manifest=new_manifest)
            try:
                self._dedup_manifest_by_content(new_manifest)
            except Exception as e:
                logger.warning("RAG: content dedup failed: %s", e)
            try:
                _save_manifest(self._rag_dir, new_manifest, removed=removed)
            except OSError as e:
                logger.warning("RAG: failed to save manifest: %s", e)
            # 删除清理可能移除了指纹条目：索引有变化就落盘
            if simhash_index.dirty:
                simhash_index.save()
            return stats
        if self._is_cancelled():
            stats["cancelled"] = True
            return stats

        # Step 2: load manifest and partition
        _log("━━━ Step 2/6: 增量对比（Manifest） ━━━")
        manifest = _load_manifest(self._rag_dir)
        if manifest:
            _log("  已加载同步记录: %d 个文件有历史记录", len(manifest))
        else:
            _log("  无历史同步记录，将全量处理")
        new_manifest: Dict[str, Dict[str, Any]] = {}
        files_to_process: List[str] = []  # new/modified files needing full pipeline
        skipped_detail: List[str] = []
        new_detail: List[str] = []
        dup_detail: List[str] = []
        # 内容去重（B 方案，2026-10-22 用户定版）：采样指纹 → owner 路径。
        # 同一本书放在不同子目录/改名，只解析入库 owner，其余记 duplicate_of
        # 跳过——省一遍解析+切片+嵌入，也避免同段内容在检索里双倍召回。
        seen_fp: Dict[str, str] = {}
        # 预扫描已算出的采样指纹，消费端直接复用（大文件每次 192KB 读盘，
        # 同一文件算两遍纯属浪费）。
        fp_by_path: Dict[str, str] = {}
        # 模式切换迁移：待处理文件中「上次以另一种模式入库」的清单
        # （filepath → 旧条目的 reading_mode）。worker 重索引该文件前
        # 据此清掉旧模式 store 里的向量+元数据（见 _migrate_stale_mode_data）。
        _mode_switch_prev: Dict[str, bool] = {}
        # 预播种：**已入库**文件的指纹先进 seen 表。新副本（新建文件夹拷贝
        # 进来的）遇到它们时把 owner 让给「已在库」的文件——复用现成向量，
        # 而不是按路径排序把新副本当成 owner 白解析一遍（2026-10-22 用户
        # 实测：拷贝进新文件夹的文件仍被重新解析，根因即遍历顺序不确定）。
        # 只播种磁盘仍存在、且**自己有向量**的条目：
        # - 已删除文件的指纹不能让新副本让位；
        # - 被标记为副本（duplicate_of）的条目向量已被清理，让它当 owner 会
        #   使同内容的新文件被判成它的副本 → 永不解析、永不入库（内容丢失）。
        for _p, _e in manifest.items():
            _h = _e.get("source_hash")
            if (_h and not _e.get("duplicate_of")
                    and _e.get("chunk_count") and os.path.exists(_p)):
                seen_fp.setdefault(_h, _p)
        for filepath in all_files:
            sig = _file_signature(filepath)
            if sig is None:
                # 扫描后文件消失/不可读：跳过并记账，别让整轮同步中断
                # （旧实现裸 os.stat，一个文件就让 manifest 不写、清理不跑）。
                msg = f"  ⚠ 跳过(无法读取): {os.path.basename(filepath)}"
                _log(msg)
                with stats_lock:
                    stats["errors"].append(msg)
                continue
            prev = manifest.get(filepath)
            # 僵尸副本提升：记录里的主文件已不在（删除/移走）。分两种：
            # - 曾真实入库（有 content_hash，向量还在）：只摘 duplicate_of，
            #   条目保留走「未修改」跳过，内容继续可检索；
            # - 从没入过库（预扫描标记的副本，content_hash 为空）：必须整条
            #   丢掉历史记录让它重新走完整管线——只摘标记的话，mtime/size/
            #   指纹未变，下面就被当「未修改」跳过，内容永远回不到知识库。
            dup_owner = (prev or {}).get("duplicate_of")
            if dup_owner and not os.path.exists(dup_owner):
                # 判据必须是 **向量是否还在**（chunk_count），而不是有没有
                # content_hash：去重清理会把副本的向量删掉但保留 content_hash，
                # 这时只摘标记 → 下面按 mtime/size/指纹判「未修改」跳过，
                # 而向量早已被删且没有路径会重新入库 → 内容永久检索不到。
                if (prev or {}).get("chunk_count"):
                    prev = dict(prev)
                    prev.pop("duplicate_of", None)
                    manifest[filepath] = prev
                else:
                    manifest.pop(filepath, None)
                    prev = None
            prev_hash = (prev or {}).get("source_hash")
            # mtime+size 未变时还要再看一眼内容指纹：只看 mtime+size 会
            # **永久**漏同步 —— `cp -p` / `rsync -t` / 解压保留 mtime /
            # git checkout / 云盘回滚都会造成「内容换了但 mtime+size 不变」；
            # HFS+/SMB 挂载的 mtime 粒度只有 1~2 秒，同一秒内改一个字也识别
            # 不出来。指纹只在「本来要跳过」时才读盘算，正常路径零额外开销。
            # 旧记录没有 source_hash 时按旧逻辑判定（不影响已同步的库）。
            # 处理模式/参数变化必须强制重跑：普通模式写的 manifest 没有
            # pipeline_signature，切到阅读模式后若继续按 mtime/size 跳过，
            # ColBERT 三表会永远是空的；阅读模式改量化位数/切片大小/阈值
            # 同理（不重跑则索引仍是旧参数产物）。legacy 条目按 normal 处理，
            # 避免普通模式无谓全量重跑。
            prev_sig = (prev or {}).get("pipeline_signature")
            if prev_sig is None:
                prev_sig = "normal"
            same_pipeline = (prev is not None
                             and prev_sig == self._pipeline_signature())
            if (not force
                    and prev is not None
                    and same_pipeline
                    and prev.get("mtime") == sig["mtime"]
                    and prev.get("size") == sig["size"]
                    and (not prev_hash
                         or prev_hash == _source_fingerprint(filepath, sig["size"]))):
                # Unchanged: carry over manifest entry, skip entirely.
                new_manifest[filepath] = prev
                with stats_lock:
                    stats["files_skipped"] += 1
                skipped_detail.append(f"  ✓ 跳过(未修改): {os.path.basename(filepath)}")
                # 去重种子：已入库文件的指纹也要进 seen 表——否则本同步里
                # 新出现的同内容副本检测不到「库里已经有一个」。
                fp = prev_hash or _source_fingerprint(filepath, sig["size"])
                if fp:
                    seen_fp.setdefault(fp, filepath)
                if progress_callback is not None:
                    try:
                        progress_callback(stats["files_extracted"] + stats["files_skipped"],
                                          total_files, os.path.basename(filepath))
                    except Exception as e:
                        logger.warning("RAG: progress_callback error: %s", e)
            else:
                # 待处理前先做内容去重：指纹 ≤4MB 全量 / 大文件头中尾三段
                # 64KB（192KB 读盘）——远小于解析成本，与跳过路径同源。
                fp = _source_fingerprint(filepath, sig["size"])
                owner = seen_fp.get(fp) if fp else None
                if owner is not None and owner != filepath:
                    # 同一内容的另一个副本（不同目录/改名）：不解析、不切片、
                    # 不入库，只记一条 duplicate_of；下次同步继续走跳过路径。
                    new_manifest[filepath] = {
                        **sig,
                        "source_hash": fp,
                        "duplicate_of": owner,
                        # 带上旧条目的 content_hash/chunk_count：这个副本
                        # 此前若真入过库（force 场景），收尾清理要靠它们
                        # 认出「还有旧向量要删」；从没入库过的副本两项为空。
                        "content_hash": (prev or {}).get("content_hash"),
                        "chunk_count": (prev or {}).get("chunk_count", 0),
                        # 与入库管线签名保持一致，避免阅读模式下每次同步都把
                        # 副本当「参数不符」重新走一遍。
                        "reading_mode": bool(self._reading_mode),
                        "pipeline_signature": self._pipeline_signature(),
                    }
                    with stats_lock:
                        stats["files_duplicated"] += 1
                    dup_detail.append(
                        f"  ⧗ 跳过(内容重复): {os.path.basename(filepath)}"
                        f" ≡ {os.path.basename(owner)}")
                    continue
                files_to_process.append(filepath)
                if fp:
                    seen_fp.setdefault(fp, filepath)
                    fp_by_path[filepath] = fp
                prev_mode = (prev or {}).get("reading_mode")
                if prev is not None and bool(prev_mode) != bool(self._reading_mode):
                    _mode_switch_prev[filepath] = bool(prev_mode)
                reason = "新增" if prev is None else "已修改"
                new_detail.append(f"  → 待处理({reason}): {os.path.basename(filepath)}")
        # 汇总输出
        if skipped_detail:
            for line in skipped_detail:
                _log(line)
        if new_detail:
            for line in new_detail:
                _log(line)
        if dup_detail:
            for line in dup_detail:
                _log(line)
        _log(
            "  对比结果: 总计%d 文件, %d 个待处理, %d 个跳过(未修改), %d 个内容重复",
            total_files, len(files_to_process), stats["files_skipped"],
            stats["files_duplicated"],
        )
        if _mode_switch_prev:
            _log(
                "  ⚠ 检索模式已切换（%s → %s）: %d 个文件将按新模式重索引，"
                "旧库数据随写入迁移清理",
                "阅读" if not self._reading_mode else "普通",
                "阅读" if self._reading_mode else "普通",
                len(_mode_switch_prev),
            )
        if progress_callback is not None:
            try:
                progress_callback(-1, 0,
                    f"增量对比: {len(files_to_process)}待处理, {stats['files_skipped']}跳过")
            except Exception:
                pass

        # Step 2b: 初始化向量库
        if progress_callback is not None:
            try:
                progress_callback(-1, 0, "初始化向量库...")
            except Exception:
                pass
        store = self._get_store()
        if progress_callback is not None:
            try:
                progress_callback(-1, 0, "向量库就绪")
            except Exception:
                pass

        # Step 3: worker 并行解析+chunk，主线程消费并增量写入
        # 只有 files_to_process 才进入 worker 池——跳过的文件不解析不 chunk
        # 本次实际写入的切片数（取消/失败分支要用它，而不是全库总数）。
        # 必须在 if 之前初始化：全跳过时下面的取消分支也要读它。
        added = 0
        if files_to_process:
            # 实际 worker 数 = min(配置并发, 文件数)——文件少时只启必要的
            # 线程（旧实现头部照写 self._parallel_workers，1 个文件也显示
            # 「2 个并行 Worker」，与实际启动的线程数不符）。
            _num_workers = min(self._parallel_workers, len(files_to_process))
            _log("━━━ Step 3/6: 解析文档 + 清洗 + 切片（%d 个文件，%d 个并行 Worker） ━━━",
                        len(files_to_process), _num_workers)
            q: "queue.Queue[Any]" = queue.Queue(maxsize=self._parallel_workers * _QUEUE_CAPACITY_FACTOR)

            # 全局文件序号计数器（用于日志显示 "文件 3/10"）
            _file_counter = [0]  # 用 list 包装以在闭包中修改
            _file_counter_lock = threading.Lock()

            # 辅助函数：触发 UI 日志刷新。
            # progress_callback(done=-1, ...) 是"纯日志刷新"信号，
            # _on_sync_progress 收到 done<0 时只消费 _log_buffer 不更新进度条。
            def _flush_logs(hint: str = "") -> None:
                if progress_callback is not None:
                    try:
                        progress_callback(-1, 0, hint)
                    except Exception:
                        pass

            def _worker(filepaths: List[str]) -> None:
                """单个 worker：处理分配给它的文件列表，把 chunks 推入队列。"""
                worker_id = threading.get_ident()
                _log("  [Worker-%d] 启动，负责 %d 个文件", worker_id % 1000, len(filepaths))
                try:
                    for filepath in filepaths:
                        if self._is_cancelled():
                            _log("  [Worker-%d] 收到取消信号，退出", worker_id % 1000)
                            return
                        # 获取全局文件序号
                        with _file_counter_lock:
                            _file_counter[0] += 1
                            file_no = _file_counter[0]
                        fname = os.path.basename(filepath)
                        t0 = time.monotonic()
                        _log("  [%d/%d] 开始处理: %s", file_no, len(files_to_process), fname)
                        _flush_logs(fname)

                        # ---- 电子书快速路径（epub/mobi/azw3/azw）----
                        # pandoc 全书转 Markdown + ebooklib 目录缩略版 + 按章节
                        # 直接切块（跳过通用切块器），切片直接进 embed/入库流程。
                        # 解析失败时落回下方通用解析路径。
                        if os.path.splitext(filepath)[1].lower() in _EBOOK_FORMAT_EXTENSIONS:
                            book = None
                            try:
                                from .ebook_parser import extract_ebook
                                book = extract_ebook(filepath)
                            except Exception as e:
                                logger.warning("    └─ ⚠ 电子书解析异常，回退通用路径: %s: %s", fname, e)
                            if book is not None:
                                try:
                                    rel_path = os.path.relpath(filepath, self._knowledge_base)
                                    md_name = _safe_filename(rel_path) + ".md"
                                    md_path = os.path.join(self._markdown_dir, md_name)
                                    cleaned = book["full_markdown"]
                                    # 碎片垃圾：整篇正文不超过门槛（多为抽取失败
                                    # 残渣或图片/附件上的零散信息）→ 整文件丢弃，
                                    # 不写缓存/不建 digest/不切片入库。
                                    if len(cleaned.strip()) <= _MIN_DOC_CHARS_FOR_INGEST:
                                        logger.warning(
                                            "    └─ ⚠ 电子书正文仅 %d 字（≤%d），"
                                            "碎片垃圾，跳过: %s",
                                            len(cleaned.strip()),
                                            _MIN_DOC_CHARS_FOR_INGEST, fname)
                                        continue
                                    # SimHash 全局相似去重（转 Markdown 后、切片前）：
                                    # 与库内已有文档判为近重复的整篇跳过——不写
                                    # 缓存、不建 digest、不切片入库。
                                    if simhash_index is not None:
                                        try:
                                            is_dup, dup_owner, dup_dist = simhash_index.check_and_insert(
                                                cleaned, filepath, md_name=md_name)
                                        except Exception as e:
                                            logger.warning(
                                                "    ├─ ⚠ 相似去重检查失败（放行入库）: %s: %s",
                                                fname, e)
                                            is_dup, dup_owner, dup_dist = False, "", 0
                                        if is_dup:
                                            with stats_lock:
                                                stats["files_duplicated"] += 1
                                                simhash_dups.append(
                                                    (filepath, dup_owner, dup_dist))
                                            _log("    └─ ⧗ 跳过(相似重复, 海明距离 %d): %s ≈ %s",
                                                 dup_dist, fname, os.path.basename(dup_owner))
                                            continue
                                    try:
                                        with open(md_path, "w", encoding="utf-8") as f:
                                            f.write(cleaned)
                                    except OSError as e:
                                        logger.warning("    ├─ Markdown 缓存写入失败: %s: %s", fname, e)
                                    _write_md_meta(md_path, {
                                        "doc_name": os.path.basename(filepath),
                                        "source": rel_path,
                                    })
                                    # 模式切换迁移：先清旧模式库，再写新模式
                                    self._migrate_stale_mode_data(
                                        filepath, _mode_switch_prev.get(filepath))
                                    # 目录缩略版：直接采用 ebooklib 目录树。
                                    # 摘要不能用带 toc_digest 前缀的 cleaned 再
                                    # extract_chapters（会把书名/目录当章节），
                                    # 显式传入 ebook_parser 切好的真实章节。
                                    summary_chapters = []
                                    for chap_md in book.get("chapters") or []:
                                        lines = (chap_md or "").splitlines()
                                        head = next(
                                            (ln.strip().lstrip("#").strip()
                                             for ln in lines if ln.strip()), "")
                                        text = "\n".join(lines[1:]).strip()
                                        level = 2
                                        for toc in book.get("toc_chapters") or []:
                                            if str(toc.get("title") or "").strip() == head:
                                                level = int(toc.get("level") or 2)
                                                break
                                        summary_chapters.append({
                                            "title": head, "level": level,
                                            "text": text,
                                        })
                                    try:
                                        self.build_and_store_digest(
                                            rel_path, cleaned, md_path=md_path,
                                            digest=book["toc_digest"],
                                            chapters=book["toc_chapters"],
                                            source=filepath,
                                            summary_chapters=summary_chapters,
                                        )
                                        _log("    ├─ 目录缩略版已生成 (ebooklib 目录树, %d 章)", len(book["toc_chapters"]))
                                    except Exception as e:
                                        logger.warning("    ├─ ⚠ 目录缩略版写入失败: %s: %s", fname, e)
                                    # 章节即切片；超长章节再用通用切块器二次切分
                                    # （避免单块超出 embedding 模型 token 上限）。
                                    # 判断标准必须是**真实 token 数**，不能用字符数
                                    # 近似：代码/数字/罕见字符密集的章节 800 字可能
                                    # 远超 800 token，直通后只能被 _clamp_chunk_budget
                                    # 硬切（正文被切碎且多一次无谓分片）。
                                    if self._reading_mode:
                                        doc_chunks = self._reading_chunks(
                                            cleaned, filepath,
                                            os.path.basename(filepath))
                                    else:
                                        doc_chunks: List[Dict[str, Any]] = []
                                        for ch in book["chapters"]:
                                            if estimate_tokens(ch) <= self._chunk_size:
                                                doc_chunks.append(
                                                    {"source": filepath, "text": ch})
                                            else:
                                                doc_chunks.extend(chunk_documents(
                                                    [{"source": filepath, "text": ch}],
                                                    chunk_size=self._chunk_size,
                                                    chunk_overlap=self._chunk_overlap,
                                            min_chunk_size=self._min_chunk_size,
                                            overlap_percent=self._overlap_percent,
                                            semantic_threshold=self._semantic_threshold,
                                            use_semantic=self._use_semantic,
                                                ))
                                        # 直通片与各章二次切分混在一起，短章节还必须与
                                        # 相邻片合并——否则「只有标题/一句话」的章节会
                                        # 以几个字的碎片进入向量库（RAG 召回全是碎句）。
                                        doc_chunks = merge_adjacent_chunks(
                                            doc_chunks, self._chunk_size)
                                        # chunk_index 必须按整篇文档重排：记录 id 是
                                        # hash(source)_index，重复索引会让 LanceDB 主键
                                        # 冲突、整片被覆盖。
                                        for i, c in enumerate(doc_chunks):
                                            c["chunk_index"] = i
                                    if not doc_chunks:
                                        raise ValueError("no chapters produced")
                                    c_hash = _content_hash(cleaned)
                                    with stats_lock:
                                        stats["files_extracted"] += 1
                                        stats["total_chars"] += len(cleaned)
                                    _log(
                                        "    └─ ✅ 电子书处理完成: %s (%d 章 → %d 切片, 总耗时 %.2fs)",
                                        fname, len(book["chapters"]), len(doc_chunks), time.monotonic() - t0,
                                    )
                                    _flush_logs(f"✅ {fname} ({len(doc_chunks)}切片)")
                                    del book, cleaned
                                    if self._is_cancelled():
                                        return
                                    with ft_lock:
                                        ft = file_times.get(filepath)
                                        if ft is None:
                                            file_times[filepath] = {
                                                "extract": time.monotonic() - t0,
                                                "clean": 0.0, "chunk": 0.0,
                                                "embed": 0.0, "store": 0.0,
                                            }
                                            ft = file_times[filepath]
                                        ft["queued_at"] = time.monotonic()
                                        consumed_order.append(
                                            (filepath, len(doc_chunks)))
                                    item = (filepath, doc_chunks, c_hash, len(doc_chunks))
                                    while not self._is_cancelled() and not _abort.is_set():
                                        try:
                                            q.put(item, timeout=2.0)
                                            break
                                        except queue.Full:
                                            continue
                                    else:
                                        return
                                    del doc_chunks, item
                                    continue
                                except Exception as e:
                                    msg = f"{os.path.basename(filepath)}: ebook clean/chunk failed: {e}"
                                    logger.error("    └─ ❌ 电子书处理失败: %s: %s", fname, e, exc_info=True)
                                    with stats_lock:
                                        stats["errors"].append(msg)
                                    continue
                            # book is None → 落回通用解析路径

                        try:
                            # ---- 1. 解析文件 ----
                            # 优先用 docling 统一解析（直接输出 Markdown），
                            # 不可用时回退到按格式的轻量解析器。
                            _log("    ├─ 解析文件: %s", fname)
                            _flush_logs(f"解析: {fname}")
                            text, is_markdown = _extract_with_docling(filepath)
                            t_extract = time.monotonic() - t0
                            with ft_lock:
                                file_times[filepath] = {
                                    "extract": t_extract, "clean": 0.0,
                                    "chunk": 0.0, "embed": 0.0, "store": 0.0,
                                }
                            _log("    ├─ 解析完成: %s (提取 %d 字符, 耗时 %.2fs%s)",
                                 fname, len(text), t_extract, " [docling]" if is_markdown else "")
                            _flush_logs(f"解析完成: {fname}")
                        except Exception as e:
                            msg = f"{os.path.basename(filepath)}: {e}"
                            logger.warning("    └─ ❌ 解析失败: %s (耗时 %.2fs): %s", fname, time.monotonic() - t0, e)
                            with stats_lock:
                                stats["errors"].append(msg)
                            continue
                        if not text.strip():
                            msg = f"{os.path.basename(filepath)}: extracted text is empty"
                            logger.warning("    └─ ⚠ 提取文本为空: %s", fname)
                            with stats_lock:
                                stats["errors"].append(msg)
                            continue
                        # clean → chunk → put 包在 try 中，避免 clean_text/
                        # normalize_markdown/chunk_documents 异常导致 worker
                        # 静默退出（异常会丢失，不记录到 stats["errors"]）。
                        try:
                            rel_path = os.path.relpath(filepath, self._knowledge_base)
                            md_name = _safe_filename(rel_path) + ".md"
                            md_path = os.path.join(self._markdown_dir, md_name)
                            # 缓存是否可用。旧实现把「缓存命中」的判断写了两次：
                            # 读缓存失败的 except 分支只把 cleaned 置空，但第二处
                            # 判断仍然命中 → cleaned 保持 ""，后面既生成一份空
                            # digest 又跳过切片。这里用同一个变量，读失败即视为
                            # 缓存未命中，强制走重新清洗。
                            t_clean_start = time.monotonic()
                            cache_is_fresh = (not force
                                    and os.path.exists(md_path)
                                    and os.path.getmtime(filepath) <= os.path.getmtime(md_path))
                            if cache_is_fresh:
                                # ---- 2. 使用缓存的 Markdown ----
                                try:
                                    with open(md_path, "r", encoding="utf-8") as f:
                                        cleaned = f.read()
                                    if not cleaned.strip():
                                        raise OSError("cached markdown is empty")
                                    _log("    ├─ 清洗文本: %s (使用缓存 Markdown, %d 字符)", fname, len(cleaned))
                                except OSError:
                                    cleaned = ""
                                    cache_is_fresh = False
                            if not cache_is_fresh:
                                if is_markdown:
                                    # docling/统一引擎已输出规范 Markdown，不做
                                    # clean_text 的 HTML 标签剥离（会误删 Markdown
                                    # 标题/表格语法），但注释类占位噪声必须洗掉——
                                    # docling 给每张图片输出 `<!-- image -->`，
                                    # 不洗会原样进切片、污染检索命中。
                                    cleaned = clean_docling_markdown(text)
                                    _log("    ├─ docling Markdown 就绪: %s (%d 字符)", fname, len(cleaned))
                                else:
                                    # ---- 1.5 纯文本 → Markdown（启发式章节还原）----
                                    # txt / 解析回退产出的非结构化纯文本没有标题结构；
                                    # 若直接 clean_text，硬回车合并会把「第三章 …」这类
                                    # 独立标题行吞进段落——目录 digest 与分块全部失去
                                    # 章节边界。必须在合并**之前**用启发式把标题标成
                                    # # 行（# 是结构行，join_hard_wrapped_lines 不合并）。
                                    if not has_markdown_headings(text):
                                        marked = plain_text_to_markdown(text)
                                        if marked != text:
                                            n_head = sum(
                                                1 for l in marked.splitlines()
                                                if l.startswith("#"))
                                            _log("    ├─ 纯文本章节还原: 标记 %d 个标题 → Markdown",
                                                 n_head)
                                            text = marked
                                    # ---- 2. 清洗文本 ----
                                    t_clean = time.monotonic()
                                    _log("    ├─ 清洗文本: %s (原始 %d 字符)", fname, len(text))
                                    _flush_logs(f"清洗: {fname}")
                                    cleaned = clean_text(text)
                                    t_clean_end = time.monotonic()
                                    _log("    ├─ 清洗完成: %s → %d 字符 (耗时 %.2fs)", fname, len(cleaned), t_clean_end - t_clean)
                                    # ---- 3. 转换为 Markdown ----
                                    _log("    ├─ 转换 Markdown: %s", fname)
                                    _flush_logs(f"Markdown: {fname}")
                                    cleaned = normalize_markdown(cleaned)
                                    _log("    ├─ Markdown 完成: %s (%d 字符)", fname, len(cleaned))
                                    _flush_logs(f"Markdown完成: {fname}")
                                try:
                                    with open(md_path, "w", encoding="utf-8") as f:
                                        f.write(cleaned)
                                    logger.debug("    ├─ Markdown 已缓存: %s", md_name)
                                except OSError as e:
                                    logger.warning("    ├─ Markdown 缓存写入失败: %s: %s", filepath, e)
                            # 清洗阶段结束（走缓存也算）：到此为止的耗时归入「清洗」，
                            # 随后的缩略版生成不混入该数字。
                            with ft_lock:
                                ft = file_times.get(filepath)
                                if ft is not None:
                                    ft["clean"] = time.monotonic() - t_clean_start
                            # 无论走缓存还是重新清洗，都补写一次 sidecar：
                            # 「缓存文件名 → 原始文档名」的映射无法从文件名反推
                            # （_safe_filename 会删空格、截断），历史缓存文件也
                            # 借此在下次同步时自动获得正确映射。
                            _write_md_meta(md_path, {
                                "doc_name": os.path.basename(filepath),
                                "source": rel_path,
                            })
                            del text

                            if not cleaned.strip():
                                logger.warning("    └─ ⚠ 清洗后文本为空: %s", fname)
                                continue

                            # 碎片垃圾：整篇正文不超过门槛（多数为抽取失败遗留
                            # 残渣，或图片/附件上的零散信息）→ 整个文件丢弃，不
                            # 建 digest、不切片、不写向量。缓存已写入，下次同步
                            # 走缓存快速跳过，不再重复抽取。
                            if len(cleaned.strip()) <= _MIN_DOC_CHARS_FOR_INGEST:
                                logger.warning(
                                    "    └─ ⚠ 正文仅 %d 字（≤%d），碎片垃圾，"
                                    "跳过切片入库: %s",
                                    len(cleaned.strip()),
                                    _MIN_DOC_CHARS_FOR_INGEST, fname)
                                continue

                            # SimHash 全局相似去重（转 Markdown 后、切片前）：
                            # 与库内已有文档判为近重复的整篇跳过——不建 digest、
                            # 不切片、不入库；刚写入的 Markdown 缓存与 sidecar
                            # 一并清掉，保持 documents/ 只留真正入库的文档。
                            if simhash_index is not None:
                                try:
                                    is_dup, dup_owner, dup_dist = simhash_index.check_and_insert(
                                        cleaned, filepath, md_name=md_name)
                                except Exception as e:
                                    logger.warning(
                                        "    ├─ ⚠ 相似去重检查失败（放行入库）: %s: %s",
                                        fname, e)
                                    is_dup, dup_owner, dup_dist = False, "", 0
                                if is_dup:
                                    with stats_lock:
                                        stats["files_duplicated"] += 1
                                        simhash_dups.append(
                                            (filepath, dup_owner, dup_dist))
                                    _log("    └─ ⧗ 跳过(相似重复, 海明距离 %d): %s ≈ %s",
                                         dup_dist, fname, os.path.basename(dup_owner))
                                    try:
                                        if os.path.isfile(md_path):
                                            os.remove(md_path)
                                        _sidecar = _md_meta_path(md_path)
                                        if os.path.isfile(_sidecar):
                                            os.remove(_sidecar)
                                    except OSError as e:
                                        logger.warning(
                                            "    ├─ ⚠ 清理重复文档 Markdown 缓存失败: %s: %s",
                                            fname, e)
                                    continue

                            # 模式切换迁移：先清旧模式库，再写新模式
                            self._migrate_stale_mode_data(
                                filepath, _mode_switch_prev.get(filepath))
                            # ---- 构建文档缩略版本（目录结构 + 标题）----
                            # 只存目录结构（标题层级），不做逐章摘要。
                            # 放在空文本检查之后：空内容不该生成一份
                            # "# 目录\n\n文件名" 的空 digest 入库。
                            try:
                                self.build_and_store_digest(
                                    # 传相对路径而非 basename：documents 表的
                                    # doc_id 以它为输入，basename 会让不同目录
                                    # 下的同名文件互相覆盖/误删。
                                    rel_path,
                                    cleaned,
                                    md_path=md_path,
                                    source=filepath,
                                )
                                _log("    ├─ 文档缩略版本已生成: %s", fname)
                            except Exception as e:
                                logger.warning("    ├─ ⚠ 缩略版本生成失败: %s: %s", fname, e)

                            # ---- 4. 文档切片 ----
                            t_chunk = time.monotonic()
                            _flush_logs(f"切片: {fname}")
                            c_hash = _content_hash(cleaned)
                            cleaned_len = len(cleaned)
                            if self._reading_mode:
                                # 检索阅读模式：Markdown 之后全部交给
                                # doc_chunker + ColBERT 三表，不再走 token 切片。
                                doc_chunks = self._reading_chunks(
                                    cleaned, filepath,
                                    os.path.basename(filepath))
                            else:
                                doc_chunks = chunk_documents(
                                    [{"source": filepath, "text": cleaned}],
                                    chunk_size=self._chunk_size,
                                    chunk_overlap=self._chunk_overlap,
                                    min_chunk_size=self._min_chunk_size,
                                    overlap_percent=self._overlap_percent,
                                    semantic_threshold=self._semantic_threshold,
                                    use_semantic=self._use_semantic,
                                    # 语义切片强制走 model2vec 静态嵌入（见 semantic_chunker）：
                                    # 不把检索用的 nomic EF 透传下去，避免 worker 切片线程与
                                    # 主线程 add_streaming 并发争抢同一 nomic/MLX 模型。
                                )
                            t_chunk_end = time.monotonic()
                            # 真实测算每片 token 数（而非打印配置预算，后者会误导：
                            # 此前日志写「每片约 1000 tokens」实际只是 rag_chunk_size，
                            # 并非切片真实大小）。中文近似 1 字/token，bge 上限 512。
                            _chunk_toks = [estimate_tokens(c["text"]) for c in doc_chunks]
                            _max_tok = max(_chunk_toks) if _chunk_toks else 0
                            _avg_tok = sum(_chunk_toks) // max(1, len(_chunk_toks))
                            _log(
                                "    ├─ 文档切片: %s → %d 个切片 (单段均值 %d / 最大 %d tokens"
                                ", 预算 %d, 重叠 %d, 耗时 %.2fs)",
                                fname, len(doc_chunks), _avg_tok, _max_tok,
                                self._chunk_size, self._chunk_overlap,
                                t_chunk_end - t_chunk,
                            )
                            with ft_lock:
                                ft = file_times.get(filepath)
                                if ft is not None:
                                    # 清洗耗时已在 Markdown 落盘处记好（不含随后
                                    # 的缩略版生成），这里只补切片。
                                    ft["chunk"] = t_chunk_end - t_chunk
                                    stage_totals["clean"] += ft.get("clean", 0.0)
                                stage_totals["extract"] += file_times.get(
                                    filepath, {}).get("extract", 0.0)
                                stage_totals["chunk"] += t_chunk_end - t_chunk
                            _flush_logs(f"切片完成: {fname} ({len(doc_chunks)}片)")
                            del cleaned
                        except Exception as e:
                            # clean/chunk 阶段异常：记录并跳过该文件，不中断整个同步。
                            msg = f"{os.path.basename(filepath)}: clean/chunk failed: {e}"
                            logger.error("    └─ ❌ 清洗/切片失败: %s: %s", fname, e, exc_info=True)
                            with stats_lock:
                                stats["errors"].append(msg)
                            continue

                        with stats_lock:
                            stats["files_extracted"] += 1
                            stats["total_chars"] += cleaned_len

                        # 文件处理完成总耗时
                        _log(
                            "    └─ ✅ 文件处理完成: %s (%d 切片, 总耗时 %.2fs)",
                            fname, len(doc_chunks), time.monotonic() - t0,
                        )
                        _flush_logs(f"✅ {fname} ({len(doc_chunks)}切片)")

                        if self._is_cancelled():
                            return
                        with ft_lock:
                            ft = file_times.get(filepath)
                            if ft is not None:
                                ft["queued_at"] = time.monotonic()
                            consumed_order.append((filepath, len(doc_chunks)))
                        # 背压：队列满时阻塞，避免内存堆积。
                        # 使用 timeout + 循环检查取消标志，避免主线程因
                        # 取消/异常停止消费后 worker 永久阻塞在 put 上。
                        item = (filepath, doc_chunks, c_hash, len(doc_chunks))
                        while not self._is_cancelled() and not _abort.is_set():
                            try:
                                q.put(item, timeout=2.0)
                                break
                            except queue.Full:
                                continue
                        else:
                            return
                        # Release local references so memory is freed before
                        # the next file is loaded (important for large PDFs:
                        # without this, doc_chunks stays alive until next iter).
                        del doc_chunks, item
                except Exception as e:
                    # 兜底：任何未预期的异常都记录，避免 worker 静默死亡。
                    logger.error("  [Worker-%d] 异常退出: %s", worker_id % 1000, e, exc_info=True)
                    with stats_lock:
                        stats["errors"].append(f"worker: {e}")
                finally:
                    # 投递哨兵也要带超时，防止队列满且主线程已退出消费时
                    # worker 永久卡在 put。
                    _log("  [Worker-%d] 完成所有文件，发送完成信号", worker_id % 1000)
                    try:
                        q.put(_SENTINEL, timeout=5.0)
                    except queue.Full:
                        pass

            # 消费端（add_streaming）失败/中途放弃时置位，让所有 worker 立即
            # 退出 put 循环。旧实现只靠 _is_cancelled()——向量化写入异常并非
            # 用户取消，不会置位该标志，worker 会永远阻塞在 q.put 上：线程与
            # 其持有的整文档切片内存一起泄漏到进程退出。
            _abort = threading.Event()

            # 把文件列表分片给各 worker（LPT 负载均衡，见 _shard_files_balanced）
            # 动态调整并发数：文件数少于默认 worker 数时，只启动必要数量的线程
            num_workers = min(self._parallel_workers, len(files_to_process))
            file_shards = _shard_files_balanced(files_to_process, num_workers)

            threads = []
            for shard in file_shards:
                t = threading.Thread(target=_worker, args=(shard,), daemon=True)
                t.start()
                threads.append(t)

            _flush_logs(f"启动 {len(threads)} 个 Worker ({len(files_to_process)} 个文件)")

            # Step 4: 主线程消费队列，逐文件增量写入 vector store
            _log("━━━ Step 4/6: 向量化 + 存入向量库 ━━━")
            def _chunk_iter() -> Iterator[Dict[str, Any]]:
                sentinels_seen = 0
                # 必须等于实际启动的 worker 数（num_workers），而不是
                # self._parallel_workers：文件数少于默认并发数时，实际启动的
                # 线程更少，若仍按 _parallel_workers 期待哨兵，会永远等不到
                # 足够数量，只能靠 15s 空超时兜底退出（白白空等）。
                expected_sentinels = num_workers
                empty_streak = 0
                # 使用较短的 q.get 超时（0.5s），确保取消后最多 0.5s 内能响应。
                _QGET_TIMEOUT = 0.5
                # 总超时 = empty_streak * _QGET_TIMEOUT，设为 15s（30 次 × 0.5s）
                _MAX_EMPTY_STREAK = 30
                consumer_file_no = 0
                while sentinels_seen < expected_sentinels:
                    if self._is_cancelled():
                        return
                    try:
                        item = q.get(timeout=_QGET_TIMEOUT)
                        empty_streak = 0
                    except queue.Empty:
                        empty_streak += 1
                        if empty_streak >= _MAX_EMPTY_STREAK and all(not t.is_alive() for t in threads):
                            logger.warning(
                                "  向量化消费者: %d/%d 个 Worker 完成信号已收到, 所有 Worker 已退出, 退出消费",
                                sentinels_seen, expected_sentinels,
                            )
                            return
                        continue
                    if item is _SENTINEL:
                        sentinels_seen += 1
                        _log("  收到 Worker 完成信号 (%d/%d)", sentinels_seen, expected_sentinels)
                        continue
                    filepath, doc_chunks, c_hash, n_chunks = item
                    consumer_file_no += 1
                    fname = os.path.basename(filepath)
                    _log(
                        "  [消费 %d] 向量化排队: %s (%d 个切片等待嵌入)",
                        consumer_file_no, fname, n_chunks,
                    )
                    # Update manifest for this processed file.
                    # 先记到 pending，等 add_streaming 整体成功后才并入
                    # new_manifest（见下方 except/cancel 分支）：旧实现在产出
                    # chunks 的同时就写 manifest，一旦后续 embedding/写库失败
                    # 或用户中途取消，文件只入库了一部分，manifest 却已记录
                    # 完成——下次同步因 mtime/size 未变被跳过，内容永久缺失。
                    try:
                        sig_now = _file_signature(filepath)
                        if sig_now is None:
                            # 文件在扫描后被删 / 权限变化：跳过它并计入 errors。
                            # 旧实现直接 ``{**sig_now}`` 解包 None 抛 TypeError，
                            # 异常穿过 _chunk_iter → add_streaming 的 except，
                            # write_failed=True —— 剩余文件的向量全部丢弃、整个
                            # manifest 作废，一次抖动毁掉整轮同步。
                            # errors 是**列表**（其他错误路径都 append dict），这里
                            # 旧实现写成 ``stats["errors"] = stats.get("errors", 0) + 1``
                            # 会把列表覆盖成 int 且不持 stats_lock —— 同步收尾的
                            # ``len(stats["errors"])`` 随即 TypeError，整轮已完成的
                            # 同步以异常告终（UI 显示「显示结果时出错」）。
                            with stats_lock:
                                stats["errors"].append(
                                    f"{os.path.basename(filepath)}: 文件在扫描后不可读（被删除/权限变化），已跳过"
                                )
                            _log("  ⚠ 跳过（文件已不可读）: %s", fname)
                            continue
                        pending_manifest[filepath] = {
                            **sig_now,
                            # 复用预扫描算好的指纹（该文件本次未被改动的
                            # 情况下一致；算不出来才回退读盘）。
                            "source_hash": (fp_by_path.get(filepath)
                                            or _source_fingerprint(
                                                filepath, sig_now["size"])),
                            "content_hash": c_hash,
                            "chunk_count": n_chunks,
                            # 模式/参数标记：切换阅读模式或改切片参数后强制重跑。
                            "reading_mode": bool(self._reading_mode),
                            "pipeline_signature": self._pipeline_signature(),
                        }
                    except OSError as e:
                        logger.warning("RAG: failed to update manifest for %s: %s", filepath, e)
                    for c in doc_chunks:
                        yield c
                    # 进度反馈：每消费完一个文件回调一次。
                    if progress_callback is not None:
                        try:
                            with stats_lock:
                                done = stats["files_extracted"] + stats["files_skipped"]
                            progress_callback(done, total_files, os.path.basename(filepath))
                        except Exception as e:
                            logger.warning("RAG: progress_callback error: %s", e)
                    # 单文件消费完毕：释放解析器引用循环与 MLX 内存池空闲
                    # 缓冲，防止长同步 RSS 单调爬升（见 release_mlx_pool 注释）。
                    release_mlx_pool()

            # 批次耗时分摊游标：已摊到第几个文件的第几个切片
            _attr_state = {"idx": 0, "pos": 0}
            stage_totals: Dict[str, float] = {
                "extract": 0.0, "clean": 0.0, "chunk": 0.0,
                "embed": 0.0, "store": 0.0,
            }

            def _attribute_batch_time(start_added: int, end_added: int,
                                      dt_embed: float, dt_store: float,
                                      batch_added: int) -> None:
                """把 [start_added, end_added) 这批切片的 embed/store 耗时按切片
                数摊回各文件；文件切片全部写完时输出一行分阶段耗时日志。"""
                remaining = end_added - start_added
                if remaining <= 0:
                    return
                now = time.monotonic()
                with ft_lock:
                    stage_totals["embed"] += dt_embed
                    stage_totals["store"] += dt_store
                    while remaining > 0 and _attr_state["idx"] < len(consumed_order):
                        fp, n_chunks = consumed_order[_attr_state["idx"]]
                        pos = _attr_state["pos"]
                        take = min(remaining, n_chunks - pos)
                        share = take / max(1, batch_added)
                        ft = file_times.get(fp)
                        if ft is not None:
                            ft["embed"] = ft.get("embed", 0.0) + dt_embed * share
                            ft["store"] = ft.get("store", 0.0) + dt_store * share
                            if ft.get("first_write_at") is None:
                                ft["first_write_at"] = now
                        remaining -= take
                        if pos + take >= n_chunks:
                            # 该文件切片已全部入库 → 输出分阶段耗时
                            _log_file_timing(fp, ft, n_chunks)
                            _attr_state["idx"] += 1
                            _attr_state["pos"] = 0
                        else:
                            _attr_state["pos"] = pos + take

            def _log_file_timing(filepath: str, ft: Optional[Dict[str, Any]],
                                 n_chunks: int) -> None:
                """单文件处理完毕：一行日志给出解析/清洗/切片/向量化/入库耗时。"""
                if not ft:
                    return
                e = float(ft.get("extract") or 0.0)
                c = float(ft.get("clean") or 0.0)
                k = float(ft.get("chunk") or 0.0)
                em = float(ft.get("embed") or 0.0)
                st = float(ft.get("store") or 0.0)
                wait = 0.0
                if ft.get("queued_at") and ft.get("first_write_at"):
                    wait = max(0.0, ft["first_write_at"] - ft["queued_at"])
                total = e + c + k + em + st
                _log(
                    "    └─ ⏱ %s: %d 切片 | 解析 %.2fs | 清洗 %.2fs | 切片 %.2fs "
                    "| 向量化 %.2fs | 入库 %.2fs | 排队 %.2fs | 合计 %.2fs",
                    os.path.basename(filepath), n_chunks, e, c, k, em, st, wait, total,
                )
                _flush_logs(f"耗时 {os.path.basename(filepath)}")

            def _on_batch(batch_added: int, total_added: int, timing=None) -> None:
                _log("  ├─ 向量化批次写入: +%d 切片 (累计 %d)", batch_added, total_added)
                # 把本批的向量化/入库耗时按切片数摊回各文件（切片按文件顺序
                # 产出，因此区间到文件的映射是确定的）。
                if timing:
                    _attribute_batch_time(total_added - batch_added, total_added,
                                          float(timing.get("embed") or 0.0),
                                          float(timing.get("store") or 0.0),
                                          batch_added)
                # 记录「已完整写入向量库」的文件：按 pending 顺序累加各文件
                # chunk_count，一旦某文件累计 chunk 数 <= total_added，说明它的
                # 全部切片都已落库，可安全记入同步记录（取消时仅提交这些）。
                # 一旦某文件累计 > total_added（尚未完整写入），其后所有文件也
                # 必然未完整写入，直接 break（保持有序、提前结束）。
                cum = 0
                for fp, entry in pending_manifest.items():
                    cum += entry.get("chunk_count", 0)
                    if cum <= total_added:
                        if fp not in committed_manifest:
                            committed_manifest[fp] = entry
                    else:
                        break
                # 增量落盘：每批提交后立即把新 committed 条目合并写进 manifest。
                # 只在收尾一次性写盘的话，用户不是点「停止同步」而是直接杀掉
                # 程序时，本轮已完整入库的文件进度全部丢失，下次同步照样重做
                # （重嵌入比重新解析更费时）。_save_manifest 是读改写合并 +
                # 跨进程锁：只合并本次新提交的条目，历史/并发实例条目不受影响；
                # 写盘发生在 table.add 之后，崩活两个方向都一致（记录了就一定
                # 已入库；没记录的下次幂等重做）。
                _flush_committed_manifest()
                if progress_callback is not None:
                    try:
                        progress_callback(stats["files_extracted"] + stats["files_skipped"],
                                          total_files, f"已写入 {total_added} 切片")
                    except Exception as e:
                        logger.warning("RAG: on_batch callback error: %s", e)

            write_failed = False
            # 每文件的分阶段耗时（worker 写解析/清洗/切片，消费端按批次摊回
            # 向量化/入库）。用于「每个文件处理完输出一行耗时」的性能排查日志。
            file_times: Dict[str, Dict[str, Any]] = {}
            ft_lock = threading.Lock()
            # 切片消费顺序（文件 → 切片数），用于把批次耗时按比例摊回各文件。
            consumed_order: List[Tuple[str, int]] = []
            pending_manifest: Dict[str, Dict[str, Any]] = {}
            # 已「完整写入向量库」的文件（取消时只提交这些，避免半截记录）。
            # 与 pending_manifest 不同：pending 记录「已产出 chunks 的文件」，
            # committed 记录「chunks 已实际落库的文件」——取消时二者之差就是
            # 正在处理 / 只写入一半的文件，不记入同步记录，下次同步重新处理即可。
            committed_manifest: Dict[str, Dict[str, Any]] = {}
            # 已增量写盘的 committed 条目（_on_batch 里每批冲刷一次增量）。
            _manifest_flushed: set = set()

            def _flush_committed_manifest() -> None:
                """把本轮新 committed 的条目增量合并写盘（已写过的跳过）。"""
                new = {fp: e for fp, e in committed_manifest.items()
                       if fp not in _manifest_flushed}
                if not new:
                    return
                try:
                    _save_manifest(self._rag_dir, new)
                    _manifest_flushed.update(new)
                except OSError as e:
                    # 增量保存失败不致命：最坏情况是进程被杀后这批文件重做一遍。
                    logger.warning("RAG: 增量保存 manifest 失败（不影响本次同步）: %s", e)
            # reading 模式不走 deferred 分支；deferred/added 必须在 try 之前
            # 初始化：旧实现只在非 reading 分支给 deferred 赋值，reading 模式
            # 收尾时 `if deferred` 直接 UnboundLocalError；写入异常时 added
            # 也可能尚未赋值，导致异常处理路径再抛一次 UnboundLocalError。
            added = 0
            deferred = False
            try:
                # 批量 200（旧值 20）：LanceDB 每次 add 都会产生一个新
                # fragment，小批量在大库上留下海量碎片，检索要逐段扫描。
                _log("  开始流式向量化写入 (每批 %d 个切片)", _WRITE_BATCH_SIZE)
                if self._reading_mode:
                    # 旁路：切片已由 doc_chunker 生成，直接编码进 ColBERT 三表。
                    _log("  [检索阅读模式] 使用 ColBERT 三表入库，跳过普通向量化")
                    added = self._reading_add_streaming(
                        _chunk_iter(),
                        on_batch=_on_batch,
                        is_cancelled=self._is_cancelled,
                    )
                else:
                    # 异步填充模式：切片文本占位行直接入库，嵌入交后台线程；
                    # 同步立即完成，BM25 立即可用，向量检索随回填逐步生效。
                    deferred = bool(getattr(self, "_embed_background", True))
                    added = store.add_streaming(
                        _chunk_iter(),
                        batch_size=_WRITE_BATCH_SIZE,
                        on_batch=_on_batch,
                        is_cancelled=self._is_cancelled,
                        defer_embeddings=deferred,
                    )
                stats["chunks"] = added
                if self._reading_mode:
                    stats["chunks_total"] = self._get_reading_store().stats()[
                        "documents"]
                else:
                    stats["chunks_total"] = store.count()
                _log("  向量化写入完成: 共 %d 个切片已存入向量库", added)
                if deferred:
                    pending = store.count_pending()
                    if pending > 0:
                        _log(
                            "  ⏳ 后台向量填充已启动: %d 个切片待嵌入，"
                            "BM25/全文检索立即可用，向量检索随填充逐步生效",
                            pending)
                        store.start_backfill()
                    else:
                        _log("  向量已全部就绪（无待填充切片）")
            except Exception as e:
                logger.error("  向量化写入失败: %s", e, exc_info=True)
                # 注意：这里不能调用 self.cancel()——向量化写入异常（如模型下载
                # 失败、磁盘满、LanceDB 写入异常）不是用户主动取消，不应该设置
                # cancelled 标志。否则 UI 会错误地显示"同步已取消"并丢弃已
                # 解析的数据。改为将异常记录到 errors，让 ingest 正常结束。
                #
                # stats["chunks"] 必须记「本次写入量」而不是全库总数：UI 用它
                # 展示「本次新增多少切片」，写全库数会让用户以为全部重算了。
                stats["chunks"] = added
                stats["errors"].append(f"Vector store add failed: {e}")
                write_failed = True
            finally:
                # 让阻塞在 q.put 上的 worker 立即退出（成功路径是空操作）。
                _abort.set()

            # 阶段汇总：定位整体卡点（解析 / 清洗 / 切片 / 向量化 / 入库）。
            try:
                tot = sum(stage_totals.values())
                if tot > 0:
                    _log(
                        "━━━ 阶段耗时汇总: 解析 %.1fs | 清洗 %.1fs | 切片 %.1fs "
                        "| 向量化 %.1fs | 入库 %.1fs (合计 %.1fs) ━━━",
                        stage_totals["extract"], stage_totals["clean"],
                        stage_totals["chunk"], stage_totals["embed"],
                        stage_totals["store"], tot,
                    )
            except Exception:
                pass
            # 只有整条写入链路成功完成才提交 manifest；失败/取消路径下这些
            # 文件下次同步会被重新处理（幂等），保证不会出现「manifest 记录
            # 了但向量库里只有半个文件」的永久性内容缺失。
            if write_failed:
                pending_manifest.clear()
                _log("  ⚠ 写入失败，本次处理的 %d 个文件将不在同步记录中（下次同步会重新处理）",
                     stats["files_extracted"])
            elif self._is_cancelled():
                # 取消时不丢弃已完成的工作：只提交「已完整写入向量库」的文件
                # （committed_manifest），其余（正在处理 / 仅写入一半）不记录，
                # 下次同步会被重新处理（幂等 upsert，不重复留垃圾）。这样已完成
                # 的解析/清洗/切片/入库不会被浪费，也未完成的不留「记录完成却只
                # 入库一半」的永久性内容缺失。
                new_manifest.update(committed_manifest)
                pending_manifest.clear()
                _log(
                    "  ⚠ 同步被取消: %d 个文件已完整入库并记入同步记录（下次从中断处续传）, "
                    "%d 个文件待下次续传",
                    len(committed_manifest), len(pending_manifest),
                )
            else:
                new_manifest.update(pending_manifest)

            # 等待所有 worker 线程结束
            _log("  等待所有 Worker 线程结束...")
            for i, t in enumerate(threads):
                t.join(timeout=5.0)
                if t.is_alive():
                    logger.warning("  Worker 线程 %d 未在 5s 内结束", i + 1)
            _log("  所有 Worker 线程已结束")
        else:
            # All files skipped — no new chunks written. Report current store count.
            stats["chunks"] = (
                self._get_reading_store().stats()["documents"]
                if self._reading_mode else store.count())
            _log("  所有 %d 个文件均未修改，无需重新处理", total_files)

        cancelled = self._is_cancelled()
        if cancelled:
            stats["cancelled"] = True
            # 记本次写入量而非全库总数：UI 展示的是「这次同步了多少切片」。
            stats["chunks"] = added
            _log("⚠ 同步已被用户取消: %d/%d 文件已提取, %d 切片已存储",
                        stats["files_extracted"], stats["files_found"], stats["chunks"])

        # Step 5: 清理已删除文件
        _log("━━━ Step 5/6: 清理已删除文件 ━━━")
        removed_sources = self._cleanup_deleted_files(
            all_files, stats, stats_lock, manifest, new_manifest)
        if stats["files_deleted"] > 0:
            _log("  已清理 %d 个已删除文件的旧向量", stats["files_deleted"])
        else:
            _log("  无已删除文件需要清理")

        # Step 6: 保存 manifest
        _log("━━━ Step 6/6: 保存同步记录 ━━━")
        # 相似重复（SimHash）收尾：worker 里判重的文件按预扫描精确去重同一套
        # duplicate_of 语义记入 manifest——下次同步 mtime/size/指纹未变走
        # 「未修改」跳过路径，不再解析/切片；owner 被删除时僵尸副本提升逻辑
        # 会让它整条丢掉历史、重新走完整管线（此时指纹索引里的 owner 条目已
        # 被 Step 5 清理移除，判重自然放行，内容不会丢失）。
        if simhash_dups:
            for dup_path, _owner, _dist in simhash_dups:
                if dup_path in new_manifest:
                    continue
                sig_now = _file_signature(dup_path)
                if sig_now is None:
                    continue
                _prev = manifest.get(dup_path) or {}
                new_manifest[dup_path] = {
                    **sig_now,
                    "source_hash": (fp_by_path.get(dup_path)
                                    or _source_fingerprint(dup_path, sig_now["size"])),
                    "duplicate_of": _owner,
                    # 带上旧条目的 content_hash/chunk_count：该副本此前若真
                    # 入过库（force 场景），收尾清理靠它们认出「还有旧向量要
                    # 删」；从没入库过的副本两项为空。
                    "content_hash": _prev.get("content_hash"),
                    "chunk_count": _prev.get("chunk_count", 0),
                    "reading_mode": bool(self._reading_mode),
                    "pipeline_signature": self._pipeline_signature(),
                    "simhash_dup": True,
                }
            _log("  ⧗ 相似重复(SimHash): %d 个近重复文件已记入同步记录（跳过切片入库）",
                 len(simhash_dups))
        # 内容去重收尾（B 方案后半程）：清理存量重复副本的向量 + 标记
        # duplicate_of，避免检索时同段内容双倍召回。
        try:
            deduped = self._dedup_manifest_by_content(new_manifest)
            if deduped:
                _log("  ⧗ 内容去重: 清理 %d 个重复副本的向量（content_hash 相同）",
                     deduped)
        except Exception as e:
            logger.warning("RAG: content dedup failed: %s", e)
        try:
            # 读改写合并 + 跨进程锁：并存的另一个 RAGEngine（agent 侧自动
            # ingest）刚写入的条目不能被这份旧快照抹掉。
            _save_manifest(self._rag_dir, new_manifest, removed=removed_sources)
            _log("  同步记录已保存: %d 个文件条目 → %s",
                        len(new_manifest), _manifest_path(self._rag_dir))
        except OSError as e:
            logger.warning("  同步记录保存失败: %s", e)

        # SimHash 相似去重指纹索引落盘（本轮有新增/删除才写）
        if simhash_index.dirty:
            simhash_index.save()
            _log("  相似去重指纹索引已保存: %d 篇 → %s",
                 len(simhash_index), simhash_index.path)

        # Step 7: 补做/重刷文档目录结构（缩略版本）。
        # 这一步不依赖「文件是否修改」——即使所有文件都被增量跳过（未修改），
        # 也要扫描 markdown 缓存，为缺记录或旧格式（含废弃的「章节摘要」段、
        # 空目录）的文档重刷为纯目录结构，确保 rag_outline 始终返回正确结果。
        # 用户已取消时跳过：该步会全量重读/重建所有缓存 digest，同步都取消了
        # 还多跑几秒（Step5 清理保留——它便宜且保证不残留已删文件的向量）。
        if not cancelled:
            try:
                refreshed = self.ensure_digests_for_cached_documents(refresh_stale=True)
                if refreshed:
                    _log("  目录结构（缩略版本）补做/重刷: %d 篇", refreshed)
            except Exception as e:
                logger.warning("  目录结构补做/重刷失败: %s", e)

        if cancelled:
            t_total = time.monotonic() - t_start
            _log("══════════════════════════════════════════")
            _log("⏹ 知识库同步已取消 (耗时 %.1fs): 扫描 %d 文件, 提取 %d, 跳过 %d, 切片 %d",
                t_total, stats["files_found"], stats["files_extracted"],
                stats["files_skipped"], stats["chunks"],
            )
            _log("══════════════════════════════════════════")
            return stats

        t_total = time.monotonic() - t_start
        _log("══════════════════════════════════════════")
        _log("✅ 知识库同步完成 (耗时 %.1fs)", t_total)
        _log("   扫描文件: %d | 新增/更新: %d | 跳过(未修改): %d | 清理删除: %d",
            stats["files_found"], stats["files_extracted"],
            stats["files_skipped"], stats["files_deleted"],
        )
        _log("   总字符数: %d | 向量切片: %d | 错误: %d",
            stats["total_chars"], stats["chunks"], len(stats.get("errors", [])),
        )
        if simhash_dups:
            _log("   相似重复跳过(SimHash): %d 个文件（海明 ≤ %d，内容复核 Jaccard ≥ %.2f）",
                 len(simhash_dups), simhash_index.ham, simhash_index.verify_jaccard)
        if stats.get("errors"):
            _log("   错误详情:")
            for err in stats["errors"][:10]:
                _log("     - %s", err)
            if len(stats["errors"]) > 10:
                _log("     ... (还有 %d 个错误)", len(stats["errors"]) - 10)
        _log("══════════════════════════════════════════")
        return stats

    def _cleanup_deleted_files(
        self,
        current_files: List[str],
        stats: Dict[str, Any],
        stats_lock: threading.Lock,
        old_manifest: Optional[Dict[str, Dict[str, Any]]] = None,
        new_manifest: Optional[Dict[str, Dict[str, Any]]] = None,
    ) -> set:
        """Delete vectors and manifest entries for files removed from the KB.

        Runs on every ingest (force or not): if a file was in the manifest
        but is no longer on disk, its vectors are stale and must be removed.

        Returns 本次有意删除的 source 集合——``_save_manifest`` 需要它来区分
        「我删掉的条目」（必须删）与「别的实例并发写入的条目」（必须保留）。
        """
        if old_manifest is None:
            old_manifest = _load_manifest(self._rag_dir)
        if new_manifest is None:
            new_manifest = dict(old_manifest)  # caller will update
        current_set = set(current_files)
        removed = [fp for fp in old_manifest if fp not in current_set]
        if not removed:
            return set()
        logger.info("  发现 %d 个已删除文件，清理对应向量与目录概要...", len(removed))
        store = self._get_store()
        # 只把**真正删成功**的文件交给调用方从 manifest 移除：返回值会喂给
        # _save_manifest(removed=…)，旧实现直接返回全部 removed —— 失败文件
        # 的条目连同「下次同步重试」的机会一起被 pop 掉，而 _cleanup_deleted_files
        # 只遍历 manifest 键 → 孤儿向量永久残留且仍可被检索。
        deleted_ok: set = set()
        for source in removed:
            # 单个文件的删除失败不能中断整个清理：此时向量写入已完成、manifest
            # 尚未保存（Step 6 在其后），一次 LanceDB 异常带着未保存的 manifest
            # 崩溃退出会让增量同步状态不一致。逐文件隔离；失败的文件**保留在
            # manifest 里**，下次同步重试——旧实现无条件 pop，「下次重试」的
            # 承诺永远不成立（条目已不在 manifest，_cleanup_deleted_files 只
            # 遍历 manifest 键），失败文件的向量会永久残留且仍可被检索。
            try:
                store.delete_by_source(source)
                # 同步清理 documents 元数据表里的目录概要（digest）/markdown 记录。
                # 三个名字都删：doc_name 存的是相对路径（子目录文件），其
                # doc_id 是 md 缓存路径的哈希——只按 basename/source 找永远
                # 找不到子目录文件的行（digest 孤儿行永久累积，rag_outline
                # 继续列出已删文档）。rel_path 按 doc_name 精确命中。
                store.delete_document(os.path.relpath(source, self._knowledge_base))
                # 两个旧版兼容：basename 哈希（最早版本）与完整路径哈希。
                store.delete_document(os.path.basename(source))
                store.delete_document(source)
                # 检索阅读模式的 ColBERT 三表也必须同步清理，否则已删除文件
                # 仍会出现在 BM25/向量召回里。无条件双删：普通模式下同样可能
                # 有阅读模式时代的残留（含 doc_meta 元数据）。
                rs = self._get_reading_store(force=True)
                if rs is not None:
                    rs.delete(source=source)
                # 缓存的 Markdown 也必须一起删。旧实现只删了向量和元数据，
                # 而紧接着的 Step 7（ensure_digests_for_cached_documents）会发现
                # 「有缓存文件、无 digest 记录」，于是用旧缓存重新生成一条 ——
                # 表现是日志打了「🗑 已清理」，但 rag_outline 仍列出该文档，
                # 且 rag/documents/ 下的 .md 永久堆积。
                md_path = self._cache_md_path(source)
                store.delete_document_by_md_path(md_path)
                try:
                    if os.path.isfile(md_path):
                        os.remove(md_path)
                    # sidecar 一并清掉：留着会在同名新文件复用时读到旧映射
                    sidecar = _md_meta_path(md_path)
                    if os.path.isfile(sidecar):
                        os.remove(sidecar)
                except OSError as e:
                    logger.warning("  ⚠ 删除 Markdown 缓存失败 %s: %s", md_path, e)
                # SimHash 相似去重索引同步移除该文件的指纹条目：否则它作为
                # 近重复 owner 的判定材料残留，新同名/同内容文件会被判为
                # 「已删文件的副本」而永不入库。
                if getattr(self, "_simhash_index", None) is not None:
                    self._simhash_index.remove_path(source)
                new_manifest.pop(source, None)
                deleted_ok.add(source)
                with stats_lock:
                    stats["files_deleted"] += 1
                logger.info("  🗑 已清理: %s", os.path.basename(source))
            except Exception as e:
                logger.warning(
                    "  ⚠ 清理已删除文件失败 %s: %s（保留 manifest 条目，下次同步重试）",
                    source, e,
                )
        return deleted_ok

    # ------------------------------------------------------------------
    # retrieval
    # ------------------------------------------------------------------

    def search(
        self,
        query: str,
        top_k: int = 5,
        source: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """Search the knowledge base with hybrid retrieval + reranking.

        Retrieves top_k * 4 candidates each from vector-similarity search and
        BM25 keyword search, merges/dedupes, then uses FastEmbed reranker to pick
        the most relevant results.  Results below the 0.5 similarity threshold
        are dropped before returning.

        ``source`` 为可选文档名/关键词过滤：定向检索某本书/文档内的切片
        （配合 rag_outline 实现 Targeted RAG——先掌握全局结构，再按需检索
        特定文档的细节）。
        """
        if self._reading_mode:
            if len(self._enabled_partitions()) >= 2:
                return self._multi_partition_reading_search(
                    query, top_k=top_k, source=source)
            return self._reading_search(query, top_k=top_k, source=source)
        # Knowledge Wiki：完全绕开向量库/KG，走 Markdown 词条 + FTS5 BM25。
        if self._rag_mode == "wiki":
            return self._wiki_search(query, top_k=top_k, source=source)
        # 知识图谱策略（local/global/hybrid/mix）对所有 RAG 模式生效：
        # 向量检索 / 极速检索 / 决策判定 / 多分区联合共用同一条图谱；
        # 图谱未构建或无召回时回退到基线检索（_base_search）。
        if self._kg_strategy != "naive":
            kg_results = self._kg_search(query, self._kg_strategy,
                                         top_k=top_k, source=source)
            if kg_results:
                logger.info("🔍 知识库检索: KG 策略 %s 命中 %d 条", self._kg_strategy,
                            len(kg_results))
                return kg_results
            logger.info("  └─ KG 策略 %s 无结果/不可用，回退基线原文检索",
                        self._kg_strategy)
        return self._base_search(query, top_k=top_k, source=source)

    def _wiki_source_path(self, source_rel: str,
                          partition: Optional[str] = None) -> str:
        if os.path.isabs(source_rel):
            return source_rel
        kb = self._knowledge_base_for(partition)
        if os.path.isdir(kb):
            return os.path.join(kb, source_rel)
        return os.path.join(os.path.dirname(kb), source_rel)

    def _load_wiki_source_chunks_index(
        self, partition: Optional[str] = None,
    ) -> Dict[str, List[Dict[str, Any]]]:
        """按分区建立 source_path → chunks 索引，避免逐文件表扫描。"""
        key = self._partition_key(partition)
        cached = self._wiki_source_chunks_index.get(key)
        if cached is not None:
            return cached
        sources: List[str] = []
        md_dir = self._markdown_dir_for(partition)
        try:
            for md_path in sorted(Path(md_dir).glob("*.md")):
                meta = _read_md_meta(str(md_path))
                rel = _safe_text_value((meta or {}).get("source"))
                if rel:
                    sources.append(self._wiki_source_path(rel, partition))
        except OSError:
            pass
        index: Dict[str, List[Dict[str, Any]]] = {}
        if sources:
            try:
                index = (self._get_store(partition) if partition
                         else self._get_store()).get_chunks_by_sources(
                    sources, limit=4000) or {}
            except Exception as e:
                logger.debug("RAG: wiki 来源切片批量索引失败: %s", e)
        self._wiki_source_chunks_index[key] = index
        return index

    def _wiki_doc_name(self, md_rel: str,
                       partition: Optional[str] = None) -> str:
        md_path = os.path.join(self._markdown_dir_for(partition), md_rel)
        meta = _read_md_meta(md_path) or {}
        return (_safe_text_value(meta.get("doc_name"))
                or _safe_text_value(meta.get("source"))
                or str(Path(md_rel).stem))

    def _wiki_outline_input(self, md_rel: str,
                            partition: Optional[str] = None) -> str:
        """两阶段第一阶段输入：目录结构 + 章节摘要 + 全书摘要。"""
        doc_name = self._wiki_doc_name(md_rel, partition)
        if not doc_name:
            return ""
        try:
            outline = self.get_document_outline(doc_name, partition) or {}
        except Exception as e:
            logger.debug("RAG: wiki 目录读取失败 %s: %s", doc_name, e)
            outline = {}
        try:
            chapters = self.get_chapter_summaries(doc_name, partition) or []
        except Exception as e:
            logger.debug("RAG: wiki 章节摘要读取失败 %s: %s", doc_name, e)
            chapters = []
        try:
            book_summary = self.get_book_summary(doc_name, partition) or ""
        except Exception as e:
            logger.debug("RAG: wiki 全书摘要读取失败 %s: %s", doc_name, e)
            book_summary = ""
        digest = _safe_text_value(outline.get("digest")).strip()
        chapter_text = ""
        for chapter in chapters:
            if not isinstance(chapter, dict):
                continue
            title = _safe_text_value(chapter.get("title")).strip()
            summary = _safe_text_value(chapter.get("summary")).strip()
            if summary:
                chapter_text += f"- {title or '章节'}: {summary}\n"
        if not digest and not chapter_text and not book_summary:
            return ""
        parts = [f"# 文档: {doc_name}", "", "## 目录结构", digest or "_(无)_", ""]
        parts += ["## 章节摘要", chapter_text.strip() or "_(无)_", ""]
        parts += ["## 全书摘要", book_summary.strip() or "_(无)_", ""]
        parts += ["只依据以上摘要提炼当前已知事实；不确定处不要补写。"]
        return "\n".join(parts)

    def _wiki_full_text_input(self, md_rel: str,
                              partition: Optional[str] = None) -> str:
        """两阶段第二阶段输入：原始文档全部文本切片（按序）。"""
        md_path = os.path.join(self._markdown_dir_for(partition), md_rel)
        meta = _read_md_meta(md_path) or {}
        source_rel = _safe_text_value(meta.get("source"))
        if not source_rel:
            return ""
        source_path = self._wiki_source_path(source_rel, partition)
        chunks = (self._load_wiki_source_chunks_index(partition).get(source_path)
                  or [])[:2000]
        if not chunks:
            return ""
        return "\n\n".join(
            f"[第 {int(c.get('chunk_index') or 0) + 1} 片]\n"
            f"{_safe_text_value(c.get('text'))}"
            for c in chunks)

    def _wiki_refine_worker(self, partition: str = "") -> None:
        """后台第二阶段：用全切片细化 draft 词条，不阻塞用户检索。"""
        from .wiki_index import WikiBuilder

        should_continue = False
        key = self._partition_key(partition)
        try:
            if self._wiki_refine_delay_seconds > 0:
                time.sleep(self._wiki_refine_delay_seconds)
            from .wiki_priority import mark_refined, prioritized_rels

            wiki_root = self._wiki_root_for(partition)
            priority_rels = prioritized_rels(wiki_root, limit=200)
            builder = WikiBuilder(
                wiki_root, self._markdown_dir_for(partition), phase="refine",
                two_stage=True, priority_rels=priority_rels,
                refine_limit=self._wiki_refine_batch,
                outline_getter=(lambda rel: self._wiki_outline_input(rel, partition))
                if partition else self._wiki_outline_input,
                full_text_getter=(lambda rel: self._wiki_full_text_input(rel, partition))
                if partition else self._wiki_full_text_input,
                source_chunk_resolver=(
                    lambda rel: self._resolve_wiki_source_chunks(rel, partition))
                if partition else self._resolve_wiki_source_chunks,
                dream_enabled=self._wiki_dream_enabled,
                dream_interval_hours=self._wiki_dream_interval_hours,
                dream_sample_size=self._wiki_dream_sample_size,
                dream_max_patches=self._wiki_dream_max_patches,
                aux_llm_getter=self._wiki_aux_llm_getter,
                main_llm_getter=self._wiki_main_llm_getter)
            stats = builder.ensure_built()
            if stats.get("refined_rels"):
                mark_refined(wiki_root, stats["refined_rels"])
            logger.info(
                "RAG Wiki 后台细化完成: partition=%s refined=%d built=%d "
                "index_rebuilt=%s priority=%d pending=%s",
                partition or "default", stats.get("refined", 0),
                stats.get("built", 0), stats.get("index_rebuilt"),
                len(priority_rels), stats.get("refine_pending"))
            should_continue = (bool(stats.get("refine_pending"))
                               and bool(stats.get("refined", 0)))
        except Exception as e:
            logger.warning("RAG Wiki 后台细化失败 %s: %s", partition, e)
        finally:
            with self._wiki_refine_lock:
                self._wiki_refine_threads.pop(key, None)
            if should_continue:
                self._schedule_wiki_refine(partition)

    def _schedule_wiki_refine(self, partition: str = "") -> None:
        key = self._partition_key(partition)
        with self._wiki_refine_lock:
            thread = self._wiki_refine_threads.get(key)
            if thread is not None and thread.is_alive():
                return
            thread = threading.Thread(
                target=self._wiki_refine_worker,
                args=(partition,) if partition else (), daemon=True,
                name=f"wiki-refine-{key or 'default'}")
            self._wiki_refine_threads[key] = thread
            thread.start()

    def _resolve_wiki_source_chunks(
        self, md_rel: str, partition: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """Markdown 缓存相对名 → 原始文档切片引用（wiki 切片级溯源）。"""
        md_path = os.path.join(self._markdown_dir_for(partition), md_rel)
        meta = _read_md_meta(md_path)
        source_rel = _safe_text_value((meta or {}).get("source"))
        if not source_rel:
            return []
        source_path = self._wiki_source_path(source_rel, partition)
        rows = (self._load_wiki_source_chunks_index(partition).get(source_path)
                or [])[:200]
        return [
            {
                "source": _safe_text_value(r.get("source")) or source_path,
                "chunk_index": int(r.get("chunk_index") or 0),
                "doc_name": os.path.basename(
                    _safe_text_value(r.get("source")) or source_path),
            }
            for r in rows
        ]

    def refresh_wiki(self, force: bool = False,
                     partition: Optional[str] = None) -> Dict[str, Any]:
        """公开的低频刷新入口：供闲时调度器/dreaming 推进 wiki 构建。

        多分区且未指定 partition 时刷新全部启用分区，返回带 ``partitions``
        明细的汇总统计；单库保持原返回结构。
        """
        scopes = ([partition] if partition else
                  [p["name"] for p in self._enabled_partitions()])
        if not scopes:
            scopes = [""]
        if len(scopes) == 1:
            return self._refresh_wiki_one(scopes[0], force=force)
        aggregate: Dict[str, Any] = {"partitions": {}, "built": 0,
                                     "skipped": 0, "refine_pending": False}
        for name in scopes:
            stats = self._refresh_wiki_one(name, force=force)
            aggregate["partitions"][name] = stats
            for k in ("built", "skipped", "drafts", "refined"):
                aggregate[k] = int(aggregate.get(k, 0)) + int(stats.get(k, 0))
            aggregate["refine_pending"] = (bool(aggregate["refine_pending"])
                                           or bool(stats.get("refine_pending")))
        return aggregate

    def _refresh_wiki_one(self, partition: str = "",
                          force: bool = False) -> Dict[str, Any]:
        key = self._partition_key(partition)
        now = time.monotonic()
        if (not force
                and now - float(self._wiki_last_refresh.get(key, 0.0)) < 300):
            return {}
        self._wiki_last_refresh[key] = now
        if partition:
            return (self._ensure_wiki_built(force=True, partition=partition)
                    if force else self._ensure_wiki_built(partition=partition))
        return self._ensure_wiki_built(force=True) if force else self._ensure_wiki_built()

    def _ensure_wiki_built(self, force: bool = False,
                           partition: Optional[str] = None) -> Dict[str, Any]:
        """确保指定分区的 wiki 词条/质检/FTS5 索引为最新。"""
        from .wiki_index import WikiBuilder

        root = self._wiki_root_for(partition)
        md_dir = self._markdown_dir_for(partition)
        builder = WikiBuilder(
            root, md_dir,
            two_stage=self._wiki_two_stage,
            outline_getter=(lambda rel: self._wiki_outline_input(rel, partition))
            if partition else self._wiki_outline_input,
            full_text_getter=(lambda rel: self._wiki_full_text_input(rel, partition))
            if partition else self._wiki_full_text_input,
            dream_enabled=self._wiki_dream_enabled,
            dream_interval_hours=self._wiki_dream_interval_hours,
            dream_sample_size=self._wiki_dream_sample_size,
            dream_max_patches=self._wiki_dream_max_patches,
            aux_llm_getter=self._wiki_aux_llm_getter,
            main_llm_getter=self._wiki_main_llm_getter,
            source_chunk_resolver=(
                lambda rel: self._resolve_wiki_source_chunks(rel, partition))
            if partition else self._resolve_wiki_source_chunks)
        try:
            stats = builder.ensure_built(force=force)
        except Exception as e:
            logger.warning("RAG Wiki 构建失败，尝试读取已有索引: %s", e)
            stats = {"client": "failed"}
        if stats.get("refine_pending"):
            if partition:
                self._schedule_wiki_refine(partition)
            else:
                self._schedule_wiki_refine()
        logger.info(
            "🔍 Wiki 构建/校验: 构建=%d 跳过=%d 模型=%s",
            stats.get("built", 0), stats.get("skipped", 0),
            stats.get("client", "unknown"))
        organized = stats.get("organized") or {}
        findings = organized.get("findings") or {}
        hard_findings = {k: v for k, v in findings.items()
                         if k != "oversized" and v}
        if hard_findings:
            logger.warning("  ├─ Wiki 质检发现待处理项: %s", hard_findings)
        elif stats.get("lint_summary"):
            logger.info("  ├─ Wiki 质检通过（仅记录摘要）")
        return stats

    def _wiki_partition_names(self, partition: Optional[str] = None) -> List[str]:
        if partition:
            if self._partition_spec(partition) is None and partition not in ("",):
                # 单库默认分区名也允许透传；未知分区不应静默变默认库。
                default = self._enabled_partitions()
                if not any(str(p.get("name")) == partition for p in default):
                    raise ValueError(f"分区不存在或未启用: {partition}")
            return [partition]
        parts = self._enabled_partitions()
        return [str(p.get("name") or "") for p in parts] or [""]

    def _wiki_search_one(
        self, query: str, top_k: int, source: Optional[str],
        partition: str,
    ) -> List[Dict[str, Any]]:
        from .wiki_index import WikiStore

        stats = self.refresh_wiki(partition=partition)
        results = WikiStore(self._wiki_root_for(partition)).search(
            query, top_k=top_k, source=source)
        for item in results:
            item["partition"] = partition
        if results:
            hot_rels = self._record_wiki_hotspots(
                query, results, [], partition)
            if hot_rels:
                self._schedule_wiki_refine(partition)
        return results

    def _wiki_search(
        self,
        query: str,
        top_k: int = 5,
        source: Optional[str] = None,
        partition: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """Knowledge Wiki 模式：按分区构建/检索并跨库融合。"""
        from .multi_search import fuse_partition_results

        names = self._wiki_partition_names(partition)
        t0 = time.monotonic()
        if len(names) == 1:
            return self._wiki_search_one(query, top_k, source, names[0])
        per: Dict[str, List[Dict[str, Any]]] = {}
        for name in names:
            try:
                results = self._wiki_search_one(query, top_k, source, name)
            except Exception as e:
                logger.warning("RAG Wiki 分区 %r 检索失败: %s", name, e)
                results = []
            for r in results:
                r["_partition"] = name
            per[name] = results
        fused = fuse_partition_results(per, {}, top_k=top_k)
        logger.info("  └─ Wiki 多分区检索完成: %d 条 (%.3fs)",
                    len(fused), time.monotonic() - t0)
        return fused

    def _wiki_dual_search_one(
        self,
        query: str,
        top_k: int = 5,
        source: Optional[str] = None,
        partition: str = "",
    ) -> Dict[str, Any]:
        from .wiki_index import WikiStore

        t0 = time.monotonic()
        stats = self.refresh_wiki(partition=partition)
        wiki_limit = max(3, min(int(top_k or 5), 20))
        wiki_results = WikiStore(self._wiki_root_for(partition)).search(
            query, top_k=wiki_limit, source=source)

        where = None
        if source:
            where = f"source LIKE '%{_escape_like(source)}%' ESCAPE '\\'"
        store = (self._get_store(partition) if partition else self._get_store())
        try:
            chunk_results = store.search_fts(
                query, top_k=3, where=where) or []
        except Exception as e:
            logger.warning("RAG Wiki 双轨检索: 原切片 BM25 失败: %s", e)
            chunk_results = []

        # wiki 命中词条的来源切片 → 用权威切片库回填原文，供气泡与核心句使用。
        refs: List[Dict[str, Any]] = []
        seen_refs = set()
        for wiki in wiki_results[:3]:
            for ref in wiki.get("source_chunks") or []:
                if not isinstance(ref, dict):
                    continue
                try:
                    idx = int(ref.get("chunk_index"))
                except (TypeError, ValueError):
                    continue
                src = _safe_text_value(ref.get("source"))
                key = (src, idx)
                if not src or key in seen_refs:
                    continue
                if source and source.strip() not in src \
                        and source.strip() not in os.path.basename(src):
                    continue
                seen_refs.add(key)
                refs.append({"source": src, "chunk_index": idx})
                if len(refs) >= 12:
                    break
            if len(refs) >= 12:
                break
        by_source: Dict[str, List[int]] = {}
        for ref in refs:
            by_source.setdefault(ref["source"], []).append(ref["chunk_index"])
        source_chunks: List[Dict[str, Any]] = []
        try:
            for src, indices in by_source.items():
                rows = store.get_chunks_by_source_indices(src, indices) or {}
                for idx in sorted(indices):
                    row = rows.get(idx)
                    if not row:
                        continue
                    source_chunks.append({
                        "source": src, "chunk_index": idx,
                        "doc_name": os.path.basename(src),
                        "text": _safe_text_value(row.get("text")),
                        "score": 0.0, "origin": "wiki_source",
                        "partition": partition,
                    })
        except Exception as e:
            logger.warning("RAG Wiki 双轨检索: 来源切片回填失败: %s", e)

        core_items: List[Dict[str, Any]] = []
        core_seen = set()
        for item in list(chunk_results[1:3]) + source_chunks:
            src = _safe_text_value(item.get("source"))
            try:
                idx = int(item.get("chunk_index"))
            except (TypeError, ValueError):
                continue
            key = (src, idx)
            if not src or key in core_seen:
                continue
            core_seen.add(key)
            core_items.append(item)
        hot_rels = self._record_wiki_hotspots(
            query, wiki_results, chunk_results, partition)
        if hot_rels:
            self._schedule_wiki_refine(partition)
        logger.info(
            "  └─ Wiki 双轨检索[%s]: wiki=%d 切片=%d 来源切片=%d 核心句=%d "
            "热点=%d (%.3fs)",
            partition or "default", len(wiki_results), len(chunk_results),
            len(source_chunks), len(core_items), len(hot_rels),
            time.monotonic() - t0)
        return {
            "wiki": wiki_results, "chunks": chunk_results,
            "source_chunks": source_chunks, "core_items": core_items,
            "stats": stats,
        }

    def wiki_dual_search(
        self,
        query: str,
        top_k: int = 5,
        source: Optional[str] = None,
        partition: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Wiki 双轨检索：单库直返；多库逐库检索后融合全部结果类别。"""
        from .multi_search import fuse_partition_results

        names = self._wiki_partition_names(partition)
        if len(names) == 1:
            return self._wiki_dual_search_one(query, top_k, source, names[0])

        per_wiki: Dict[str, List[Dict[str, Any]]] = {}
        per_chunks: Dict[str, List[Dict[str, Any]]] = {}
        per_source: Dict[str, List[Dict[str, Any]]] = {}
        stats: Dict[str, Any] = {"partitions": {}, "refine_pending": False}
        for name in names:
            try:
                bundle = self._wiki_dual_search_one(query, top_k, source, name)
            except Exception as e:
                logger.warning("RAG Wiki 双轨检索分区 %r 失败: %s", name, e)
                bundle = {"wiki": [], "chunks": [], "source_chunks": [],
                          "core_items": [], "stats": {}}
            for key, bucket in (("wiki", per_wiki), ("chunks", per_chunks),
                                ("source_chunks", per_source)):
                for item in bundle.get(key) or []:
                    item["_partition"] = name
                bucket[name] = bundle.get(key) or []
            stats["partitions"][name] = bundle.get("stats") or {}
            stats["refine_pending"] = (bool(stats["refine_pending"])
                                       or bool((bundle.get("stats") or {})
                                               .get("refine_pending")))
        wiki = fuse_partition_results(
            per_wiki, {}, top_k=max(3, min(int(top_k or 5), 20)))
        chunks = fuse_partition_results(per_chunks, {}, top_k=3)
        source_chunks = fuse_partition_results(per_source, {}, top_k=12)
        core_items = list(chunks[1:3]) + source_chunks
        return {"wiki": wiki, "chunks": chunks,
                "source_chunks": source_chunks, "core_items": core_items,
                "stats": stats}

    def _record_wiki_hotspots(
        self,
        query: str,
        wiki_results: List[Dict[str, Any]],
        chunk_results: List[Dict[str, Any]],
        partition: str = "",
    ) -> List[str]:
        """记录双轨命中来源，供第二阶段 refine / dreaming 优先处理。"""
        try:
            from .wiki_priority import record_hits

            result = record_hits(
                self._wiki_root_for(partition), wiki_results,
                chunk_results, query=query)
            return list(result.get("hits") or [])
        except Exception as e:
            logger.debug("RAG Wiki 热点记录失败: %s", e)
            return []

    def _base_search(
        self,
        query: str,
        top_k: int = 5,
        source: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """基线检索（不含知识图谱）：按当前模式分发。

        决策判定 / 多分区联合 / 单库混合检索三条路径，供 ``search`` 在图谱
        策略未命中时回退，也供 KG 的 mix 策略做原文 chunk 直召。
        """
        if self._rag_mode == "decision":
            return self._decision_search(query, source=source)
        # 多知识分区联合检索（启用分区 ≥2）：全库粗筛 → RRF 融合 → 模式精排 /
        # 判定模式（决策模型路由选库 + 融合后判定），见 _multi_partition_search。
        if len(self._enabled_partitions()) >= 2:
            return self._multi_partition_search(query, top_k=top_k, source=source)
        t0 = time.monotonic()
        store = self._get_store()
        store_count = store.count()
        if store_count == 0:
            logger.info("🔍 知识库检索: 向量库为空，无结果返回 (查询=%r)", query[:60])
            return []
        # 知识图谱策略已在 search() 入口统一分发（对所有模式生效），
        # 这里只做基线混合检索。
        # 构造 SQL 过滤条件：source 字段存完整路径，用 LIKE 匹配文档名。
        where = None
        if source:
            where = f"source LIKE '%{_escape_like(source)}%' ESCAPE '\\'"
            logger.info("  ├─ 定向检索: 限定来源包含 %r", source)
        logger.info(
            "🔍 知识库检索开始: 查询=%r 目标结果数=%d 向量库总量=%d",
            query[:80], top_k, store_count,
        )
        logger.info("  ├─ 混合初检: 向量相似度 + BM25 关键词, 各取 top %d 候选", top_k * 4)
        # 两条路径都走 search_with_rerank：关闭精排时仍保留向量 + BM25 的
        # RRF 融合。旧实现退回 store.search() 是**纯向量**，中文关键词/专名/
        # 书名等 BM25 强项整条通道消失，日志却仍宣称「混合检索」。
        results = store.search_with_rerank(
            query, top_k=top_k, where=where,
            min_similarity=self._min_similarity,
            use_reranker=self._rerank_enabled,
        )
        if not self._rerank_enabled:
            logger.info("  ├─ 重排序已在配置中关闭 (rag_rerank_enabled=false)，"
                        "跳过 reranker，保留向量 + BM25 的 RRF 融合排序")
        t_total = time.monotonic() - t0
        if results:
            logger.info("  └─ ✅ 检索完成: 返回 %d 条结果 (耗时 %.2fs)", len(results), t_total)
            for i, r in enumerate(results, 1):
                # 循环变量不能叫 source：会覆盖函数形参 source（定向检索
                # 过滤条件），后续任何对它的引用都会拿到最后一条结果的文件名。
                src_name = os.path.basename(r.get("source") or "")
                score = r.get("score") or 0
                text_preview = (r.get("text") or "")[:80].replace("\n", " ")
                logger.info("      [%d] %s (相关度: %.4f) | %s...", i, src_name, score, text_preview)
        else:
            logger.info("  └─ ⚠ 检索完成: 无匹配结果 (耗时 %.2fs)", t_total)
        return results

    def _multi_partition_search(
        self,
        query: str,
        top_k: int = 5,
        source: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """多分区联合检索（vector/fast 模式）。

        两条路径（由「多库联合检索使用判定模式」开关分发）：

        默认（开关关）：**BM25 快筛可用库**（问句在库内零 BM25 命中的分区
        不参与粗筛，避免污染候选池；全部零命中时保留全库兜底）→ 每个可用
        分区各粗筛 ``COARSE_PER_LIB`` 条候选
        （各库向量 + BM25 混合检索，库级屏蔽 reranker 避免 N 库 × 精排长停顿）
        → 全库候选加权 RRF 融合（无路由，等权）取前 ``FUSION_POOL`` 条
        → **沿用本模式原有精排方案**：vector = 对融合候选做一次 reranker
        交叉编码精排；fast = 各库粗筛内已含二值量化两段式精排（rag_mode=fast
        强制开启），融合序即精排序 → 最终取前 ``MULTI_FINAL_TOP`` 条。

        判定模式（开关开）：路由（决策模型判定去哪些库）→ 命中库各粗筛
        ``COARSE_PER_LIB`` 条 → RRF 融合取前 ``FUSION_POOL`` 条 → 决策模型
        对融合候选一次批量判定 → 取前 ``MULTI_FINAL_TOP`` 条。
        """
        from .decision_model import get_decision_model
        from .multi_search import (
            COARSE_PER_LIB, FUSION_POOL, MULTI_FINAL_TOP,
            fuse_partition_results, multi_decision_search, route_partitions,
        )

        t0 = time.monotonic()
        partitions = self._enabled_partitions()
        where = None
        if source:
            where = f"source LIKE '%{_escape_like(source)}%' ESCAPE '\\'"
        logger.info("🌐 多分区联合检索 (%s): 查询=%r 分区 %d 个, 判定模式=%s",
                    self._rag_mode, query[:60], len(partitions),
                    "开" if self._multi_decision_mode else "关")

        # ---- 判定模式：路由选库 → 各库粗筛 → 融合 → 决策模型判定 → top3 ----
        model = None
        if self._multi_decision_mode:
            try:
                model = get_decision_model(self._decision_backend,
                                           self._decision_model_path)
            except Exception as e:
                logger.warning("  └─ ⚠ 决策模型获取失败: %s", e)
                model = None
            if model is not None:
                routed = route_partitions(
                    query, partitions, model,
                    hit_probe=lambda p: bool(self._get_store(p["name"]).search_fts(
                        query, top_k=1)))
                route_scores = {str(p.get("name") or ""): s for p, s in routed}
                logger.info("  ├─ 分区路由命中 %d/%d 库", len(routed),
                            len(partitions))

                def _fetch_hybrid(name: str) -> List[Dict[str, Any]]:
                    # 各库粗筛 = 原混合检索（vector+BM25），库级屏蔽 reranker：
                    # 精排统一移到融合后的决策模型批量判定
                    return self._get_store(name).search_with_rerank(
                        query, top_k=COARSE_PER_LIB, where=where,
                        min_similarity=self._min_similarity,
                        use_reranker=False) or []

                try:
                    results = multi_decision_search(
                        self, query, routed, model,
                        fetch_candidates=_fetch_hybrid,
                        use_core_sentences=self._decision_use_core,
                        core_top=self._decision_core_top,
                    )
                except Exception as e:
                    logger.warning("  └─ ⚠ 多库判定检索失败，回退融合排序: %s", e)
                    results = []
                logger.info("  └─ ✅ 多分区判定检索完成: 返回 %d 条 (耗时 %.2fs)",
                            len(results), time.monotonic() - t0)
                for i, r in enumerate(results, 1):
                    logger.info("      [%d] %s@%s (判定分: %.4f) | %s...", i,
                                r.get("partition", "?"),
                                os.path.basename(r.get("source") or ""),
                                r.get("score") or 0,
                                (r.get("text") or "")[:60].replace("\n", " "))
                return results
            # 模型不可用 → 落入默认融合路径（等权全库检索，不中断）

        # ---- 默认：BM25 快筛可用库 → 全库粗筛 20 → RRF 等权融合前 20 ----
        # ----           → 模式精排 → top3                              ----
        # BM25 快筛：问句在库内零 BM25 命中的分区完全不相关，不参与粗筛——
        # 免得其候选污染融合池。全部零命中（纯语义问句/专名不在词表）时保留
        # 全库兜底，保证检索永远有落点。
        usable: List[Dict[str, Any]] = []
        for p in partitions:
            name = str(p.get("name") or "")
            try:
                hit = bool(self._get_store(name).search_fts(query, top_k=1))
            except Exception as e:
                logger.warning("  └─ ⚠ 分区 %r BM25 快筛失败: %s", name, e)
                hit = False
            if hit:
                usable.append(p)
        if usable and len(usable) < len(partitions):
            logger.info("  ├─ BM25 快筛可用库: %d/%d（零命中库已排除: %s）",
                        len(usable), len(partitions), ", ".join(
                            str(p.get("name")) for p in partitions
                            if p not in usable))
            partitions = usable
        elif not usable:
            logger.info("  ├─ BM25 快筛: 各库均零命中（纯语义问句），保留全库粗筛")
        per_partition: Dict[str, List[Dict[str, Any]]] = {}
        for p in partitions:
            name = str(p.get("name") or "")
            try:
                results = self._get_store(name).search_with_rerank(
                    query, top_k=COARSE_PER_LIB, where=where,
                    min_similarity=self._min_similarity,
                    use_reranker=False,  # 精排统一移到融合后（一次性）
                ) or []
            except Exception as e:
                logger.warning("  └─ ⚠ 分区 %r 检索失败: %s", name, e)
                results = []
            for r in results:
                r["_partition"] = name
            per_partition[name] = results
        # 无路由 → route_scores 空 → 各库等权（fuse 内部默认 1.0）
        fused = fuse_partition_results(per_partition, {},
                                       top_k=FUSION_POOL)
        # ---- 模式精排 ----
        if self._rag_mode == "vector" and self._rerank_enabled and fused:
            # vector 模式：对融合候选做**一次** reranker 交叉编码精排
            # （单库语义阈值同样适用；reranker 不可用时自动回退向量距离排序）
            store = self._get_store()
            logger.info("  ├─ 融合后精排: reranker 对 %d 条融合候选交叉编码打分",
                        len(fused))
            fused = store.rerank(query, fused, top_k=MULTI_FINAL_TOP,
                                 min_similarity=self._min_similarity)
            for r in fused:
                r["partition"] = r.pop("_partition",
                                       r.get("partition", ""))
        elif fused:
            # fast 模式：二值量化两段式精排已在各库粗筛内完成（rag_mode=fast
            # 强制开启），reranker 关闭/其它模式直接按融合序取 top3
            fused = fused[:MULTI_FINAL_TOP]
            for r in fused:
                r["partition"] = r.pop("_partition",
                                       r.get("partition", ""))
        logger.info("  └─ ✅ 多分区检索完成: 返回 %d 条 (耗时 %.2fs)",
                    len(fused), time.monotonic() - t0)
        for i, r in enumerate(fused, 1):
            logger.info("      [%d] %s@%s (分: %.4f) | %s...", i,
                        r.get("partition", "?"),
                        os.path.basename(r.get("source") or ""),
                        r.get("score") or r.get("fusion_score") or 0,
                        (r.get("text") or "")[:60].replace("\n", " "))
        return fused

    def _multi_decision_search(
        self,
        query: str,
        partitions: List[Dict[str, Any]],
        source: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """多库联合判定检索：路由 → 各库 BM25 粗筛 → 融合 → 判定 → Top3。

        实现委托 multi_search.multi_decision_search（先融合后判定）。
        """
        from .decision_model import get_decision_model
        from .multi_search import multi_decision_search, route_partitions

        model = None
        try:
            model = get_decision_model(self._decision_backend,
                                       self._decision_model_path)
        except Exception as e:
            logger.warning("  └─ ⚠ 决策模型获取失败: %s", e)
            model = None
        routed = route_partitions(
            query, partitions, model,
            hit_probe=lambda p: bool(self._get_store(p["name"]).search_fts(
                query, top_k=1)))
        where = None
        if source:
            where = f"source LIKE '%{_escape_like(source)}%' ESCAPE '\\'"
            logger.info("  ├─ 定向检索: 限定来源包含 %r", source)
        return multi_decision_search(
            self, query, routed, model,
            coarse_k=self._decision_coarse_k,
            use_core_sentences=self._decision_use_core,
            core_top=self._decision_core_top,
            where=where)

    def _multi_partition_reading_search(
        self, query: str, top_k: int = 5, source: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        from .multi_search import fuse_partition_results

        per: Dict[str, List[Dict[str, Any]]] = {}
        for p in self._enabled_partitions():
            name = str(p.get("name") or "")
            try:
                results = self._reading_search(
                    query, top_k=top_k, source=source, partition=name)
            except Exception as e:
                logger.warning("RAG 阅读模式分区 %r 检索失败: %s", name, e)
                results = []
            for r in results:
                r["_partition"] = name
            per[name] = results
        return fuse_partition_results(per, {}, top_k=top_k)

    def _reading_search(self, query: str, top_k: int = 5,
                        source: Optional[str] = None,
                        partition: Optional[str] = None,
                        ) -> List[Dict[str, Any]]:
        """检索阅读模式：ColBERT BM25 + 中心向量 RRF 粗筛 + MaxSim 精排。"""
        store = (self._get_reading_store(partition=partition) if partition
                 else self._get_reading_store())
        if store is None:
            return []
        t0 = time.monotonic()
        try:
            stats = store.stats()
        except Exception as e:
            logger.warning("RAG 阅读模式: 读取 ColBERT store 失败: %s", e)
            return []
        if not stats.get("documents"):
            logger.info("🔍 阅读模式检索: ColBERT 库为空，无结果")
            return []
        top_k = max(1, min(int(top_k or self._reading_top_n), 30))
        logger.info(
            "🔍 阅读模式检索: query=%r top_k=%d coarse=%d ann=%s min_score=%.2f",
            query[:80], top_k, self._reading_coarse_k, self._reading_use_ann,
            self._reading_min_score)
        hits = store.search(
            query, top_k=top_k, coarse_k=self._reading_coarse_k,
            include_content=True, max_content_chars=10_000_000,
            source=source or "", use_ann=self._reading_use_ann,
            min_score=self._reading_min_score)
        if not hits:
            logger.info(
                "  └─ 阅读模式检索: 无切片达到相关度门限 %.2f（每查询词平均相似度, 总耗时 %.3fs）",
                self._reading_min_score, time.monotonic() - t0)
        out: List[Dict[str, Any]] = []
        for h in hits:
            out.append({
                "text": h.get("content") or "",
                "source": h.get("source") or "",
                "chunk_index": h.get("chunk_index", 0),
                "score": h.get("score", 0.0),
                "score_per_token": h.get("score_per_token", 0.0),
                "doc_id": h.get("doc_id", ""),
                "title": h.get("title", ""),
                "reading_mode": True,
            })
        logger.info(
            "  └─ 阅读模式检索完成: 返回 %d 个长切片 (总耗时 %.3fs, 分阶段明细见 ⏱ 行)",
            len(out), time.monotonic() - t0)
        return out

    def _decision_search(self, query: str,
                         source: Optional[str] = None
                         ) -> List[Dict[str, Any]]:
        """决策判定模式：BM25 粗筛 → 字符级 BM25 核心句 → 决策模型判定。"""
        # 多分区联合：各库 BM25 粗筛 → 加权 RRF 融合取前 20 → 判定模型对
        # 核心句一次批量评判 → 取最高 3（multi_search.multi_decision_search）。
        partitions = self._enabled_partitions()
        if len(partitions) >= 2:
            return self._multi_decision_search(query, partitions, source=source)
        t0 = time.monotonic()
        store = self._get_store()
        try:
            store_count = store.count()
        except Exception as e:
            logger.warning("RAG 决策判定模式: 读取向量库失败: %s", e)
            return []
        if store_count == 0:
            logger.info("🔍 决策判定模式检索: 向量库为空，无结果返回")
            return []
        logger.info(
            "🔍 决策判定模式检索: query=%r coarse_k=%d 核心句=%s(%d) "
            "TopN=%d 模型=%s/%s",
            query[:80], self._decision_coarse_k,
            "开" if self._decision_use_core else "关", self._decision_core_top,
            self._decision_top_n, self._decision_backend,
            self._decision_model_path or "(默认 Meteor-0.8B)")
        # 定向检索（source 过滤）与向量路径同款 SQL：source 字段存完整路径，
        # 用 LIKE 匹配文档名（配合 rag_outline 的 Targeted RAG）。
        where = None
        if source:
            where = f"source LIKE '%{_escape_like(source)}%' ESCAPE '\\'"
            logger.info("  ├─ 定向检索: 限定来源包含 %r", source)
        # 模型不可用（加载失败）时传 None：decision_search 自动回退字符 BM25
        # 句分聚合排序，检索不崩、精度降级。
        model = None
        if self._rag_mode == "decision":
            try:
                from .decision_model import get_decision_model
                model = get_decision_model(
                    self._decision_backend, self._decision_model_path)
            except Exception as e:
                logger.warning("  └─ ⚠ 决策模型获取失败: %s", e)
                model = None

        class _Cfg:  # 轻量参数对象，对齐 decision_search 的 dot-access 契约
            coarse_k = self._decision_coarse_k
            use_core_sentences = self._decision_use_core
            core_top = self._decision_core_top
            top_n = self._decision_top_n

        results = decision_search(store, query, _Cfg, model, where=where)
        logger.info(
            "  └─ ✅ 决策判定检索完成: 返回 %d 条结果 (总耗时 %.3fs)",
            len(results), time.monotonic() - t0)
        return results

    def search_formatted(
        self,
        query: str,
        top_k: int = 5,
        source: Optional[str] = None,
        max_chars_per_result: int = 1500,
        max_total_chars: int = 8000,
    ) -> str:
        """Search and return formatted results as a string.

        Each result's text is truncated to ``max_chars_per_result`` and the
        total output is capped at ``max_total_chars`` to avoid blowing up the
        LLM context window with oversized chunks (some documents produce very
        long chunks, which previously caused ``exceed_context_size_error``).

        ``source`` 为可选文档名过滤（定向检索某本书）。
        """
        results = self.search(query, top_k, source=source)
        if not results:
            return (
                "（知识库中未找到与该查询相关的内容。"
                "若是想了解知识库整体有哪些资料，请改用 "
                "rag_tools(op=\"outline\")（不带 book_name）列出全部文档；"
                "若是检索词太偏，可换用资料中可能出现的措辞重试。）"
            )

        head = f"从知识库检索到 {len(results)} 条相关内容（已重排序）：\n"
        lines = [head]
        total = len(head) + 1
        for i, r in enumerate(results, 1):
            # 回退结果（向量排序）可能缺键，直接下标会 KeyError 打断整个工具
            # 调用；用 .get() 兜底。
            src_name = os.path.basename(r.get("source") or "")
            header = f"### [{i}] 来源: {src_name} (相关度: {(r.get('score') or 0):.4f})"
            text = r.get("text") or ""
            if len(text) > max_chars_per_result:
                text = text[:max_chars_per_result] + "…"
            # 追加前预估：旧实现在 append 之后才判断，单条最长 1500 字会把
            # 8000 上限撑到 ~9500 字，工具层 200k 兜底对此毫不起作用。
            block = len(header) + 1 + len(text) + 1 + 1
            if total + block > max_total_chars:
                lines.append("…（结果过长，已截断）")
                break
            lines.append(header)
            lines.append(text)
            lines.append("")
            total += block
        return "\n".join(lines)

    # ------------------------------------------------------------------
    # 切片阅读器（检索即展示：气泡点开查看原文 + 前/后翻页）
    # ------------------------------------------------------------------

    def get_chunk_window(self, source: str,
                         chunk_index: Any) -> Dict[str, Any]:
        """返回当前切片 + 同文档前/后各一片。

        ``{"current": {...}, "prev": {...}|None, "next": {...}|None}``；
        文档首/末片时对应方向为 None。只读取已存在的 store（不在 UI 线程
        触发懒加载/重模型初始化）；源文件已删除或切片已变更时返回空 dict，
        由调用方回退到气泡里携带的文本。
        """
        try:
            idx = int(chunk_index)
        except (TypeError, ValueError):
            return {}
        if getattr(self, "_reading_mode", False):
            store = self._get_reading_store()
            if store is None or not source:
                return {}
            return store.get_chunk_window(source, idx)
        store = getattr(self, "_store", None)
        if store is None or not source:
            return {}
        try:
            rows = store.get_chunks_by_source_indices(
                source, [idx - 1, idx, idx + 1])
        except Exception as e:
            logger.warning("RAG: 读取切片窗口失败: %s", e)
            return {}
        cur = rows.get(idx)
        if cur is None:
            return {}
        return {"current": cur, "prev": rows.get(idx - 1),
                "next": rows.get(idx + 1)}

    # ------------------------------------------------------------------
    # Meta-context + Targeted RAG (文档缩略版本)
    # ------------------------------------------------------------------

    def _cache_md_path(self, source: str) -> str:
        """源文件 → 它对应的 Markdown 缓存文件路径。

        与 ingest 里的命名规则保持一致（``_safe_filename(rel) + ".md"``），
        删除清理时才能定位到该删哪个缓存（此时源文件已不存在，只能算出来）。
        """
        try:
            rel = os.path.relpath(source, self._knowledge_base)
        except ValueError:      # 不同盘符（Windows）
            rel = os.path.basename(source)
        return os.path.join(self._markdown_dir, _safe_filename(rel) + ".md")

    def build_and_store_digest(
        self,
        doc_name: str,
        markdown: str,
        md_path: str = "",
        digest: Optional[str] = None,
        chapters: Optional[list] = None,
        source: str = "",
        mode: Optional[bool] = None,
        summary_chapters: Optional[list] = None,
        partition: Optional[str] = None,
    ) -> str:
        """Build a document's digest (缩略版本) and store it in the metadata table.

        The digest is the document's 目录结构（标题层级），不含逐章摘要——避免
        对每章调用 LLM 带来的慢速与空结果问题。标题层级已足以作为 Targeted RAG
        的全局结构元信息。

        ``markdown`` 只用于**构建**目录结构，不会写入元数据表（全文已缓存在
        ``rag/documents/*.md``，表内再存一份是第三份冗余且会被全量载入内存）。

        ``digest`` / ``chapters`` 允许调用方传入已计算好的结果（批量重刷场景
        里 build_digest 的标题提取很昂贵，避免算两遍）。
        """
        if chapters is None:
            digest, chapters = build_digest(markdown)
        # 兜底：纯文本解析结果（如 PDF OCR）通常没有 Markdown 标题，提取不到
        # 任何章节。此时用文档名作为最小缩略版本，避免 rag_outline 返回空目录。
        if not chapters:
            # 无标题文档：目录、chapters JSON、摘要输入统一用文件名作为单章，
            # 避免 digest 有条目而 chapters JSON 为空的长期不一致。
            fallback_title = os.path.basename(doc_name)
            chapters = [{"level": 1, "title": fallback_title, "text": markdown}]
            digest = f"# 目录\n\n{fallback_title}"
            if summary_chapters is None:
                summary_chapters = chapters
        # Serialize chapters (title + level) for targeted retrieval.
        # 兼容两种形态：正常路径（build_digest）传 Chapter 对象；电子书快速
        # 路径（ebook_parser）传 [{"level": int, "title": str}] 的 dict 列表。
        def _chapter_to_dict(c):
            if isinstance(c, dict):
                return {"level": c.get("level"), "title": c.get("title")}
            return {"level": c.level, "title": c.title}
        chapters_json = json.dumps(
            [_chapter_to_dict(c) for c in chapters],
            ensure_ascii=False,
        )
        # digest 归属当前同步模式：阅读模式写 ColBERT doc_meta 表，普通模式
        # 写 VectorStore documents 表——两模式各存各读，阅读模式同步不再往
        # 普通表写「有目录、无向量」的孤儿行。``mode`` 供批量对账场景显式
        # 指定归属（ensure_digests 按 manifest 条目的历史模式写入）。
        reading = self._reading_mode if mode is None else bool(mode)
        if reading:
            # 跨模式补做（普通模式引擎为历史阅读条目写回归属库）必须 force：
            # _get_reading_store() 默认在普通模式返回 None，会在这里抛
            # RuntimeError 被逐文件 except 吞掉，digest 永远写不回。副作用仅
            # 是建出空 ColBERT 库/空表（不加载 587MB 模型），可接受。
            rs = (self._get_reading_store(force=True, partition=partition)
                  if partition else self._get_reading_store(force=True))
            if rs is None:
                raise RuntimeError("检索阅读模式 store 不可用")
            if not source:
                # doc_meta.doc_id = sha1(source) 必须与切片表同源；调用方
                # （chapter_summarizer 的对账路径）拿不到 source 时按 doc_name
                # 反查，否则会产生删除/迁移清不掉的孤儿 meta 行。
                try:
                    source = rs.resolve_source(doc_name)
                except Exception:
                    source = ""
            rs.upsert_doc_meta(
                doc_name=doc_name, digest=digest, chapters=chapters_json,
                md_path=md_path, source=source)
        else:
            store = self._get_store(partition) if partition else self._get_store()
            # 存完整 doc_name（通常是相对路径）：basename 会让不同目录下的同名
            # 文件在 documents 表里共用 doc_id 互相覆盖。doc_name 列同时承担
            # rag_outline 的展示与按名检索（含 basename/子串匹配），存相对路径
            # 不影响这两种用法。
            store.upsert_document(
                doc_name=doc_name,
                digest=digest,
                chapters=chapters_json,
                md_path=md_path,
            )
        # 入库内联摘要：切片入库完成后立即用本地核心句方案生成本书的
        # 章节摘要 + 全书摘要，写入 chapter_summaries.json 供 rag_outline
        # 即刻使用（空闲调度器保留作缺失补充，会按指纹/idx 自动跳过已生成的书）。
        # 仅 markdown 非空时执行（对账路径传 markdown="" 会被函数内跳过）。
        if markdown and (md_path or source):
            try:
                from .chapter_summarizer import build_book_summaries_inline
                build_book_summaries_inline(
                    self._workspace, doc_name, markdown,
                    state_dir=(self._rag_dir_for(partition) if partition
                               else self._rag_dir),
                    md_path=md_path, source=source,
                    chapters_override=summary_chapters)
            except Exception as e:
                logger.warning("入库内联摘要（导入/调用）失败，不影响入库: %s", e)
        return digest

    def get_document_outline(self, doc_name: str,
                             partition: Optional[str] = None) -> Optional[Dict[str, Any]]:
        """Return a document's stored digest + chapter list by (partial) name.

        The full markdown is no longer persisted in the metadata table; use
        the returned ``md_path`` (or the on-disk ingest cache) to read it.

        按模式分流：阅读模式读 ColBERT doc_meta 表，普通模式读 VectorStore
        documents 表。
        """
        if self._reading_mode:
            rs = (self._get_reading_store(partition=partition) if partition
                  else self._get_reading_store())
            return rs.get_doc_meta(doc_name) if rs is not None else None
        store = self._get_store(partition) if partition else self._get_store()
        return store.get_document_digest(doc_name)

    def delete_document(self, name: str) -> bool:
        """删除指定文档（按名/子串匹配）：元数据 + 向量 chunks + markdown 缓存。

        供 MCP 工具 ``delete_document`` / ``forget_context`` 复用，实现「知识遗忘」：
        彻底移除文档在向量库、倒排索引与磁盘缓存中的全部痕迹，使后续检索不再
        召回该文档内容。返回是否确有记录被删除。

        按模式分流 + 无条件双删：本模式的库必定删；另一模式的库有残留也
        一并清（防跨模式遗留可检索的旧副本）。阅读模式没有普通 chunks，
        KG 证据清理自然为空操作。
        """
        rs = self._get_reading_store(force=True)
        if self._reading_mode:
            info = rs.get_doc_meta(name) if rs is not None else None
            md_path = info.get("md_path") if info else None
            if rs is not None:
                rs.delete_matching(name)    # 三表 + doc_meta 一并删
            if md_path and os.path.isfile(md_path):
                try:
                    os.remove(md_path)
                except OSError as e:
                    logger.warning("删除文档 markdown 缓存失败: %s", e)
            logger.info("🗑 已删除文档（知识遗忘, 阅读模式）: %s", name)
            return info is not None
        store = self._get_store()
        info = store.get_document_digest(name)
        md_path = info.get("md_path") if info else None
        # 先收集将被删除的 chunk id（KG purge 需要按 id 前缀剔除证据）。
        # chunk id = f"{_hash_source(source)}_{chunk_idx}"，source 为完整路径。
        kg_chunk_prefixes: List[str] = []
        try:
            from .vector_store import _hash_source
            seen_sources = set()
            for c in store.iter_all_chunks():
                src = c.get("source") or ""
                if name in src and src not in seen_sources:
                    seen_sources.add(src)
                    kg_chunk_prefixes.append(_hash_source(src))
        except Exception as e:
            logger.debug("KG: 收集待删 chunk 前缀失败（跳过 KG 清理）: %s", e)
        store.delete_document(name)      # 元数据（documents 表）
        store.delete_by_source(name)     # 向量 chunks + 失效 FTS/ANN 索引
        # 无条件双删：普通模式下 ColBERT 里的残留（此前以阅读模式入库）
        # 也一并清掉，防止知识遗忘后仍被阅读模式检索召回。
        if rs is not None:
            rs.delete_matching(name)
        if md_path and os.path.isfile(md_path):
            try:
                os.remove(md_path)
            except OSError as e:
                logger.warning("删除文档 markdown 缓存失败: %s", e)
        # 知识遗忘同步生效到 KG：剔除证据 → weight 重算 → 重建图快照。
        if kg_chunk_prefixes:
            try:
                self._kg_purge(kg_chunk_prefixes)
            except Exception as e:
                logger.warning("KG: 文档证据清理失败: %s", e)
        logger.info("🗑 已删除文档（知识遗忘）: %s", name)
        return info is not None

    def _kg_purge(self, chunk_id_prefixes: List[str]) -> None:
        """KG 侧的知识遗忘：删证据行、重算 weight、重建内存图与快照。"""
        from .kg.builder import kg_dir_for, snapshot_path_for
        from .kg.graph import KnowledgeGraph
        from .kg.storage import KGStore
        kg = KGStore(kg_dir_for(self._rag_dir))
        try:
            stats = kg.purge_document(chunk_id_prefixes)
            if stats["entities"] or stats["relationships"]:
                graph = KnowledgeGraph()
                graph.rebuild_from_store(kg)
                graph.save_snapshot(snapshot_path_for(self._rag_dir))
                # 使检索器缓存的图失效（下次检索重建/重载快照）。
                if self._kg_retriever is not None:
                    self._kg_retriever.close()
                    self._kg_retriever = None
            logger.info("KG: 文档证据已清理 %s", stats)
        finally:
            kg.close()

    def get_document(self, doc_name: str) -> Optional[str]:
        """返回指定文档经解析/提取/清洗后的完整 markdown 正文（磁盘透传）。

        供 MCP 工具 ``get_document`` 复用：文档的原始 ``.md`` 缓存位于
        ``markdown_dir``，由 ``get_document_outline`` 给出的 ``md_path`` 定位，
        这里直接读盘回传全文。
        """
        info = self.get_document_outline(doc_name)
        if not info:
            return None
        md_path = info.get("md_path")
        if not md_path or not os.path.isfile(md_path):
            return None
        try:
            with open(md_path, "r", encoding="utf-8") as f:
                return f.read()
        except OSError as e:
            logger.warning("读取文档 markdown 失败: %s", e)
            return None

    def list_documents(self, partition: Optional[str] = None) -> List[str]:
        """Return stored document names that have a digest.

        按模式分流：阅读模式读 ColBERT doc_meta，普通模式读 VectorStore
        documents 表——各模式只列出自己同步入库的文档。
        """
        if self._reading_mode:
            rs = (self._get_reading_store(partition=partition) if partition
                  else self._get_reading_store())
            return rs.list_doc_names() if rs is not None else []
        store = self._get_store(partition) if partition else self._get_store()
        return store.list_documents()

    def get_book_summary(self, doc_name: str,
                         partition: Optional[str] = None) -> str:
        """返回某本书的后台逐章摘要进度产出的**全书摘要**（无则空串）。

        数据源是 ``{workspace}/rag/chapter_summaries.json``——由
        ``rag/chapter_summarizer.py`` 的闲时后台调度器增量写入。这里只读，
        与调度器（单写者）无锁竞争。

        模式门控：文档必须存在于**当前模式**的库（有切片/向量）才返回，
        否则跨模式引用会展示不属于本模式的文档摘要。
        """
        # 门控先行：两处匹配逻辑都会走完，提前拦截可省一次 JSON 读取。
        if self._reading_mode:
            rs = (self._get_reading_store(partition=partition) if partition
                  else self._get_reading_store())
            if rs is None or rs.get_doc_meta(doc_name) is None:
                return ""
        else:
            store = self._get_store(partition) if partition else self._get_store()
            if store.get_document_digest(doc_name) is None:
                return ""
        try:
            from .chapter_summarizer import load_summaries_state
            state = load_summaries_state(
                self._workspace, self._rag_dir_for(partition))
            books = state.get("books", {})
            if doc_name in books:
                return books[doc_name].get("book_summary", "") or ""
            # 精确 → basename → 单向子串（且查询词至少 4 字，多候选命中返回空）。
            # 旧实现的双向子串会让「导论」「第一卷」这类短词命中错误书籍的
            # 全书摘要，作为【全书摘要】注入后直接误导回答。
            target = (doc_name or "").strip().lower()
            fuzzy_hits = []
            for name, book in books.items():
                low = name.lower()
                if low == target or os.path.basename(name).lower() == target:
                    return book.get("book_summary", "") or ""
                if len(target) >= 4 and target in low:
                    fuzzy_hits.append(book)
            if len(fuzzy_hits) == 1:
                return fuzzy_hits[0].get("book_summary", "") or ""
            if len(fuzzy_hits) > 1:
                logger.info("RAG: 书名 %r 模糊匹配到 %d 本，跳过全书摘要以免串书",
                            doc_name, len(fuzzy_hits))
        except Exception as e:
            logger.warning("RAG: 读取全书摘要失败: %s", e)
        return ""

    def get_chapter_summaries(self, doc_name: str,
                              partition: Optional[str] = None) -> list:
        """返回某本书的逐章摘要列表（入库内联/空闲调度器产出，无则空）。

        每项 ``{"idx","title","level","summary"}``，按 idx 排序。书名匹配
        与 get_book_summary 一致（精确 → basename → 单向子串）。
        """
        # 模式门控：与 get_book_summary 保持一致，避免把另一模式下的章节
        # 摘要串进当前 rag_outline / wiki 输入。
        if self._reading_mode:
            rs = (self._get_reading_store(partition=partition) if partition
                  else self._get_reading_store())
            if rs is None or rs.get_doc_meta(doc_name) is None:
                return []
        else:
            store = self._get_store(partition) if partition else self._get_store()
            if store.get_document_digest(doc_name) is None:
                return []
        try:
            from .chapter_summarizer import load_summaries_state
            books = load_summaries_state(
                self._workspace, self._rag_dir_for(partition)).get("books", {})
            book = books.get(doc_name)
            if book is None:
                target = (doc_name or "").strip().lower()
                for name, b in books.items():
                    if name.lower() == target or os.path.basename(name).lower() == target:
                        book = b
                        break
                if book is None and len(target) >= 4:
                    hits = [b for name, b in books.items() if target in name.lower()]
                    if len(hits) == 1:
                        book = hits[0]
            if book is None:
                return []
            return sorted(book.get("chapters", []), key=lambda c: c.get("idx", 0))
        except Exception as e:
            logger.warning("RAG: 读取章节摘要失败: %s", e)
            return []

    def ensure_digests_for_cached_documents(self, refresh_stale: bool = False) -> int:
        """为已缓存 Markdown 的文档补做/重刷 digest（目录结构）。

        扫描 ``markdown_dir`` 缓存目录，对每个 .md 缓存文件：
          * documents 表中缺记录的 → 补做 digest（关键场景：功能上线前已同步
            的文档，有 markdown 缓存 + 向量，但无 metadata 记录）；
          * ``refresh_stale=True`` 时，对已存在但 digest 为旧格式（含「章节摘要」
            段）或目录为空的记录 → 用当前目录结构重刷。

        旧格式判定：历史版本曾生成「# 章节摘要」段（逐章 LLM/提取式摘要），
        该功能已废弃，残留数据需重刷为纯目录结构。

        Returns 本次补做/重刷的文档数量。
        """
        if not os.path.isdir(self._markdown_dir):
            return 0

        store = self._get_store()
        rs = self._get_reading_store() if self._reading_mode else None
        # 一次性快照两张元数据表（普通 documents + ColBERT doc_meta），在
        # 内存里建索引。旧实现逐个文件调 get_document_by_md_path/
        # get_document_digest —— 每次 build_and_store_digest 都会让缓存
        # 失效，下一轮迭代重新从磁盘全表加载：N 篇文档 = N 次全表物化 +
        # O(N²) 次线性扫描。这里各读一次，之后全部走内存 dict。
        def _index_rows(rows):
            bmd: Dict[str, Dict[str, Any]] = {}
            bdn: Dict[str, Dict[str, Any]] = {}
            for r in rows:
                mp = r.get("md_path") or ""
                if mp:
                    bmd[os.path.abspath(mp)] = r
                dn = r.get("doc_name") or ""
                if dn:
                    bdn.setdefault(dn, r)
            return bmd, bdn

        norm_md, norm_dn = _index_rows(store.all_document_rows())
        read_md: Dict[str, Dict[str, Any]] = {}
        read_dn: Dict[str, Dict[str, Any]] = {}
        if rs is not None:
            read_md, read_dn = _index_rows(rs.all_meta_rows())
        # manifest 用于判定缓存文件的历史归属模式（取消的同步等边界下，
        # 缓存文件的归属可能仍是另一模式——digest 必须写回它自己的库）。
        manifest_for_digest: Dict[str, Dict[str, Any]] = {}
        try:
            manifest_for_digest = _load_manifest(self._rag_dir)
        except Exception:
            manifest_for_digest = {}

        created = 0
        for fn in sorted(os.listdir(self._markdown_dir)):
            if not fn.endswith(".md"):
                continue
            md_path = os.path.join(self._markdown_dir, fn)
            try:
                # doc_name 的解析优先级：
                #   1) sidecar（写缓存时落下的原始 source 相对路径，最权威）
                #   2) documents 表按 md_path 反查（表里的 md_path 也是原值）
                #   3) 从缓存文件名反推（**不可靠**：_safe_filename 会删掉空格、
                #      并把名字截断到 32 字符，"Report 2024.pdf" → "Report2024.pdf"）
                # 只用第 3 种会导致每次同步都查不到已有记录 → 全文重读 + 重建
                # digest，并用错名字再写一条 → documents 表出现永久重复条目。
                meta = _read_md_meta(md_path)
                doc_name = ""
                if meta:
                    doc_name = (meta.get("source") or meta.get("doc_name") or "").strip()
                if not doc_name:
                    # 表记录按 md_path 精确匹配：缓存文件名经过清洗（空格/括号/
                    # 中文标点都被丢掉），从文件名反推 doc_name 必然失真，会把
                    # "Chapter 1.pdf" 认成 "Chapter1.pdf"，于是每轮同步都判定
                    # 缺记录并写入一条重复行。md_path 是入库时原样记录的。
                    existing = norm_md.get(os.path.abspath(md_path))
                    doc_name = existing["doc_name"] if existing else ""
                if not doc_name:
                    # 兜底：老缓存没有 md_path 记录时才退回按文件名猜。
                    # 缓存文件名格式：{safe_base}_{md5[:12]}.md → 还原 doc_name。
                    stem = fn[:-3]  # 去掉 .md
                    doc_name = stem
                    if len(stem) > 13 and stem[-13] == "_":
                        suffix = stem[-12:]
                        if all(c in "0123456789abcdef" for c in suffix):
                            doc_name = stem[:-13]
                # 统一用内存快照判定「记录是否存在」，不再逐文件查表。
                # 归属模式：manifest 条目的 reading_mode 优先；无条目（旧缓存/
                # 取消的同步）按当前模式兜底——正常流程 Step 7 前重跑已完成
                # 归属迁移，快照与当前模式一致。
                src_abs = ""
                if meta:
                    cand = str(meta.get("source") or "").strip()
                    if cand:
                        src_abs = (cand if os.path.isabs(cand)
                                   else os.path.join(self._knowledge_base, cand))
                entry = manifest_for_digest.get(src_abs) if src_abs else None
                owning_reading = self._reading_mode
                if entry is not None and entry.get("reading_mode") is not None:
                    owning_reading = bool(entry.get("reading_mode"))
                if owning_reading == self._reading_mode:
                    existing = (read_md if owning_reading else norm_md).get(
                        os.path.abspath(md_path))
                    if existing is None:
                        # 廉价预检：先查记录再决定要不要读全文。绝大多数缓存
                        # 文件的 digest 记录已是最新——旧实现无条件全文读入 +
                        # build_digest，大知识库下每次同步都白跑一遍全文 IO。
                        existing = (read_dn if owning_reading else norm_dn).get(
                            doc_name)
                else:
                    # 罕见边界（同步中途取消）：按历史归属直接查对应表，
                    # digest 写回它自己的库而不是当前模式。
                    if owning_reading:
                        rs_x = self._get_reading_store(force=True)
                        if rs_x is None:
                            continue
                        existing = rs_x.get_doc_meta(doc_name)
                    else:
                        existing = store.get_document_digest(doc_name)
                if existing is not None:
                    if not refresh_stale:
                        continue
                    if not _is_stale_digest(existing.get("digest", "")):
                        continue
                with open(md_path, "r", encoding="utf-8") as f:
                    markdown = f.read()
                if not markdown.strip():
                    continue
                digest, chapters = build_digest(markdown)
                # 记录存在但格式合法时只有内容真的变了才需要重写。
                if existing is not None and digest == existing.get("digest", ""):
                    continue
                # 传入已计算的 digest/chapters，避免 build_and_store_digest 内部
                # 再跑一遍昂贵的标题提取。md_path 必须传：upsert 的 doc_id 以它
                # 为输入——漏传会落库 hash(doc_name) 的重复行，与已有记录
                # （hash(md_path)）并存，get_document_digest 精确匹配永远命中
                # 旧行，重刷结果对用户不可见且 by_md_path 反查永久失效。
                self.build_and_store_digest(
                    doc_name, markdown,
                    digest=digest, chapters=chapters,
                    md_path=md_path,
                    source=src_abs,
                    mode=owning_reading,
                )
                created += 1
                logger.info("  ├─ 补做/重刷缩略版本: %s (%d 字符)", doc_name, len(markdown))
            except Exception as e:
                logger.warning("  ⚠ 补做缩略版本失败 %s: %s", fn, e)
        return created

    # ------------------------------------------------------------------
    # management
    # ------------------------------------------------------------------

    def status(self) -> Dict[str, Any]:
        """Return current status of the knowledge base."""
        if self._reading_mode:
            store = self._get_reading_store()
            stats = store.stats() if store is not None else {}
            docs = store.list_documents(500) if store is not None else []
            sources = [d.get("source") or d.get("title") or "" for d in docs]
            chunk_count = int(stats.get("documents") or 0)
            logger.info("📊 阅读模式状态: 切片数=%d 文档数=%d",
                        chunk_count, len(docs))
            return {
                "knowledge_base": self._knowledge_base,
                "rag_dir": self._rag_dir,
                "chunks_stored": chunk_count,
                "reading_documents": len(docs),
                "reading_mode": True,
                "sources": sources,
                "has_knowledge_base": bool(
                    self._knowledge_base and os.path.isdir(self._knowledge_base)),
                "kg_strategy": self._kg_strategy,
                "kg_extractor": self._kg_extractor_scheme,
                "kg_ready": False,
            }
        store = self._get_store()
        chunk_count = store.count()
        sources = store.list_sources()
        logger.info("📊 知识库状态查询: 切片数=%d 来源文件数=%d", chunk_count, len(sources))
        return {
            "knowledge_base": self._knowledge_base,
            "rag_dir": self._rag_dir,
            "chunks_stored": chunk_count,
            "sources": sources,
            "has_knowledge_base": bool(self._knowledge_base and os.path.isdir(self._knowledge_base)),
            "kg_strategy": self._kg_strategy,
            "kg_extractor": self._kg_extractor_scheme,
            "kg_ready": self.kg_ready(),
        }

    def clear(self) -> None:
        """Clear all stored vectors, cached markdown files, and manifest."""
        logger.info("🗑 正在清空知识库...")
        store = self._get_store()
        store.clear()
        if self._reading_mode:
            rs = self._get_reading_store()
            if rs is not None:
                rs.clear()
        # Also clear cached markdown
        if os.path.isdir(self._markdown_dir):
            import shutil
            shutil.rmtree(self._markdown_dir, ignore_errors=True)
            os.makedirs(self._markdown_dir, exist_ok=True)
            logger.info("  已清除缓存 Markdown 文件")
        # Clear the incremental-sync manifest so the next ingest processes
        # everything from scratch (no stale "already processed" entries).
        # 必须持 manifest 锁：并发的另一个实例可能已进入 _save_manifest 的
        # 读改写（它 merged 里是旧条目），我们删完后它 os.replace 一写，
        # manifest **立刻被复活** → 向量库空、记录满，此后所有文件都被判为
        # 「已同步」而跳过，检索永远返回空且不会自愈。
        manifest = _manifest_path(self._rag_dir)
        with _ManifestLock(self._rag_dir):
            if os.path.exists(manifest):
                try:
                    os.remove(manifest)
                    logger.info("  已清除同步记录文件")
                except OSError as e:
                    logger.warning("  同步记录文件删除失败: %s", e)
        # SimHash 相似去重指纹索引随知识库一起清空
        simhash_idx_path = os.path.join(self._rag_dir, "simhash_index.json")
        try:
            if os.path.exists(simhash_idx_path):
                os.remove(simhash_idx_path)
                logger.info("  已清除相似去重指纹索引")
        except OSError as e:
            logger.warning("  相似去重指纹索引删除失败: %s", e)
        # 知识图谱随知识库清空（三张表 + 快照），下次需重新构建。
        try:
            import shutil
            kg_dir = os.path.join(self._rag_dir, "kg")
            if os.path.isdir(kg_dir):
                shutil.rmtree(kg_dir, ignore_errors=True)
                if self._kg_retriever is not None:
                    self._kg_retriever.close()
                    self._kg_retriever = None
                logger.info("  已清除知识图谱（kg/）")
        except Exception as e:
            logger.warning("  知识图谱清理失败: %s", e)
        logger.info("  知识库已清空")

    def close(self) -> None:
        """Release the underlying VectorStore's resources.

        Drops the cached VectorStore (LanceDB connection, FastEmbed ONNX model,
        FastEmbed reranker). After close(), a new VectorStore is lazily created on
        the next operation. Call this when the RAGEngine is no longer needed
        (e.g. after SyncKnowledgeWorker finishes) to avoid leaking ~600MB of
        C++ heap memory per instance.
        """
        # 先请求取消并等待 ingest 的 worker 退出：worker 的 join(timeout=5) 超时
        # 后 ingest 仍会返回，调用方（SyncKnowledgeWorker）紧接着就 close()。
        # 不先撤 worker 的话，它们随后会对着已关闭的 LanceDB/ONNX 会话报错，
        # 并把大文档的切片内存继续占着（线程是 daemon，不会阻止进程退出）。
        self._cancelled.set()
        # 决策判定模型是进程级单例（decision_model.get_decision_model），
        # 引擎重建后还要用——只丢引擎侧引用，不卸载权重（与 ColBERT runtime
        # 同策略）。
        # 释放 KG 检索器（SQLite 连接）。
        if self._kg_retriever is not None:
            try:
                self._kg_retriever.close()
            except Exception:
                pass
            self._kg_retriever = None
        # 等待在途 ingest 退出：worker 的取消是协作式的（文件/批次边界生效），
        # 若此刻直接 close store，它们在途的 add_streaming 会对着已关闭的
        # LanceDB 报错，整轮已解析数据全废，OCR/docling 单例也会被提前摘掉。
        # 先无阻塞探测（绝大多数路径没有在途 ingest，零延迟）；探测失败才
        # 带超时等待，避免关窗被一个数分钟的大文件解析无限期卡住。
        if self._ingest_lock.acquire(blocking=False):
            self._ingest_lock.release()
        elif self._ingest_lock.acquire(timeout=5.0):
            self._ingest_lock.release()
        else:
            logger.warning(
                "RAG: close() 等待在途 ingest 退出超时 5s，仍继续释放资源；"
                "本次同步可能丢弃尚未写入的切片")
        if self._store is not None or self._stores:
            with self._store_lock:
                if self._store is not None:
                    try:
                        self._store.close()
                    except Exception as e:
                        logger.debug("RAG: VectorStore close error: %s", e)
                    self._store = None
                for slug, store in self._stores.items():
                    try:
                        store.close()
                    except Exception as e:
                        logger.debug("RAG: VectorStore[%s] close error: %s",
                                     slug, e)
                self._stores.clear()
        # 释放检索阅读模式库引用。注意：store 是 get_store_for_workspace 的
        # 进程级单例（注册表共享，模型 runtime 也是单例），不能 close()——
        # 引擎重建后还要用；这里只丢弃引擎持有的引用，表句柄由单例继续持有，
        # 进程退出统一回收（与 embedding 单例同策略）。
        if self._reading_store is not None:
            with self._reading_store_lock:
                self._reading_store = None
        self.release_parsers()

    def release_parsers(self) -> None:
        """释放同步期占用的重量级解析单例（OCR / docling / marker / ovis）。

        UI 同步路径会调 ``close()``，但 **agent 的 rag_ingest 工具路径不会**
        （引擎被 ToolRegistry 长期持有，只在 shutdown 时 close）——一次
        rag_ingest 后 docling 池（~4.6GB）+ OCR（~0.5GB）+ ovis（~0.9GB）
        会常驻到会话结束。所以 ingest 结束时**无条件**调用本方法（见
        ``ingest()`` 的 finally），下次需要时惰性重建。
        """
        # Release the global OCR singleton (~500MB) as well.  It is only needed
        # during ingestion of image-based PDFs; after a sync finishes the
        # engine can reclaim it.  Lazy re-created on the next OCR-requiring run.
        try:
            from .parsers import release_ocr_engine
            release_ocr_engine()
        except Exception as e:
            logger.debug("RAG: release_ocr_engine error: %s", e)
        # 同样释放 docling 的共享转换器池（重量级模型常驻）。
        try:
            from .docling_parser import release_converter
            release_converter()
        except Exception as e:
            logger.debug("RAG: release_converter error: %s", e)
        # marker（rag_pdf_engine=marker 时启用）共享 PdfConverter 同步释放；
        # 未装 marker 时导入失败静默跳过。
        try:
            from .marker_parser import release_converter as _release_marker
            _release_marker()
        except Exception as e:
            logger.debug("RAG: release marker converter error: %s", e)
        # ovis（OvisOCR2 VLM，#133）模型单例同步释放（~0.9GB MLX）。
        try:
            from .ovis_ocr_parser import release_model
            release_model()
        except Exception as e:
            logger.debug("RAG: release ovis model error: %s", e)
        # 最后一刀：上面各 release 只是「摘引用」，docling 的对象图带引用循环、
        # marker/ocr 的 torch 张量也在 MPS 池里。不同步 gc + 清缓存池，数 GB
        # 会一直挂在进程 footprint 上直到下次 GC（同步结束后 RSS 不降的主因）。
        release_mlx_pool()

    def reload(self) -> None:
        """Drop the cached table handle so the next search sees fresh data.

        Call this after SyncKnowledgeWorker finishes writing — the agent's
        RAGEngine holds a stale table snapshot that won't reflect newly
        written rows until the table is re-opened.
        """
        with self._store_lock:
            stores = [("default", self._store)] + list(self._stores.items())
            for label, store in stores:
                if store is not None:
                    try:
                        store.reload()
                        logger.info("RAG: VectorStore[%s] reloaded", label)
                    except Exception as e:
                        logger.warning("RAG: VectorStore[%s] reload error: %s",
                                       label, e)

    # ------------------------------------------------------------------
    # internal
    # ------------------------------------------------------------------

    def _get_store(self, partition: Optional[str] = None) -> VectorStore:
        """返回分区对应的 VectorStore（懒创建）。

        ``partition`` 为 None 且存在活动分区（ingest/dedup 循环重绑中）时
        返回**活动分区**的 store——管线代码内部的 ``self._get_store()`` 无参
        调用由此自动落到当前正在同步的分区库。None 且无活动分区 / 默认分区
        时返回默认分区 store（双检锁逻辑，既有调用点零改动）。
        """
        if partition is None and self._active_partition is not None:
            partition = self._active_partition["name"]
        slug = self._partition_slug_of(partition)
        if slug is None or slug == self._default_partition_slug():
            # Double-check locking：避免并发 search() 时创建多个 VectorStore 实例
            if self._store is None:
                with self._store_lock:
                    if self._store is None:
                        self._store = VectorStore(
                            persist_dir=self._vector_dir,
                            embedding_model=self._embedding_model,
                            rerank_model=self._rerank_model,
                            embedding_function=self._custom_ef,
                        )
            return self._store
        with self._store_lock:
            store = self._stores.get(slug)
            if store is None:
                pdir = self._partition_dirs().get(slug)
                store = VectorStore(
                    persist_dir=os.path.join(pdir, "vectors"),
                    embedding_model=self._embedding_model,
                    rerank_model=self._rerank_model,
                    embedding_function=self._custom_ef,
                )
                self._stores[slug] = store
            return store

    # ------------------------------------------------------------------
    # 多知识分区：解析 / slug / 活动分区切换
    # ------------------------------------------------------------------

    @staticmethod
    def _parse_partitions(rag_partitions: str) -> List[Dict[str, Any]]:
        """解析分区 JSON；非法/空 → 空列表（单知识库模式）。"""
        if not (rag_partitions or "").strip():
            return []
        try:
            data = json.loads(rag_partitions)
            if isinstance(data, list):
                return [p for p in data if isinstance(p, dict)
                        and p.get("name") and p.get("path")]
        except (ValueError, TypeError):
            pass
        return []

    @staticmethod
    def _partition_slug(name: str) -> str:
        """分区名 → 唯一目录名：可读前缀（alnum/CJK/._-，截 32）+ md5 前 12 位。"""
        import hashlib
        h = hashlib.md5(name.encode("utf-8")).hexdigest()[:12]
        safe = "".join(c for c in name if c.isalnum() or c in "._-")[:32]
        return f"{safe or 'partition'}_{h}"

    @staticmethod
    def delete_partition_data(workspace: str, name: str,
                              is_default: bool = False,
                              wiki_root: str = "") -> Tuple[bool, str]:
        """删除知识库分区及其数据文件（UI「删除」按钮入口）。

        - 命名分区：整目录删除 ``workspace/rag/partitions/<slug>/``（向量库、
          documents、manifest、simhash 指纹索引、Markdown 缓存等全部数据）；
        - 默认分区：清理 ``workspace/rag`` 下除 ``partitions/`` 子目录外的
          **自身**数据（manifest、documents/、vectors/、simhash_index 及
          阅读模式产物），保留其它命名分区的存储不被误删。

        只删数据不碰源目录；返回 (是否成功, 说明)。
        """
        rag_dir = os.path.join(workspace or "", "rag")
        if not os.path.isdir(rag_dir):
            return True, "无数据目录，跳过文件清理"
        if is_default:
            try:
                removed = 0
                # 默认分区 wiki 位于 wiki 根目录；命名分区在 wiki/<slug>/，
                # 因此这里只清理根目录下的文件，不能递归删除其它分区。
                wiki_base = wiki_root or os.path.join(workspace or "", "wiki")
                if os.path.isdir(wiki_base):
                    for entry in os.listdir(wiki_base):
                        p = os.path.join(wiki_base, entry)
                        if os.path.isfile(p):
                            os.remove(p)
                            removed += 1
                for entry in os.listdir(rag_dir):
                    if entry == "partitions":
                        continue  # 保留其它命名分区的存储
                    p = os.path.join(rag_dir, entry)
                    if os.path.isdir(p):
                        shutil.rmtree(p, ignore_errors=True)
                    else:
                        os.remove(p)
                    removed += 1
                return True, f"已清理默认分区数据 {removed} 项（保留其它分区目录）"
            except OSError as e:
                return False, f"删除默认分区数据失败: {e}"
        slug = RAGEngine._partition_slug(name or "")
        data_dir = os.path.join(rag_dir, "partitions", slug)
        removed = []
        if os.path.isdir(data_dir):
            try:
                shutil.rmtree(data_dir)
                removed.append(f"partitions/{slug}")
            except OSError as e:
                return False, f"删除分区数据目录失败: {data_dir}: {e}"
        # wiki 按 slug 独立存放；删除分区必须同步清理，避免残留可检索词条。
        wiki_base = wiki_root or os.path.join(workspace or "", "wiki")
        wiki_dir = os.path.join(wiki_base, slug)
        if os.path.isdir(wiki_dir):
            shutil.rmtree(wiki_dir, ignore_errors=True)
            removed.append(f"wiki/{slug}")
        return True, ("已删除分区数据: " + ", ".join(removed)
                      if removed else f"分区 {name!r} 无数据目录，跳过文件清理")

    def _enabled_partitions(self) -> List[Dict[str, Any]]:
        """启用分区列表（default 分区排最前；无 rag_partitions 时为空 = 单库）。"""
        parts = [p for p in self._partitions if p.get("enabled")]
        parts.sort(key=lambda p: (not p.get("default"),))
        return parts

    def _default_partition_slug(self) -> Optional[str]:
        for p in self._partitions:
            if p.get("default") and p.get("enabled"):
                return self._partition_slug(p["name"])
        return None

    def _partition_slug_of(self, partition: Optional[str]) -> Optional[str]:
        """分区参数（slug / 名称 / None）→ slug；未知分区返回 None。"""
        if not partition:
            return None
        for p in self._partitions:
            slug = self._partition_slug(p["name"])
            if partition in (p["name"], slug):
                return slug
        return None

    def _partition_dirs(self) -> Dict[str, str]:
        """slug → 分区 rag_dir。默认分区沿用 workspace/rag，其余独立子目录。"""
        dirs: Dict[str, str] = {}
        for p in self._partitions:
            slug = self._partition_slug(p["name"])
            if slug == self._default_partition_slug():
                dirs[slug] = self._default_rag_dir
            else:
                dirs[slug] = os.path.join(self._default_rag_dir,
                                          "partitions", slug)
        return dirs

    def _set_active_partition(self, p: Optional[Dict[str, Any]]) -> None:
        """把管线目录属性重绑到指定分区（ingest/dedup 循环内调用）。

        默认分区 → 恢复 workspace/rag 原布局；其它分区 → partitions/<slug>/。
        结束后必须调 ``_reset_active_partition()`` 恢复。
        """
        if p is None:
            self._reset_active_partition()
            return
        slug = self._partition_slug(p["name"])
        dirs = self._partition_dirs()
        rag_dir = dirs.get(slug, self._default_rag_dir)
        self._rag_dir = rag_dir
        self._markdown_dir = os.path.join(rag_dir, "documents")
        self._vector_dir = os.path.join(rag_dir, "vectors")
        self._knowledge_base = p.get("path") or self._default_knowledge_base
        self._active_partition = p

    def _reset_active_partition(self) -> None:
        self._rag_dir = self._default_rag_dir
        self._markdown_dir = self._default_markdown_dir
        self._vector_dir = self._default_vector_dir
        self._knowledge_base = self._default_knowledge_base
        self._active_partition = None

    # ---- 分区路径解析（只读，不改活动分区；供 wiki/摘要后台使用） ----

    @contextmanager
    def partition_scope(self, partition: Optional[str] = None):
        """临时切换活动分区的上下文；未指定则恢复默认分区。"""
        previous = (dict(self._active_partition)
                    if self._active_partition is not None else None)
        if partition:
            spec = self._partition_spec(partition)
            if spec is None:
                raise ValueError(f"分区不存在或未启用: {partition}")
            self._set_active_partition(spec)
        else:
            self._reset_active_partition()
        try:
            yield
        finally:
            if previous is None:
                self._reset_active_partition()
            else:
                self._set_active_partition(previous)

    def iter_document_scopes(self) -> List[Tuple[str, str]]:
        """返回所有启用分区的 ``(name, rag_dir)``；单库返回 ``("", rag_dir)``。"""
        parts = self._enabled_partitions()
        if not parts:
            return [("", self._default_rag_dir)]
        dirs = self._partition_dirs()
        out = []
        for p in parts:
            slug = self._partition_slug(p["name"])
            out.append((str(p.get("name") or ""), dirs.get(slug,
                                                          self._default_rag_dir)))
        return out

    def _partition_spec(self, partition: Optional[str] = None) -> Optional[Dict[str, Any]]:
        """分区名/slug → 配置；None/默认分区返回 None（沿用默认目录）。"""
        if not partition:
            return None
        default_slug = self._default_partition_slug()
        for p in self._enabled_partitions():
            slug = self._partition_slug(p["name"])
            if partition in (p.get("name"), slug):
                return None if slug == default_slug else p
        return None

    @staticmethod
    def _partition_key(name: Optional[str]) -> str:
        return name or ""

    def _wiki_root_for(self, partition: Optional[str] = None) -> str:
        spec = self._partition_spec(partition)
        if spec is None:
            return self._rag_wiki_dir
        slug = self._partition_slug(spec["name"])
        return os.path.join(self._rag_wiki_dir, slug)

    def _rag_dir_for(self, partition: Optional[str] = None) -> str:
        spec = self._partition_spec(partition)
        if spec is None:
            return self._default_rag_dir
        slug = self._partition_slug(spec["name"])
        return self._partition_dirs().get(slug, self._default_rag_dir)

    def _markdown_dir_for(self, partition: Optional[str] = None) -> str:
        return os.path.join(self._rag_dir_for(partition), "documents")

    def _knowledge_base_for(self, partition: Optional[str] = None) -> str:
        spec = self._partition_spec(partition)
        if spec is not None and spec.get("path"):
            return str(spec["path"])
        return self._default_knowledge_base


def _safe_filename(path: str) -> str:
    """Convert a relative path to a safe, collision-free filename.

    Uses a short hash of the full relative path to avoid collisions between
    e.g. ``dir1/file.txt`` and ``dir1_file.txt`` which would otherwise produce
    the same safe name.
    """
    import hashlib
    h = hashlib.md5(path.encode("utf-8")).hexdigest()[:12]
    # Build a readable prefix from the basename for easier debugging
    base = os.path.basename(path)
    safe_base = "".join(c for c in base if c.isalnum() or c in "._-")[:32]
    prefix = safe_base or "document"
    return f"{prefix}_{h}"