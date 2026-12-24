"""Configuration for the agent."""
from __future__ import annotations

import logging
import os
from dataclasses import dataclass, field

logger = logging.getLogger(__name__)

# 配置文件路径（单一来源）：main_window 与模型目录解析（local/registry）共用。
# 模型自动下载的默认落点即该目录下的 models/ 子目录（~/.base-agent/models）。
DEFAULT_CONFIG_PATH = os.path.expanduser("~/.base-agent/config.json")


@dataclass
class AgentConfig:
    """Runtime configuration. Persisted to ~/.base-agent/config.json by the UI."""

    base_url: str = "https://api.openai.com/v1"
    api_key: str = ""
    model: str = "gpt-4o-mini"
    temperature: float = 0.7
    max_tokens: int = 32768
    top_p: float = 0.95
    min_p: float = 0.05
    top_k: int = 20
    repetition_penalty: float = 1.0
    workspace: str = field(default_factory=lambda: os.path.expanduser("~/base-agent-workspace"))
    # Default to <workspace>/knowledge_base so RAG tools are available out of
    # the box.  Users can override via the UI or config.json.
    knowledge_base: str = ""
    request_timeout: float = 120.0
    max_iterations: int = 15
    # [LEGACY 不驱动行为] 上下文治理已由内核五级压缩接管（kernel_max_context_
    # tokens 预算 + L3 折叠）。字段仅为旧配置文件兼容保留——改它没有任何效果。
    max_history: int = 50  # max messages retained in conversation history
    # Context window budget (tokens). When the estimated prompt size reaches
    # 90% of this value, the agent proactively summarizes older messages and
    # persists the summary to memory.md. Also used to recover from
    # context_length_exceeded errors returned by the LLM API.
    # Default matches max_tokens (32768) so the shrink threshold tracks the
    # model's actual context window.
    max_context_tokens: int = 32768
    # Shrink ratio: trigger proactive shrink when estimated context size
    # exceeds this fraction of max_context_tokens.
    # [LEGACY 不驱动行为] 同 max_history：被动收缩已被内核预算制折叠取代。
    context_shrink_ratio: float = 0.9

    # ---- 内核（三态自动机 + 五级压缩）----
    # 硬上限：整个 prompt（系统提示 + 历史 + 工具 schema）的目标预算。
    # 五级压缩的目标就是让它恒定落在这个数以内。
    kernel_max_context_tokens: int = 30_000
    # 保留「原文」（未折叠）的最近轮数。更早的轮次折叠成一行摘要（L3）。
    # 这是历史从 O(轮次) 变 O(1) 的旋钮：调大 → 上下文更准但更贵。
    # 同时作为后台「事实抽取/经验蒸馏」的批量单位：每 raw_turns 个真实轮
    # 沉淀一次（见 agent.py 的 before_consolidate / finished 钩子）。
    kernel_raw_turns: int = 8
    # [LEGACY 仅日志文案] CONSOLIDATE 已改为「仅预算溢出触发」（见
    # KernelLoop._needs_consolidate），周期值只出现在折叠日志的原因文案里。
    kernel_consolidate_every: int = 4
    # web_scan / search_tool 专用代理（如 http://127.0.0.1:7890）。空 = 不走显式代理
    # （httpx 仍会读 HTTP(S)_PROXY 环境变量，但不会读系统级代理设置——
    # GUI 启动的应用常没有代理环境变量，直连被墙目标会一直 30s 超时）。
    web_proxy: str = ""
    # 工具子进程默认剔除密钥类环境变量；沙箱/IDE 自身的中继变量必须保留，
    # 否则 shell_run 会报 "Brokered program policy check unavailable"。
    scrub_tool_env: bool = True
    # 单个工具结果注入上下文的字符上限（L1 裁剪后的目标值）。
    kernel_max_tool_chars: int = 6_000
    # 工具 schema 常驻前缀的 token 预算；0 = 自动取 ContextBudget.tools 配额。
    # 必须与预算同源，否则校验通过但记账超支（从 RAW 配额静默扣回）。
    kernel_max_schema_tokens: int = 0
    # 单次用户输入（含自动续跑段）的 token 上限；0 = 不限。超限时内核停车并
    # 明确告知用户，避免坏计划/死循环烧光额度。
    max_run_tokens: int = 0
    # 备用模型：主模型连续可重试失败（429/5xx/断流）时自动切换一次。
    # base_url + model 都填才启用。
    fallback_base_url: str = ""
    fallback_api_key: str = ""
    fallback_model: str = ""
    # L3 折叠摘要区保留的最大摘要行数。
    kernel_max_digest_lines: int = 40
    # 多级记忆管理（L0~L4）常驻提示开关。默认关闭：不把 L0 META-SOP 与
    # L1 全局索引拼进 system prompt，避免长期占用上下文预算（实测 L0+L1
    # 约 1~2k token）。关闭不影响记忆工具：update_working_checkpoint 仍写
    # Session key_info；start_long_term_update 仍可用，并在调用时按需物化
    # L0 全文、回执中自带决策树与写入规则。L2/L3/L4 的磁盘数据与后台维护
    # 保持原行为，只是不再常驻注入。
    memory_system_enabled: bool = False
    # 每 4 小时增量扫描 raw_sessions、抽取记忆写入 memwiki 的后台任务。
    # 该任务独立运行，不依赖每轮对话抽取。
    memory_fact_extract_enabled: bool = True
    memory_fact_extract_interval_hours: int = 4
    # 是否在每轮/任务结束时从当前对话实时抽取事实（写 graph observations
    # 与当天事实）。默认关闭：实时抽取改由上面的 4h raw_sessions 日志扫描
    # 统一完成，避免对话过程中反复调用 LLM；需要实时沉淀时可手动开启。
    memory_turn_fact_extract_enabled: bool = False
    # Wiki 式长期记忆：<workspace>/memwiki/ Markdown 词条 + SQLite FTS5 `memory`。
    # 用户画像常驻注入，其余按需检索（≤5 条，相关性阈值过滤 + 打分融合）。
    memwiki_enabled: bool = True
    memwiki_dir: str = ""                   # 留空 = <workspace>/memwiki
    memwiki_relevance_threshold: float = 0.35
    memwiki_max_inject: int = 5
    memwiki_archive_unused_days: float = 14.0
    memwiki_dream_enabled: bool = True
    memwiki_dream_interval_hours: float = 24.0

    # RAG settings
    # 切片大小，单位 = token。chunker.estimate_tokens 优先用生效 embedding 模型
    # 自带的分词器（RAGEngine 初始化时从 tokenizer.json 绑定，计数与嵌入阶段
    # 完全一致）；模型没有本地分词器时才退回字符类别启发式估算。
    # 默认 800：默认 embedding 为 nomic-embed-text-v1.5（RoPE 8192 窗口），
    # 800 token 远小于窗口，嵌入不会被截断；更大分片能保留更完整语义、减少
    # 分片数与检索噪声。切到 bge（512 窗口）时请把本值调回 ≤510。
    rag_chunk_size: int = 800
    # 相邻分片重叠：固定按 5% 计算（800 × 5% = 40 token）；
    # rag_chunk_overlap 仅作无百分比时的兜底，保持同一比例。
    rag_chunk_overlap: int = 40
    rag_chunk_overlap_percent: float = 0.05
    # 语义切分的相似度阈值：默认 0.55，按相邻句相似度分布自适应，
    # 下限 0.15（越低越容易在语义低谷断开）。
    rag_chunk_semantic_threshold: float = 0.55
    # 是否启用语义切片：True（默认）走「混合分片 → 语义分片 → 递归分片」三级回退，
    # 按语义边界切分；False 时跳过语义/混合分片，直接按字数（token）递归切分，
    # 不加载任何嵌入模型，适合追求确定性 / 离线 / 不希望语义切片的场景。
    rag_chunk_semantic: bool = True
    # Matryoshka（俄罗斯套娃）维度裁剪开关：对支持该特性的 embedding 模型
    # （nomic-embed-text-v1.5、jina-embeddings-v3 等）启用「截取前 N 维 → 重新
    # L2 归一化 → int8 量化」入库/查询。关闭则保留模型原始维度（仍做 int8 量化）。
    # 详见 rag/vector_store.py 的 _prepare_vector_for_index。
    rag_matryoshka_enabled: bool = True
    # Matryoshka 裁剪维度（仅 rag_matryoshka_enabled 为 True 时生效，且仅作用于
    # 支持 Matryoshka 的模型）。可选 128 / 256 / 512；其它值（含 <=0）视为不裁剪。
    #   128（默认，配 v5-nano）：最小体积/最快，实测检索无损、STS 反而最高；
    #   256：体积与质量均衡；
    #   512：质量最高，体积最大。
    # 截断后**务必重新 L2 归一化**再量化到 int8（vector_store 统一处理），
    # 入库与查询同步。改动后向量维度/指纹变化，旧库需清空重建。
    rag_embedding_dims: int = 128
    # rag_search 默认返回条数（重排后的最终结果数）。
    rag_search_top_k: int = 5
    # 检索即展示（Retrieval-as-Presentation）：开启后 rag_search 不再把所有
    # 召回切片塞进模型上下文——只有**排名最高的 1 个切片**进上下文供模型参考
    # 作答，其余切片按原顺序以气泡形式附在回复末尾，供用户点击查看原文。
    # 知识图谱的实体/关系仍全量进上下文（它们本身就是摘要形态，体积可控）。
    # 关闭时退回旧行为：全部结果格式化/精简后注入。
    rag_presentation_mode: bool = True
    # ---- 检索阅读模式（ColBERT 旁路）----
    # 是否启用由 rag_mode 决定：rag_mode="fast"（极速检索模式）即启用，
    # vector/decision 即关闭。UI 不再提供独立开关；本字段由 UI 在保存配置时
    # 按 rag_mode 派生，保留仅为兼容旧配置/旧调用方。
    # 开启后知识库同步在文档解析为 Markdown 之后，跳过原有「token 切片 →
    # embedding → 向量库」链路，改用 doc_chunker + Jina ColBERT v2 残差量化
    # 写 LanceDB 三表；检索用 BM25 + 中心向量 RRF 粗筛 + MaxSim 精排。
    # 召回时所有切片抽取核心观点句后注入模型上下文供综合总结，完整原文
    # 作为回复末尾气泡；不再只注入最高分切片。
    rag_reading_mode_enabled: bool = False
    # 普通向量模式异步填充：同步时切片文本先行入库（无向量），同步立即
    # 完成、BM25 立即可用；后台 daemon 线程分批回填 embedding，向量检索
    # 随填充逐步生效。关闭则回退原同步嵌入行为。
    rag_embed_background: bool = True
    # 残差量化位数：4（默认，精度更高）或 2（体积更小）。
    rag_reading_quant_bits: int = 4
    # RRF 粗筛候选数（10/20/50/100，默认 50）。两条通道各取该数量的候选，
    # 并集（≤2×）进入 MaxSim 精排；50 在保持精排耗时 <20ms 的同时显著提升
    # 大库召回（126 切片实测：20 → 14/16，50 → 16/16 命中精排最优切片）。
    rag_reading_coarse_k: int = 50
    # MaxSim 精排后返回的切片数（1/3/5，默认 3）。
    rag_reading_top_n: int = 3
    # 检索相关度门限：MaxSim ÷ 查询 token 数（每个查询词的平均最优相似度）
    # 低于该值的切片视为不相关、不返回（0 = 关闭）。查询侧做了轻量清理
    # （只去标点/停用词），实测 20 条相关查询最低 0.615、20 条无关查询
    # 中位数 0.590；默认 0.61 在样本内不误杀相关查询，并挡掉约 80% 无关查询。
    rag_reading_min_score: float = 0.61
    # 是否使用 LanceDB ANN 向量索引；关闭时强制精确扫描（bypass_vector_index）。
    rag_reading_use_ann: bool = False
    # 模型目录：空 = 自动使用/下载 ~/.base-agent/models/jina-colbert-v2-64-onnx-int8。
    rag_reading_model_dir: str = ""
    # 检索阅读模式切片长度（字符）：默认 2500~3000，章节优先、小节尽量
    # 不切分，句子级切分才有 1% overlap。
    rag_reading_chunk_max: int = 3000
    rag_reading_chunk_min: int = 2500
    # ---- RAG 检索模式（四选一，UI 下拉驱动）----
    # vector（默认）= 原向量+BM25+reranker 流程；fast = 极速检索（强制开启
    # 二值量化粗筛两段式）；decision = 决策判定模式（BM25 粗筛 → 字符级
    # BM25 选核心句 → 本地决策模型逐片判定相关性，返回 TopN）；wiki =
    # Knowledge Wiki 模式（Markdown 词条 + SQLite FTS5 BM25 加权检索）。
    rag_mode: str = "vector"
    # Wiki 根目录；留空 = <workspace>/wiki。词条 Markdown 与 FTS5 索引均在此。
    rag_wiki_dir: str = ""
    # Wiki 两阶段提取：先用目录/章节摘要/全书摘要快速出可用初稿，
    # 再在后台读取全文切片细化；关闭时保持原来的单阶段完整提取。
    rag_wiki_two_stage: bool = True
    rag_wiki_refine_delay_seconds: float = 2.0
    # 每轮后台 refine 最多处理多少 draft；热点文件优先进入该批次。
    rag_wiki_refine_batch: int = 10
    # Wiki dreaming consolidation：定时轮换抽检源文档与词条，发现漏掉的数字/
    # 日期/CONFLICT 等高价值事实时回补，并更新 FTS5 索引。
    rag_wiki_dream_enabled: bool = True
    rag_wiki_dream_interval_hours: float = 24.0
    rag_wiki_dream_sample_size: int = 5
    rag_wiki_dream_max_patches: int = 10
    # 决策判定模式的模型后端：mlx-vlm（默认，Meteor readout 头协议）、
    # mlx-lm / gguf（生成式输出 0-100 相关性数字）。
    rag_decision_model_backend: str = "mlx-vlm"
    # 决策模型目录：留空 = 自动解析 models/PKU-KCL-Meteor-0.8B-mlx-int4
    # （仓库自带优先，其次 ~/.base-agent/models/）。
    rag_decision_model_path: str = ""
    # BM25 粗筛候选数（20/50/100，默认 50）：从普通向量库切片表的全文
    # 索引召回的候选切片数量。
    rag_decision_coarse_k: int = 50
    # 是否用字符级 BM25 从切片中选核心句代表整片参与判定；关闭则整片送判。
    rag_decision_use_core_sentences: bool = True
    # 核心句数量（3/5，默认 3）：按字符级 BM25 分数取 top N，按原文顺序拼接。
    rag_decision_core_top: int = 3
    # 判定后返回的相关切片数（3/5/10，默认 5）。
    rag_decision_top_n: int = 5
    # 多知识分区配置（JSON 数组字符串）：每分区 = {"name": 领域名,
    # "path": 源目录, "enabled": 是否启用, "default": 是否默认分区}。
    # 默认分区沿用 workspace/rag 旧布局（老用户零迁移）；其余分区数据存于
    # workspace/rag/partitions/<slug>/。空串 = 单知识库（现行为）。
    rag_partitions: str = ""
    # 多库联合检索使用判定模式（仅向量检索/极速检索模式生效）：开启后多库
    # 联合检索先由决策模型判定去哪些库检索，各库粗筛候选 RRF 融合取前 20
    # 后再由决策模型判定一次，取前 3 返回；关闭（默认）则全库粗筛融合后
    # 沿用各模式原精排（vector= reranker；fast= 二值量化两段式），取前 3。
    rag_multi_decision_mode: bool = False
    # 章节内语义低谷阈值（默认 0.55，代码会按分布自适应且不低于 0.15）。
    rag_reading_semantic_threshold: float = 0.55
    # 辅助模型归纳精简（rag_search 后处理）的触发区间（按检索分片总字数）：
    # 总量落在 [min, max] 区间才调用辅助模型浓缩；低于 min 原样注入（内容少，
    # 精简只会丢细节、白耗一次辅助模型调用）；高于 max 也不送辅助模型（超出
    # 其舒适上下文），交由格式化路径按相关度截断。
    rag_condense_min_chars: int = 4000
    rag_condense_max_chars: int = 12000
    # 检索结果浓缩策略：默认用本地「核心句压缩」（无字数门槛、任何长度都抽取，
    # 不耗辅助模型）。关闭时回退旧的「辅助模型摘要」路径（受上面区间约束）。
    rag_condense_use_core_sentences: bool = True
    # 章节/全书摘要策略：默认同样用本地核心句压缩；关闭时才用辅助模型摘要。
    rag_summary_use_core_sentences: bool = True
    rag_embedding_model: str = "nomic-ai/nomic-embed-text-v1.5-Q"
    # 重排序模型：**INT8 量化版**（~570MB）。fp32 全量是 2.27GB，4 倍体积
    # 4 倍内存，而 cross-encoder 只输出排序分数，INT8 的排序质量损失可忽略
    # （ONNX int8 加速在 CPU EP 上还更快）。与 deps.RERANK_MODEL_ID /
    # vector_store.DEFAULT_RERANK_MODEL 必须是同一个值——三处曾不一致：
    # deps 预下载并探测 int8，运行时却按 fp32 名加载，导致首次检索额外触发
    # 一次 2.27GB 下载（预下载的 int8 白下）。_migrate() 会把旧配置里的
    # fp32 名迁到 int8。
    rag_rerank_model: str = "BAAI/bge-reranker-v2-m3-int8"
    rag_rerank_enabled: bool = True
    # 重排序结果相似度下限（绝对语义阈值）：rerank 分数低于该值的分片视为不相关、
    # 不送入 LLM。默认 0.5。jina-reranker-v2 对中文短查询的绝对分校准偏低（常落在
    # 0.3~0.55），若整体打分偏低导致正确结果被过滤，可调低本值；且 search_with_rerank
    # 内置「至少保留得分最高一条」兜底，保证始终有可用结果返回（不会因阈值过严而
    # 完全丢弃上下文）。<=0 表示不过滤。
    rag_rerank_min_similarity: float = 0.5
    rag_auto_ingest: bool = True
    # 两段式检索第一阶段（二值量化粗筛）开关：开启后 search_with_rerank 先用
    # 查询向量的二进制表示（sign 量化 + 位打包）对全表做 XOR+Popcount 汉明
    # 距离扫描，极速选出 top 200 候选，再在候选集内重算 int8 余弦相似度 +
    # BM25 并交给 reranker 精排——大向量库（数十万行+）下显著快于全量 ANN 且
    # 召回更稳。默认 False（维持原 ANN + 全表 FTS 流程）。旧向量库打开时会
    # 自动迁移补 vector_bin 列（从已存量化向量派生，无需重嵌）。
    rag_binary_prefilter_enabled: bool = False
    # 二值粗筛候选数（第一阶段汉明距离保留的 top N，默认 200）。
    rag_binary_prefilter_top: int = 200
    # RAG 检索策略（知识图谱能力，spec 第八步）：
    #   naive（默认）= 无图谱的原始实现；local/global/hybrid/mix 为 KG 策略，
    #   仅在「构建知识图谱」完成后生效（未构建时检索自动回退 naive）。
    rag_kg_strategy: str = "naive"
    # 知识图谱三元组抽取方案（构建期 + 检索期关键词抽取共用）：
    #   - "llm_raw"（默认）：自实现方案，辅助模型输出 entity/relation 行文本，
    #     本地按 <|#|> 分隔符解析；
    #   - "llm_pydantic"：辅助模型输出严格 JSON，pydantic BaseModel 校验后入库
    #     （结构化输出，非法字段整体拒绝）；
    #   - "gliner"：不基于 LLM，本地 GLiNER NER 模型抽实体 + 同句共现启发式
    #     连边（需 pip install gliner，首次使用下载模型权重；无需启用辅助模型）。
    rag_kg_extractor: str = "llm_raw"
    # 知识图谱单片抽取上限（构建期）：既渲染进抽取 prompt 的约束，也在入库时
    # 兜底截断（模型不守约时防止洪泛）。描述字数同时是「一条描述的最大长度」。
    rag_kg_max_entities: int = 20
    rag_kg_max_relations: int = 50
    rag_kg_max_description_chars: int = 100
    # 补漏轮（gleaning）：首轮漏抽/截断/零关系时，带上一轮结果再抽一次，
    # 只取新增或修正项。提升召回，代价是触发时多一次 LLM 调用。
    rag_kg_glean_enabled: bool = True
    # 第一种 LLM 抽取方案（llm_raw）改用 JSON 格式 prompt（宽松 JSON 解析，
    # 不依赖 pydantic）。与「llm_pydantic」方案无关：后者始终 JSON + 严格校验。
    # 仅配置文件可调（不放到配置面板）。
    rag_kg_llm_raw_json: bool = False
    # 知识图谱抽取使用 Outlines 约束解码总开关（需 pip install outlines）：
    # 由 schema 在解码层强制合法结构，输出更紧凑、更快、抗截断。
    # 默认开启；仅 MLX 后端可用，不可用时自动回退自由生成。
    # 各方案子开关见下方 rag_kg_raw_* / llm_pydantic 自身逻辑。
    rag_kg_constrained_decode: bool = True
    # llm_raw 方案的子开关（受 rag_kg_constrained_decode 总开关约束）：
    # JSON 输出模式默认开（约束保证 JSON 语法合法，宽松解析不变）；
    # 分隔符输出模式默认关（CFG 只保结构不保语义，解析器本就容错）。
    rag_kg_raw_constrained_json: bool = True
    rag_kg_raw_constrained_delim: bool = False
    # PDF 统一解析引擎切换（仅影响「有文本层的常规 PDF/office 文档」首选谁，
    # 扫描件/图片重 PDF 始终走 parsers 的 RapidOCR 路径）：
    #   - "docling"（默认，现状）：docling 统一解析，不可用回退按格式解析器
    #   - "marker"：marker-pdf 优先（需手动 pip install marker-pdf，另依赖
    #     llama-server 二进制；未装时静默回退 docling → 按格式解析器）。
    # 实测（#基准）：marker 输出结构化 Markdown 且 CJK 文本层无乱码，但扫描
    # 件比 RapidOCR 慢 8 倍、依赖重（torch + 1.4GB VLM + datalab S3 模型）；
    # docling 对无 ToUnicode CMap 的中文文本 PDF 会输出乱码。两者取舍交给用户。
    rag_pdf_engine: str = "docling"
    # 统一 PDF/office 解析引擎切换（#133 三选一）：
    #   - "docling"（默认）：docling 统一管线（布局/表格模型走 MPS，OCR 走
    #     Apple Vision/ANE），输出版面良好的 Markdown
    #   - "marker"：marker-pdf 优先（需手动 pip install marker-pdf；未装时
    #     静默回退 docling）
    #   - "ovis"：OvisOCR2 VLM（PyMuPDF 取页/裁表 → OvisOCR2 转 Markdown），
    #     作为 docling/marker 之外的第三选项与最后兜底（替换原 PyMuPDF+
    #     RapidOCR 方案，后者只能出无版面纯文本）
    # 回退链：主引擎 → 其余统一引擎 → ovis → PyMuPDF 纯文本兜底。
    # OvisOCR VLM 模型配置（ovis 引擎用）：
    #   rag_ocr_engine    实现后端：mlx-vlm（safetensors 目录）| gguf（主模型
    #                     .gguf + mmproj*.gguf，llama-cpp 多模态）| onnx
    #                     （genai_config.json 目录，onnxruntime-genai 推理）
    #   rag_ocr_model_name 模型目录名（默认 OvisOCR3-MLX-4bit-mixed46，mlx-vlm 后端）
    #   rag_ocr_model_path 显式本地路径（优先于 models/<name>，留空自动）
    rag_ocr_engine: str = "mlx-vlm"
    rag_ocr_model_name: str = "OvisOCR3-MLX-4bit-mixed46"
    rag_ocr_model_path: str = ""
    # OCR 的 GGUF mmproj 视觉塔路径（可选，留空则按目录自动发现 / 纯文本）与
    # ONNX 的 tokenizer 路径（可选；ORT-GenAI 通常打包在模型目录内，故多留空）。
    rag_ocr_mmproj_path: str = ""
    rag_ocr_tokenizer_path: str = ""
    # docling OCR 渲染 scale（#132）：
    #   rag_ocr_scale_base    固定 scale 值（默认 2.0；原 3.0，位图内存 ∝ scale²）
    #   rag_ocr_scale_dynamic 动态策略开关（默认 False=固定用 base 值）
    #   rag_ocr_scale_table   动态策略下表格页的 scale（默认 2.5）
    # 动态策略开启时：convert 前预分析 PDF，表格页用 table 值、其余用 base 值。
    rag_ocr_scale_base: float = 2.0
    rag_ocr_scale_dynamic: bool = False
    rag_ocr_scale_table: float = 2.5
    # Apple Vision（ocrmac）识别级别：accurate（默认，精确）| fast（更快、质量略低）。
    # 同时作用于 docling 的 OcrMacOptions 与 ocrmac 兜底路径；切换后已构建的
    # docling converter 会释放重建，下一次同步/转换生效。
    rag_ocr_vision_level: str = "accurate"
    # OCR（图片型 PDF）：Apple M 系列上让 RapidOCR 走 CoreML EP（CPU+GPU+ANE），
    # 关掉则回退 onnxruntime 默认 EP。
    #
    # 默认 False（2026-10 实测修订）：CoreML EP 的原生缓存按**输入形状**保留，
    # 真实扫描书实测 ~67MB/页——182 页扫描件单文件就把峰值推到 4.99GB，叠加
    # 常驻的本地 LLM（MLX 统一内存不可换出）在 16GB 机器上触发系统级内存压力
    # （整机卡死/崩溃）。而同一本书走 CPU EP：峰值 3.10GB、耗时 172.6s vs
    # 282.0s（快 39%），输出字符数 58246 完全一致。即 CoreML 在本负载下既更慢
    # 又更耗内存且无质量收益，故默认关闭。
    # 仍保留开关：EP 实现改进、或小图/固定形状的大批量场景可能反转结论。
    # 另见 parsers._OCR_RSS_BUDGET_GB——即使本项为 True，内存护栏也会在原生
    # 缓存超预算时自动冲刷并永久降级到 CPU EP。
    rag_ocr_coreml: bool = False
    # 跨轮 KV / 前缀复用开关（本地主模型，2026-10-24 新增）。
    # 系统提示与历史在多轮间保持恒定，前缀不变的部分可直接复用上一轮算好的
    # KV，首字延迟大幅下降（GGUF 实测首轮 2.3s → 续接轮只 eval 增量）。
    # 关闭后每轮整体重建（全量预填充，最慢但最保守）——用于排查前缀错位导致
    # 的罕见乱码，或在上下文/显存极紧张时以时间换空间。
    local_llm_kv_reuse: bool = True
    # KV cache INT8 量化（省显存，质量近乎无损）。2026-10-24 需求：对 MLX 与
    # GGUF、主模型与辅助模型都启用。MLX 在模型默认缓存是标准 KV 缓存时换成
    # QuantizedKVCache；Qwen3.5 等线性注意力模型用 ArraysCache（无标准 KV），
    # 量化不适用，自动退回默认缓存（功能不降级）。GGUF 走 llama.cpp 的
    # type_k/type_v="q8_0"。None 同样按默认 True（bool(None) 会被当成 False）。
    local_llm_kv_quantize: bool = True
    # Flash attention（融合注意力），默认启用：长上下文与显存受限设备收益明显，
    # GGUF 上实测 Metal compute buffer 612→493 MiB(-19%)。GGUF 通过 llama.cpp 的
    # flash_attn=True 生效，加载失败会自动逐级降级；MLX 由 mlx_lm 原生使用
    # mx.fast.scaled_dot_product_attention，本身即融合注意力、无独立开关。
    local_llm_flash_attn: bool = True
    # 本地 GGUF 视觉塔（mmproj）路径与本地 ONNX 分词器路径（均可选，留空走默认）：
    #   local_llm_mmproj_path      GGUF 的 clip_model_path（多模态 GGUF 才需要）
    #   local_llm_tokenizer_path   ONNX 的独立 tokenizer 目录/文件（缺则随模型目录）
    local_llm_mmproj_path: str = ""
    local_llm_tokenizer_path: str = ""
    # RapidOCR 引擎池大小（设置区「并发实例」下拉，可选 1-6，默认 1）。
    # 背景：ocrmac 识别不了的页会整页透传到 RapidOCR，透传请求占比不低，
    # 单实例串行是扫描书解析的吞吐瓶颈；2+ 实例可并发提速（≈2 × 0.5GB 常驻）。
    # 固定纯 CPU EP——CoreML 单实例基线 1.7GB 且按输入形状 67MB/页爬升，
    # 并发会翻倍；CPU EP 的 arena 增量实测为 0 且更快（见 parsers 模块头）。
    # 设 1 退化为单实例串行（最省内存）；用户定版默认 1，需要时可在 UI 调到 2-6。
    rag_ocr_pool_size: int = 1
    # docling 转换器池大小（设置区「并发实例」下拉，可选 1-6，默认 1）。
    # 控制 docling 解析器同时 convert 几个文件；⚠️ docling 的 MPS 推理非线程安全，
    # 进程内多实例在 16GB 机器上会触发 GPU 重置硬崩，故默认 1 最稳；≥32GB 可试 2-6。
    rag_docling_pool_size: int = 1
    # OCR 前的图像归一化与增强（尺寸归一化 + 灰度 CLAHE + 锐化）。
    # 关掉则把渲染出的原始位图直接送进引擎（旧行为）。
    rag_ocr_preprocess: bool = True
    # OCR 前的二值化：灰度经锐化后用自适应阈值压成黑白。
    # 默认开——实测白底黑字的扫描件上字符数完全一致且更快（单页 4.15s →
    # 2.50s）。但二值化会丢掉灰度层次，对**有阴影/渐变/彩色插图**的页面可能
    # 少识别字（全书实测 -0.45%）。这类文档可关掉本项退回灰度路径。
    rag_ocr_binarize: bool = True

    # ---- 本地模型 provider 开关（应用内直接加载，不走网络）----
    # 每个模型用途一个开关：``api``（默认走网络实现）/ ``local``（加载本地权重）。
    # embedding / reranker / 主 LLM / 辅助 LLM 默认 ``local``（仓库自带 MLX 权重）。
    # 具体模型路径为空时走 local.registry 的默认值（models/ 下的自带权重）。
    #
    # 主 LLM：默认本地模式，默认加载 models/qwen3.5-4b-agentic-coder-v4-4bit-mlx。
    llm_provider: str = "local"
    local_llm_model: str = ""
    local_llm_backend: str = "mlx"
    # 本地主模型是否启用思考模式（Qwen3 系模板的 enable_thinking）。False 时
    # 模板注入空 <think></think> 块，模型直接作答——首字延迟显著降低，但
    # 复杂任务的推理质量会下降。
    local_llm_enable_thinking: bool = True

    # 辅助 LLM（本地专用，用于事实抽取等轻量子任务）：默认加载
    # models/Qwen3.5-2B-MLX-4bit。不带 OpenAI 模式（辅助任务始终本地）。
    # 辅助模型启用开关（设置窗口「启用」勾选框）：默认不启用。关闭时应用启动
    # 不自动加载、知识库同步结束后不自动重载；「加载模型」按钮仍可手动临时加载。
    aux_llm_enabled: bool = False
    aux_llm_provider: str = "local"
    aux_local_llm_model: str = ""
    aux_local_llm_backend: str = "mlx"
    aux_temperature: float = 0.3
    aux_max_tokens: int = 8192
    aux_top_p: float = 0.95
    aux_min_p: float = 0.05
    aux_top_k: int = 20
    aux_repetition_penalty: float = 1.1
    aux_request_timeout: float = 120.0
    # 辅助模型 KV 缓存相关（2026-10-24 需求：主/辅助都可配）。
    #   aux_local_llm_kv_reuse    跨轮 KV 复用（默认 False：辅助 prompt 每轮都变，
    #                           复用通常无意义；开放给用户按需开启）
    #   aux_local_llm_kv_quantize KV INT8 量化（默认 True，与主模型同款省显存）
    #   aux_local_llm_flash_attn  Flash attention（默认 True，同主模型）
    aux_local_llm_kv_reuse: bool = False
    aux_local_llm_kv_quantize: bool = True
    aux_local_llm_flash_attn: bool = True
    # 同主模型：辅助 GGUF 的 mmproj 路径、辅助 ONNX 的 tokenizer 路径（均可选）。
    aux_local_llm_mmproj_path: str = ""
    aux_local_llm_tokenizer_path: str = ""
    # 辅助模型思考模式（同 local_llm_enable_thinking，Qwen3 系模板专用）。
    # 默认 **关闭**：辅助模型只干事实抽取、要点提炼这类轻量子任务——输入短、
    # 输出短、要的是结构化结果而不是推理链。开思考会让它先吐一长串推理再给
    # 结论，首字延迟成倍上升（主模型实测 3.49s → 0.38s 的差额就是这段），而
    # 抽取质量并没有可观测收益。主模型默认仍开着（复杂任务需要推理）。
    aux_local_llm_enable_thinking: bool = False
    # 投机解码：主模型生成时用小草稿模型并行猜 token、一次验证多个，解码吞吐
    # 通常 1.5-2.5x。本仓库固定复用「已加载的辅助模型」当草稿（不另起权重），
    # 故无额外显存；辅助模型未加载时自动退化为普通自回归生成。0 = 关闭。
    local_llm_num_draft_tokens: int = 6
    # prefill 批大小（mlx-lm 的 prefill_step_size）：长 prompt（系统提示约 5900
    # token）预填充的分块大小，调大加快缓存失效轮（压缩）的重填；0 = 用默认值。
    local_llm_prefill_step_size: int = 4096
    # GGUF 上下文窗口（token）。0 = 自动（max_tokens + 1024，下限 8192）。
    # 默认 max_tokens=32768 时自动值约 33792，KV 显存/加载时间偏高；只做
    # 多轮对话、长文档场景可显式降到 16384/24576。显式值小于 prompt 长度
    # 时会触发容量保护（整体重建），启动日志会给出提示。
    local_llm_n_ctx: int = 0
    # GGUF 批处理大小（llama.cpp n_batch / n_ubatch）。默认 512；调大
    # （如 1024）可减少长 prompt 预填充的批次数，代价是更高的瞬时内存。
    local_llm_n_batch: int = 512
    local_llm_n_ubatch: int = 512

    embedding_provider: str = "local"
    # 默认 embedding：jina-embeddings-v5-text-nano 的 MLX int4 权重（EuroBERT-
    # 210M，last-token 池化；retrieval LoRA 已预合并，query/passage 靠
    # "Query: " / "Document: " 文本前缀区分，由 local/embedding.py 的 jina-v5
    # 前缀族自动叠加）。路径相对项目根解析（<root>/models/...）。支持
    # Matryoshka：向量库层截取前 128 维、重新 L2 归一化后量化到 int8，
    # 入库与查询同步（见 rag/vector_store.py，维度由 rag_embedding_dims 指定）。
    # 跨平台 / 无 Apple Silicon 时改用 ONNX 版：local_embedding_model 指向
    # models/jina-embeddings-v3-onnx-int4、local_embedding_backend="onnx"。
    local_embedding_model: str = "models/jina-embeddings-v5-text-nano-mlx-int4"
    local_embedding_backend: str = "mlx"
    # MLX Metal 缓冲缓存上限（MB）。MLX 默认 cache_limit = 统一内存的 ~75%，空闲
    # Metal buffer 不归还系统、一路涨到上限（16GB 机器上 ~12GB，是 #131 同步内存
    # 爆炸的根因）。压到 2GB：空闲即还、避免暴涨；同时给 embedding/LLM 编译后的
    # 核更宽松的缓存，减少重复编译开销。调大可略提速度但 idle 内存占用上升，调小
    # 省内存但可能因核被挤出而重编译变慢。2GB 是内存安全与速度的平衡点。
    mlx_cache_limit_mb: int = 2000

    reranker_provider: str = "local"
    local_reranker_model: str = "jina-reranker-v2-base-multilingual-onnx"
    local_reranker_backend: str = "onnx"

    # --- 默认模型自动下载（首次启动） ---
    # 默认本地模型（provider=local 的 embedding / reranker）在 models/ 缺失时，
    # 从 HF 镜像站按 <namespace>/<模型名> 仓库拉取**必需文件**（REST 树接口取
    # 清单 → 白名单过滤 → Range 断点续传），落盘 models/<模型名>/。见
    # local/model_downloader.py。下载完成前 UI 阻塞（模态进度对话框）。
    hf_mirror_base_url: str = "https://hf-mirror.com"
    hf_model_namespace: str = "arlenecc"
    model_auto_download: bool = True

    vlm_provider: str = "api"
    local_vlm_model: str = ""
    local_vlm_backend: str = "mlx"

    # Browser endpoint for webexec_js (Playwright-like bridge). Optional.
    browser_endpoint: str = ""

    # code_run / shell_run 的确认策略。默认 False = 风险分级（tools/risk.py）：
    # 只读与工作区内操作直接执行，sudo/系统控制/写工作区外路径等才弹确认。
    # True = 恢复旧的逐次确认行为。
    always_confirm_code: bool = False

    # web_scan / webexec_js 的初始 URL 私网/内网访问开关（SSRF 防护）。
    # 默认 False：拦截私网/loopback/链路本地/保留地址（如云元数据
    # 169.254.169.254），防止模型通过本工具读取内网凭证。本地调试需扫
    # localhost 时在配置中开启。重定向目标始终受 _is_blocked_host 约束。
    web_allow_private_hosts: bool = False

    # MCP servers —— 由 fastmcp 4.x Client 连接，支持两类配置（逐项 dict）：
    #   stdio 子进程（旧格式，继续兼容）:
    #     {"name", "command", "args"?, "env"?, "cwd"?, "timeout"?}
    #   远程 server（新增）:
    #     {"name", "url", "transport"?: "http"|"sse", "headers"?, "timeout"?}
    #     transport 缺省为 "http"（2025 streamable-HTTP）。
    # env 只透传白名单变量 + 配置内显式值，不会把父进程的密钥带给 server。
    # 例：
    #   [{"name": "filesystem", "command": "npx",
    #     "args": ["-y", "@modelcontextprotocol/server-filesystem", "/tmp"]},
    #    {"name": "remote", "url": "http://127.0.0.1:8080/mcp/",
    #     "headers": {"Authorization": "Bearer ..."}}]
    mcp_servers: list = field(default_factory=list)

    # ---- RSI（递归自我改进，参考 Harness2，见 docs/rsi_design.md）----
    # 触发模式：off（默认，零开销）/ auto（仅重复失败/纠正信号触发，受每日
    # 限额）/ on（用户显式指令触发）。
    rsi_mode: str = "off"
    # 任务级递归预算 k：1 = 单对比步（1 参考 + 2 探针 + 1 采纳重跑）；
    # k>1 走并行递归（agg，k 路候选 + k 路独立组合）或顺序递归（seq）。
    rsi_k: int = 1
    # auto 模式每日改进次数上限（每次改进 ≈ 4 次完整回放 + 3 个编辑会话）。
    rsi_auto_max_per_day: int = 3
    # 编辑器会话（INV/DOM/组合/反思）的最大轮数。
    rsi_editor_max_iterations: int = 30
    # 单次改进的成本硬上限（0 = 用内置默认，见 RSI_DEFAULT_TOKEN_BUDGET）。
    rsi_token_budget: int = 0
    rsi_wall_budget_s: float = 0.0
    # 采纳回归门的 holdout 任务；成对回放 base/候选，任一回退超过噪声地板即 KEEP_BASE。
    rsi_holdout_tasks: list = field(default_factory=list)

    # ---- 结构化 trace（见 src/agent/trace.py）----
    # 把每轮关键事件（run/tool/consolidate/guard/exit/rsi）写成 JSONL，落在
    # <workspace>/logs/trace-<date>.jsonl。默认开启：单条事件几十字节，8MB
    # 轮转；设 False 或环境变量 BASE_AGENT_TRACE=0 可完全关闭（零 IO）。
    trace_enabled: bool = True

    # ---- RAG MCP 服务（2025 streamable-HTTP）----
    # 将 RAG 能力以 MCP 工具形式对外暴露，供其它大模型应用对接使用。默认关闭。
    rag_mcp_enabled: bool = False
    # 监听范围：'localhost'（仅本机，监听 127.0.0.1）/ 'lan'（局域网，监听 0.0.0.0）
    rag_mcp_scope: str = "localhost"
    rag_mcp_port: int = 8080

    # 数值字段的类型，用于把 config.json 里的字符串/浮点值强制转换回正确类型。
    # 手工编辑过的 config.json 常出现 "32768"（字符串）或 32768.0（浮点），
    # 直接喂给 dataclass 会让后续算术/比较在运行时炸掉。
    _INT_FIELDS = ("max_tokens", "top_k", "max_iterations", "max_history",
                   "max_context_tokens", "rag_chunk_size", "rag_chunk_overlap",
                   "rag_search_top_k", "rag_embedding_dims",
                   "rag_condense_min_chars", "mlx_cache_limit_mb",
                   "rag_condense_max_chars", "memory_fact_extract_interval_hours",
                   "kernel_max_context_tokens", "kernel_raw_turns",
                   "kernel_consolidate_every", "kernel_max_tool_chars",
                   "kernel_max_digest_lines", "kernel_max_schema_tokens",
                   "max_run_tokens",
                   "rag_ocr_pool_size",
                   "rag_docling_pool_size",
                   "rag_binary_prefilter_top",
                   "aux_max_tokens", "aux_top_k",
                   "local_llm_num_draft_tokens", "local_llm_prefill_step_size",
                   "local_llm_n_ctx", "local_llm_n_batch",
                   "local_llm_n_ubatch",
                   "rag_mcp_port",
                   "rag_kg_max_entities", "rag_kg_max_relations",
                   "rag_kg_max_description_chars",
                   "rag_reading_quant_bits", "rag_reading_coarse_k",
                   "rag_reading_top_n", "rag_reading_chunk_max",
                   "rag_reading_chunk_min",
                   "rag_decision_coarse_k", "rag_decision_core_top",
                   "rag_decision_top_n",
                   "rag_wiki_refine_batch", "rag_wiki_dream_sample_size",
                   "rag_wiki_dream_max_patches", "memwiki_max_inject",
                   "rsi_k", "rsi_auto_max_per_day",
                   "rsi_editor_max_iterations", "rsi_token_budget")
    _FLOAT_FIELDS = ("temperature", "top_p", "min_p", "repetition_penalty",
                     "request_timeout", "context_shrink_ratio",
                     "rag_rerank_min_similarity",
                     "rag_chunk_overlap_percent", "rag_chunk_semantic_threshold",
                     "rag_wiki_refine_delay_seconds",
                     "rag_wiki_dream_interval_hours",
                     "memwiki_relevance_threshold",
                     "memwiki_archive_unused_days",
                     "memwiki_dream_interval_hours",
                     "rag_reading_semantic_threshold",
                     "rag_reading_min_score",
                     "aux_temperature", "aux_top_p", "aux_min_p",
                     "aux_repetition_penalty", "aux_request_timeout",
                     # 这些是 float/bool 却被错分进 _STR_FIELDS —— config.json
                     # 里手写成 "2.0" 或 2 后，运行期 set_ocr_scale_config 会
                     # 把 str 当 truthy（bool）或对 float 比较报错。
                     "rag_ocr_scale_base", "rag_ocr_scale_table",
                     "rsi_wall_budget_s")
    _STR_FIELDS = ("base_url", "api_key", "model", "workspace", "knowledge_base",
                   "fallback_base_url", "fallback_api_key", "fallback_model",
                   "rag_embedding_model", "rag_rerank_model", "rag_pdf_engine",
                   "rag_ocr_engine", "rag_ocr_model_name", "rag_ocr_model_path",
                   "browser_endpoint", "llm_provider", "local_llm_model",
                   "local_llm_backend", "embedding_provider", "local_embedding_model",
                   "local_embedding_backend", "reranker_provider", "local_reranker_model",
                   "local_reranker_backend", "vlm_provider", "local_vlm_model",
                   "local_vlm_backend",
                   "aux_llm_provider", "aux_local_llm_model", "aux_local_llm_backend",
                   "local_llm_mmproj_path", "local_llm_tokenizer_path",
                   "aux_local_llm_mmproj_path", "aux_local_llm_tokenizer_path",
                   "rag_ocr_mmproj_path", "rag_ocr_tokenizer_path",
                   "rag_ocr_vision_level",
                   "rag_mcp_scope", "rag_kg_strategy", "rag_kg_extractor",
                   "rag_reading_model_dir",
                   "rag_mode", "rag_wiki_dir", "rag_decision_model_backend",
                   "memwiki_dir",
                   "rag_decision_model_path", "rag_partitions",
                   "rsi_mode")
    _BOOL_FIELDS = ("rag_rerank_enabled", "rag_auto_ingest", "always_confirm_code",
                    "scrub_tool_env",
                    "rag_ocr_coreml", "rag_ocr_preprocess", "rag_ocr_binarize",
                    "rag_ocr_scale_dynamic", "aux_llm_enabled",
                    "local_llm_enable_thinking", "aux_local_llm_enable_thinking",
                    "local_llm_flash_attn", "aux_local_llm_flash_attn",
                    "rag_matryoshka_enabled", "rag_binary_prefilter_enabled",
                    "web_allow_private_hosts", "rag_mcp_enabled",
                    "rag_kg_glean_enabled", "rag_kg_llm_raw_json",
                    "rag_kg_constrained_decode",
                    "rag_kg_raw_constrained_json", "rag_kg_raw_constrained_delim",
                    "rag_presentation_mode",
                    "rag_reading_mode_enabled", "rag_reading_use_ann",
                    "rag_embed_background",
                    "rag_decision_use_core_sentences",
                    "rag_wiki_two_stage",
                    "rag_wiki_dream_enabled",
                    "rag_condense_use_core_sentences",
                    "rag_summary_use_core_sentences",
                    "rag_multi_decision_mode",
                    "memory_system_enabled",
                    "memory_fact_extract_enabled",
                    "memory_turn_fact_extract_enabled",
                    "memwiki_enabled", "memwiki_dream_enabled",
                    "trace_enabled")

    def __post_init__(self) -> None:
        """构造期即归一多知识分区（_migrate 只在 load() 路径触发）。"""
        self._normalize_partitions()

    @classmethod
    def _coerce(cls, name: str, value):
        """Force a raw JSON value into the declared field type.

        Returns ``None`` when the value cannot be coerced, so the caller can
        fall back to the dataclass default instead of storing a wrong type.
        """
        # null 一律视为「字段缺失」：str(None) 会产生字符串 "None"，随后
        # base_url + "/models" 之类的拼接会把它当真实值用；workspace = "None"
        # 更是会在当前目录创建一个名为 None 的目录。
        if value is None:
            return None
        try:
            if name in cls._INT_FIELDS:
                return int(value)
            if name in cls._FLOAT_FIELDS:
                return float(value)
            if name in cls._STR_FIELDS:
                # 只接受真正的字符串：手写 config.json 把 model 写成列表/字典
                # 时，str() 会存成 "['x']" 这类垃圾值而不是回退默认。
                return value if isinstance(value, str) else None
            if name in cls._BOOL_FIELDS:
                # bool("false") 是 True——手工编辑配置时常见的 "false"/"no"/"0"
                # 字符串会把用户显式的关闭悄悄变成打开。只接受明确的映射。
                if isinstance(value, bool):
                    return value
                if isinstance(value, (int, float)):
                    return bool(value)
                s = str(value).strip().lower()
                if s in ("true", "1", "yes", "on"):
                    return True
                if s in ("false", "0", "no", "off", ""):
                    return False
                return None
        except (TypeError, ValueError):
            return None
        return value

    @classmethod
    def load(cls, path: str) -> "AgentConfig":
        import json

        if not os.path.exists(path):
            return cls()
        try:
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
            if not isinstance(data, dict):
                raise ValueError("config root is not an object")
        except (OSError, json.JSONDecodeError, ValueError) as e:
            # 配置文件损坏（写一半崩溃 / 手工编辑出错）时不能让程序起不来：
            # 备份坏文件后用默认配置启动，用户重新「应用配置」即可恢复。
            logger.warning("config: %s 无法解析 (%s)，备份后使用默认配置", path, e)
            try:
                os.replace(path, path + ".corrupt")
            except OSError:
                pass
            return cls()

        known = {k for k in cls.__dataclass_fields__}  # type: ignore[attr-defined]
        kwargs = {}
        for k, v in data.items():
            if k not in known:
                # config.json 可能与另一个共用 ~/.base-agent 的软件共享同一文件，
                # 对方会写入本方不识别的键（参数定义不同）——这些不是拼写错误，
                # 不该刷 "ignoring unknown key" 噪音，也不能在 save() 时被冲掉。
                # 仅在 debug 级别记录，便于排查真正的拼写错误。
                logger.debug("config: 忽略外部软件写入的键 %r（共享配置文件）", k)
                continue
            coerced = cls._coerce(k, v)
            if coerced is not None:
                kwargs[k] = coerced
        # 一次性迁移：旧配置没有 rag_mode 键，但勾选了「快速粗筛」→ 迁移为
        # 极速检索模式（rag_mode="fast"）。仅在旧配置（无 rag_mode 键）时生效，
        # 新配置里 rag_mode 是显式保存的，快速粗筛勾选不再反向驱动模式。
        if ("rag_mode" not in data
                and kwargs.get("rag_binary_prefilter_enabled")):
            kwargs["rag_mode"] = "fast"
        cfg = cls(**kwargs)
        cfg._migrate()
        return cfg

    def _migrate(self) -> None:
        """Normalize obsolete config values from older versions.

        Runs after loading from disk so that stale values saved before a
        migration don't break the current code. Silently rewrites the
        in-memory config; the next ``save()`` persists the fix.
        """
        # Pre-LanceDB era used sentence-transformers model names or
        # ChromaDB defaults that FastEmbed doesn't recognize. Map any
        # unsupported embedding model to the current default.
        _DEPRECATED_EMBEDDING_MODELS = {
            "all-MiniLM-L6-v2",
            "sentence-transformers/all-MiniLM-L6-v2",
            "BAAI/bge-small-zh-v1.5",
            "BAAI/bge-large-zh-v1.5",
            "",
        }
        if self.rag_embedding_model in _DEPRECATED_EMBEDDING_MODELS:
            self.rag_embedding_model = "nomic-ai/nomic-embed-text-v1.5-Q"
        # Non-quantized nomic-embed-text-v1.5 (~548MB) → quantized -Q (~137MB).
        # Same 768-dim embeddings, 4x smaller download, same quality.
        elif self.rag_embedding_model == "nomic-ai/nomic-embed-text-v1.5":
            self.rag_embedding_model = "nomic-ai/nomic-embed-text-v1.5-Q"
        # fp32 全量 reranker（2.27GB）→ 官方 INT8 量化版（~570MB）。
        # cross-encoder 只产出排序分数，INT8 的排序质量损失可忽略，体积与
        # 常驻内存降到 1/4。旧配置里持久化的 fp32 名必须迁走，否则用户会
        # 继续每次加载 2.27GB。
        elif self.rag_rerank_model == "BAAI/bge-reranker-v2-m3":
            self.rag_rerank_model = "BAAI/bge-reranker-v2-m3-int8"
        # 后端标识归一化：配置被手工编辑 / 旧版本 / 外部工具写入时，*_backend
        # 可能是 UI 显示名（"mlx-lm"）或 llama.cpp 旧称（"llama_cpp"）。不归一化
        # 会让 LocalLLMClient 抛「未知 LLM 后端」→ 主模型加载失败、每句都报错
        # （用户侧表现就是「莫名抽风」）。统一走 local.backends 的别名表。
        from .local.backends import normalize_backend
        for fname in ("local_llm_backend", "aux_local_llm_backend"):
            raw = getattr(self, fname, None)
            if raw is None:
                continue
            norm = normalize_backend(raw)
            if norm and norm != raw:
                logger.warning(
                    "config: %s=%r 不是合法后端标识，已归一化为 %r",
                    fname, raw, norm)
                setattr(self, fname, norm)
            elif norm is None:
                logger.warning(
                    "config: %s=%r 无法识别，已回退为 mlx", fname, raw)
                setattr(self, fname, "mlx")
        # local_llm_kv_reuse 被写成 null 时 bool(None)=False，会把跨轮 KV 复用
        # 静默关掉（每句全量预填充、明显变慢）。None → 默认值 True。
        if getattr(self, "local_llm_kv_reuse", None) is None:
            logger.warning(
                "config: local_llm_kv_reuse=null 已回退为默认值 True"
                "（null 会被当成 False，导致跨轮 KV 复用被关掉）")
            self.local_llm_kv_reuse = True
        # 同上：local_llm_kv_quantize=null → 默认 True（否则 INT8 KV 量化被静默关掉）。
        if getattr(self, "local_llm_kv_quantize", None) is None:
            self.local_llm_kv_quantize = True
        # 同上：aux 侧 kv 字段 null → 默认值（与 main 对称）。
        if getattr(self, "aux_local_llm_kv_reuse", None) is None:
            self.aux_local_llm_kv_reuse = False
        if getattr(self, "aux_local_llm_kv_quantize", None) is None:
            self.aux_local_llm_kv_quantize = True
        # 同上：flash attention 字段被写成 null → 默认 True（否则 FA 被静默关掉）。
        if getattr(self, "local_llm_flash_attn", None) is None:
            self.local_llm_flash_attn = True
        if getattr(self, "aux_local_llm_flash_attn", None) is None:
            self.aux_local_llm_flash_attn = True
        # Old LLMClient builds defaulted to max_tokens=4096. Only rewrite the
        # value when it is still that legacy default — an explicitly chosen
        # small budget (e.g. 4096 for a local 4K model) must survive; silently
        # bumping every sub-8192 value would fight the user on every start.
        if self.max_tokens == 4096:
            self.max_tokens = 32768
        # 切片旧默认 500 → 新默认 800：默认 embedding 已切到 nomic（RoPE 8192
        # 窗口，800 token 不会被截断）。仅当仍是旧默认值时迁移，用户显式设置的
        # 其它值保持不变（若仍用 bge，引擎会按其 512 窗口把 800 夹回 ~510）。
        if self.rag_chunk_size == 500:
            self.rag_chunk_size = 800
        # max_context_tokens was introduced at 32000; older configs that
        # saved a stale small value should also be bumped. Track max_tokens
        # so the shrink threshold follows the model's actual window.
        if self.max_context_tokens < 8192:
            self.max_context_tokens = self.max_tokens
        # 辅助模型默认参数调优（2026-10-31 需求：辅助模型仅做事实抽取等轻量子
        # 任务，降低输出上限 + 低温 + 轻微重复惩罚 → 加快响应、忠于原文、避免
        # 无效重复）。仅当仍是旧默认值时迁移，用户显式设置的值保持不变。
        if self.aux_max_tokens == 32768:
            self.aux_max_tokens = 8192
        if self.aux_temperature == 0.7:
            self.aux_temperature = 0.3
        if self.aux_repetition_penalty == 1.0:
            self.aux_repetition_penalty = 1.1
        # OvisOCR 默认模型升级：OvisOCR2-0.8B-MLX-4bit → OvisOCR3-MLX-4bit-mixed46。
        # 旧配置持久化的旧默认名必须迁走，否则用户继续加载 OvisOCR2（磁盘上已
        # 替换为 OvisOCR3 时）导致 OCR 模型加载失败。只精确匹配旧默认字符串——
        # 用户若显式选了别的 OvisOCR2 目录名则不受影响。
        if self.rag_ocr_model_name == "OvisOCR2-0.8B-MLX-4bit":
            self.rag_ocr_model_name = "OvisOCR3-MLX-4bit-mixed46"
        # Apple Vision 识别级别只接受 accurate / fast；手改配置写成其它值
        # （True/None/"precise"）时回退到精确模式，避免 OcrMacOptions 构造失败。
        self.rag_ocr_vision_level = str(
            self.rag_ocr_vision_level or "").strip().lower()
        if self.rag_ocr_vision_level not in ("accurate", "fast"):
            self.rag_ocr_vision_level = "accurate"
        # 本地 embedding 默认模型定为 jina-embeddings-v5-text-nano（MLX int4，
        # EuroBERT-210M，支持 Matryoshka；中文实测检索/STS 不劣于 v3 且约 4 倍速）。
        # 空路径（旧配置默认走 fastembed 网络模型）、历史默认 bge-small-zh-v1.5-mlx
        # 与上一代默认 jina-embeddings-v3-mlx-int4 都迁到新默认；nomic 用户
        # （非 bge/空）保持原样。用户显式指定的其它本地模型目录保持原样。
        # 迁移会改变模型指纹/向量维度，旧向量库需清空重建。
        if not self.local_embedding_model or self.local_embedding_model in (
            "bge-small-zh-v1.5-mlx", "models/bge-small-zh-v1.5-mlx",
            "jina-embeddings-v3-mlx-int4", "models/jina-embeddings-v3-mlx-int4",
        ):
            self.local_embedding_model = "models/jina-embeddings-v5-text-nano-mlx-int4"
        if not self.local_reranker_model:
            # 默认 reranker 改为 jina（onnx / CPU-only）。仅在「未显式指定本地
            # 模型」时填充——显式指定了其它模型（如 bge-mxfp8）的用户保持原样。
            # jina 必须走 onnx 后端，故后端一并归一到 onnx，避免「模型=jina 但
            # 后端=mlx」让 mlx_lm 误加载 onnx 权重而失败。
            self.local_reranker_model = "jina-reranker-v2-base-multilingual-onnx"
            self.local_reranker_backend = "onnx"
        # Matryoshka 裁剪维度归一：仅在启用且为受支持的 128/256/512 时保留，
        # 其它值（含 <=0）归一到默认 128，避免无效维度导致截断逻辑异常。关闭时不裁剪。
        if getattr(self, "rag_matryoshka_enabled", True):
            if self.rag_embedding_dims not in (128, 256, 512):
                self.rag_embedding_dims = 128
        else:
            self.rag_embedding_dims = 0
        # 检索阅读模式参数归一：UI 只提供固定选项，但 config.json 可能被手改。
        # 非法值回退默认，切片尺寸保证 min <= max 且 max 有安全下限。
        if self.rag_reading_quant_bits not in (2, 4):
            self.rag_reading_quant_bits = 4
        if self.rag_reading_coarse_k not in (10, 20, 50, 100):
            self.rag_reading_coarse_k = 50
        if self.rag_reading_top_n not in (1, 3, 5):
            self.rag_reading_top_n = 3
        if self.rag_reading_chunk_max < 500:
            self.rag_reading_chunk_max = 3000
        if self.rag_reading_chunk_min < 100:
            self.rag_reading_chunk_min = 2500
        self.rag_reading_chunk_min = min(
            self.rag_reading_chunk_min, self.rag_reading_chunk_max)
        try:
            threshold = float(self.rag_reading_semantic_threshold)
        except (TypeError, ValueError):
            threshold = 0.55
        # 上限 0.55 是本模式的产品默认；下限 0.15 与 doc_chunker 的自适应下限
        # 一致，避免手改成 0 让所有句间空隙都成为切点。
        self.rag_reading_semantic_threshold = min(0.55, max(0.15, threshold))
        # 相关度门限：0 = 关闭；上限 0.95 防止手改成 1.0 后永远无结果。
        try:
            min_score = float(self.rag_reading_min_score)
        except (TypeError, ValueError):
            min_score = 0.61
        self.rag_reading_min_score = min(0.95, max(0.0, min_score))
        # RAG 检索模式归一：手改 config.json 写非法值时回退向量检索模式。
        if self.rag_mode not in ("vector", "fast", "decision", "wiki"):
            self.rag_mode = "vector"
        try:
            threshold = float(self.rag_chunk_semantic_threshold)
        except (TypeError, ValueError):
            threshold = 0.55
        self.rag_chunk_semantic_threshold = min(0.55, max(0.15, threshold))
        self.rag_wiki_dir = str(self.rag_wiki_dir or "")
        self.rag_wiki_two_stage = bool(self.rag_wiki_two_stage)
        try:
            self.rag_wiki_refine_delay_seconds = max(
                0.0, float(self.rag_wiki_refine_delay_seconds))
        except (TypeError, ValueError):
            self.rag_wiki_refine_delay_seconds = 2.0
        self.rag_wiki_dream_enabled = bool(self.rag_wiki_dream_enabled)
        try:
            self.rag_wiki_dream_interval_hours = max(
                0.0, float(self.rag_wiki_dream_interval_hours))
        except (TypeError, ValueError):
            self.rag_wiki_dream_interval_hours = 24.0
        self.rag_wiki_refine_batch = max(
            1, min(int(self.rag_wiki_refine_batch or 10), 50))
        self.rag_wiki_dream_sample_size = max(
            0, min(int(self.rag_wiki_dream_sample_size or 0), 50))
        self.rag_wiki_dream_max_patches = max(
            0, min(int(self.rag_wiki_dream_max_patches or 0), 50))
        # Wiki 长期记忆参数归一
        self.memwiki_enabled = bool(self.memwiki_enabled)
        self.memwiki_dir = str(self.memwiki_dir or "")
        self.memwiki_dream_enabled = bool(self.memwiki_dream_enabled)
        try:
            threshold = float(self.memwiki_relevance_threshold)
        except (TypeError, ValueError):
            threshold = 0.35
        self.memwiki_relevance_threshold = min(0.95, max(0.0, threshold))
        self.memwiki_max_inject = max(1, min(int(self.memwiki_max_inject or 5), 5))
        try:
            self.memwiki_archive_unused_days = max(
                0.0, float(self.memwiki_archive_unused_days))
        except (TypeError, ValueError):
            self.memwiki_archive_unused_days = 14.0
        try:
            self.memwiki_dream_interval_hours = max(
                0.0, float(self.memwiki_dream_interval_hours))
        except (TypeError, ValueError):
            self.memwiki_dream_interval_hours = 24.0
        # 决策判定模式参数归一：UI 只提供固定选项，非法值回退默认。
        if self.rag_decision_model_backend not in ("mlx-vlm", "valen",
                                                   "mlx-lm", "gguf"):
            self.rag_decision_model_backend = "mlx-vlm"
        if self.rag_decision_coarse_k not in (20, 50, 100):
            self.rag_decision_coarse_k = 50
        if self.rag_decision_core_top not in (3, 5):
            self.rag_decision_core_top = 3
        if self.rag_decision_top_n not in (3, 5, 10):
            self.rag_decision_top_n = 5
        # 多知识分区归一：非法 JSON / 结构错误时回退空串（单知识库模式）。
        self._normalize_partitions()

    def _normalize_partitions(self) -> None:
        """校验并归一 rag_partitions；空/非法时按旧 knowledge_base 合成默认分区。"""
        import json

        raw = (self.rag_partitions or "").strip()
        parts = []
        if raw:
            try:
                data = json.loads(raw)
                if isinstance(data, list):
                    for item in data:
                        if not isinstance(item, dict):
                            continue
                        name = str(item.get("name") or "").strip()
                        path = str(item.get("path") or "").strip()
                        if not name or not path:
                            continue
                        parts.append({
                            "name": name,
                            "path": path,
                            "enabled": bool(item.get("enabled", True)),
                            "default": bool(item.get("default", False)),
                        })
            except (ValueError, TypeError):
                parts = []
        if not parts:
            # 老配置兼容：无分区但有 knowledge_base → 合成唯一默认分区
            kb = (self.knowledge_base or "").strip()
            if kb:
                parts = [{"name": "默认知识库", "path": kb,
                          "enabled": True, "default": True}]
            self.rag_partitions = json.dumps(parts, ensure_ascii=False) if parts else ""
            return
        # 名字去重（后者加后缀）；有且仅一个 default；default 必须 enabled。
        seen: set = set()
        has_default = False
        for i, p in enumerate(parts):
            base, n = p["name"], 2
            while p["name"] in seen:
                p["name"] = f"{base}_{n}"
                n += 1
            seen.add(p["name"])
            if p["default"] and p["enabled"] and not has_default:
                has_default = True
            else:
                p["default"] = False
        if not has_default:
            first_enabled = next((p for p in parts if p["enabled"]), None)
            if first_enabled is not None:
                first_enabled["default"] = True
            else:
                parts[0]["enabled"] = True
                parts[0]["default"] = True
        self.rag_partitions = json.dumps(parts, ensure_ascii=False)

    def get_partitions(self) -> List[dict]:
        """解析后的分区列表（已归一）。"""
        import json

        try:
            data = json.loads(self.rag_partitions or "[]")
            return data if isinstance(data, list) else []
        except (ValueError, TypeError):
            return []

    def get_default_partition(self) -> Optional[dict]:
        """默认分区（必须 enabled）；无则取第一个启用分区，再无则 None。"""
        parts = self.get_partitions()
        for p in parts:
            if p.get("default") and p.get("enabled"):
                return p
        for p in parts:
            if p.get("enabled"):
                return p
        return None

    @staticmethod
    def list_config_backups(path: str) -> List[str]:
        import glob
        return sorted(glob.glob(f"{path}.bak-*"))

    @staticmethod
    def restore_config_backup(path: str, backup: str) -> bool:
        """从指定备份恢复 config.json（调用方负责重载到 UI）。"""
        import shutil
        import os
        if not backup or not os.path.isfile(backup):
            return False
        try:
            shutil.copy2(backup, path)
            return True
        except OSError:
            return False

    def save(self, path: str) -> None:
        import json
        import shutil
        import time

        from .atomic_io import atomic_write_json

        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        # 保留「本软件不认识的键」：config.json 可能与另一个共用 ~/.base-agent
        # 的软件共享同一文件，对方会写入本方不识别的键（参数定义不同）。旧实现
        # 直接 dump self.__dict__ 会把那些外来键冲掉，导致另一个软件的配置丢失。
        # 因此先读回现有文件，把本方管理的已知字段覆盖上去，其余键原样保留。
        out: dict = {}
        if os.path.exists(path):
            try:
                with open(path, "r", encoding="utf-8") as f:
                    existing = json.load(f)
                if isinstance(existing, dict):
                    out = dict(existing)
            except (OSError, json.JSONDecodeError):
                pass
        for name in type(self).__dataclass_fields__:
            out[name] = getattr(self, name)
        # 配置版本备份：保存前留一份时间戳快照（最多 5 份），供 UI 回退。
        if os.path.isfile(path):
            try:
                backup = f"{path}.bak-{time.time_ns()}"
                shutil.copy2(path, backup)
                backups = sorted(
                    p for p in __import__("glob").glob(f"{path}.bak-*")
                )
                for old in backups[:-5]:
                    os.unlink(old)
            except OSError:
                pass
        # 统一原子写：唯一 tmp + fsync + 继承原文件权限（旧实现新建文件
        # 会变成 0600，破坏与本软件共享 config.json 的其它工具）。
        atomic_write_json(path, out, indent=2)

    def ensure_workspace(self) -> str:
        os.makedirs(self.workspace, exist_ok=True)
        return self.workspace
