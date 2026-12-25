# Changelog

---

## 2026-12-24 · 1.3.6 · 对齐打包版本号并补全变更日志

> chore: `pyproject.toml` 与两个 `.spec` 的 `CFBundleShortVersionString` 统一对齐到 `1.3.6`

- 修复版本号自 `1.2.18` 起与 git tag 脱节的问题（此前多次发版未同步打包元数据）
- 补全 1.3.0～1.3.5 变更条目

## 2026-12-24 · 1.3.5 · 重构长期记忆为 Wiki 模式

> feat(memory): 完善提取/校验/抽检/检索闭环

- 新增 `src/agent/memwiki/`：Markdown 词条 + SQLite FTS5 `memory` 表（`file_path,title,tags,links,body`），BM25 权重 `[0,10,5,3,1]`，jieba `QuerySegment` 入库 / `MixSegment` 查询
- 抽取器对比已有记忆去重与消解矛盾，双时间轴 + TTL，过滤噪声与敏感信息，允许空输出
- 新增 `quality.py` 质量校验与自动修复、`dream.py` 抽检/Dreaming 整理（遗忘/归档/提权/合并）
- 检索阈值过滤 + `user/scope/type` 结构化过滤 + 相关性/新近度/重要性/使用率打分融合，画像常驻、≤5 条注入
- 重构 `long_memory` 工具与 `LongTermMemory`，4h 周期抽取与 L4 蒸馏统一写 memwiki
- 附带核心句/全书摘要噪声过滤改动

## 2026-12-13 · 1.3.5 前置 · 完善 RAG Wiki 两阶段构建与多知识分区隔离

> feat(rag): 草稿快速构建 + 后台全量精修、热点优先、Dreaming 与分区隔离

- Wiki 两阶段：草稿快速构建 + 后台全量精修，支持按需热点优先
- Dreaming：仅 final 条目抽查并合并回写，原子写入
- 多知识分区：wiki 根/摘要/Fast-ColBERT/检索按分区隔离，索引扫描改 glob 避免串库
- 检索：wiki FTS + chunk BM25 + source chunk 回填，结果带 partition
- 切片：章节/标题优先、语义回退、表格代码块保护、5% 重叠
- 质量：wiki_lint/schema/escalations 与索引一致性；性能：缓存节流、原子写、损坏状态备份

## 2026-12-11 · 1.3.4 · 新增 Knowledge Wiki 检索模式与质量校验

> feat(rag): Markdown 词条 + SQLite FTS5 BM25 加权检索

- `rag_mode` 增加 `wiki`：新增 `wiki_index` / `wiki_quality`，词条构建、增量同步与冲突/超长/过期质检
- RAG 工具在 wiki 模式直接注入词条原文并附原文气泡；索引构建辅助模型优先，主模型以隔离 KV 兜底
- `config` 增加 `rag_wiki_dir`，UI 检索模式增加「wiki模式」；引入 `tools/knowledge-wiki` 参考实现

## 2026-12-11 · 1.3.3 · harness 治理收敛 + 可观测与成本控制

> feat: 晚注册工具缓存失效、子代理隔离、提示预算化与单轮 token 预算

- MCP 晚注册工具双层缓存失效，下一轮即可见；委派子代理继承父 harness、只读父工作区，关闭 RSI/长期记忆并回传产物
- 系统提示预算化装配，按 guardrails 优先级裁剪并硬性封顶；子进程环境变量脱敏、工具输出不可信信封、确认操作入 trace
- RSI auto 改为 propose-only，落盘前校验安全不变量
- 新增 `llm_step` 指标、提示/harness 指纹、trace 30 天保留与用量字段脱敏豁免
- 单轮 `max_run_tokens` 预算停车 + 备用模型自动切换；会话快照保存/恢复回归验证；移除 `tools/harness2`

## 2026-12-09 · 1.3.2 · 完善 harness 治理与评估闭环

> feat: 可验证的 RSI 采纳门槛、硬性 harness 规则、trace 阶段与审计 UI

- 新增可验证 RSI adoption gates、hard harness rules、trace stages、tool declarations
- 增加审计 UI 与安全加固

## 2026-12-08 · 1.3.1 · 加固 harness 运行时与治理

> feat: 可取消工具执行、会话快照、RSI 效果追踪、trace 生命周期与 UI 生命周期安全

- 工具执行可取消，会话快照保存/恢复
- RSI effect tracking、trace 生命周期管理、UI 生命周期安全与工具边界加固

## 2026-11-30 · 1.3.0 · 完善工具输出压缩统计行保留与 stderr 优先级

> fix(tools): 压缩策略与错误呈现修正

- SUMMARY 增补包管理器安装统计行（`Successfully installed` / `added N packages`），exit=0 激进压缩保留安装数量与耗时
- 失败场景 stderr 专项预算预留（≤budget/2），保证 stderr 按行序排最后也不被挤掉
- 负退出码映射信号名（SIGKILL/SIGTERM...），`render_error` 显式告知 killed；jest 失败用例详情保留

## 2026-10-27 · 调整：子批下限 2 → 4（防御性抬高地板）

> 即使 RSS 软墙等异常降档路径仍触发 `force_down`，也不应把吞吐打到地板 2。
> 将 `_SUBBATCH_MIN` 由 2 抬到 4；上限 64 / 步进 2 / 启动 16 维持不变。
> `force_down`、clamp、`test_subbatch_never_below_min` 等均以该常量为准，自动生效。
> `tests/test_subbatch_tuner.py` 全过（7/7）。

## 2026-10-27 · 修复：RSS 软墙把 bge 嵌入子批钉死在最小 2（绝对阈值过激）

> 现象：真实同步日志里嵌入子批稳定在 `size=2`（最小），吞吐平坦（~40-50k 字符/s），
> 即「快模型沉底」的旧症状重现。但本次根因与上次（窗口比率噪声）不同。

### 根因
`_embed_chunks` 每子批查 RSS，只要 `rss > 8GB` 就调 `tuner.force_down()`；而同进程内
docling 转换器（~7-9GB）+ MLX 主/辅 LLM + LanceDB 的**稳定基线本就在 6-10GB**（#129
注释自陈）。绝对阈值 8GB 落在区间内 → **每个子批都触发 `force_down`**，把子批一路压到 2。
更致命的是：嵌入激活已被 `_SUBBATCH_SHAPE_BUDGET` 钳死在 ~2GB，缩小子批**并不能**降低
docling/LLM 占用的 RSS → RSS 永远 >8GB → 永远触发 → 永久卡死在 2。与旧 5GB 闩锁版同形
（#129 注释已预警）。

### 改动（`vector_store.py`）
- `rss_over_limit(rss_gb)` 改**相对基线**判定：首次观测记基线（**高水位**只升不降，吸收同步中
  后加载的 docling/LLM 常驻内存）；仅当 RSS 高出 `_SUBBATCH_RSS_HEADROOM`（2.5GB，嵌入
  激活预算）**且**越过绝对地板 `_SUBBATCH_RSS_LIMIT`（现 13GB，16GB 机器临近 OOM 的硬红线）
  才降档。docling/LLM 占的内存是基线一部分，其波动不再触发降档；嵌入循环自身只贡献被形状
  预算限制的激活，正常不越线，墙退化为「仅对真正异常 RSS 尖峰」报警。
- 判定顺序修正：先按旧基线算有效上限并判定，**再**把基线抬到高水位（否则任何观测值都会先变成
  新基线、上限随之抬升，导致永远不触发）。
- `force_down` 日志去掉硬编码的 8GB 数字（改为「相对基线」表述）。

### 验证
`tests/test_subbatch_tuner.py` 新增：稳态 9GB RSS 下相对基线逻辑**不触发**、子批停在 16；
对照用旧「绝对 8GB」逻辑复刻，确证它会把子批钉死在 2；`rss_over_limit` 语义单测（记基线 /
同基线不触发 / 越绝对地板触发 / 高水位吸收后加载内存 / 回落不触发）。相关 RAG 套件全过。
## 2026-10-26 · 验证：bge-small 的 MLX 缓存上限生效且全程不爆内存

> 用户确认 bge-small（默认 `local`+`mlx` 后端）嵌入时的 MLX Metal buffer 缓存上限
> 是否真正生效、不会爆内存。

### 结论（已用测试实证）
- bge-small 默认走 `LocalEmbeddingFunction` 的 **MLX 后端**，前向激活进入 MLX 的
  Metal buffer 缓存池，正是 `configure_mlx_memory_limits` 管的那块内存。
- 上限 = **1GB**，在应用初始化（`factory.py` `configure_local_models`）与每轮同步
  起点（`engine.py` `build_index` 内）两处调用 `configure_mlx_memory_limits()` 设下。
- 关键：每文件后 `release_mlx_pool()` 里的 `mx.clear_cache()` **只释放未使用 buffer，
  不重置 `set_cache_limit` 的全局上限**（MLX 标准行为，本仓库代码也依赖此——若会
  重置，#131 修复在第一个文件后就失效）。故 1GB 上限**全程持续生效**，bge 的缓存
  池被钉死在 1GB 内，不可能无限涨。
- 1GB 远宽松于 bge-small 所需（权重 ~90MB fp32，单批激活仅数十 MB），故**可用、不
  会 thrashing/报错**；同时子批 `_SUBBATCH_SHAPE_BUDGET`（6M 单位）与
  `_SUBBATCH_RSS_LIMIT`（8GB 软墙）还独立约束激活内存，双保险。

### 验证
新增 `tests/test_mlx_cache_limit.py`：monkeypatch 证明 `configure_mlx_memory_limits`
接到 `mx.set_cache_limit(1e9)`；断言默认配置 bge 走 mlx；并实测 `clear_cache` 多次
后 `set` 调用序列仍为单次（证明不重置上限）。仅 macOS/装 mlx 时跑（importorskip）。
本文件记录每次提交的可见行为变更。格式参考 Conventional Commits，按时间倒序排列。

---

## 2026-10-26 · 修复：切片内容保真兜底（任何路径/EF 下都不丢原文）

> 在修复 bge 512 窗口截断（切片不超窗、不截断）之后，进一步确认「切片本身不丢字符」。
> 排查发现：语义/混合分片器在退化 embedding（全零、截断、与真实语义不符的伪 EF）
> 下可能产出未覆盖全文的切片——相邻片之间存在真实内容间隔（如整句
> "Retrieval augmented generation..." 被漏切）。退化 EF 是测试伪影，但生产若遇
> 异常 EF 同样会丢内容，需硬保证。

### 改动（`chunker.py`）
- 新增 `_covers_source(chunks, source)`：用**布尔覆盖数组**权威判定每片是否覆盖原文所有
  非空白字符（重叠、重复、边界空白被 `.strip()` 掉均不影响；只有「某段非空白内容从未
  出现在任何切片中」才判未覆盖 = 真实丢内容）。早期 `str.find` 贪心定位版本对重叠/重复
  文本会误判为已覆盖（假阳性），已弃用。
- `chunk_documents` 每个文档分片后调用 `_covers_source` 校验；若发现真实内容间隔，
  **回退到确定性递归分片**（`chunk_text`，已单独验证无损），再句末收口。正常路径
  （真实 EF，chonkie 返回覆盖全文的子串）校验通过、不触发回退，该检查仅 O(n) 扫描。

### 验证
新增 `tests/test_chunk_content_preservation.py`：非重复文本（中/英/代码/URL/混合）+ 逼真
哈希 EF，断言 `chunk_documents` 输出 `_covers_source` 为真且每片 `estimate_tokens ≤ 500`
（不超 bge 窗口）；并单测 `_covers_source` 对真实间隔判否、对纯空白间隔判真；
以及全零退化 EF 下兜底仍保证不丢内容。相关 RAG 套件全过。

---

## 2026-10-26 · 修复：bge-small 等快模型嵌入子批被误压到最小子批 2

> 现象：bge-small 嵌入快，单子批耗时被计时器量化成 0，子批自适应控制器一路
> 下探，最终以最小子批 2 工作，吞吐远低于最优。

### 根因
`_SubBatchTuner.report` 对每个子批做 `self._win_dt += max(dt, 1e-6)`：快模型单子批
`dt≈0` 被兜底成 `1e-6`，使 `score = ops / dt` 变成天文数字且**噪声极大**；相邻窗口
比率被噪声主导，爬山反复误判「变慢」→ monitor 里连续触发降档，一路降到最小子批 2。

### 改动（`vector_store.py`）
- 窗口闭合不再按固定子批数（旧 `_SUBBATCH_WINDOW=2`），改为「累计真实耗时达
  `_SUBBATCH_MIN_WINDOW_DT=20ms`（保证比率有稳定时间基准）**或**子批数达
  `_SUBBATCH_MAX_WINDOW=32`（极端快模型 dt 恒为 0 的最后兜底）」才闭合。
- `dt` 改为**真实累加**，不再逐子批 `max(dt, 1e-6)` floor；仅在窗口级、作为最后兜底
  floor（正常累计 dt 已 ≥ 阈值不会触发）。消除单子批 dt=0 注入巨分与比率抖动。

### 验证
新增 `tests/test_subbatch_tuner.py`：模拟快模型（单子批亚毫秒、偶发 dt=0）——
计算受限（吞吐平坦）停在起点 16、开销受限爬升至 50、慢模型行为不变（16）；任何
噪声 profile 都不跌破最小子批。相关 RAG 测试套件全过。

---

## 2026-10-26 · 修复：切片预算超 embedding 模型窗口（GUI 同步路径用引擎默认 1000 导致静默截断）

> 用户反馈：同步 PDF 后日志显示「每片约 1000 tokens」。bge-small-zh 上下文窗口仅
> 512 token，切片被静默截断丢内容。根因有两层。

### 改动
- **`estimate_tokens` 按字符类别计权（方案 1）**：数字/全角标点/ASCII 标点此前统一
  按 3 字符/token 折算，标点/代码/URL 密集文档切片真实 token 被低估 30%+（实测 450→627），
  嵌入时被截断。改为 CJK/假名/全角/数字/标点均 1 token/字符、英文 ≈3 字符/token，
  估算恒 ≥ 真实值。同步修正 `chunker._split_by_tokens` 内联计数器以匹配新规则。
- **`RAGEngine` 加模型窗口硬上限（方案 2）**：`_clamp_chunk_size_to_model_window`
  把切片预算夹紧到 embedding 模型上下文窗口 −2（bge 512→510，nomic 等 RoPE 8K 不受影响）。
  无论配置或引擎默认值多大，切片预算都不超模型窗口。
- **GUI 同步路径接线 config 切片参数**：`main_window.py` 构造 `RAGEngine` 此前**未传
  `chunk_size`**，走引擎默认 1000（config 的 `rag_chunk_size=500` 在 GUI 路径是死配置），
  这是日志显示 1000 的直接原因。现传入 `rag_chunk_size`/`rag_chunk_overlap`/`rag_chunk_overlap_percent`。
- **`chunk_text` 新增 `_clamp_chunk_budget` 最终收口**：语义/混合分片在退化情形下
  （无句末标点的长文、chonkie 拿到退化 EF 整体返回）与 `_snap_to_sentence_end` 残句并入
  都可能产出超预算切片——此前完全漏出。现用与 `estimate_tokens` 一致的、不依赖 EF 的
  token 硬切兜底，保证每片估算 ≤ chunk_size ⇒ 真实 ≤ chunk_size+2 ≤ 模型窗口。
- **修正误导日志**：切片日志原打印 `self._chunk_size`（配置预算）冒充「每片约 X tokens」，
  现改为真实测算的每片均值/最大 token 数。
- **电子书直通支补齐收口**：`engine.py` 电子书快速路径（epub/mobi）原对「章节 ≤
  `max_chars`」的整章直接 `append` 切片、绕过 `chunk_documents`/`_clamp_chunk_budget`，
  完全依赖「字数 ≤ token 数」近似（罕见多 token 字符可漏窗）。现直通支也过一遍
  `_clamp_chunk_budget`，安全网统一；`max_chars = self._chunk_size` 已被窗口夹紧到 510
  （bge），故整章直通 ≤ 510 字 ≈ ≤ 512 token。这就是日志里「1000 字直通」的来源——
  此前 `max_chars` 等于引擎默认 1000，≤1000 字章节整体切片 → 超窗截断。
- **新增 500 字硬上限（小窗口模型）**：`_clamp_chunk_budget` 原有 token 预算收口只保证
  `估算 ≤ chunk_size`（bge=510），对中文够用（≈510 字），但对英文/URL/代码——
  一个 510 token 的英文片 ≈ 1700 字符，超出「切片 ≤ 500 字」的字数要求。现对小窗口
  模型（`chunk_size ≤ 512`，此时 1 字≈1 token）额外保证每片字符数 ≤ 500；追加
  `_split_by_chars` 字符级兜底切分器处理 token 已达标但字数仍超限的长串。大窗口模型
  （nomic RoPE 8K，`chunk_size > 512`）不卡字符，避免英文被无谓碎裂。经验证：bge 路径下
  中/英/URL/代码四类文档最终切片最大字符 = 500、最大真实 token = 502，无一片超限。

### 验证
`pytest tests/test_estimate_tokens.py tests/test_vector_fingerprint.py tests/test_hybrid_chunker.py
tests/test_semantic_chunker.py tests/test_rag_e2e.py …` 全部通过（196 用例）。
用 `models/bge-small-zh-v1.5-mlx` 真实 tokenizer 复验：中文无标点长文、标点/代码/URL/混合
文档的每片真实 token 均 ≤ 512。

---

## 2026-10-26 · 修复：换 embedding 模型后旧向量库的静默混用 / 维度报错

> 用户需求：更换 embedding 模型后，旧向量库（LanceDB）没有防护——维度不同时
> `add`/`search` 抛难懂的 Arrow 字节长度错误；维度相同时（如 nomic fp32→Q）
> 新旧模型的向量静默混在同一语义空间，检索质量劣化且无任何告警。

### 改动
- **VectorStore 新增 embedding 指纹校验**（`vector_store.py`）：
  - 建表时把当前 embedding 指纹（`ef.name()`，如 `local:mlx:bge-small-zh-v1.5-mlx` /
    `fastembed:nomic-ai/nomic-embed-text-v1.5-Q`）+ 维度写入同库的
    `_embedding_meta` 表（按 table_name 区分行，与 documents 表共存）。
  - `add` / `add_streaming` 在嵌入前、`search` 在检索前校验指纹：不一致抛
    RuntimeError，明确给出「清空知识库重新同步 / 切回原模型」两条出路；
    同维度换模型不再静默混用。校验结果按实例缓存，通过后不重复读 meta 表。
  - 老库（无指纹表）打开时采用当前模型为基线并回写（历史模型无从得知）；
    维度兜底校验（schema 的 vector 列 `list_size` vs 实际向量长度）拦下
    「采用后维度不同」的场景，报可读错误而非 Arrow 字节长度错误。
  - `clear()` 同步删除指纹表：清空后换模型可直接重建，不被旧指纹挡住。
  - 指纹校验只在真正读写向量的路径拦截，`clear()` 永远可用（用户有自愈通道）。
- 新增测试 `tests/test_vector_fingerprint.py`：建表记录指纹、同模型重开正常、
  换模型报错（含错误信息出路）、老库采用、维度兜底、clear 后换模型重建。

### 验证
`pytest tests/test_vector_fingerprint.py` 全部通过；既有
`test_vector_dedup.py` / `test_rag_e2e.py` 等向量相关测试无回归。

---

## 2026-10-24 · 交互：主窗口「知识同步」快捷按钮 + 知识区「PDF 解析引擎」下拉

> 用户需求：① 主窗口配置与日志按键之间增加「知识同步」按键，不进设置窗口即可
> 直接同步知识；② 知识同步配置的工作/源知识库行下新增 PDF 解析引擎选择
> （docling / marker / OvisOCR）与自定义 OCR 模型（含按类型显隐的第二路径）。

### 改动
- **主窗口顶栏新增「知识同步」按钮**（`⚙ 配置` 与 `日志` 之间，`kb_sync_btn`）：
  - 左键 = 增量同步、右键菜单「强制全量重新处理」= 全量，与设置区「同步知识」
    按钮走同一 `_on_sync_knowledge(force=...)` 流程（含 agent 运行互斥校验、
    依赖检查、停止同步等既有逻辑），无需打开设置窗口。
  - 新增 `_set_kb_sync_state(text, enabled)` 助手统一刷新顶栏 + 设置区两处按钮：
    进行中文案一致（检查依赖…/同步中…），恢复时各自回到默认标签
    （顶栏「知识同步」/ 设置区「同步知识」）。原 `sync_knowledge_btn` 的
    ~12 处散落状态切换（同步开始/abort/完成/失败/去重/agent 忙闲）全部收敛
    到该助手，按钮未创建时安全跳过。
- **「知识同步配置」区新增「PDF 解析引擎」下拉**（`pdf_engine_combo`）：
  - 选项 docling（默认）/ marker / OvisOCR ↔ 内部值 `rag_pdf_engine`
    （docling/marker/ovis，新增 `_PDF_DISPLAY_TO_VALUE` / `_PDF_VALUE_TO_DISPLAY`
    映射），apply/gather 已接入；保存配置后经既有 `set_pdf_engine` 注入生效。
  - 与「自定义OCR模型」下拉（mlx-vlm/gguf/onnx）+ 模型路径 + 第二路径
    （gguf→mmproj / onnx→tokenizer，沿用 `_sync_second_path`）组成一行。
- **修复 OCR 模型行不显示的 bug**（前次改动引入）：原代码 OCR 行布局 `r` 被
  第二路径行重赋值后从未 `klay.addLayout`，末尾的 `klay.addLayout(r)` 实际把
  第二路径布局加了两次——导致「OCR模型」下拉 + 路径整行缺失。现改为独立
  `r2` 变量并各添加一次。
- **标签改名**：「知识库」→「源知识库」（含配置按钮 tooltip）；主/辅助模型的
  「KV INT8 量化」→「KV量化」。

### 验证
编译 + lint 无错；GUI 重启无 Traceback；`_set_kb_sync_state` 行为实测
（进行中文案同步、恢复各自默认标签、enabled 独立切换、无按钮时安全跳过）。

---

## 2026-10-24 · 配置区：主/辅助/OCR 模型按类型显示第二路径（gguf→mmproj / onnx→tokenizer）

> 用户需求：配置窗口里主模型、辅助模型、OCR 三块，模型类型选 **gguf** 或
> **onnx** 时，类型后面变成两个路径框——`模型路径` + `mmproj 路径`（gguf，可选）
> 或 `tokenizer 路径`（onnx，可选）；选 mlx 等时只读单个模型路径。

### 改动
- **config**：三块各加一对路径字段（默认空、可选）：
  - 主模型 `local_llm_mmproj_path` / `local_llm_tokenizer_path`
  - 辅助模型 `aux_local_llm_mmproj_path` / `aux_local_llm_tokenizer_path`
  - OCR `rag_ocr_mmproj_path` / `rag_ocr_tokenizer_path`
  （均登记进 `_STR_FIELDS`，加载时做 None→默认 兜底。）
- **UI（main_window.py）**：三块各加「第二路径」控件组（`*_second_w`，含一个
  随类型切换文字/显隐的 QLabel + mmproj 编辑框/选择钮 + tokenizer 编辑框/选择钮）。
  新增 `_sync_second_path(second_w, combo, label, mmproj_edit, mmproj_pick,
  tokenizer_edit, tokenizer_pick)`：类型含 `gguf`→显示 mmproj 组、隐藏 tokenizer
  组并标「mmproj 路径」；含 `onnx`→反之标「tokenizer 路径」；其余（mlx 等）→整组隐藏。
  各类型下拉 `currentTextChanged` 接该方法实时切换；主模型还随「本地/OpenAI」模式
  显隐（`_on_main_mode_changed` 内处理）。新增 `_pick_dir_btn`/`_pick_dir_path`
  给 tokenizer 路径选目录（mmproj 仍走 `_pick_btn` 的 `.gguf` 文件筛选）。
- **后端真实接入**：
  - LLM（`llm.py` `LocalLLMClient`）：`__init__` 增 `mmproj` / `tokenizer_path`；
    gguf 加载把 `mmproj` 作为 `Llama(..., clip_model_path=...)`（仅配置时传，纯文本
    GGUF 不传避免被拒）；onnx 加载用 `tokenizer_path` 作 `AutoTokenizer.from_pretrained`
    来源（缺则回退模型目录）。
  - OCR（`ovis_ocr_parser.py`）：`set_ovis_model_config` 增 `mmproj`/`tokenizer` 并
    纳入变更判定（变了即释放模型单例）；gguf 加载改为 `_load_gguf_model(model_dir,
    mmproj_path)`：**显式 mmproj 路径 > 目录自动发现(mmproj*.gguf) > 无（纯文本，
    仅打 warning，图像/表格 OCR 不可用）**——mmproj 由「必填」放宽为「可选」，与
    用户「如不需要多模态能力可不配置」一致。
  - `factory.build_llm_client` / `build_aux_llm_client` 透传两路径；`engine.set_ovis_model_config`
    包装同步透传。
- **范围**：按用户确认，仅主/辅助/OCR 三块（Embedding/Reranker 的本地 onnx/gguf
  无 mmproj/tokenizer 概念，故排除）。

### 重要说明（诚实告知）
- **OCR onnx 的 tokenizer 路径是占位/记录项**：ORT-GenAI 的 `og.Tokenizer` 从模型
  目录统一加载分词器，不接受独立路径参数，故该字段在 OCR onnx 下**不生效**
  （给出时打 debug 日志提示），仅 LLM onnx 真正接入。
- mmproj 仅对**多模态 GGUF** 有意义：给纯文本 GGUF 或错误路径配 mmproj 会被
  llama.cpp 拒绝（报错即用户配置问题，非缺陷）。

### 验证
GUI 重启无 Traceback（全程执行了 `_apply_config_to_widgets` → aux/OCR 的
`_sync_second_path` 与主模型经 `_on_main_mode_changed` 的切换，无 AttributeError）；
`LocalLLMClient(mmproj=, tokenizer_path=)` 与 `set_ovis_model_config(..., mmproj, tokenizer)`
构造/调用正常；config 新增 6 字段默认空且序列化正确。

---

## 2026-10-24 · 配置区精简：去掉超时项、OCR 模型名隐藏、辅助模型补 KV 开关

> 用户需求：① 主/辅助模型配置里去「超时」释放空间；② kv INT8 量化与跨轮复用
> 也作为辅助模型的可配项。

### 改动
- **去掉「超时(秒)」**：主模型与辅助模型参数行都移除超时编辑框（控件定义 /
  apply / gather / 非法值钳制块全清）。模型内部仍保留默认 120s 超时
  （`request_timeout` / `aux_request_timeout` 配置字段保留，仅不再暴露编辑），
  行为不变。
- **OCR 模型名隐藏**（延续前一轮）：本地 VLM 模型名由 config 默认值
  （`rag_ocr_model_name=OvisOCR2-0.8B-MLX-4bit`）决定、路径留空自动解析，暴露
  可编辑的「模型名」只会造成拼写错误，设置区不再显示。
- **辅助模型新增 KV 开关**：参数行增加「跨轮复用」「KV INT8 量化」两个勾选框，
  与主模型同款可配。新增配置字段 `aux_local_llm_kv_reuse`（默认 False：
  辅助 prompt 每轮都变，复用通常无意义，开放按需开启）、`aux_local_llm_kv_quantize`
  （默认 True，与主模型同款省显存），`_migrate` 内补 null→默认值兜底。
- **factory**：`build_aux_llm_client` 的 `kv_reuse` / `kv_quant` 由硬编码改为读
  `aux_local_llm_kv_*` 配置（原为 `kv_reuse=False` / `kv_quant=True`，默认值
  与之前一致，行为不变）。
- `_params_widget` 移除已无用的 `to`（超时）参数与「超时(秒)」标签，避免残留
  错误标签与控件错位。

### 验证
GUI 重启无 Traceback；`AgentConfig` 默认 `aux_local_llm_kv_reuse=False`、
`aux_local_llm_kv_quantize=True`，null 兜底正确；`build_aux_llm_client` 按
config 透传（`reuse=True, quantize=False → client._kv_reuse=True, _kv_quant=False`）。
KV 量化单测 6/6 不回归。

---

## 2026-10-24 · 功能：KV cache INT8 量化（MLX + GGUF，主模型与辅助模型都启用）

> 用户需求：对 KV cache 做 INT8 量化节省显存，对 mlx 与 gguf 格式、主模型和辅助模型都采用。

### 实现
- **MLX**：`_make_prompt_cache()` 在模型默认缓存是**标准 KV 缓存**（`KVCache`/`RotatingKVCache`）时，改用 `mlx_lm.models.cache.QuantizedKVCache(group_size=64, bits=8)` 构建缓存列表传给 `stream_generate` 的 `prompt_cache`；跨轮前缀复用（form①）与裁剪复用（form②③，`QuantizedKVCache.is_trimmable()` 返回 True）均不受影响。
- **GGUF（llama.cpp）**：`Llama(..., type_k=GGML_TYPE_Q8_0, type_v=GGML_TYPE_Q8_0)`（`type_k`/`type_v` 是**整数枚举**，不是字符串 `"q8_0"`——此坑已在实测中踩中并修正；硬编码值取自 `llama_cpp.GGML_TYPE_Q8_0`，带兜底 8）。
- **配置 / UI**：新增 `local_llm_kv_quantize`（默认 `True`，`null` 当 `True` 处理）；`factory.build_llm_client` 与 `build_aux_llm_client` 都透传 `kv_quant=True`（主、辅助都启用）；配置区新增「KV INT8 量化」勾选框，与「跨轮复用」并列。

### 优雅降级（关键）
- **MLX 线性注意力模型**（如 Qwen3.5，默认缓存是 `ArraysCache`，无标准 KV）量化无意义 → 自动退回默认缓存并 info 级日志说明，**功能不降级**。
- **部分 llama.cpp 构建/模型不支持 `type_k`/`type_v` 覆盖**（实测任何取值都触发 `Failed to create llama_context`）→ 捕获后**退回默认 f16 KV**，仅 warning，绝不因量化把模型加载搞挂（与上面 MLX 跳过逻辑一致）。

### 验证
- 单测 6 例（`tests/test_kv_quant.py`）：标准 KV → `QuantizedKVCache` 列表；`RotatingKVCache` 同样量化；`ArraysCache` → 原样返回（不量化）；`kv_quant=False` → 默认；非 mlx 后端 → 防御性透传；GGUF `type_k`/`type_v` 参数存在性。
- 真实 GGUF 0.8B 模型：q8_0 尝试失败 → 降级默认 KV → 成功加载并 `eval=17` 生成，证明降级路径不阻断生成。

### 对你当前环境的重要说明（诚实告知）
- 你的**主模型 Qwen3.5 走 MLX 线性注意力**（`ArraysCache`），MLX KV 量化对本机该模型**自动跳过**（无标准 KV 可量化）——这是模型架构决定的，不是缺陷；换用标准注意力的 MLX 模型（如 Llama/Qwen 标准版）即生效。
- 你的 **llama.cpp 构建拒绝 `type_k`/`type_v` 覆盖**（任何值都 context 创建失败），GGUF KV 量化在本机构建下**同样降级为默认 f16 KV**。需换用支持 KV 量化的 llama.cpp 构建（或该构建开启对应编译选项）才能真正拿到 GGUF 侧显存收益。

### 测试
新增 `tests/test_kv_quant.py`（6 例）。

---

## 2026-10-24 · 修复：技能检索链路上的三处断层（量化权重 / 模型路径 / 技能放错工作区）

> 用户要求：检查技能检索是否真的能按意图检索到需要的 skill 并读取应用。

### 排查结论（端到端逐通道隔离）
意图检索**此前完全失效**，三层原因叠加：

1. **嵌入权重是 MLX 量化格式，加载器不识别**：用户今天把 nomic embedding 转成 8-bit/group64 量化版（`.weight` 打包 + `.scales`/`.biases`），`mlx_nomic.load_nomic_bert` 直接 `astype(float32)`——打包整数被当浮点、列数停在打包宽度 192（而非 768）→ 前向在第一层 LayerNorm 就崩（`weight must have the same size as the last dimension of x but has 768 elements`）→ 嵌入不可用 → **向量通道全灭**，技能表因探测失败也建不起来，BM25 随之无表可查。
2. **裸模型名解析不到 `~/models`**：权重已从 `<project>/models/`（该目录已不存在）搬到 `~/models/`，`resolve_model_path` 只搜项目内 → 嵌入/重排模型「目录不存在」。
3. **技能建错了工作区**：`fetch-ate-job-board` 写在了 `base-agent-workspace/skills`，而当前配置的 workspace 是 `app-space`（检索器扫 `<workspace>/skills`）→ 扫不到。另发现重排器配置值拼写错误（`-mx-fp8` vs 实际 `-mxfp8`）。

### 修复
- `mlx_nomic._dequantize_quantized()`：自动识别量化三件套并按「形状 + config 候选维度」反推 `group_size`/`bits` 调 `mx.dequantize` 还原稠密权重（不写死 8/64，2/3/4/6/8-bit 与常见 group 都覆盖）；无三件套的稠密模型原样返回。实测反量化后 768 维、L2 归一化正确、同句余弦 0.84。
- `registry.resolve_model_path` 新增 **`~/models/<name>` 兜底**（搜索顺序：绝对/相对 → `<root>/models` → `<root>` → `~/models`）。
- 技能复制到当前工作区 `/Volumes/ebook/app-space/skills/`；配置里的重排器路径改为正确的绝对路径。
- 本机 `config.json` 同步修正（重排器两个键）。

### 验证（端到端）
`skill_semantic_search("…获取今天所有的招聘信息，并整理成列表")` → **`fetch-ate-job-board` 排名第一**（向量 0.808 + BM25 9.80）→ `skill_load` 读到完整 1935 字技能内容。嵌入/重排器真实权重加载与推理均恢复正常。

### 测试
新增 3 用例：量化权重自动推断反量化（合成张量，含近似误差与附属键清理）/ 稠密权重原样返回 / `~/models` 兜底解析。

---

## 2026-10-24 · 修复：rollback 把原始任务从上下文里抹掉（模型自问「你没有给出具体任务」的真凶）

> 用户反馈（第四次）：消息里 URL 和任务都写得很清楚，模型却反复说「用户没有给出具体任务内容」，甚至幻觉出用户说过「直接开始」。

### 根因（探针逐轮打印 messages 实证）
规划前置门/反思门在拦截时会 `_rollback_turn(session)` —— 它把**含用户消息**的轮次整个 pop 掉；随后 `pending` 又被纠正提示**整体覆盖**（而非追加）。而 `anchor_prompt()` 只回注 `pending`、不会重新注入原始用户消息。于是：

| 轮次 | messages |
|---|---|
| 1 | `[system, user(带 URL 的任务)]` |
| 2 | `[system, user("[System] 你只是在回复文本里写出了计划…")]` ← **任务没了** |

任务两轮内从上下文永久消失，模型后来说「没有具体任务内容」是**字面事实**，随即进入复读直到空响应熔断。（此前加的四条禁语规则没用——模型确实看不到任务。）

### 修复
- 新增 `kernel/loop.py::_carry_task_text(task, hint)`：**rollback 路径的纠正提示必须自带原始任务原文**（`任务 + --- + 提示`；提示已含任务时幂等不重复）。4 处 rollback+覆盖点（反思门计划提示 / 空响应重试 / 大段代码未调工具 / 规划前置门）全部改走它。
- 回归测试 `test_kernel_rollback_keeps_user_task_in_context`：脚本化 LLM 先发“只在文本里写计划”触发 rollback，断言**此后每一轮**的 user 消息都仍含原始 URL。基线（无修复）如预期失败。
- 真机复测：同一条消息现在 7 轮跑完，正确建计划（4 步）→ 调 web_scan → 输出 25 条招聘列表。

---

## 2026-10-24 · 修复：本地模型拿到明确任务却反复自问「你没有给出具体任务」

> 用户反馈（第三次同类）：任务描述（目标+步骤）就摆在消息里，本地小模型却进入复读循环——「用户没有给出具体任务内容…需要先询问用户」。

### 根因
小模型把**元描述式**的任务消息（「我需要先规划步骤：1)…2)…3)…」）误解成“用户在给我讲规则/系统提示”，从而认为没有任务；一旦进入该分支就用复读代替推进。诱因还包括：那条消息里确实没带 URL（上下文丢失），模型遂以“缺任务”泛化提问。

### 修复（双管）
1. **SYSTEM_PROMPT 新增硬规则**：用户消息里写了具体目标就是任务，**直接开做**（哪怕用了「先规划步骤」这类元描述）；**明确禁语**「你没有给出具体任务 / 请告诉我你想做什么」；只缺某个参数（网址/路径）时用 `ask_user` 问**那一个参数**；**禁止复读**——同一句话不许输出第二遍。测试同步加断言锁死这四条。
2. **固化技能 `fetch-ate-job-board`**（写入 `<workspace>/skills/`）：把「applytoeducation 当日新发布职位」这条反复要用的流程做成确定性配方——实测可用的 JSON 端点（`GET /api/SearchIndex/GetSearch?SearchText=job`，页面是 JS 空壳不能直抓）、字段表（`position_Subject`/`employer_Name`/`posted_On`/`closing_Date`/`longLink`）、排序与拼链规则、输出格式。已用真实 SkillRetriever 验证该技能对「获取今天的招聘信息并整理成列表」检索**排名第一**（BM25 9.66）。

---

## 2026-10-24 · 清理启动警告：tokenizer 正则修复 + MLX 缓存 API 升级

> 用户贴出启动日志里的残留警告。其中 tokenizer 那条 transformers 明确提示 "will lead to incorrect tokenization"——不是噪声，是真实的分词偏差。

### 修复
- **`fix_mistral_regex=True`**：Qwen3.5 系 tokenizer 的 pre-tokenizer 正则用 Mistral 风格 `\p{...}` 类，transformers 后端不认 → 启动刷警告且分词结果确实偏差（中英混合/代码场景尤明显）。`mlx_lm.load` 的 `tokenizer_config` 会透传给 `AutoTokenizer.from_pretrained`，`_load_mlx` 显式传该参数；老版本 transformers 不认识时 `TypeError` 回退默认加载（功能不降级）。实测：警告消除、中英混排往返解码一致。
- **`mx.set_cache_limit` 替代 `mx.metal.set_cache_limit`**：后者已标记 deprecated 并将在未来版本移除。探测式调用（有新 API 用它，没有则回退旧路径）。
- 启动日志现已 0 条配置死键警告 / 0 条 tokenizer 警告 / 0 条 deprecation。

---

## 2026-10-24 · 修复：手写 config.json 的后端标识导致主模型加载失败（“莫名抽风”）

> 用户反馈：又开始莫名抽风。

### 根因
`~/.base-agent/config.json` 是**手工编辑**的（含 23 个本版本不认识的死键，如 `llm_kv_reuse`/`llama_gpu_layers`/`rag_fts_overfetch`），其中 `local_llm_backend` 与 `aux_local_llm_backend` 被写成了配置窗口下拉的**显示名** `mlx-lm`——而代码只认 `mlx`/`gguf`/`onnx`。`LocalLLMClient._ensure_model()` 直接抛 `未知 LLM 后端: 'mlx-lm'`，主/辅模型都加载失败，每一句对话都报错。另外 `local_llm_kv_reuse: null` 在直接构造客户端时会被 `bool(None)=False` 当成“关闭跨轮复用”。

### 修复
- 新增 `local/backends.py`：后端标识的**单一来源**（`normalize_backend` + `VALID_BACKENDS`），识别 UI 显示名（`mlx-lm`/`MLX-LM`/`mlx_vlm`）、llama.cpp 旧称（`llama_cpp`/`llama.cpp`）、onnxruntime 等写法，统一归一化为 `mlx`/`gguf`/`onnx`；无法识别返回 None 由调用方报错（错误信息带合法值列表）。
- `LocalLLMClient.__init__` 构造时即归一化，后续 `_ensure_model` 分支一律认规范值；`kv_reuse=None` 按默认 `True` 处理（不再被静默关掉）。
- `AgentConfig._migrate()` 加载时归一化 `*_backend` 并把 `local_llm_kv_reuse: null` 修回 `True`，两条都打 WARNING 说明改了什么。
- `factory.build_llm_client` 对 None 的 kv_reuse 同样按 True 处理。
- 已用代码路径重写本机 `~/.base-agent/config.json`（`mlx-lm` 改回 `mlx`、清掉 23 个死键；原文件备份 `/tmp/config.json.bak`）。

### 测试
- `test_local_models.py` 新增 4 用例：别名归一化表（显示名/旧称/大小写/空/无法识别）/ 构造时归一化 + 非法值报错带合法值列表 / `kv_reuse=None` 按默认开 / `AgentConfig.load` 修好手写配置。

---

## 2026-10-24 · web_scan 增强：JSON API 直采 / 动态页端点发现 / iframe 嵌套

> 用户需求：增强 web_scan 使其能处理 API 类数据源、动态页面与 iframe 嵌套页面，避免抓不到信息返回空；尽量不新增工具。

### 能力（单工具三层兜底，不引浏览器）
1. **JSON API 直采**：响应体是 JSON 时输出结构化摘要（顶层键、主列表字段、条目数/总数、逐条关键字段，`Document` 之类内层实体自动展开），不再被当 HTML 剥成乱码。
2. **JS 渲染空壳 → 端点发现**：可见文本过薄或含加载提示（"Loading jobs please wait…"）时，从**内联脚本 + 同源 .js**（配置类脚本优先，最多 6 个）里挖站点自己的数据端点并逐个试探，命中即返回其数据：
   - 端点路径与查询串常**分开放在不同脚本**——额外挖掘 `?Param=` 片段与语义键字面量（如 settings 的 `module:"job"`）做**跨脚本拼接**；
   - 候选按「数据类命名」优先、页面型（.aspx/.html…）排最后；查询片段按参数名语义排序（SearchText/q/query 优先，ip/utm/token 靠后）；
   - 预算：子请求 ≤10、端点变体 ≤8、总时限 25s。
3. **iframe 嵌套**：提取 `<iframe src>` 抓取子框架内容并拼回（≤3 个）。

### 安全与兼容
- 所有子请求复用既有 `_read_capped`（逐跳 SSRF 校验 + 8MB 流式上限）；新增**同源豁免**：同源子请求不做私网判定（透明代理/VPN 环境所有域名都解析到 fake-ip 198.18.x.x，严格判定会把一切误判为内网、导致全部候选被跳过——本机实测），跨源目标仍严格拦截私网/回环/链路本地。
- `raw=true`、协议白名单、ReDoS 安全的线性降噪、截断标注等既有行为不变；未发现端点时返回**可操作提示 + 候选端点列表**，不再空手而归。

### 实测
applytoeducation 招聘页（Azure Search 驱动的 JS 渲染站）：自动拼出 `?SearchText=job` 并返回 **25 条当日发布职位（库内共 3505 条）**，全程 ~6s；直调其 JSON API 亦返回结构化摘要。

### 测试
- `tests/test_web_scan_enhanced.py`（新文件，10 用例）：JSON 对象/数组摘要、动态页跨脚本拼接发现端点（含 `Document` 展开）、无候选时给提示不返回空、iframe 内容拼回、既有纯 HTML/raw/协议白名单不回退、端点正则回归（`/` 与 `api` 间无字符也必须匹配）、同源豁免。`test_tools.py`/`test_web_scan_enhanced.py` 等全过（kernel 2 个失败为存量，基线对照确认）。

---

## 2026-10-24 · 同步日志输出每文件分阶段耗时 + 全局阶段汇总

> 用户需求：同步过程中每个文件处理结束时输出日志，包含解析抽取、切片、向量化、入库的耗时，方便定位卡点。

### 新增
- **每文件一行耗时日志**（切片全部入库时输出）：
  `⏱ book_1.txt: 35 切片 | 解析 0.01s | 清洗 0.01s | 切片 0.33s | 向量化 0.13s | 入库 0.00s | 排队 0.63s | 合计 0.48s`
- **全局阶段汇总**（整轮写入结束）：
  `阶段耗时汇总: 解析 0.2s | 清洗 0.0s | 切片 0.7s | 向量化 0.4s | 入库 0.0s (合计 1.2s)`——一眼看出整体卡在哪一段。
- `VectorStore.add_streaming` 的 `on_batch` 回调支持**新第三参数** `timing={"embed": …, "store": …}`（向量化与入库分开计时）；两参数旧回调完全兼容。

### 实现要点
向量化/入库是**按 200 切片批量跨文件**执行的，单文件没有直接计时点：按「批次耗时 ×（该文件在批内切片数 / 批大小）」摊回各文件（切片按文件顺序产出，摊回映射确定）。解析/清洗/切片由 worker 线程按文件直接计时（清洗计时收在 Markdown 落盘处，不含缩略版生成）。另记录「排队」耗时（切片完成 → 首片写入）。

### 测试
- `tests/test_rag_timing_log.py`（新文件，3 用例）：每文件耗时行含全部阶段名 / 阶段汇总行存在 / `on_batch` 回调 2 参与 3 参两种签名都兼容。

---

## 2026-10-24 · 修复：ONNX 后端多处必崩缺陷（LLM 路径从未可用过）

> 用户要求：核查 ONNX 支持后端的实现，确认 ONNX 模型能正常加载使用。

### 实测结论
ONNX **LLM** 路径此前**从未可用过**（本地也没有 ONNX LLM 权重，只能靠构造型 ORT 会话 + 真实 HF tokenizer 端到端验证）。逐一修掉 5 个必崩点：

1. **tokenizer 取值错误**（连带 ONNX reranker 实测直接崩）：`hf = getattr(tok, "tokenizer", tok)` 是 MLX 的写法，在 ONNX（transformers AutoTokenizer）上取到的是底层 Rust `tokenizers.Tokenizer`——**不可调用、也没有 `apply_chat_template`**，表现为 `TypeError: 'tokenizers.Tokenizer' object is not callable`（reranker 实测）。新增 `local/tokenizer_compat.hf_tokenizer()`：**按能力取值**（可调用 + decode + apply_chat_template），MLX wrapper 与 ONNX tokenizer 都正确。
2. **缺 `attention_mask` / `position_ids`**：旧实现只喂 `input_ids` + past，带这些输入的导出直接 `Missing Input`。改为按会话声明喂，且 `attention_mask` 覆盖 **past+new 全长**（只喂增量时按增量长度拼会算在错位位置）。
3. **首轮缺空 past**：很多导出把 `past_key_values.*` 列为**必需**输入，没有历史时不喂 → `Required inputs missing`。新增 `_onnx_zero_past()`（按声明形状、序列维=0）。
4. **对 numpy 数组用 `or` 取回退值**：`outs.get("logits") or next(...)` 在数组/空数组上抛 `truth value ... is ambiguous`（两处）。改为显式 `is None` 判断。
5. **`_sample` 的 top_k 越界**：`np.sort(logits)[-top_k]` 在词表 < top_k（小模型/裁剪 logits）时 IndexError。改为按实际词表裁剪。

### 顺带修的 KV 续算错位
`_onnx_prompt_ids` 只记 prompt 段、**不含已生成 token** → 第二轮起把 assistant 那段重复喂一遍（正是该文件注释说要修掉的历史重复计入问题）。改为 `prompt + generated`，并让 ONNX 也输出 `raw_content`、参与双视图历史重建，跨轮 past 复用才真正触发（此前 raw_content 被剥 → 永不复用）。

### 其它
- 自定义 tokenizer 代码的模型目录（如 jina ONNX）会弹 **trust_remote_code 交互式确认**，GUI 无 stdin → EOFError/卡死。ONNX 的 tokenizer 加载统一 `trust_remote_code=True`（与 MLX 路径同款取舍）。
- 实测：`bge-reranker-base-ONNX`、`jina-reranker-v2-base-multilingual-onnx` 均可正常加载打分（相关文档高分、无关文档低分）；MLX reranker 未受影响。

### 测试
- `test_local_models.py` 新增 5 用例：`hf_tokenizer` 按能力取值（fast/wrapper/None）/ top_k 越界不崩 / **真实 ORT 会话端到端跑 `_stream_onnx`**（喂空 past、attention_mask 全长、`_onnx_prompt_ids` 含生成、第二轮复用 past、失效清空）/ 真实 ONNX reranker 权重加载打分。58 个全过。

---

## 2026-10-24 · GGUF 后端支持跨轮 KV / 前缀复用（对齐 MLX）+ 复用开关

> 用户需求：在 GGUF 后端增加跨轮 KV/前缀复用开关，对齐 MLX 行为，用 KV cache 缓解系统提示不变部分，加快响应。

### 背景（实测）
llama-cpp-python 0.3.36 的 `generate()` 虽有 prefix-match 逻辑，但本 build 的 **`kv_cache_seq_rm` 不支持**（日志：`prefix-match found but partial kv removal not supported`），随即 reset 全量重算——GGUF 此前**每轮都付全量预填充**（1500 token ≈ 2.3s）。

### 实现
- **append-only 复用**：自己渲染 prompt（复用 llama.cpp 内部同款 `Jinja2ChatFormatter`，template/eos/bos 取自 GGUF metadata）→ 自己 `eval()`。新 prompt 是已 eval 序列的**严格扩展**时只 eval 增量；分叉/回退/超 `n_ctx` 才 reset 全量（无法裁剪，与 MLX 的 ArraysCache 退化路径同款）。
- **`preload_system_kv` 扩展到 GGUF**：启动空闲期把系统提示 token eval 进上下文（渲染**不带** generation prompt，保证真实首句 prompt 是它的严格扩展）。
- **`raw_content` 对齐 MLX**：必须是 `gen_prefix + 原始生成文本`（实测不带 gen_prefix 只能对齐 1512/1576，带上后 1576/1576 全对齐），否则下轮在 assistant 边界分叉、复用失效。
- **开关 `local_llm_kv_reuse`（默认开）**：MLX 与 GGUF 都遵守；关闭后每轮整体重建（最保守，用于排查前缀错位乱码）。辅助模型恒为 False（prompt 每轮都变）。配置窗口新增「跨轮复用」勾选框。
- 健壮性：生成期逼近 `n_ctx` 自动停手；复用路径异常→reset+清状态后退回旧路径（功能不降级）；`invalidate_kv_cache` 对 GGUF 显式 `reset()`。

### 实测效果（Qwen3.5-2B-Agent-Q4_K_M）
| 场景 | 旧 | 新 |
|---|---|---|
| 首轮（已预填系统提示） | 2.28s | **0.85s** |
| 第 2/3 轮续接 | 2.3~2.4s | **0.27~0.34s**（只 eval 16~17 token） |
| 开关关闭 / 缓存失效 | 2.3s | 2.1~2.4s（全量，符合预期） |

### 测试
- `test_local_models.py` 新增 5 用例：默认开 + config 字段 / GGUF 关闭开关走 legacy / 开启时复用失败自动回落（reset+清状态）/ `invalidate_kv_cache` 显式 reset / formatter 缺失时渲染返回 None / factory 传参（aux 恒 False）。

---

## 2026-10-23 · 修复：模型路径选择只能选目录（GGUF/ONNX 选不到权重文件）+ 新填配置不落盘

> 用户反馈：设置界面只能选目录，选不到 .gguf 文件；手工输入文件路径后加载不了。

### 修复
- **选择按钮按「模型类型/实现」下拉分流**（`_pick_model_path`，替代只弹目录框的 `_pick_model_dir`）：GGUF → `*.gguf` 文件框、ONNX → `*.onnx` 文件框、MLX/fastembed → 目录框。覆盖主模型、辅助模型、OCR、Embedding、Reranker 五处（`gguf`/`onnx` 子串匹配，OCR 的 `mlx-vlm` 走目录）。GGUF 目录形式（目录内有 .gguf）仍可手工输入，加载层支持。
- **加载/应用配置改为「先 gather 再 save」**（`_on_load_main_model` / `_on_load_aux_model` / `_on_apply_config`）：旧实现先 `config.save()` 再 rebuild（rebuild 内部才 gather 控件）——新填的路径/后端只进内存、**不写进 config.json，重启应用即丢失**，且磁盘存的是旧值、与内存不一致。
- 配合上一条 GGUF 加载修复（`~` 展开 + 明确报错），手工输入路径现在也可用。

### 测试
- `test_ui_flow.py` 新增 3 用例：GGUF 弹文件框（过滤 `*.gguf`）/ MLX 弹目录框 / ONNX 弹文件框（过滤 `*.onnx`）。

---

## 2026-10-23 · 修复：GGUF 加载失败时错误不可读 + 不支持 `~` 路径

> 用户反馈：GGUF 模型加载不了，实现可能有问题。

### 排查结论（实测）
- 标准 GGUF 加载/流式/工具调用**全部正常**：Qwen3.5-2B-Agent-Q4_K_M.gguf 5.5s 加载、`create_chat_completion` 流式与 tools 解析均 OK；IQ3_XXS 亦可加载。失败的是 `Ternary-Bonsai-2-27B-PTQ1_0.gguf`——PTQ1_0 是 llama.cpp 不支持的特殊量化（需定制构建），属模型文件问题。
- 真正的实现缺陷：**路径无效时报错不可读**——路径不存在 / 目录里没有 `.gguf` / 把 MLX 目录当成 GGUF 路径时，旧代码把无效路径直接喂给 llama.cpp，只报一句 `Failed to load model from file: xxx`，用户完全看不出是路径问题（MLX/ONNX 路径都有明确 `FileNotFoundError`，唯独 GGUF 没有）；且**不支持 `~` 路径**（填 `~/Downloads/x.gguf` 直接失败）。

### 修复
- `llm._load_gguf` / `vlm._load_gguf` 加载前做路径校验：不存在 / 目录无 `.gguf` → 明确的 `FileNotFoundError`（含目录提示与填法指引）；支持 `~` 展开。
- llama.cpp 构造失败时包装为带常见原因的 `RuntimeError`：文件损坏 / 非 GGUF 格式 / 量化类型不被当前构建支持（PTQ/IQ 等需定制构建）/ `n_gpu_layers=-1` 显存不足。
- 显式置 `self._tokenizer = None`（GGUF 的对话模板由 llama.cpp 内建处理，预填/校验路径对非 mlx 后端均提前返回）。

### 测试
- `test_local_models.py` 新增 4 用例：不存在路径报 `FileNotFoundError` / 目录无 `.gguf` 报明确错误 / 目录取字典序首个 `.gguf` 且 `n_ctx=max_tokens+1024` / `~` 路径展开。

---

## 2026-10-23 · manifest 逐批增量落盘（杀进程也不丢同步进度）

> 用户反馈：manifest 只在收尾一次性写盘——用户不是点「停止同步」而是直接杀掉程序时，本轮已完整入库的文件下次同步仍然全部重做。

### 修复
- `_on_batch` 每个写入批次提交后，立即把新 committed 条目（全部切片已入库的文件）**增量合并写盘**（`_save_manifest` 读改写合并 + 跨进程锁，只合并本次新条目，历史/并发实例条目不受影响）。
- 一致性方向安全：写盘发生在 `table.add` 之后——manifest 里记了的一定已入库；没来得及记的（正在处理/写入一半）下次幂等重做，`add_streaming` 按 source 删旧写新，无重复无缺失。
- 收尾 Step 6 的最终保存保留不变（全量归并 + 清理已删除条目），与增量落盘幂等兼容。

### 测试
- `test_cancel_mid_sync_completed_files_not_redone` 强化：取消触发改用 `_on_batch` 的「已写入 N 切片」回调（`done` 计数在生产者侧递增，跑在消费端前面，用它触发有竞态），并在首批回调内快照磁盘 manifest——断言「首批写完但尚未收尾时 manifest 已在盘上」。旧实现（收尾才写盘）在该断言处失败，已验证。

---

## 2026-10-23 · 纯文本 → Markdown：启发式章节还原（txt / 非结构化纯文本）

> 用户需求：对 txt 或转换产出的非结构化纯文本，用现有「纯文本启发式还原章节目录」的方法生成章节结构，再参照该结构把纯文本转成 Markdown。

### 新增
- `document_outline.plain_text_to_markdown()`：用 `extract_chapters_plain` 同款启发式（中文章节 `第X章/节/卷/篇`、编号 `1.2.3`、全大写行）在正文定位独立标题行，按层级加 `#`~`######` 生成 Markdown——目录 digest 从此走标准标题路径、分块获得章节边界、按章检索可用。
  - **目录块只作权威级别映射，不转标题**：目录里的短标题（自序/后记等强模式覆盖不到的）在正文原样重现时按目录级别补标；目录条目本身变标题会把封面目录页炸成一堆假章节。
  - **目录区间终止改进**：目录里已见过的标题再次出现 → 目录块结束（否则紧邻目录的第一章标题会被吞掉漏标）。
  - **同名标题只标首现**（后续重现多为页眉噪声）；标记数 < 2 视为误判、整体不改写。
- `has_markdown_headings()`：已含标题的文本（.md / docling 输出）保守跳过转换。

### 接入（engine ingest）
- 在非 docling 分支、**`clean_text` 之前**调用：`clean_text` 第 11.5 步的硬回车合并会把「第三章 …」这类独立标题行吞进段落，必须先标记（`#` 行是结构行，`join_hard_wrapped_lines` 不合并）——这同时修好了纯文本文档的目录 digest（此前启发式跑在已合并文本上，标题早被吞了）。
- ⚠ 历史缓存：此前同步过的 txt 文档已有无标题的 `.md` 缓存，需**强制重新同步**才会按新逻辑重建。

### 测试
- `test_document_outline.py` 新增 7 用例：标题层级标记 / 目录块跳过+级别补标+正文紧邻不吞 / 无结构不改写 / 同名去重 / **标记后过 `clean_text` 标题存活**（锁住时序约束）。

---

## 2026-10-23 · 修复：问什么都去查知识库 +「知识库里有什么」查不出结果

> 用户反馈：问「你能做什么」去查知识库；问「知识库里有什么」也去查，关键还没结果。

### 根因
- **过度泛化**：上一轮把「知识库里都有什么资料」写成了「简单问答该调工具」规则的**示例**，模型把一切问题都往知识库查询上套——连「你能做什么」这种答案就在系统提示里的问题也去查库。
- **查不出结果**：`rag_search("知识库里有什么资料")` 这种**元问题当检索词**只会捞回噪声（实测 43 个文档的库只返回 1 条无关切片）；而正确的姿势是 `rag_outline` 不带参数列出全部文档（实测同款引擎路径返回 43 个文档——库本身完好）。

### 修复
- **SYSTEM_PROMPT 规则拆成三条**：纯寒暄（禁工具）；**自我认知/能力类（「你能做什么」「你是谁」）→ 直接回答，不查知识库不查记忆**（知识库存的是用户的资料，不是能力说明）；依赖用户资料/文件的问题才查证，并给出正确姿势——「有哪些资料」→ `rag_outline` 不带参数；检索词 ≠ 用户问句原文。
- **工具描述同步**：`rag_search` 明确「仅当问题依赖用户资料时使用，元问题不适用、query 不要传问句原文」；`rag_outline` 明确「问知识库里有什么 → 不带 book_name 列出全部文档」。
- **空结果指引**：`search_formatted` 空结果文案从「未找到相关内容」改为给出下一步指引（用 rag_outline 列文档 / 换措辞重试），模型不会再把空结果当成「知识库坏了」。

### 验证
- 探针实测：`list_documents()` 经 GUI 同款引擎路径返回 43 个文档（库完好）；元问题作检索词仅 1 条噪声——印证根因在调用姿势而非数据。
- 回归：提示词测试更新为新契约（自我认知直接答 / rag_outline 无参列文档 / 问句≠检索词），`test_agent.py` / `test_tools.py` / RAG 相关 68 个全过。

---

## 2026-10-23 · 修复：启动预热形同虚设（首句 18s 才出字）

> 用户反馈：应用启动后自动加载的主模型理应已预热，但第一句话等了 18s 才开始返回——预热根本没生效。

### 根因（探针实测复现）
- `preload_system_kv` 的前向 `self._model(input, cache)` 是 **MLX 惰性求值**：没有 `mx.eval()`，计算图根本没执行，KV 全是懒数组。实测 preload 耗时 **0.0s**（假完成），首句 `stream_generate` 第一次求值时才把 1400+ token 的 prefill 整体补算——预热完全白做，首句 TTFT 4.5s 里全是这笔迟到账。
- 叠加因素：预热（preload + warm_up）**串行占住 worker 线程**后才进消息循环。用户手快在预热窗口内发消息，就得在队列里干等 warm_up 完成（应用内表现为 18s+）。且内核首句生成前还有技能检索等 aux LLM 调用（各自 prefill）。

### 修复
- `preload_system_kv` 在前向后 `mx.eval(logits)` 强制求值——logits 级联依赖所有层的 KV，预热成本在启动空闲期一次性付清。实测 preload 0.0s→4.2s，**首句 TTFT 4.5s→0.9s**（`reuse=1410/1426`，只喂 16 个新 token）。
- `AgentWorker.run` 在做空闲期预热前先查队列：**已有用户消息排队就跳过预热**，直接处理真实消息（首句自己会把编译/预填付掉——反正躲不掉；让它干等 warm_up 是纯浪费）。
- 主对话组（kv_group="main"）的 KV 命中/复用日志从 debug 升为 info：`MLX KV cache: cached=… reuse=… suffix=…`，UI 日志里直接可查预热是否生效（重建另有「KV 缓存整体重建」info 行说明原因）。

### 验证
- 探针复刻应用时序（加载→preload→warm_up→首句→第二句）：preload 0.0s→4.2s，首句 TTFT 4.5s→0.9s。同步结束后重载路径走同一 `AgentWorker.run`，一并生效。

---

## 2026-10-23 · 修复：同步前卸载对话模型并未真正回收 MLX 内存

> 用户反馈：点「同步知识」理论上会先卸载主/辅本地模型释放显存，但实测同步时内存不降。

### 根因
- 卸载代码路径**没失效**：同步只能在 agent 空闲时启动（`_on_sync_knowledge` 在 `_busy` 时直接拒绝），且同步期间不置 `_busy`，所以 `_start_sync` 里的 `_on_unload_main_model()` / `_on_unload_aux_model()` 确实会被调用。
- 但 `LocalLLMClient.close()`（llm.py）只把 `self._model = None`，**没有 `gc.collect()` + `mx.clear_cache()`**。MLX 有独立的 Metal 缓冲池，权重 `del` 后只是回到池里、不立刻还给系统；而 worker 线程的 `release_mlx_pool()`（gc+clear_cache）运行时那批刚摘引用的模型阵列往往还没 freed，抓不到 → 权重滞留统一内存，同步峰值照旧冲高。

### 修复
- `LocalLLMClient.close()` 对 MLX 后端在摘引用后立即 `gc.collect() + mx.clear_cache()`，使「同步前卸载模型」**同步、确定性**地回收 ~3GB 统一内存；已加载的其它 MLX 模型（嵌入/重排）仍被引用，clear_cache 只回收无引用缓冲，不会误伤。非 MLX 后端（ONNX）走原来的 `session=None` + GC，不触发 clear_cache。
- 新增回归测试 `test_llm_close_reclaims_mlx_memory` / `test_llm_close_no_clear_cache_for_non_mlx`，锁住「MLX 后端必须调 clear_cache、非 MLX 后端不调」。

---


## 2026-10-23 · RapidOCR 引擎池：2 实例纯 CPU 并发

> 用户定版：ocrmac 识别不了的页会整页透传到 RapidOCR，透传请求占比不低，单实例串行是扫描书解析的吞吐瓶颈。启用 2 个实例、纯 CPU EP 并发。

### 新增
- `parsers` 的 OCR 引擎从「单实例 + Semaphore(1) 全程串行」改为**引擎池**：默认 2 个实例、**纯 CPU EP**，逐页借用/归还（PDF 兜底路径与扫描版 EPUB 路径共用同一池）。`rag_ocr_pool_size` 可调（设 1 退化串行）。
- 为什么纯 CPU：CoreML EP 单实例基线 ~1.7GB 且按输入形状 67MB/页爬升（182 页推到 5GB 峰值），并发会翻倍；CPU EP arena 增量实测 0、同书更快（172.6s vs 282.0s）、输出一字不差。
- 冲刷机制改用「代数」：`release_ocr_engine()` 丢空闲实例并 +1 代，借出中的实例归还时旧代即淘汰——周期重建/内存护栏对池化后依然生效（docling 池同款教训：整池归零计数会让池大小永久缩水）。
- 构建在锁外进行（~1-2s），不阻塞他人归还/借用；加载失败 60s 负缓存、失败不占池位。

### 测试
- `tests/test_parsers.py` 重写为池语义 + 新增 8 用例：借出不同实例 / 池满超时返回 None / 归还唤醒等待者 / release 只丢空闲且不缩水池 / 缺依赖不占池位 / 固定 CPU EP（配置请求 CoreML 也不注入）/ 调小池大小丢空闲 / `set_ocr_config` 注入池大小。

---

## 2026-10-23 · EPUB 扫描版串行闸门（2 路并发不变，扫描版之间串行）

> 用户定版：整体 EPUB 解析仍 2 路并发（扫描版 + 文字版可同时跑），但同一时刻只解析一本扫描版。

### ✨ 新增
- `ebook_parser._SCANNED_EPUB_GATE`（Semaphore(1)）：只闸「扫描版 EPUB 的 OCR」段——两份 OCR 同时打共享引擎单例既有线程安全风险，也让内存/CPU 尖峰翻倍。
- **探测在锁外**（`_detect_scanned_epub`，毫秒级）：文字版 EPUB 完全不碰闸门，永不为排队中的扫描版让路；排队时才打「排队中」日志（无阻塞试拿，不刷屏）。
- 逐页 OCR 改为按页粒度与图片型 PDF 兜底路径共用 `_OCR_SEMAPHORE`（300s 超时跳页），保护共享引擎单例。

### 🧪 测试
- 新增 `tests/test_ebook_scanned_gate.py` 4 用例：两个扫描版峰值并发 == 1 / 文字版不被扫描版闸门堵住 / 两个文字版仍真并行 / OCR 抛异常后闸门必然释放。

---

## 2026-10-23 · 回退 docling 多实例池（修复同步内存暴涨导致系统崩溃）

> 用户实测：同步时内存 20+GB，系统卡死崩溃；旧版可长期稳定运行。

### ⏪ 回退
- **docling 转换器改回「单实例 + 全程持锁串行」**。多实例池方案（小 PDF 并行转换）实测不可用：单实例构建即 +4.6GB（import torch + 布局 + TableFormer + 首次推理激活），两实例常驻 ≈9GB，再叠加两路转换各自工作集（~2.6GB/路）+ 嵌入/重排，峰值越过 16GB 物理内存 → swap 死亡 → 系统冻结崩溃。
- 连带移除：`rag_parse_parallel` / `rag_parse_large_mb` 配置字段、`set_docling_concurrency()` 注入、实例池测试（改为「转换串行化」契约测试）。PDF 解析吞吐的瓶颈在嵌入侧（主线程单路），转换并发只堆内存不提速。
- 保留的改进：空闲 90s 自动释放、同步结束显式释放、`release_parsers()` 全路径释放、心跳日志、MPS 缓存护栏。

### 🧪 测试
- `test_rag_audit_fixes.py`：三线程并发 `extract_markdown` 断言 convert 峰值并发 == 1；断言并发配置/池 API 已移除。

---

## 2026-10-23 · 全链路审计：修复泄漏 / 数据丢失 / 性能，文档同步

> 主题：审计全部流程与实现逻辑，修复确认的资源泄漏、状态不一致与性能问题，更新 README 与软件设计文档。

### 🐛 修复（内存泄漏）
- **`rag_ingest` 工具路径泄漏（最严重）**：抽取 `RAGEngine.release_parsers()`，在 `ingest()` 的 `finally` 无条件调用——UI 同步路径会 `close()`，但 agent 侧引擎被 `ToolRegistry` 长期持有，一次 ingest 后 docling 池（~4.6GB）+ OCR（~500MB）+ ovis（~0.9GB）会常驻到会话结束。
- **docling 实例池空闲释放失效**：`release_all()` 把实例计数整池归零，若此刻有实例在租，归还后计数不再增加 → 90s 空闲释放永久短路。改为只释放空闲实例、保留在租计数。
- **关窗口不关辅助模型**：`closeEvent` 补 `_aux_llm.close()`。
- **ONNX 后端 KV 只增不清且多轮错位**：`_past` 只在 prompt 是旧 prompt 延长时续用（且只喂新增段），否则清空；`invalidate_kv_cache` 一并清 `_onnx_prompt_ids`。

### 🐛 修复（数据丢失 / 状态不一致）
- **去重后 owner 删除 → 副本内容永久检索不到**：提升判据从 `content_hash` 改为 `chunk_count`（向量是否还在）。
- **无向量的副本被当 owner → 同内容新文件永不入库**：预播种排除 `duplicate_of` / `chunk_count == 0` 条目。
- **删除失败的文件仍被移出 manifest**（"下次重试"承诺失效）：`_cleanup_deleted_files` 只返回真正删成功的集合。
- **去重清副本时留孤儿 digest**：同步删除 `.md` 缓存与 documents 表行。

### 🐛 修复（UI）
- **同步期间点发送会在主线程重建 Agent**（与 sync worker 并发读写同一张 LanceDB 表）→ 明确拒绝并说明。
- **依赖检查 3 个提前 return 漏复位 `_sync_active`** → 同步按钮此后永久脱离 busy 管理。

### 🔧 优化（性能）
- 切块回退路径 `_gap_between` O(N²)（每个 chunk 从头 find 全文档）→ `_GapLocator` 游标，约 O(N)。
- 采样指纹重复读盘（预扫描 + 消费端各算一次）→ 预扫描结果复用。
- 「向量去重」入库时间每行一次 `os.stat` → 逐 source 缓存。

### 📝 文档
- README：更新 RAG 流水线（分片 1000/5%、并发 2、增量指纹）、新增内容去重 / 向量去重 / 解析并发分流 / 清洗与密度压缩 / 同步期卸载对话模型 / 取消续传；修正过时描述。
- 软件设计文档：更新 §4.2 摄取流水线（7 步）、§6 资源生命周期表与 `release_parsers` 说明、新增 §3.6.8 去重与 §3.6.9 清洗、§8.1 配置补 RAG 解析/并发字段。

### 🧪 测试
- 新增 `tests/test_rag_audit_fixes.py`（10 用例）锁定上述修复；`test_rag_dedup.py` 用例按新判据同步。

---

## 2026-10-22 · 31c1915 — UI 体验与本地推理优化

> 主题：输入体验、模型预热时序、辅助模型状态、启动加载、技能提示收敛、本地推理参数化。

### ✨ 新增
- **启动自动加载模型**
  - 本地模式（`llm_provider == "local"`）下，应用启动即主动加载主模型。
  - 辅助模型恒为本地（无 OpenAI 模式），**无论主模型什么模式，启动即加载**，供事实抽取 / RAG 归纳等子任务，避免首次用到才冷启动。
  - 加载走后台线程，不阻塞 UI；加载完触发常驻 worker 在空闲期预热。
- **本地推理可调参数**（见 `config.py`）
  - `local_llm_num_draft_tokens`（默认 6）：投机解码草稿 token 数，0 = 关闭。
  - `local_llm_prefill_step_size`（默认 4096）：prefill 批大小，加快长 prompt 预填。

### 🐛 修复
- **输入框回车发送**：Enter 发送，Shift+Enter 换行（此前只有按钮可发送）。
- **重载/加载主模型不再误伤辅助模型**：`_rebuild_agent` 新增 `rebuild_aux` 参数，仅重载主模型时保留已加载的辅助模型（含权重）与按钮态。此前任意「加载/重新加载主模型」都会把辅助模型按钮错置为「未加载」。
- **预热时序修正**：模型加载完成后**立即**启动常驻 worker（不再等 `warm_up` 编译），worker 内先预填系统提示 KV、再串行跑 `warm_up` 编译。消除「加载完头 30s 内发首句 → worker 未起、首句内联预热偏慢」的边角。

### 🔧 优化
- **技能提示收敛**：寒暄 / 问询 / 查询类简单输入（短且无多步信号，对应「不涉及计划、非多步」）不再触发「是否保存为技能」弹窗；真正的多步 / 执行类任务仍正常累积、达阈值后建议固化。
- **本地推理（mlx-lm）**
  - 投机解码已完整接线（复用辅助模型当草稿、零额外显存），但 **Qwen3.5 线性注意力层用 `ArraysCache`（不可裁剪），与 mlx-lm 投机解码要求的可裁剪缓存互斥，且 mlx-lm 已是最新 0.32.2 无版本可升**——故在此模型 / 库上**运行时自动安全降级**为普通生成（探测到缓存不可裁剪即跳过，不崩溃）；`prefill_step_size` 优化仍生效。
  - 接线全部保留，未来升级支持混合模型投机解码的 mlx-lm 版本、或换非线性注意力模型时会自动启用。

### 📝 备注
- 之前"感觉预热是在用户说了第一句话后才开始"，根因是**默认不加载模型**——用户直接打字会触发懒加载 + 内联预热。启动自动加载后该假象已消除。
- 默认不加载的行为保留在 API 模式（主模型为网络调用，无需本地权重），但辅助模型仍会启动即加载。

---

## 2026-10-22 · d439a35 — 系统提示 KV 缓存预热 + 首句命中

- 模型加载完成后用完整 system prompt（含工具描述，约 5900 token）预填 KV 缓存，用户第一条消息直接命中缓存、跳过数千 token 全量预填充。
- 修正在 `ArraysCache`（不可裁剪）下 `trim_prompt_cache` 分叉修复此前从未真正生效的问题。
