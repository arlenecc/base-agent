# base-agent RSI（递归自我改进）能力设计

> 参考论文：*Harness2: Recursive Agent Harnessing for an Open World*（Google Cloud AI Research, 2026）
> 参考实现：`tools/harness2/`（`harness2/core/{recursion,tree,library,selection,context,judge,spec,prompts,report}.py`）
> 状态：**已实现**（2026-12-03）。实现见 `src/agent/rsi/`，测试见 `tests/test_rsi.py`。
> 本文档第 1-7 节为设计，第 8 节为实现对照。

---

## 1. 背景与目标

LLM agent 的能力不只取决于底层模型，还取决于其 **harness**——围绕冻结模型的提示词、记忆、技能、工具与编排。Harness2 证明：在开放世界任务流中，通过**双层递归**对 harness 做运行时自我改进，可以在无真值反馈的条件下稳定提升 agent 表现（单步 +3~11.5 分，跨三个专业基准与四种模型-harness 组合），且改进过程本身产生的经验可迁移到后续任务。

base-agent 本质上就是一个本地 harness（冻结本地模型 + 内核三态机 + 预算系统 + 工具集 + 记忆管线）。本设计的目标是：参考 Harness2 的机制，为 base-agent 规划一套**可逐步落地的 RSI 能力**——让 agent 能依据执行证据改进自己的提示词/技能/规则，并把改进经验跨任务积累起来。

**核心挑战（与 Harness2 相同）**：

1. **无真值反馈**：交互式任务没有评分器，改进只能依赖「行为对比」而非对错判断；
2. **任务特异性**：为当前任务调优的 harness 不能直接继承到下一任务，改进**过程**本身必须成为学习对象。

---

## 2. 论文核心机制提炼

论文 + 参考实现共同刻画了一个「双层递归 + 对比式改进」框架，其可移植的核心是五条纪律：

1. **对比式一步（Propose–Probe–Compose）**：
   - 参考执行 e0 揭示「harness 表现如何」（而非交付物对错）；
   - 提出两路候选：**INV**（不变式缺陷：规划/工具使用/上下文管理/委托等跨领域问题）与 **DOM**（领域缺陷：当前领域的知识/流程/约束）；
   - 每个候选在**匹配条件**下探针执行，与参考执行形成**行为对比**（缓解了什么缺陷 / 引入了什么回归），对比只指导组合、不验证对错；
   - 组合器按证据**选择性**合并受支撑的改动、修订冲突编辑或保留原状，每处决策必须绑定具体观察。
2. **双层递归**：
   - **任务级递归**：改进当前任务的执行 harness（可并行 k 路候选 + k 路独立组合，或顺序链式 k 步）；
   - **驾驭级递归**：任务结束后反思完整改进记录，把**采纳的 harness 全量树 + EXPERIENCE.md** 沉淀进按领域组织的经验库，指导后续 Propose/Compose。下一任务仍从基础 harness 出发——**选择性复用而非直接继承**，避免任务特异性过拟合。
3. **可编辑面 = 文件树**（c1..c8）：system prompt / guardrails / memory / tool guidance / skills / subagents / scripts / plugin。编辑即 diff，**省略即继承**（omit-is-inherited）；配套强校验：技能触发器行、脚本可编译、被引用的脚本必须随行、always-on 总量上限、hook schema。非法提案重试一次，再失败回退继承树。
4. **证据以文件下发**：编辑器会话的证据放在工作目录（`context/`），mission 提示只是短指针，不做 prompt 内截断。
5. **防泄漏与匿名选择**：
   - grader 结论/评分标记严禁进入编辑器上下文（文件名+内容双重 tripwire）；
   - 最终选择匿名对比交付物（种子洗牌 ID），选不出就回退 base 交付物；k=1 跳过选择；
   - 经验库条目只有 cue/lesson/evidence 齐全（有执行对比支撑）才写入，证据不足时不产生新条目。

**关键消融结论**（指导设计取舍）：去掉经验库 -3.1~3.3 分；去掉候选探针/经验库对 Code 与 Web 域损害最大；同模型既当执行者又当编辑器依然有效（GLM-5 自改进 +3.9）。

---

## 3. 与 base-agent 现状的映射（可编辑面）

base-agent 的 harness 组件与 Harness2 c1..c8 的对应关系：

| Harness2 组件 | base-agent 现状 | 差距 / 改造 |
|---|---|---|
| C1 系统提示 | `agent.py` 中硬编码的 HEAD / MEMORY / TAIL 三段 | **外置为文件**（`harness/systemprompt.md`），否则不可编辑 |
| C2 护栏 | 内核门禁（规划门/反思门/rag 上限/重复熔断/寒暄短路）为代码 | 代码护栏保持不动（安全红线）；新增**可编辑文本护栏** `harness/guardrails.md` 追加进系统提示 |
| C3 记忆 | `memory_management_sop.md` + L0-L4 蒸馏 + 知识图谱 + `# Today's facts` | 已文件化，直接纳入可编辑面 |
| C4 工具指引 | 工具 schema + 系统提示中的工具使用段 | 工具使用提示外置为 `harness/tool_guidance.md` |
| C5 子代理 | **无**（无委托工具） | 远期项（Phase 3） |
| C6 技能 | `skills/` + skill_retriever + `skill_tools(load/save)` | 最接近；已有 frontmatter 解析，补触发器行/引用完整性校验 |
| C7 脚本 | shell_run / code_run 可执行工作区脚本 | 即 workspace `scripts/`，天然可编辑 |
| C8 中间件 | 内核钩子（AgentCallbacks、risk 分级、output_processor、plan_review）全是代码 | 新增**声明式规则引擎** `harness/rules.json`（OpenCode hooks 风格），由 output_processor / 内核读取执行 |

**可编辑面总原则**：只允许编辑 `harness/` 目录内的文本、规则、技能与脚本；内核代码、工具实现、风险分级逻辑是**不可编辑面**。

---

## 4. 总体架构：双层递归

```
任务级递归（单任务内改进执行 harness）
   参考执行 → 提议(INV+DOM) → 探针(行为对比) → 组合+校验 → 重跑+匿名选择 → 采纳 H*
                                                                              │
驾驭级递归（跨任务改进「改进过程」）                                            │
   反思（仅对比证据支撑的教训）→ 经验库 R（全量树 + EXPERIENCE.md）←───────────┘
        └──→ 指导下一任务的 Propose / Compose（复用/适配，不自动继承）
```

### 4.1 任务级递归

#### 触发时机（关键适配点）

base-agent 是交互式本地 agent，不能像 benchmark 那样对每个任务都跑 k 次回放。三档设计：

- `config.rsi = "off" | "auto" | "on"`；
- `auto`：仅当任务出现**重复失败 / 用户纠正 / 超时**时触发（复用内核现有 `failure_snapshot` 记账判定）；
- 显式用户指令触发（如「优化一下这个任务的处理方式」）；
- **shadow 模式**：优化在后台进行，不阻塞用户交互；采纳后自动写回并留 git/备份历史，用户可随时通过「变更历史/回滚」撤销。

#### 参考执行与回放（replay seam）

Harness2 的 `adapter.execute` 对应 base-agent 的**回放器**（新模块 `replay.py`）：

- 把 session 转录重放为全新 Agent 运行：克隆工作区、注入同一任务文本、尽量固定随机种子；
- 时间/网络等不可控因素在证据中标注差异；对比聚焦**结构性差异**（是否产出指定工件、关键工具调用序列、错误签名），不依赖逐字节一致。

#### Propose（提议）

- 两个编辑器会话（INV / DOM），编辑器复用 Agent 类本身 + 受限工具集（file_tools 读写 harness 目录 + shell_run 做校验）；
- 证据按 `context/` 目录树下发：`task.md` / `rollouts/<label>.md`（全量轨迹）/ `deliverables/` / `harness/`（待编辑树）/ `library/`（领域经验库）；
- mission 提示为短指针（证据在磁盘上，不截断进 prompt）；
- 本地小模型弱时可配置独立「编辑器模型」（API 模型），与执行模型解耦；论文证实同模型也可行。

#### Probe（探针）

- 候选 harness 在克隆工作区回放同一任务，产出轨迹 + 交付物；
- 与参考执行做**行为对比**（轨迹 diff、交付物差异、关键事件对照）——只做对比，不打分。

#### Compose（组合 + 校验）

- 一个组合会话读全部证据产出 H′，每处改动绑定具体轨迹证据（无证据不采纳）；
- 校验器 = 现有 skill_retriever 校验 + 新增：技能触发器行、always-on 总量 ≤ 内核 system 配额、`rules.json` schema、无敏感信息泄露标记；
- 校验失败重试一次，再失败回退继承树（`fell_back` 语义）。

#### 选择（Final Selection）

- k>1：匿名交付物对比选择（种子洗牌 ID + 无来源信息 + 失败回退 base 交付物）；
- k=1：直接采纳组合结果并重跑一次。

### 4.2 驾驭级递归

#### 反思（Reflect）

- 每次采纳后反思完整改进记录（参考执行、候选、探针、组合决策、选择）；
- 仅当改动有**执行对比支撑**时才产出 experience：`cue`（适用场景）/ `lesson`（可迁移教训）/ `evidence`（支撑它的轨迹片段）/ `confidence`；
- 证据不足则**不写库**（参考实现 `has_experience` 的硬门槛：三个字段缺一不可）。

#### 经验库（Library）

- 目录结构：`<workspace>/library/<domain>/`，`domain` 按任务特征粗分类（code / doc / web / office / other，可扩展）；
- 每个条目：`harnesses/<task>/`（**全量 harness 树，永不摘要化**）+ `EXPERIENCE.md` + `INDEX.md`（领域索引）；
- 下一任务的 Propose 会话携带 library 目录，可复制/适配组件，但**不得自动继承**；task 事实必须对照当前任务证据核实。

---

## 5. 必须继承的工程护栏（参考实现教训）

1. **可编辑面硬边界**：只允许改 harness 目录内文本/规则/技能/脚本；禁止触碰内核代码路径；`rules.json` 只允许声明式规则（无任意代码执行）。
2. **敏感信息防泄漏**（对应 grader 泄漏 tripwire）：编辑器证据树构造时复用现有风险分级/脱敏逻辑，日志中的 API key、用户隐私内容先脱敏；证据文件名+内容双重检查。
3. **成本台账**：Ledger 记录每次 rollout/编辑会话的 token 与耗时（复用现有 on_usage 回调），k 预算封顶，超限终止；`auto` 模式限频（每任务最多 1 轮、每日上限）。
4. **可回退**：每次采纳生成 harness diff，`git` 提交到 harness 版本历史，一键 revert；用户可见「本次优化改了什么」。
5. **稳定性**：提议无效 → 重试一次 → 回退 base，编辑失败永不崩溃主流程。

---

## 6. 分阶段实施路线

| 阶段 | 内容 | 前置 |
|---|---|---|
| **P0 地基** | 外置 systemprompt.md / guardrails.md / tool_guidance.md；SurfaceSpec + 校验器；replay 回放器（session 转录 → 克隆工作区重跑）；Ledger；harness 目录 git 化 | 无 |
| **P1 单步 k=1** | 参考执行 → 1 INV + 1 DOM 提议 → 双探针 → 组合校验 → 重跑采纳；反思入库；`rsi=auto` 触发策略 | P0 |
| **P2 并行/顺序递归** | k>1 并行（共享证据、k 路独立组合）、顺序链式、匿名选择 | P1 |
| **P3 规则引擎与子代理** | `rules.json` 中间件（output_processor/内核钩子接入）；`task` 委托工具（自有上下文、返回摘要，对应 C5） | P1 |
| **P4 完整 RSI 闭环**（可选） | 「改进 harness 自身的阶段提示/组合规则」也进入可编辑面——元层面自改进 | P2 |

---

## 7. 风险与开放问题

1. **回放确定性**：交互式任务含时间/网络/随机性，行为对比噪声大于 benchmark。缓解：对比聚焦结构性差异，evidence 中标注不可复现部分。
2. **本地模型当编辑器**：2B-8B 本地模型能否胜任「读证据改 harness」需小规模实验验证；编辑器模型可配置为更强的 API 模型（与执行模型解耦）。
3. **成本**：k=1 单步 ≈ 1 参考 + 2 探针 + 1 采纳重跑 = 4 次完整回放 + 3 个编辑会话。交互场景默认 `auto` 且限频。
4. **用户接受度**：采纳后**自动写回** harness 目录（配置/挂接层面无确认 UI），每次写回前做 `.bak` 备份 + harness 目录内 `git` 提交，可一键 revert；结果摘要（含 diff 计数）进日志。用户确认门列为可选后续项（需 UI 挂接），当前接受「自动采纳 + 可回退」。
5. **领域库冷启动**：无历史时第一步纯靠对比式一步（论文证实单步仍 +3~11 分），库随任务流积累。

---

## 附录：关键参考实现文件索引

| 文件 | 职责 |
|---|---|
| `tools/harness2/harness2/core/recursion.py` | 并行/顺序任务级递归编排（4k rollouts + 3k stages 调度、fell_back、Ledger） |
| `tools/harness2/harness2/core/tree.py` | 可编辑面 SurfaceSpec：读/写/校验/diff/多样性（omit-is-inherited 契约） |
| `tools/harness2/harness2/core/proposer.py` | 编辑器会话通道（重试、成本、workspace 回收） |
| `tools/harness2/harness2/core/context.py` | 证据树构造 + grader 泄漏 tripwire + mission 短指针 |
| `tools/harness2/harness2/core/selection.py` | 匿名选择 + 反思蒸馏（cue/lesson/evidence 硬门槛） |
| `tools/harness2/harness2/core/library.py` | 领域经验库：全量树 + EXPERIENCE.md + INDEX.md |
| `tools/harness2/harness2/core/prompts.py` | 各阶段提示（answer-free、evidence-boundary、surface 规则） |
| `tools/harness2/harness2/core/spec.py` | 基准/通道 seam（BenchmarkAdapter/Substrate/RunView 协议） |
| `tools/harness2/harness2/core/judge.py` / `report.py` | 采纳后评分与报告（base-agent 场景替换为用户验收/对比证据） |

---

## 8. 实现对照（2026-12-03）

实现位置：`src/agent/rsi/`（新包）+ 少量既有文件集成。测试：`tests/test_rsi.py`（用例数随回归持续增加，以实际文件为准）。

### 模块与阶段对应

| 阶段 | 实现 |
|---|---|
| P0 地基 | `surface.py`（可编辑面：`<workspace>/harness/` 读写/校验/diff/触发器自动补齐）；`replay.py`（克隆工作区回放，含自包含 copytree 防护）；`ledger.py`（token/耗时台账 + 每日限额）；`harness_loader.py`（systemprompt/guardrails/tool_guidance 合并进系统提示，空 harness 零影响）；`agent.py::_system_prompt` 集成 |
| P1 单步 k=1 | `runner.py::run_contrastive_step`（参考回放 → INV+DOM 提议 → 双探针 → 组合校验重试 → 采纳重跑）；`editor.py`（编辑会话：校验失败重试一次→回退继承树，BudgetExceeded 熔断）；`rsi_manager.py`（三档触发 off/auto/on + shadow 后台改进 + 采纳落地 .bak+git 回退）；`agent_adapter.py`（真实 Agent 回放/编辑适配器，隔离在克隆工作区）；`agent.py` failed 钩子触发 auto 改进 |
| P2 并行/顺序 | `runner.py::run_parallel` / `run_sequential`（2k 候选 + k 路独立组合 / k 步链式）；`selection.py`（种子洗牌匿名化、未交付剔除、失败回退） |
| P3 规则引擎+子代理 | `rules.py`（`harness/rules.json` 声明式规则，纯文本提示零代码执行，集成进 `output_processor`）；`tools/delegate_tool.py`（C5 子代理：独立上下文、只回答案，工厂由 Agent 注入） |
| P4 元层面 | `prompts.py::load_improve_overrides`（`harness/improve/<stage>.md` 覆盖阶段提示） |
| 驾驭级 | `reflection.py`（反思蒸馏 cue/lesson/evidence）+ `library.py`（领域经验库：全量树 + EXPERIENCE.md + INDEX.md，经验不完整拒绝入库） |

### 配置（config.py）

- `rsi_mode`: off（默认）/ auto（重复失败信号 + 每日限额）/ on（用户显式指令）
- `rsi_k`: 任务级递归预算（1 = 对比步；>1 = agg/seq）
- `rsi_auto_max_per_day`: auto 模式每日限额（默认 3）
- `rsi_editor_max_iterations`: 编辑器会话轮数（默认 30）

### 与设计的偏差说明

1. 回放/编辑会话各自构造独立 ToolRegistry（隔离优先），重资源（embedding/reranker）为进程级单例，实际只加载一次；
2. 编辑器会话工具集未做白名单——隔离边界是「克隆工作区 + 文件写护栏」，与 Harness2 的沙箱工作目录同构；
3. 交互式场景无 grader：最终选择在 k=1 时跳过（平凡选择），k>1 由选择器模型做匿名交付物对比，失败回退 base。
4. 采纳生效策略：**自动采纳 + 可回退**（见第 7 节第 4 条），不做事前用户确认；diff 进结果摘要与 harness git 历史。
5. 证据路径以**编辑器工作区根**为准（`harness/`、`rollouts/`、`pool/` 等），不带 `context/` 前缀——提示词与 mission 按此约定书写，防止模型写到错误目录导致提案静默失效。
6. 自动（auto）限频：每日上限之外，同一任务每天最多触发一轮，且进程内单飞（同时只跑一轮改进，失败也计入当日配额）。
