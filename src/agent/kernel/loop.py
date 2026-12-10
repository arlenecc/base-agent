"""极简三态自动机：内核只做控制流。

    THINK ──has_calls──► ACT ──continue──► THINK
      │                   │
      │ no_calls          ├─ consolidate ─► CONSOLIDATE ──► THINK
      ▼                   └─ interrupt/done ─► EXIT
     EXIT

它不拥有工具实现、不拥有记忆、不拥有 RAG —— 那些都是注入的能力：
``dispatcher``（能力）、``session``（历史）、``hooks``（经验沉淀）。
"""
from __future__ import annotations

import json
import logging
import re
import time
from collections import Counter
from typing import Any, Callable, Dict, List, Optional, Tuple

from .budget import (
    ContextBudget, calibrate_tokens, estimate_tokens, estimate_tokens_raw,
)
from .compressor import (
    has_summary_tag, l0_capture, l1_trim_result, l2_summary, strip_summary_tags,
)
from .outcome import (
    ExitReason, KernelState, LLMResponse, StepOutcome, ToolCall, next_state,
)
from .session import Session

logger = logging.getLogger(__name__)


# 规划门 / 反思门「同一条纠正提示」连续重复拦截的上限。
# 实测「查项目计划文档」被规划前置门（hint 恒为同一句）与反思门轮流拦了
# 9 次、13 次完整 LLM 生成共 93s，模型每次都看到同一句话却始终不照做。
# 因此按 hint 去重：同一句提醒连发 N 次仍无效就放行，不再原地打转。
#
# 刻意**不用**全局总次数预算：反思门的失败感知路径有 _FINISH_NUDGE_FAIL_MAX
# 的合法宽预算（发生失败时给模型多次机会换方案）、「建完计划只复述」也有
# _FINISH_NUDGE_PLAN_MAX，这些 hint 带「第 n 次提醒」逐轮变化，按 hint 去重
# 不会削减它们；全局总预算则会把二者一起误砍（test_failure_recovery 断言）。
_MAX_SAME_REDIRECTS = 2

# 空响应 / 流中断的重试上限
_MAX_EMPTY_RETRY = 3
# 模型输出了工具调用文本、但解析器没抽出结构化 tool_calls 时的重试上限。
# 这类「只在思考/正文里写了调用，实际没执行」不能当普通空回复处理，否则
# 用户看到的是连试 3 次后「模型连续多次返回空响应」。
_MAX_TOOL_PARSE_RETRY = 2
_TOOL_MARKUP_RE = re.compile(
    r"<tool_call\b|<function[=\s]|\"(?:arguments|args)\"\s*:", re.IGNORECASE
)
# 正文达到该长度时，出现工具调用标记更可能是在「讲解写法」而不是空转：
# 例如用户问「tool_call 怎么写」，回答里必然带示例。这种有实质正文的轮次
# 不按解析失败重试，避免把正常回答打断成格式错误提示。
_TOOL_MARKUP_PROSE_MIN = 120
_LLM_RETRY_BASE_DELAY = 1.5
_MAX_LLM_RETRIES = 2

# L0 硬上限：工具结果进上下文前先兜住病态长度（工具自身上限更高，例如
# file_read 允许 200K 字符）。L1 之后还会按 RAW 区余额再裁一刀。
_L0_HARD_CAP = 20_000

# 流中断 / 截断标记（对齐 GenericAgent 的 do_no_tool）
_TRUNCATION_MARKS = ("[!!! 流异常中断", "!!!Error:", "max_tokens !!!]")
_CODE_BLOCK_RE = re.compile(r"```[a-zA-Z0-9_]*\n[\s\S]{50,}?```")
_TAG_STRIP_RE = re.compile(r"<(thinking|think|summary)>[\s\S]*?</\1>", re.I)

# rag_search 轮内硬上限（先总后分检索收敛）：提示词层面的「至多 3 次」对本地
# 小模型不可靠——2026-11-03 实测问「主要思想是什么」时 outline 后连发大量
# 无效 search 甚至退化复读。在派发层面强制：超过上限的 rag_search 不执行。
_RAG_SEARCH_MAX_PER_RUN = 3
# 退化复读判定：协议片段在单轮输出里重复超过该次数（如 <summary>×1000）
# 即视为退化输出，按空回复重试。
_DEGENERATE_REPEAT_LIMIT = 5
# 通用复读判定（不只 <summary>）：同一句/同一行在正文里重复 >=5 次且占
# 可切分片段的比例 >=35%，判定为退化输出。用户实测模型会整段复述
# 「步骤4已完成 / 直接调用 search_tool」几十次，既不复述工具调用也不收尾。
_DEGENERATE_PART_MIN = 6
_DEGENERATE_TOP_COUNT = 5
_DEGENERATE_TOP_RATIO = 0.35
_DEGENERATE_PART_MIN_CHARS = 12
# 复读回滚重试上限；超过后给用户一条可见的终止说明，绝不无限续跑。
_MAX_REPEAT_RETRY = 2
# 用户输入极端重复时折叠：唯一行占比低于该值才动手，避免误伤正常日志。
_INPUT_UNIQUE_RATIO = 0.5
_INPUT_MIN_LINES = 8


def _normalize_repeat_part(text: str) -> str:
    """去掉空白与 Markdown 装饰，保留可比较的正文。"""
    return re.sub(r"[\s#>*`\-\u3000]+", "", text or "")


def _repetition_stats(text: str) -> Tuple[float, int, int]:
    """返回 (最高频片段占比, 最高频次数, 有效片段数)。"""
    raw_parts = re.split(r"[\n。！？!?；;]+", text or "")
    parts = []
    for part in raw_parts:
        normalized = _normalize_repeat_part(part)
        if len(normalized) >= _DEGENERATE_PART_MIN_CHARS:
            parts.append(normalized)
    if len(parts) < _DEGENERATE_PART_MIN:
        return 0.0, 0, len(parts)
    counts = Counter(parts)
    top = counts.most_common(1)[0][1]
    return top / len(parts), top, len(parts)


def _looks_degenerate_text(text: str) -> bool:
    """正文是否出现成段复读（不依赖 <summary> 等协议标签）。"""
    if len((text or "").strip()) < 120:
        return False
    ratio, top, parts = _repetition_stats(text)
    return (parts >= _DEGENERATE_PART_MIN
            and top >= _DEGENERATE_TOP_COUNT
            and ratio >= _DEGENERATE_TOP_RATIO)


def _collapse_degenerate_input(text: str) -> str:
    """折叠用户输入中的极端重复行。

    用户可能把整段模型复读日志重新贴回来；重复输入会诱导模型继续复读。
    仅在「行数足够多且唯一行占比很低」时去重，正常代码/日志不受影响。
    """
    if not text or len(text) < 300:
        return text
    lines = text.splitlines()
    normalized = [_normalize_repeat_part(line) for line in lines]
    normalized = [line for line in normalized if line]
    if len(normalized) < _INPUT_MIN_LINES:
        return text
    if len(set(normalized)) / len(normalized) >= _INPUT_UNIQUE_RATIO:
        return text
    out: List[str] = []
    seen = set()
    for line, key in zip(lines, [_normalize_repeat_part(x) for x in lines]):
        if key:
            if key in seen:
                continue
            seen.add(key)
        out.append(line)
    collapsed = "\n".join(out)
    return collapsed if collapsed.strip() else text

# 单次生成的「无 EOS 熔断」下限（估算 token）。模型偶尔漏 EOS / 退化复读时
# 会一直生成到 max_tokens（默认 32768，本地 2B 实测单轮吐 4.7 万字、耗时
# 663s），用户全程看着字滚却等不到结束。超过该阈值即判定异常生成：中止流、
# 保留已生成内容直接收尾。实际阈值 = max(此值, max_tokens//2)，在 __init__
# 里由 self.config 计算（正常回答含长代码也远达不到）。


_MIN_SINGLE_GEN_TOKENS = 8192

# 轻量工具子集：一句话任务（问候 / 单文件读写 / 单命令 / 知识库问答）用不到
# 技能管理 / 记忆图谱 / checkpoint / 计划 / 批量检索这些「任务编排类」工具。
# 下发前缀从 ~6200 token 降到 ~4100（实测 schema 全量 3984 / system 2238）。
# 注意：不放进 update_plan——简单任务本就被规划门豁免，给了反而诱导建计划。
_LITE_TOOL_NAMES = frozenset({
    "file_tools", "code_run", "shell_run", "web_scan", "search_tool",
    "doc_search_tool", "ask_user", "rag_tools", "long_memory",
})
# 输入含 URL/域名/明确点名工具、或定时任务意图时**强制全量工具组**：这类
# 输入是用户在指挥具体的工具操作，几乎必然是多步（抓取 → 处理 → 输出），
# 需要 update_plan 建计划、需要完整工具面。实测「用 web_scan 抓 cnn.com 今日
# 新闻并总结」被判成简单任务 → lite 组（无 update_plan）→ 模型直接文字收尾，
# 计划面板空白、任务不执行——正是用户报告的「计划不执行」。定时任务同理：
# schedule_tools 不在 lite 组，若按短句判成简单任务，schema 不下发，模型不会
# 创建任务。
_NEEDS_FULL_TOOLS_RE = re.compile(
    r"(https?://|\b[a-z0-9-]+\.(?:com|cn|net|org|io|dev|app|xyz)\b|"
    r"web_scan|search_tool|code_run|shell_run|file_tools|rag_tools|long_memory|"
    r"skill_tools|doc_search_tool|doc_search|长文档|整本书|ColBERT|"
    r"schedule_tools|定时任务|定时|每天|每日|每周|每月|每年|"
    r"周[一二三四五六日天]|星期[一二三四五六日天]|\d+\s*月\s*\d+\s*[日号]|"
    r"\d+\s*(?:分钟|小时)\s*(?:后|之后)|每隔\s*\d+|明天|后天|今晚|明早|提醒)",
    re.I)

# 用户询问知识库里有什么：必须以 rag_tools(op="outline") 的工具返回为准。
# 模型容易把 volatile_context 里的 # Today's facts / 工作记忆 / 对话历史
# 当成知识库内容，编造出并不存在的资料清单（实测「你知识库里有什么」被
# 回答成「知识库包含上海天气信息」，而知识库实际为空）。
_KB_CONTENT_RE = re.compile(
    r"(知识库|资料库|文档库)[^，。！？\n]{0,10}"
    r"(有什么|有哪些|有啥|包含什么|包含哪些|内容是(?:什么|啥)|"
    r"存了什么|收录了?(?:什么|哪些))", re.I)

# 寒暄 / 自我认知（能力、功能、身份）类问答：答案就在系统提示里，不需要
# 推理也不需要工具。但本地小模型会无视系统提示的软禁令：连发 rag_* 空转
# 6 次才熔断（10s+），或把几百字内心独白塞进 <summary>、夹带工具 XML 残片，
# 最后只留下一句占位文本甚至一片空白。内核对这类输入直接短路（见
# KernelLoop.run），由 _smalltalk_fallback 给出确定性文字答复。
_SELF_QUERY_RE = re.compile(
    r"(你能(做|干|帮|完成)?(什么|啥|哪些)|你会(什么|啥|哪些)|"
    r"(介绍|说说|讲讲|谈谈|描述|列举|列一下)(一下|下)?"
    r"(你|自己|你的|你们的|功能|能力|技能|工具|本领)|"
    r"你(都)?有(哪些|什么|啥)(功能|能力|技能|工具|本领)|"
    r"你是谁|你是什么|你叫(什么|啥)|你的(功能|能力|作用|用途)|"
    r"what can you do|who are you|what are your (features|capabilities|functions))",
    re.I,
)
# 带具体任务对象时不算纯问答——「你能做什么？顺便帮我读 config.json」必须
# 保留工具能力，不能被门禁误伤。
_TASK_OBJECT_RE = re.compile(
    r"(https?://|```|\.py\b|\.txt\b|\.md\b|\.json\b|\.csv\b|\.pdf\b|"
    r"帮我\s*(写|读|改|跑|执行|创建|删除|打开|查|找|分析)|"
    r"请\s*(写|读|改|跑|执行|创建|删除|打开)|请帮我|读一下|打开|运行)",
    re.I,
)
_SELF_QUERY_FALLBACK = (
    "我是 base-agent，本地自主智能体：可以读写工作区文件、执行 Python 与 shell "
    "命令、检索知识库与长期记忆、访问网页，并规划推进多步任务。"
    "直接告诉我你想完成什么即可。"
)

# ---- 门禁地图（gates map）------------------------------------------------
# 内核对模型输出共设以下门禁。**新增门禁前先读这里**：每道门都有自己的
# 预算/豁免与跨段传递语义，随意叠加会让交互路径组合爆炸（历史教训见
# _MAX_SAME_REDIRECTS 注释）。改动任何一道门前，先核对本表：
#
# ┌─────────────────────┬──────────┬───────────────────────┬───────────────┐
# │ 门禁（位置）         │ 触发条件 │ 预算 / 豁免            │ 动作          │
# ├─────────────────────┼──────────┼───────────────────────┼───────────────┤
# │ 寒暄短路（run 头）   │ 本地后端 │ _is_smalltalk_query    │ 0 次 LLM 直接 │
# │                     │ + 纯问答 │ 且非 resume            │ 文字收尾      │
# │ 规划门软提示（THINK）│ 无 plan  │ local/resume/simple 豁免│ pending 追加  │
# │ 规划前置门（ACT）    │ 无 plan  │ _redirect 同 hint ≤2； │ 提交+纠正反馈 │
# │                     │ 发实际工具│ local/resume/simple 豁免│ 不 rollback  │
# │ 反思门·未建计划      │ 多步收尾 │ local 豁免、resume 豁免│ 提交+纠正反馈 │
# │  （no_tool 分支）    │ 未动手   │ _FINISH_NUDGE_PLAN_MAX │               │
# │ 反思门·未完成步骤    │ open>0   │ 三档预算(无活2/普通3/  │ 提交+纠正反馈 │
# │  （no_tool 分支）    │          │ 失败8)；same-hint ≤2   │               │
# │ ask_user 门禁（ACT） │ 严格问候 │ _is_greeting           │ blocked 占位  │
# │ rag_search 上限(ACT)│ 每轮 >3  │ _RAG_SEARCH_MAX_PER_RUN│ blocked 占位  │
# │ 补建计划提示(ACT尾)  │ 干了活   │ _PLAN_NUDGE_MAX；local │ parts 追加    │
# │                     │ 无 plan  │ 豁免                   │               │
# │ 空回复重试(no_tool)  │ 空/截断/ │ _MAX_EMPTY_RETRY=3     │ rollback      │
# │                     │ 退化复读 │                        │               │
# │ 无 EOS 熔断（_ask） │ >16k tok │ max(8k, max_tokens//2) │ 中止流收尾    │
# │ 重复调用熔断（ACT） │ 同签名5/ │ _REPEAT_CALL_LIMIT 等  │ 收尾          │
# │                     │ 同工具6  │                        │               │
# └─────────────────────┴──────────┴───────────────────────┴───────────────┘
# 跨段传递：finish_nudge / plan_finish_nudge / block_nudge / empty_retry /
# reask_guard / plan_nudged / same_redirect_streak 等计数走 failure_snapshot
# → seed_failures，防止 5 段续跑放大额度。guard 语义是「提示用尽后放行」，
# 不是终止——终止由三级失败熔断与 max_turns 兜底。
#
# ---- 规划门 / 反思门（防止「跑丢」与「半路停」）---------------------------
# 规划门：任务开始后、还没干过实际活、且还没有计划时，每轮提醒先规划；一旦
# 开始干实际活就停止（一句话任务如「读 a.txt」不被强制规划）。多步任务真正
# 要执行前，ACT 态的「规划前置门」还会硬拦一次，强制先把计划写进 Session。
_PLAN_GATE_TURNS = 3  # 历史常量/测试断言用；规划门现已持续化（见 THINK 态）
# 补建提示上限：已开始执行但 plan 仍空时，最多提醒这么多次把计划补上（兜底，
# 防止「首轮误执行」导致全程无 plan 可跟踪）。
_PLAN_NUDGE_MAX = 3
# 多步任务信号：用户输入命中这些模式时视为应强制先规划（硬拦截不豁免）。
_MULTISTEP_HINT = re.compile(
    r"(步骤|计划|规划|先做|先要|然后|接着|依次|分别|逐个|多个|多项|"
    r"第[一二三四五六七八九十\d]+步|^\s*\d+[\.、\)]|一、|二、|首先|其次|最后|"
    r"以下任务|分别做|依次做|分步)",
    re.I | re.M,
)
# 多步**动词**：不含上面那些连接词也显然不是一步能做完的动作。
# 「帮我重构 foo.py」「批量转换这些图片」「把项目部署到测试服」都不命中
# _MULTISTEP_HINT，旧实现的 simple 豁免会把它们整条放行 → 无计划、无监督地
# 跑完，反思门因 plan_open_steps() 恒空而完全失效。
_MULTISTEP_VERB_RE = re.compile(
    r"(重构|重写|批量|全部|所有|每个|一系列|整套|完整|"
    r"部署|迁移|搭建|改造|升级|替换|整合|拆分|合并|"
    r"整理|归档|备份|还原|恢复|排查|定位并|分析并|"
    r"制定|实现|开发|配置|初始化|生成报告|写一份|做一份)",
    re.I,
)
# 多步任务却只在文本里「规划 + 声称开始」、既没把计划写入执行计划也没真正
# 动手就想收尾时，反思门给出的强制纠正提示。
_PLAN_FINISH_HINT = (
    "[System] 你只是在回复文本里写出了计划、并声称「开始执行第一个任务」，"
    "但既没有调用 update_plan 把计划写入执行计划（Session.working['plan'] 为空），"
    "也没有发出任何实际工具调用——这等于什么都没做。\n"
    "请立即：1) 用 update_plan(op='create', goal=..., steps=[...]) 把计划写入执行计划；"
    "2) 紧接着发出第一步的实际工具调用并持续推进，直到计划完成。\n"
    "禁止只在文本里描述计划——计划必须写进执行计划，每一步都必须真正调用工具。"
)
# 模型想收尾但计划里还有未完成步骤时的最大提醒次数。超过后尊重模型的决定，
# 但在回复末尾附上未完成清单——用户必须知道任务其实没做完。
_FINISH_NUDGE_MAX = 2
# 发生过失败时大幅放宽预算：模型在失败后想用文字收尾 = 「停车等用户打继续」，
# 正是要防的行为。一次提醒的成本就是一轮 LLM，而停车的代价是用户被迫手动
# 介入，因此给到 8 次而不是 4 次。每次提醒都会附上最近一次错误**和已经试过
# 且失败的方案清单**，所以第 n 次提醒不是第 1 次的复读。
_FINISH_NUDGE_FAIL_MAX = 8
# 「计划建好了但一步都还没干」时的预算。模型建完计划后最常见的行为就是把
# 计划念一遍然后收尾——此时没有失败可引用，但「本段一次实际工具调用都没发
# 生」本身就是最强的不该停车信号。默认 2 次会让它第 3 次就放行，正是用户
# 看到的「规划完不执行，得手动说继续」。
_FINISH_NUDGE_PLAN_MAX = 6
# 收尾前的「成果核验反思」打回次数：计划所有步骤都关闭（done/skipped/blocked）
# 且真干过活后，放行收尾之前以「从业 10 年领域资深专家」身份注入质量核验——
# 对照原始目标，逐项核验每个 done 步骤是否真的产出了可用结论（note 是否写明）、
# 最终答复是否完整准确、有无遗漏可优化之处；质量不达标就打回完善。反思门
# （open_steps>0）管「半路停」，本门管「草草交卷」。
# 每次核验成本 = 一轮 LLM + 可能的补做，收益是最终答复质量。上限 3：给「打回
# 完善 → 复看 → 仍不达标 → 再打回」留足余地，又不至于无限烧轮次。
_FINAL_REFLECT_MAX = 3
# 失败调用签名保留数（识别「原样重试」：同名工具 + 相同参数再次失败）
_MAX_FAIL_SIGS = 8
# 把步骤标记 blocked 前至少要有多少次失败尝试（步骤边界 = 上次 update_plan）。
# 3 次 = 要求「至少 3 种不同方法都失败」才允许放弃一步，与系统提示 rule 8
# 和反思门提醒里的措辞保持一致。
_MIN_ATTEMPTS_BEFORE_BLOCK = 3
# 「未充分尝试就标记 blocked」的提醒上限（防无限循环）
_BLOCK_NUDGE_MAX = 2
# 重复调用检测：同名 + 同参数的调用连续出现到第 (N+1) 次时开始提醒；达到
# 上限则直接结束本轮。注意这里管的是**成功**调用——失败调用由 _fail_sigs 负责。
_REPEAT_CALL_WARN = 2      # 第 3 次相同调用 → 提醒换动作
_REPEAT_CALL_LIMIT = 4     # 第 5 次 → 收尾，不再烧轮次
# 同签名**累计**上限（不要求连续，run 内全局计数）：覆盖「交替变体绕过连续
# 检测」的空转形态（如 web_scan{url} 与 web_scan{} 交替）。参数每次都变的
# 调用（code_run 迭代调试）不受影响。
_SIG_TOTAL_LIMIT = 6
# 失败调用「原样重试」的熔断：与成功调用的 _REPEAT_CALL_LIMIT 对等。
# 模型对同一无效参数反复重试（如 update_working_checkpoint({}) 缺 key_info）
# 只提示不收敛会烧满 max_iterations。连续相同失败签名达到上限 → 强制结束本轮。
# 设为 3：允许「失败→失败→改而回复」的正常模式完整跑完（第三轮才收尾），
# 而对「持续相同失败」的问候场景在第 4 轮熔断（远优于烧满 max_iterations）。
_FAIL_REPEAT_LIMIT = 3      # 连续 3 次相同失败签名（第 4 次出现）→ 收尾

# 「同一工具连续失败（不论参数是否一致）」熔断：_FAIL_REPEAT_LIMIT 只兜签名
# 完全一致的纯重试；本地弱模型退化时同一工具会只换/漏参数连发（2026-11-03
# 实测 rag_search({}) 空参连发 14 次，参数每次微变即可绕过签名熔断）。连续
# N 次同工具失败 → 收尾。中途穿插任何成功调用会清零计数，「失败→换参数
# 再试→成功」的正常排查不受影响；阈值给足探索空间。
_SAME_TOOL_FAIL_LIMIT = 6   # 同一工具连败 6 次 → 收尾

# 「失败总数硬上限」熔断：前两类熔断都依赖「连续/同工具」语义，失败-成功-
# 失败-成功交替时计数被穿插的成功清零（见 _track_failures 的 `not failed`
# 清零分支），无法收敛而烧满 max_iterations。这里用整个 run 的失败总数作为
# 绝对兜底，不依赖连续性，覆盖极端抖动场景。阈值给足探索空间（正常多步任务
# 难达此数，卡死才会）。
_FAILED_TOTAL_HARD_CAP = 40   # 单 run 失败工具调用累计达此数 → 收尾


# ---------------------------------------------------------------------------
# 护栏计数状态（唯一真源）
# ---------------------------------------------------------------------------
import dataclasses  # noqa: E402
from dataclasses import dataclass, field as _dc_field  # noqa: E402

_CARRIED = {"carried": True}


@dataclass
class GuardState:
    """护栏计数的唯一真源。

    旧实现把 ~28 个计数器散落成 KernelLoop 的实例属性，并在四处各手工维护
    一份清单：``run()`` 开头逐个清零、``failure_snapshot()`` 逐个导出、run()
    里的 seed 逐个回填、``Agent.reset()`` 再挑几个归零。新增一道门禁时漏登记
    任一处，续跑段就会凭空多出额度（额度放大后单次输入最坏几十轮无墙钟上限）。

    收敛成单一 dataclass 后：
      * 字段列表就是唯一清单——新增门禁只加一个字段；
      * ``metadata={"carried": True}`` 标记该计数是否跨续跑段传递，
        ``snapshot()`` / ``apply_seed()`` 都由这份元数据生成，不再手写键名；
      * KernelLoop 通过自动生成的同名 property 读写（``self._finish_nudge``
        等全部调用点无需改动，见 ``_install_guard_properties``）。
    """

    # ---- 空回复 / 解析失败 / 复读 / 收缩重试 ----
    empty_retry: int = _dc_field(default=0, metadata=_CARRIED)
    tool_parse_retry: int = _dc_field(default=0, metadata=_CARRIED)
    repeat_retry: int = _dc_field(default=0, metadata=_CARRIED)
    shrink_guard: int = _dc_field(default=0, metadata=_CARRIED)
    reask_guard: int = _dc_field(default=0, metadata=_CARRIED)
    kb_content_nudge: int = 0
    last_no_tool_norm: str = ""
    same_no_tool_streak: int = 0
    # 本段 run 的 token 消耗（prompt+completion，含估算的 reasoning）。
    # 不跨段传递：预算按「一次用户输入」计，续跑段重新计。
    run_tokens: int = 0
    # ---- 反思门 / 规划门 / 同 hint 拦截 ----
    finish_nudge: int = _dc_field(default=0, metadata=_CARRIED)
    final_reflect: int = _dc_field(default=0, metadata=_CARRIED)
    plan_finish_nudge: int = _dc_field(default=0, metadata=_CARRIED)
    block_nudge: int = _dc_field(default=0, metadata=_CARRIED)
    plan_nudged: int = _dc_field(default=0, metadata=_CARRIED)
    last_redirect_hint: str = _dc_field(default="", metadata=_CARRIED)
    same_redirect_streak: int = _dc_field(default=0, metadata=_CARRIED)
    did_work: bool = _dc_field(default=False, metadata=_CARRIED)
    # ---- 失败恢复记账 ----
    fail_streak: int = _dc_field(default=0, metadata=_CARRIED)
    failed_total: int = _dc_field(default=0, metadata=_CARRIED)
    last_fail: Optional[Tuple[str, str]] = _dc_field(default=None, metadata=_CARRIED)
    fail_sigs: List[str] = _dc_field(
        default_factory=list,
        metadata={"carried": True, "cap": _MAX_FAIL_SIGS})
    step_fails: int = _dc_field(default=0, metadata=_CARRIED)
    fail_repeat_streak: int = _dc_field(default=0, metadata=_CARRIED)
    same_tool_fail_streak: int = _dc_field(default=0, metadata=_CARRIED)
    same_tool_fail_name: Optional[str] = _dc_field(default=None, metadata=_CARRIED)
    # ---- 重复调用 / 检索上限 ----
    repeat_streak: int = _dc_field(default=0, metadata=_CARRIED)
    sig_counts: Dict[str, int] = _dc_field(default_factory=dict)
    last_call_sigs: List[str] = _dc_field(default_factory=list, metadata=_CARRIED)
    rag_search_calls: int = _dc_field(default=0, metadata=_CARRIED)

    def snapshot(self) -> Dict[str, Any]:
        """导出跨段传递的计数（自动续跑段之间用）。"""
        out: Dict[str, Any] = {}
        for f in dataclasses.fields(self):
            if not f.metadata.get("carried"):
                continue
            value = getattr(self, f.name)
            if isinstance(value, list):
                value = list(value)
                cap = f.metadata.get("cap")
                if cap:
                    value = value[-cap:]
            out[f.name] = value
        return out

    def apply_seed(self, seed: Dict[str, Any]) -> None:
        """按快照回填（键缺失则保持默认：兼容旧快照）。"""
        for f in dataclasses.fields(self):
            if not f.metadata.get("carried") or f.name not in seed:
                continue
            value = seed.get(f.name)
            current = getattr(self, f.name)
            if isinstance(current, list):
                items = list(value or [])
                cap = f.metadata.get("cap")
                if cap:
                    items = items[-cap:]
                setattr(self, f.name, items)
            elif isinstance(current, bool):
                setattr(self, f.name, bool(value))
            elif isinstance(current, int):
                setattr(self, f.name, int(value or 0))
            elif isinstance(current, str):
                setattr(self, f.name, str(value or ""))
            else:
                setattr(self, f.name, value)


def _install_guard_properties(cls):
    """为 GuardState 的每个字段生成 ``self._<字段>`` property。

    内核循环里上百处 ``self._finish_nudge`` 读写保持原样，状态却集中在一个
    dataclass 里——避免一次性大改调用点带来的回归风险。
    """
    for f in dataclasses.fields(GuardState):
        attr = "_" + f.name

        def getter(self, _name=f.name):
            # __dict__ 直取：单测会用 KernelLoop.__new__ 绕过 __init__。
            return getattr(self.__dict__.setdefault("_guards", GuardState()),
                           _name)

        def setter(self, value, _name=f.name):
            setattr(self.__dict__.setdefault("_guards", GuardState()),
                    _name, value)

        setattr(cls, attr, property(getter, setter))
    return cls


# ---------------------------------------------------------------------------
# 工具 schema 预算守卫
#
# 全量 15 个工具的 schema 实测 ~5.6k token，已经超过 tools 配额（30k 上下文下
# 5100），而它属于**每轮常驻前缀**：描述越长，KV 预填越慢、小模型注意力越稀释。
# 旧实现只在「简单任务」时切 lite 子集，多步任务仍全量常驻，没有总量约束。
#
# 超限时按两步降级：
#   1) 截断每个工具的描述（参数 schema 原样保留——那是正确调用所必需的）；
#   2) 仍超则按 _SCHEMA_DROP_ORDER 停用「任务编排类」可选工具。
# 核心工具（file/code/shell/ask_user/update_plan）永不因预算被停用。
# ---------------------------------------------------------------------------
_SCHEMA_DESC_MAX = 160
_SCHEMA_DROP_ORDER = (
    "delegate_tool", "schedule_tools", "doc_search_tool", "search_tool",
    "web_scan", "skill_tools", "rag_tools", "long_memory",
    "update_working_checkpoint", "start_long_term_update",
)


def _schema_tokens(schemas: List[Dict[str, Any]]) -> int:
    return estimate_tokens(json.dumps(schemas or [], ensure_ascii=False))


def _shorten_schema(schema: Dict[str, Any]) -> Dict[str, Any]:
    """截断工具描述（只改描述，name/parameters 原样）。"""
    fn = schema.get("function") or {}
    desc = str(fn.get("description") or "")
    if len(desc) <= _SCHEMA_DESC_MAX:
        return schema
    return {**schema,
            "function": {**fn,
                         "description": desc[:_SCHEMA_DESC_MAX].rstrip() + "…"}}


# 「模型在向用户追问必要信息」的信号。只在任务未起步时作为放行依据，
# 因此刻意收得比反思门的禁止清单更窄：只认真正索取信息的句式，不认
# 「请问需要我继续吗」这类停车话术（后者由反思门继续拦）。
_ASK_USER_RE = re.compile(
    r"(请(提供|告诉|告知|说明|补充|指定|确认)|需要(你|您)(提供|告诉|确认|补充)|"
    r"能否(提供|告诉|说明)|麻烦(提供|告诉)|"
    r"(哪个|哪些)(文件|目录|路径|项目|模块|分支|环境)|"
    r"想?要我(先)?(做|处理|修改|改)|希望我(做|先做)|你希望|你想要)",
    re.I,
)

_PLAN_GATE_HINT = (
    "\n[System] 开始执行前，先用 update_plan(op=\"create\", goal=..., steps=[...]) "
    "把目标和路径规划成 2~7 个可验证的步骤，并写入执行计划（Session.working['plan']）；"
    "**计划建好之前不要先发实际工具调用**——先把目标与步骤登记为执行计划，"
    "再**紧接着在同一轮或下一轮开始执行第一步**（计划建好不等于任务开始，"
    "不要停下来问用户是否开始/是否继续）；然后从第一步开始，每完成一步就用 "
    "update_plan(op=\"patch\", step_id=..., status=\"done\", note=\"结论\") 更新进度。"
)


def _carry_task_text(task_text: str, hint: str) -> str:
    """把纠正提示拼在原始任务之后，防止任务从上下文里永久消失。

    ``_rollback_turn`` 会把**含用户消息**的轮次从历史摘掉，而
    ``anchor_prompt`` 只回注 ``extra``（即 pending）——提示若整体覆盖
    pending，模型下一轮就再也看不到用户要什么。实测：带 URL 的明确任务在
    两轮内消失，模型开始自问「你没有给出具体任务内容」并进入复读循环，
    直到空响应熔断（用户侧表现为「莫名抽风/只会反问」）。
    """
    if not hint:
        return task_text
    if not (task_text or "").strip() or task_text.strip() in hint:
        return hint
    return f"{task_text.strip()}\n\n---\n{hint}"


class KernelHooks:
    """经验沉淀回调。默认 no-op —— 内核本身不做任何沉淀。"""

    def consolidated(self, session: Session, reason: str) -> bool:
        """折叠/沉淀回调。返回 True 表示上下文真的变小了。"""
    def before_consolidate(self, session: Session, reason: str) -> None:
        """折叠丢弃旧轮「前」的回调（可选）。默认 no-op。用于裁剪前做经验沉淀。"""
    def finished(self, session: Session, text: str) -> None: ...
    def failed(self, session: Session, err: str) -> None: ...

    # 记忆层工具分类（改进 5/6）。内核只做控制流，不认识 memory/ 路径：
    # 由上层 hooks 判定，内核只按返回的标签插入提示或触发同步。
    def classify_tool_call(self, call: ToolCall) -> str:
        """返回 "" / "sop_read"（读了 L3 SOP）/ "l23_write"（写了 L2/L3）。"""
        return ""

    def sop_hint(self) -> str:
        """读到 L3 SOP 后要回灌的「提炼进 key_info」提示；空串表示不提醒。"""
        return ""

    def memory_written(self) -> None:
        """L2/L3 写入成功后的同步（L1 索引刷新等）。"""
        ...


class KernelResult:
    """一次 run() 的产物。"""

    def __init__(self, text: str = "", reason: ExitReason = ExitReason.DONE,
                 turns: int = 0, distilled: bool = False,
                 no_memory: bool = False):
        self.text = text
        self.reason = reason
        self.turns = turns
        self.distilled = distilled
        # 短路轮（寒暄/能力类直接文字作答）不写 session 历史、也不该触发
        # 事实抽取 / L4 蒸馏：那会启动一次 aux LLM 调用，对 GGUF 还会 reset
        # 掉刚预热好的主对话 KV 缓存。
        self.no_memory = no_memory

    def __repr__(self) -> str:
        return f"<KernelResult {self.reason.value} turns={self.turns} len={len(self.text)}>"


@_install_guard_properties
class KernelLoop:
    """三态自动机主循环。"""

    def __init__(
        self,
        llm: Any,
        dispatcher: Any,                      # dispatch(List[ToolCall]) -> List[ToolResult]
        callbacks: Any,
        config: Any,
        system_prompt: Callable[[], str],
        volatile_context: Callable[[], str],
        session: Optional[Session] = None,
        hooks: Optional[KernelHooks] = None,
        log: Optional[Callable[[str], None]] = None,
        trace: Optional[Callable[..., None]] = None,
        max_turns: int = 0,
    ):
        # llm 允许是「对象」或「返回对象的 callable」。UI 会整体替换
        # agent.llm（切换模型/配置），用 callable 才能拿到最新的客户端。
        self.llm = llm
        self.dispatcher = dispatcher
        self.callbacks = callbacks
        self.config = config
        self.system_prompt = system_prompt
        self.volatile_context = volatile_context
        self.hooks = hooks or KernelHooks()
        self.log = log or (lambda *_a, **_k: None)
        # 结构化 trace 钩子（旁路）：``trace(event, **fields)``。置空则零开销。
        self._trace = trace or (lambda *_a, **_k: None)
        self.session = session or Session(
            budget=ContextBudget(
                int(getattr(config, "kernel_max_context_tokens", 30_000) or 30_000)
            ),
            raw_turns=int(getattr(config, "kernel_raw_turns", 8) or 8),
            max_digest_lines=int(getattr(config, "kernel_max_digest_lines", 40) or 40),
        )
        # 必须与 Session 共用同一个预算对象，否则内核记的账和 Session 折叠时
        # 读的余额是两本账（L1/L3 会各按自己的数裁决）。
        self.budget = self.session.budget
        self.consolidate_every = max(1, int(getattr(config, "kernel_consolidate_every", 4) or 4))
        self.max_tool_chars = int(getattr(config, "kernel_max_tool_chars", 6_000) or 6_000)
        # 单次生成「无 EOS 熔断」阈值：漏 EOS / 退化复读时模型会一直生成到
        # max_tokens（本地 2B 实测 4.7 万字 / 663s），用户看着字滚等不到结束。
        # 阈值 = max(8k, max_tokens//2)：正常回答（含长代码）远达不到。
        self._max_single_gen_tokens = max(
            _MIN_SINGLE_GEN_TOKENS,
            int(getattr(config, "max_tokens", 32768) or 32768) // 2)
        self.max_turns = max(1, int(max_turns or getattr(config, "max_iterations", 15) or 15))

        self.state: KernelState = KernelState.THINK
        self.distill_requested = False
        self._schemas: Optional[List[Dict[str, Any]]] = None
        self._lite_schemas: Optional[List[Dict[str, Any]]] = None
        # 当前 run 的工具下发模式（run() 开始时确定，整段固定——见 schemas()）
        self._tool_mode = "full"
        self._schema_tokens = 0
        # 护栏计数的唯一真源（字段清单见 GuardState；本类上的 self._xxx 由
        # _install_guard_properties 生成，写入即落到这里）。必须在任何
        # self._<guard> 读写之前创建。
        self._guards = GuardState()
        self._turns_used = 0
        self._last_consolidated_turn = -1
        self._total_tokens = 0
        # 本地后端标记：决定是否跳过「强制先建执行计划」（见 run()）。
        self._is_local_backend = False
        # 上层（Agent 自动续跑）注入的「上一段失败上下文」，run() 开始时消费一次。
        self._seed_failures: Optional[Dict[str, Any]] = None

    def reset_guards(self) -> None:
        """会话级归零（Agent.reset「清空对话」调用）。"""
        self._guards = GuardState()

    # ------------------------------------------------------------------
    # 注入的能力：工具 schema
    # ------------------------------------------------------------------
    def set_schemas(self, schemas: List[Dict[str, Any]]) -> None:
        schemas = list(schemas or [])
        fitted, tokens = self._fit_schema_budget(schemas)
        self._schemas = fitted
        self._schema_tokens = tokens
        self.budget.set_used("tools", self._schema_tokens)

    def _fit_schema_budget(self, schemas: List[Dict[str, Any]]):
        """把 schema 常驻前缀压进预算（见 _SCHEMA_DESC_MAX / _SCHEMA_DROP_ORDER）。

        返回 ``(schema 列表, token 数)``。未超限时原样返回（零拷贝、零行为变化）。
        """
        tokens = _schema_tokens(schemas)
        cap = int(getattr(self.config, "kernel_max_schema_tokens", 0) or 0)
        if cap <= 0:
            cap = max(1, self.budget.quota.tools)
        if tokens <= cap:
            return schemas, tokens
        # 1) 截断描述
        shrunk = [_shorten_schema(s) for s in schemas]
        tokens = _schema_tokens(shrunk)
        if tokens <= cap:
            self.log(f"[kernel] 工具 schema {tokens} > 预算 {cap}：已截断描述")
            self._trace("schema_budget", action="shorten",
                        tokens=tokens, cap=cap)
            return shrunk, tokens
        # 2) 按优先级停用可选工具（核心工具不在 _SCHEMA_DROP_ORDER 里）
        dropped = []
        kept = shrunk
        for name in _SCHEMA_DROP_ORDER:
            if tokens <= cap:
                break
            remain = [s for s in kept
                      if s.get("function", {}).get("name") != name]
            if len(remain) == len(kept):
                continue
            kept, tokens = remain, _schema_tokens(remain)
            dropped.append(name)
        if dropped:
            note = (f"[kernel] 工具 schema 仍超预算 {cap}：已停用 "
                    f"{', '.join(dropped)}（本段不可调用）")
            self.log(note)
            logger.warning(note)
            self._trace("schema_budget", action="drop", dropped=dropped,
                        tokens=tokens, cap=cap)
        return kept, tokens

    def invalidate_schemas(self) -> None:
        """工具注册表发生变化（如 MCP 后台连接就绪）时清空缓存。

        注意：只在 run 边界生效——_ask 进行中读到的仍是旧列表（本地变量），
        下一轮 build prompt 时才用新清单，KV 前缀的分叉因此只发生在轮次边界。
        """
        self._schemas = None
        self._lite_schemas = None
        self._schema_tokens = 0

    def _tool_available(self, name: str) -> bool:
        """当前下发的工具面里是否有 ``name``。

        规划门/反思门都建立在「模型能调用 update_plan」的前提上；子代理或
        精简注册（only=...）下该工具不存在，门禁若照常触发，模型无法合规，
        只能把轮次烧在重复纠正里。所有依赖具体工具的门禁都应先问这里。
        """
        try:
            return any(
                (s.get("function") or {}).get("name") == name
                for s in self.schemas())
        except Exception:  # pragma: no cover - schema 获取失败时按「无此工具」
            return False

    def schemas(self) -> List[Dict[str, Any]]:
        # 双模式下发：简单任务（一句话能完成的）只给轻量工具子集。23 个工具
        # 的 schema 实测 ~3984 token，占常驻前缀（system 2238 + tools 3984
        # ≈ 6200）的 64%——对 2B/4B 小模型是注意力稀释（不守协议、乱调工具
        # 的诱因之一），也是 KV 预填 6s 的主要构成。轻量组把前缀降到 ~4100。
        # 模式在 run() 开始时确定并**整段固定**：tools 注入 system 段，中途
        # 切换会让 KV 前缀分叉 → 每轮全量预填充。resume/多步任务用全量。
        if self._tool_mode == "lite":
            if self._lite_schemas is None:
                if self._schemas is None:
                    # 先拉全量（复用 set_schemas 的错误处理），再过滤出轻量组。
                    # 不能递归调 self.schemas()：mode 仍为 lite 会死循环。
                    try:
                        self.set_schemas(self.dispatcher.schemas())
                    except Exception as e:
                        self.log(f"[kernel] 工具 schema 获取失败，本轮将无工具可用: {e}")
                        logger.warning("kernel: tool schema unavailable: %s", e)
                        self.set_schemas([])
                self._lite_schemas = [
                    s for s in self._schemas
                    if s.get("function", {}).get("name") in _LITE_TOOL_NAMES]
            self.budget.set_used("tools", _schema_tokens(self._lite_schemas))
            return self._lite_schemas
        if self._schemas is None:
            try:
                self.set_schemas(self.dispatcher.schemas())
            except Exception as e:
                # 静默降级成「没有任何工具」会让模型在无法调用工具的状态下空跑，
                # 用户只看到反复的文字回复却不知道原因。至少留一条日志。
                self.log(f"[kernel] 工具 schema 获取失败，本轮将无工具可用: {e}")
                logger.warning("kernel: tool schema unavailable: %s", e)
                self.set_schemas([])
        self.budget.set_used("tools", self._schema_tokens)
        return self._schemas or []

    def _reset_retry_guards(self) -> None:
        """一轮被真正提交后，清掉「空回复 / 只吐代码块」的重试计数。

        只应在 ``session.finish_turn`` 之后调用：被回滚的重试轮不算提交，
        提前清零会让重试永远触不到上限（空回复无限循环）。
        """
        self._empty_retry = 0
        self._tool_parse_retry = 0
        self._reask_guard = 0
        self._repeat_retry = 0
        self._last_no_tool_norm = ""
        self._same_no_tool_streak = 0

    def _emit_ui(self, attr: str, *args) -> None:
        """安全调用 UI 回调。

        UI 回调抛异常不能把整轮变成 ExitReason.ERROR：那时用户只看到一句
        「LLM error」，完全看不出是界面侧的问题（on_content / on_reasoning /
        on_token_speed 之前都没包，同文件的 on_token_speed 收尾处却包了）。
        这里统一降级为日志。
        """
        fn = getattr(self.callbacks, attr, None)
        if not callable(fn):
            return
        try:
            fn(*args)
        except Exception as e:
            logger.warning("kernel: UI callback %s failed: %s", attr, e)

    # ------------------------------------------------------------------
    # 主循环
    # ------------------------------------------------------------------
    def run(self, user_input: str, resume: bool = False,
            emit_finished: bool = True) -> KernelResult:
        """执行一段内核循环。

        ``emit_finished=False`` 供「自动续跑」使用：续跑段是同一个用户轮次的
        一部分，此时不能触发 ``hooks.finished`` —— 它会做事实抽取与 L4 蒸馏，
        每段都触发意味着单次用户输入最多跑 4 次冗余的后台 LLM 调用，并向知识
        图谱重复写入多条近似实体。只有最后一段才允许触发。
        """
        session = self.session
        self.state = KernelState.THINK
        # 每段从干净的护栏状态开始（字段清单 = GuardState；跨段要继承的计数
        # 由 apply_seed 统一回填）。
        self._guards = GuardState()
        # 本地小模型不遵守「先建计划」的软提示；由 run() 检测后端后跳过该门。
        _client = self._llm()
        self._is_local_backend = getattr(_client, "_backend", None) in (
            "mlx", "gguf", "onnx")
        # 工具下发模式：简单任务给轻量子集（整段固定，见 schemas() 注释）。
        # 含 URL/域名/点名工具的输入强制全量（见 _NEEDS_FULL_TOOLS_RE）；
        # 续跑段/多步任务用全量；切模式只发生在 run 边界，KV 前缀在同段内稳定。
        # _lite_schemas 是全量的确定性子集，**不随 run 重置**——保持同一对象
        # 是「schema 不每轮重建」契约的一部分（test_tools_schemas_are_cached）。
        self._tool_mode = "lite" if (
            not resume and self._is_simple_input(user_input)
            and not _NEEDS_FULL_TOOLS_RE.search(user_input or "")) else "full"
        # 续跑段（Agent 自动续跑）跳过「规划前置门」：续跑由系统提示驱动，
        # 其 user_input 含「步骤 / 继续执行」等多步信号，不应被当成用户发起的
        # 多步任务而强制先建计划——否则会把续跑段的正常收尾也卡掉。
        self._resume = resume
        # 续跑段：把上一段的失败上下文带进来（见 seed_failures / failure_snapshot）。
        # 不这么做的话，新段 _failed_total=0 → 反思门退回默认 2 次预算，且提醒里
        # **不再有任何错误信息** —— 模型在续跑段完全不知道上一段卡在哪，只能
        # 瞎试或再次停车。这正是「失败后就停住、等人提醒」在多段续跑下的放大器。
        # 哪些计数跨段继承由 GuardState 的 metadata 决定，不再手写键名清单。
        seed = self._seed_failures
        self._seed_failures = None
        if seed:
            self._guards.apply_seed(seed)
        # max_turns 是「本次 run() 的轮次上限」，不是「整个会话的累计轮次」。
        # Session.turn_index 跨 run() 单调递增（它就是历史编号），拿它当循环
        # 上界会让 Agent 在累计 N 轮之后彻底不再调用 LLM。
        self._turns_used = 0
        self.distill_requested = False

        # 用户可能把整段模型复读日志重新贴回来；极端重复的输入会诱导模型
        # 继续复读。仅在唯一行占比很低时折叠，正常代码/日志不受影响。
        collapsed_input = _collapse_degenerate_input(user_input)
        if collapsed_input != user_input:
            self.log(
                "[kernel] 用户输入重复行已折叠: "
                f"{len(user_input)} → {len(collapsed_input)} 字符")
            user_input = collapsed_input

        pending = user_input
        final_text = ""
        exit_reason = self._exit(ExitReason.MAX_TURNS)
        # 原始任务文本：rollback 路径的纠正提示必须自带它（见 _carry_task）。
        task_text = user_input or ""

        def _carry_task(hint: str) -> str:
            return _carry_task_text(task_text, hint)

        def _redirect(hint: str, rec, resp, tool_calls=None,
                      pending: Optional[str] = None,
                      reset_guards: bool = True) -> Optional[str]:
            """把被拦截的一轮**正常提交**（不 rollback），纠正反馈注入下一轮。

            旧实现用 _rollback_turn 摘掉整轮。但本轮 token 已经 eval 进
            llama.cpp / MLX 上下文（_gguf_ids 记的是 prompt + gen_ids）；摘掉后
            下一轮 build_messages 渲染出的历史少了这一轮，prompt 与缓存前缀分叉
            → 每轮全量预填充 6300 token（实测 8~9s × 9 轮）。而且 splice 依赖
            「每个历史 assistant 对应一条真实 gen_ids」，rollback 会让两者数量
            对不齐，进一步退回全量重建。

            改为正常 finish_turn：历史保持追加式，下一轮 prompt 是缓存的严格
            前缀扩展，form①/splice 都能命中；纠正反馈同时作为本轮工具结果与
            下一轮 user 提示，模型既能看到自己刚才做了什么，也知道该改什么。

            ``pending`` 可由调用方直接给出（反思门已精心拼好提示文本）；不传时
            用 `_carry_task(hint)` 保留用户原始任务。① 同一条 hint 连发
            _MAX_SAME_REDIRECTS 次仍无效时返回 None，调用方应放行（不再
            continue）；hint 变化（如「第 n 次提醒」）则重新计数，因此不削减
            反思门的失败感知 / 只规划不执行等合法宽预算。

            ``reset_guards=False`` 供空回复/工具格式错误等重试路径使用：这些
            路径仍要靠 _empty_retry/_tool_parse_retry 计数兜底，不能在提交
            本轮后清零，否则重试会无限循环。
            """
            # 必须用完整 hint：反思门的「这是第 n 次提醒」在文本靠后位置，
            # 截断前缀会把逐轮变化的合法提醒误判成同一句，反而削掉宽预算。
            key = hint or ""
            if key == self._last_redirect_hint:
                self._same_redirect_streak += 1
            else:
                self._last_redirect_hint = key
                self._same_redirect_streak = 1
            if self._same_redirect_streak > _MAX_SAME_REDIRECTS:
                try:
                    self._trace("guard", kind="redirect_exhausted",
                                hint=key[:120],
                                streak=int(self._same_redirect_streak))
                except Exception:
                    pass
                return None
            tcs = list(tool_calls or [])
            results = [
                # blocked=True：这些调用从未执行，content 只是内核纠正提示。
                # _turn_messages 只读 id/name/content（模型仍能看到反馈）；
                # record_turn 据此把落盘 TOOLS 段标注成「内核拦截，未执行」，
                # 不再伪装成真实工具结果污染记忆/归档。
                {"id": tc.id, "name": tc.name, "content": hint, "blocked": True}
                for tc in tcs
            ]
            session.finish_turn(
                rec, resp.content, tcs, results,
                resp.summary or l2_summary(resp.content, [tc.name for tc in tcs]),
                raw_content=resp.raw_content,
            )
            # 重试类路径（空回复/工具格式错误）不能重置重试计数，否则会
            # 无限循环；反思门/成果核验才需要在本轮提交后清零。
            if reset_guards:
                self._reset_retry_guards()
            try:
                self._trace("guard", kind="redirect", hint=key[:120],
                            streak=int(self._same_redirect_streak),
                            tools=len(tcs))
            except Exception:
                pass
            return pending if pending is not None else _carry_task(hint)

        # ---- 寒暄 / 能力类问答：直接文字作答，完全不进 LLM 循环 ----
        # 答案就在系统提示里，不需要推理、不需要工具。但本地小模型在
        # enable_thinking 下会把几百字内心独白塞进 <summary>（且不闭合）、
        # 夹带 <function=…> 工具 XML 残片，或干脆连发 rag_* 空转 6 次才熔断；
        # 用户看到的就是「想了半天，最后什么也没回答」。系统提示的软禁令对
        # 这类模型不可靠（项目已多次验证），因此在内核层短路：一次 on_content
        # 推出干净文字，0 次 LLM 调用、不动 KV 缓存、不污染对话气泡。
        # 网络 API 后端不强模型不受此限，保留其自由作答能力。
        client = self._llm()
        is_local = getattr(client, "_backend", None) in ("mlx", "gguf", "onnx")
        if (is_local and not resume
                and self._is_smalltalk_query(user_input)):
            final_text = self._smalltalk_fallback(user_input)
            self._emit_ui("on_content", final_text)
            # 刻意**不写 session 历史**：这轮没有任何 token 被 eval 进
            # llama.cpp / MLX 上下文，若往 session.turns 追加一轮，下一轮
            # build_messages 会把它渲染进 prompt，而 KV 缓存里没有对应 token，
            # 前缀分叉 → 全量预填充（GGUF 实测 reuse=0）。寒暄/能力问答对
            # 后续任务无信息量，不进历史既保住跨轮 KV 复用，也不污染上下文。
            self.log("[kernel] 寒暄/能力类问答，直接文字作答（跳过 LLM 循环）")
            try:
                self._trace("kernel_exit", reason="smalltalk", turns=0,
                            text_len=len(final_text or ""))
            except Exception:
                pass
            return KernelResult(final_text, ExitReason.DONE, 0, False,
                                no_memory=True)

        while self._turns_used < self.max_turns:
            if self._cancelled():
                self.log("[kernel] 收到取消请求，终止")
                exit_reason = self._exit(ExitReason.CANCELLED)
                break

            # ---- CONSOLIDATE ----
            # 仅预算溢出触发折叠：历史保持「追加式」（不删头部），KV 缓存才能
            # 稳定命中（form ①）。每轮删头部会让 system 之后整体分叉、ArraysCache
            # 不可裁剪 → 每轮全量重建，响应变慢。预算溢出由 force_fold 成块折叠
            # 兜底（稀疏触发，fold 后恢复追加式）。
            if self._needs_consolidate():
                self.state = KernelState.CONSOLIDATE
                self._last_consolidated_turn = session.current_turn
                over = self.budget.raw_over
                reason = "预算告罄" if over else f"每 {self.consolidate_every} 轮"
                # 周期性沉淀也必须真的折叠（旧代码这里传 0，force_fold 变成空操作），
                # 否则 turns 只会增长、extra_digest 永远为空。
                #
                # 折叠量必须匹配原文窗口：consolidate_every 默认 4（每 4 轮
                # 触发一次），旧实现恒折 1 轮 → 净增长 +3 轮/4 轮，turns
                # （每条都带 raw_content / prompt / tool_results，推理模型
                # 单轮几十 KB）无界增长，与「L2+L3 历史 O(1)」的设计直接
                # 矛盾。现在一律压到 raw_turns + 1（原文窗口 + 当前轮）。
                # 折叠**前**：先把即将被丢弃的旧轮沉淀（事实抽取），避免裁剪丢事实。
                try:
                    self.hooks.before_consolidate(session, reason)
                except Exception as e:
                    self.log(f"[kernel] before_consolidate hook error: {e}")
                keep = session.raw_turns + 1
                folded = session.force_fold(max(1, len(session.turns) - keep))
                if folded:
                    # 历史被改写了（旧轮次摘掉、换成摘要行）。不必整体丢弃 KV
                    # 缓存——_stream_mlx 的「中途分叉」复用逻辑(form ③)会在下一
                    # 轮按 token 比对裁到公共前缀(系统提示 + 幸存早期轮次)，只
                    # 重算被折叠的那一小段；整体丢弃反而让折叠后整轮退回全量
                    # 预填充(十几秒)。这里故意不再调用 _invalidate_kv()。
                    # 注意：Qwen3.5 的线性注意力层用 ArraysCache（不可裁剪），
                    # form ③ 的裁剪会失败、退化为全量重建——折叠/回滚后的那一
                    # 轮仍会慢（llm.py 有 info 级日志），属预期而非回归。
                    pass
                self.log(f"[kernel] CONSOLIDATE ({reason}) folded={folded} {session.stats()}")
                try:
                    self._trace("consolidate", reason=reason, folded=int(folded),
                                turns=len(session.turns),
                                digest=len(session.extra_digest))
                except Exception:
                    pass
                try:
                    self.hooks.consolidated(session, reason)
                except Exception as e:
                    self.log(f"[kernel] consolidate hook error: {e}")
                # 只折一轮就回 THINK：`raw` 的账在 build_messages 里刷新，这里
                # 旧实现用 continue 循环折叠——但 _used["raw"] 是上一轮的旧值，
                # 会连折 3×3=9 轮才罢休（其中 6 轮是白折的）。
                # 真的没东西可折了才交上层兜底收缩。
                if over and folded == 0 and self._shrink_guard < 3:
                    self._shrink_guard += 1
                    try:
                        self.hooks.consolidated(session, "fold-exhausted")
                    except Exception:
                        pass
                self.state = self._advance("done")

            # ---- THINK ----
            self.state = KernelState.THINK
            # 规划门：还没干过实际活、且还没有计划时，持续提醒先规划再动手。
            # 一旦开始干实际活（调过非 update_plan 的工具）就停止——一句话任务
            # （「读一下 a.txt」）不会被强制规划。多步任务真正要执行前，ACT 态
            # 的「规划前置门」还会硬拦一次（见下）。
            # 简单输入（一句问候 / 单个小问题）豁免：不要求先建执行计划。
            # 否则「hi」也会被逼着 create 一个『询问用户需求』的一步计划，
            # 而「询问」根本不是可执行的工具动作——模型随即卡在「立即开始第
            # 1 步」上，表现为反复发无意义的工具调用。
            if (session.get_plan() is None and not self._did_work
                    and not self._is_simple_input(user_input)
                    and not self._resume
                    # 工具面里没有 update_plan（子代理 / 精简注册）时不要提醒：
                    # 模型无法合规，只会把轮次烧在「该建计划」的循环里。
                    and self._tool_available("update_plan")):
                # 软提示对本地后端**保留**：它不 rollback、不消耗重定向预算，
                # 不会造成死循环（硬拦仍有 local 豁免兜底）。去掉它的代价是
                # 本地模型几乎从不建计划 → 计划面板空白、open_steps 推进机制
                # 整个失效——用户实测报告「计划不执行」正源于此。
                pending = (pending or "") + _PLAN_GATE_HINT
            user_text = session.anchor_prompt(extra=pending)
            # 每轮易变上下文（工作记忆 / 当天事实 / 匹配技能）从系统提示移到用户
            # 消息：本模型 KV 缓存（ArraysCache）不可裁剪，多轮只认完整前缀匹配，
            # 系统提示每轮漂移会令缓存整体失效。移入用户消息后系统提示恒定，多轮
            # 稳定命中缓存；模型每轮仍可见这些即时上下文（见 agent.volatile_context）。
            vc = self.volatile_context()
            if vc:
                user_text = user_text + "\n\n" + vc
            rec = session.start_turn(user_text)
            # rollback 路径不减计数：重试由各自的 guard 兜底，这里只保证终止性。
            self._turns_used += 1
            messages = session.build_messages(self.system_prompt(), user_text)
            self.schemas()

            try:
                resp = self._ask(messages)
            except Exception as e:
                msg = str(e)
                # 上下文超长是可恢复的：交给上层兜底收缩后重试同一轮。
                # 不重试 = 用户直接看到硬错误（旧实现的被动收缩正是为此存在）。
                if self._is_context_error(msg) and self._shrink_guard < 3:
                    self._shrink_guard += 1
                    self._rollback_turn(session)
                    # 本轮被摘掉 → 缓存末尾对应段从历史消失。同样不必整体丢弃：
                    # 下一轮 form ③ 会按 token 比对裁到新末尾(新 prompt 是旧缓存
                    # 的前缀)，只重算被回滚掉的那一轮。保留缓存优于全量重建。
                    shrunk = False
                    try:
                        shrunk = bool(self.hooks.consolidated(session, "fold-exhausted"))
                    except Exception:
                        pass
                    if shrunk:
                        self.log(f"[kernel] 上下文超长，兜底收缩后重试 ({self._shrink_guard})")
                        # 重置 pending：否则重试循环会在下一轮把规划门提示
                        # **再次**追加到已含提示的 pending 上（最多 3 份相同
                        # 段落重复进 prompt，纯浪费 token）。
                        pending = user_input
                        continue
                    # 没东西可压了 —— 再发一次同样的超长 prompt 没有意义。
                self.log(f"[kernel] LLM error: {e}")
                try:
                    self.hooks.failed(session, str(e))
                except Exception:
                    pass
                exit_reason = self._exit(ExitReason.ERROR)
                break

            if resp is None:                      # 流式期间被取消
                # 这一轮只有 user 没有 assistant，留着会让历史出现两条相邻
                # user 消息；取消即丢弃，回退掉。
                self._rollback_turn(session)
                exit_reason = self._exit(ExitReason.CANCELLED)
                break

            # 单轮 token 预算（config.max_run_tokens，0=不限）：超过后不再派发
            # 工具，直接停车并告知用户。没有这道闸时，坏计划/死循环只能靠
            # max_iterations 兜底，而每轮的 prompt 可能已经很大。
            _run_limit = int(getattr(self.config, "max_run_tokens", 0) or 0)
            if _run_limit > 0 and self._run_tokens >= _run_limit:
                self._rollback_turn(session)
                final_text = (
                    f"（本轮 token 预算 {_run_limit} 已用完，已暂停以避免继续消耗。"
                    "可以回复「继续」让我接着做，或在配置里调高 max_run_tokens。）")
                exit_reason = self._exit(ExitReason.MAX_TURNS)
                self.log(f"[kernel] token 预算用尽: {self._run_tokens}/{_run_limit}")
                break

            # 本地后端的寒暄/能力类问答已在进入循环前短路（不调 LLM、不派发
            # 工具），这里只处理网络 API 后端及未命中判定的输入，沿用原有
            # ask_user 硬门禁 / 问候熔断 / 失败熔断，不再额外 rollback。
            if not resp.has_calls:
                # 知识库内容询问：模型不查工具就凭上下文作答，必须打回一次。
                # volatile_context 同时注入「知识库为空」和 # Today's facts，
                # 小模型会把当天事实当成知识库内容，编造出不存在的资料清单。
                if (not self._did_work and not self._resume
                        and _KB_CONTENT_RE.search(user_input or "")
                        and self._kb_content_nudge < 1):
                    self._kb_content_nudge += 1
                    hint = (
                        "[System] 用户问的是知识库内容，必须调用 "
                        'rag_tools(op="outline") 查看真实结果后再回答；'
                        "知识库为空就如实说空。# Today's facts、工作记忆、"
                        "对话历史只是上下文，不是知识库内容，禁止把它们"
                        "说成知识库内容。")
                    if not self._can_rewind_kv():
                        p = _redirect(hint, rec, resp,
                                      pending=_carry_task(hint),
                                      reset_guards=False)
                        if p is not None:
                            pending = p
                            self.log("[kernel] 知识库内容询问未调工具，追加纠正反馈")
                            continue
                    self._rollback_turn(session)
                    pending = _carry_task(hint)
                    self.log("[kernel] 知识库内容询问未调工具，回滚本轮并要求查库")
                    continue
                # 通用复读防护：模型把「步骤4已完成 / 直接调用 search_tool」
                # 整段复述几十次却一次工具都不调，会先被反思门反复提醒；
                # 这里在进入反思门前直接判定退化输出并回滚，避免复读内容进
                # 历史后自我强化。重试上限用尽后给用户可见的终止说明。
                if self._is_degenerate_no_tool(resp):
                    self._repeat_retry += 1
                    steps = session.plan_open_steps()
                    nxt = ""
                    if steps:
                        s = next((x for x in steps if x.get("status") == "doing"),
                                 steps[0])
                        nxt = f"{s.get('id')}.{s.get('title')}"
                    self.log(
                        f"[kernel] 检测到无工具退化复读（第 {self._repeat_retry} 次），"
                        f"回滚本轮并要求直接调用工具")
                    if self._repeat_retry <= _MAX_REPEAT_RETRY:
                        self._rollback_turn(session)
                        pending = _carry_task(
                            "[ERROR] 你上一条回复在同一段内容上重复了多次，"
                            "已被内核丢弃。禁止复述任务、计划或步骤状态，"
                            "禁止输出「我将调用…」「现在开始…」这类描述。\n"
                            + (f"当前未完成步骤：{nxt}。\n" if nxt else "")
                            + "现在必须调用工具推进该步骤；若缺少必要信息，"
                              "只用一句话说明缺少什么。")
                        continue
                    final_text = (
                        "⚠ 模型连续输出重复内容且没有调用任何工具，"
                        "已中止以避免空转。请重试，或改用支持 "
                        "function calling 的模型。")
                    if steps:
                        todo = "; ".join(
                            f"{x.get('id')}.{x.get('title')}" for x in steps[:8])
                        final_text += f"\n未完成步骤：{todo}"
                    session.finish_turn(
                        rec, final_text, [], [], l2_summary(final_text),
                        raw_content=resp.raw_content)
                    exit_reason = self._exit(ExitReason.DONE)
                    break
                # 反思门：模型想收尾，但计划里还有未完成步骤 —— 不能就这么放它
                # 走。这正是「半路任务跑丢 / 直接就停了」的主因：模型自认为做完
                # 了，实际步骤没走完。提醒有限次，超过后尊重决定但在回复里附上
                # 未完成清单（用户必须知道任务并没完成）。
                open_steps = session.plan_open_steps()
                # 任务尚未起步（既没执行计划、也没干过实际活）时，若模型是在向
                # 用户追问必要信息（目标文件 / 路径 / 范围），必须放行：把提问
                # 当作最终答复收下并结束本轮，用户才回答得了。
                #
                # 旧行为是无差别 rollback + 提醒「禁止问用户是否继续」：模型的
                # 提问被整轮丢弃，用户一个字都看不到，内核又拿同一份上下文重问
                # 一遍——表现为「一遍又一遍提示要用户输入任务，却完全不给输入
                # 机会，然后循环起来」。任务还没开工时强推工具调用只会让它原地
                # 打转，因为缺少的正是用户那句回答。
                #
                # 限定「未起步」是刻意的：一旦计划建好或已经干过活，模型就不能
                # 再用「请问需要我继续吗」当停车借口（那正是反思门要防的行为）。
                if (session.get_plan() is None and not self._did_work
                        and self._looks_like_asking_user(resp.content)):
                    final_text = resp.content
                    session.finish_turn(rec, resp.content, [], [],
                                        l2_summary(resp.content),
                                        raw_content=resp.raw_content)
                    self.log("[kernel] 任务未起步且模型在向用户追问必要信息 → 收下提问，交给用户回答")
                    exit_reason = self._exit(ExitReason.DONE)
                    break
                # 多步任务却连执行计划都没写、也没真正动手就想收尾 —— 这正是
                # 「思考里显示计划 + 声称开始第一个任务，然后就停住、什么也没干」
                # 的失败模式。先拦：必须先把计划写入执行计划并立即发第一步工具。
                if (session.get_plan() is None
                        and (_MULTISTEP_HINT.search(user_input or "")
                             or _MULTISTEP_VERB_RE.search(user_input or ""))
                        and not self._did_work
                        and self._plan_finish_nudge < _FINISH_NUDGE_PLAN_MAX
                        and not self._is_local_backend   # ③ 本地后端免强制建计划
                        and not self._resume
                        and self._tool_available("update_plan")):
                    p = _redirect(_PLAN_FINISH_HINT, rec, resp)
                    if p is not None:                    # ① 预算未耗尽
                        self._plan_finish_nudge += 1
                        pending = p                      # ② 不 rollback
                        self.log("[kernel] 反思门：多步任务未写计划也未动手，追加纠正反馈")
                        continue
                    self.log("[kernel] 反思门同一提醒达上限 → 放行收尾")
                # 预算分三档。「停下来问用户是否继续」在两种情况下尤其不该放行：
                #   1. 发生过失败 → 应依据错误信息自动恢复（最宽）；
                #   2. 计划建好了但本段一次实际工具调用都没有 → 只是把计划念了
                #      一遍就收尾，正是「规划完不执行，必须手动说继续」的成因。
                if self._failed_total:
                    nudge_budget = _FINISH_NUDGE_FAIL_MAX
                elif not self._did_work:
                    nudge_budget = _FINISH_NUDGE_PLAN_MAX
                else:
                    nudge_budget = _FINISH_NUDGE_MAX
                if open_steps and self._finish_nudge < nudge_budget:
                    self._finish_nudge += 1
                    todo = "; ".join(
                        f"{s.get('id')}.{s.get('title')}" for s in open_steps[:5]
                    )
                    # ② 不再 rollback：历史保持追加式，保住跨轮 KV 前缀
                    if self._failed_total and self._last_fail:
                        # 失败感知的提醒：把最近一次失败摆到模型眼前，并要求
                        # 「依据失败信息自动解决」而不是停下来等用户发话。
                        # 关键信息有三块：最近的错误、已经试过且失败的方案、
                        # 以及「第 n 次提醒」——模型必须知道自己在原地打转。
                        fname, ferr = self._last_fail
                        tried = self._tried_approaches()
                        tried_txt = f"\n已试过且失败的方案（不要再走）：{tried}。" if tried else ""
                        pending = (
                            f"[System] 计划中还有 {len(open_steps)} 个未完成步骤：{todo}。"
                            f"此前有工具调用失败（共 {self._failed_total} 次，"
                            f"最近：{fname} → {ferr[:200]}）。{tried_txt}\n"
                            f"这是第 {self._finish_nudge} 次提醒。"
                            "禁止停下来、禁止问用户「是否继续」、禁止只输出文字总结——"
                            "你必须**调用工具**往下推进：\n"
                            "1) 读完整错误，判定属于参数错误 / 路径不存在 / 权限 / "
                            "依赖缺失 / 语法错误 / 网络不可达 中的哪一类；\n"
                            "2) 针对该原因换一种**没试过**的方法（换工具、换参数、"
                            "或用 code_run 写最小诊断脚本先验证假设）；\n"
                            "3) 至少尝试 3 种不同方法都确认不可行，才把该步标记 "
                            "blocked 并在 note 写明原因，然后继续后续步骤。\n"
                            "现在就调用工具。"
                        )
                    elif not self._did_work:
                        # 「只规划不执行」专用提醒：计划建好了，但本段一次实际
                        # 工具调用都没有。此时模型只是把计划复述了一遍——必须
                        # 点名让它执行 Now 那一步，而不是泛泛地说「继续」。
                        now = next(
                            (f"{s.get('id')}.{s.get('title')}" for s in open_steps
                             if s.get("status") == "doing"),
                            f"{open_steps[0].get('id')}.{open_steps[0].get('title')}",
                        )
                        pending = (
                            f"[System] 计划已建立，但你还"
                            + ("**一次工具都没调用**" if not self._resume
                               else "在本段没有调用任何工具")
                            + "——只把计划写出来不算开始执行。"
                            f"这是第 {self._finish_nudge} 次提醒。\n"
                            f"现在立即开始执行当前步骤（Now）：{now}。\n"
                            "要求：下一轮必须包含**工具调用**（读文件 / 执行命令 / "
                            "检索 / 写代码等实际动作），不要只描述你打算做什么，"
                            "不要停下来问用户是否开始或是否继续。"
                        )
                    else:
                        pending = (
                            f"[System] 计划中还有 {len(open_steps)} 个未完成步骤：{todo}。"
                            "请继续执行下一步（调用相应工具）。注意：若某步的工作**实际已经"
                            "完成**只是忘了更新状态，用 update_plan(op=\"patch\", "
                            "step_id=..., status=\"done\", note=\"结论\") 收尾即可，"
                            "不要为响应提醒而重复已完成的工作；若某步确实无法完成，"
                            "把它标为 blocked/skipped 并写明原因。"
                        )
                    # ② 正常提交本轮（不 rollback），历史追加式 → KV 前缀命中。
                    # ① 同一提醒连发到上限 → 放行收尾，不再重定向。
                    p = _redirect(pending, rec, resp, pending=pending)
                    if p is not None:
                        pending = p
                        self.log(f"[kernel] 反思门：还有 {len(open_steps)} 步未完成，追加纠正反馈")
                        continue
                    self.log("[kernel] 反思门同一提醒达上限 → 放行收尾")
                # ---- 成果核验反思门（计划已全部关闭时）----
                # 反思门只拦「还有未完成步骤」；计划全部 done/skipped/blocked 后，
                # 旧实现直接放行收尾 —— 模型常草草把步骤标 done（note 没写结论）、
                # 或给一个不完整/不准确的总结就交卷。这里在放行前以「从业 10 年
                # 领域资深专家」身份注入质量把关：对照原始目标逐项审视，指出问题
                # 与可优化之处，质量不达标就打回完善，最多 _FINAL_REFLECT_MAX 次。
                # 仅在有计划 + 真干过活 + 非简单任务时触发。
                if (not open_steps and session.get_plan() and self._did_work
                        and self._final_reflect < _FINAL_REFLECT_MAX
                        and not self._is_simple_input(user_input)):
                    self._final_reflect += 1
                    goal = str(session.get_plan().get("goal", "") or "").strip()
                    plan_txt = session.render_plan()
                    n = self._final_reflect
                    pending = (
                        "[System] 现在切换为**最终交付质量把关**：请以一位在该领域"
                        f"有 10 年经验的资深专家身份，严格审视即将交付给用户的结果。\n"
                        f"任务目标：{goal}\n"
                        f"当前计划状态：\n{plan_txt}\n"
                        "【第 "
                        f"{n} / {_FINAL_REFLECT_MAX} 次反思把关】\n"
                        "执行计划的步骤虽已标记完成，但「标记完成」不等于「交付合格」。"
                        "请以专家标准逐项审视，明确指出问题与可优化之处：\n"
                        "1) 每个 done 步骤是否真产出了**可用的实质结论**——若 note 为空或"
                        "只是「完成」「OK」这类空话，说明结论没有沉淀，必须补上实质"
                        "结论（数据 / 结果 / 验证方式 / 依据）；\n"
                        "2) 最终答复是否**完整、准确、专业**地回答了用户的原始问题，"
                        "而不是只复述过程、罗列步骤或含糊其辞；\n"
                        "3) 是否存在遗漏的关键信息、未验证的假设、逻辑不严谨之处，"
                        "或可进一步提升质量的优化点。\n"
                        "判定与行动：\n"
                        "- 若发现任何问题或可优化之处（质量不达标）：立即调用工具补做、"
                        "核实、修正，然后重新组织最终答复——不要直接交卷；\n"
                        "- 若已确认达到交付标准：直接输出最终完整答复（本轮之后不再追问）。"
                    )
                    p = _redirect(pending, rec, resp, pending=pending)
                    if p is not None:
                        pending = p
                        self.log(f"[kernel] 成果核验：第 {n} 次专家把关，质量不达标则打回")
                        continue
                    self.log("[kernel] 成果核验同一提醒达上限 → 放行收尾")
                event = self._no_tool_event(resp)
                if event == "retry_summary":
                    # summary-only 专用重试：明确把模型推向工具调用，而不是
                    # 泛泛的「重新生成」（实测泛化提示拉不回这种形态）。
                    hint = (
                        "[ERROR] 你上一条回复只有一个 <summary> 任务复述，"
                        "没有任何正文、也没有调用任何工具——这不是有效的执行。"
                        "请立即：1) 调用完成本任务所需的第一个工具（例如 "
                        "web_scan 抓取页面 / file_tools 读取文件）；2) 等工具"
                        "结果返回后再输出正文。不要只复述计划。")
                    # 缓存不可回退（Qwen3.5 ArraysCache / GGUF hybrid）时，
                    # 回滚会让下一轮 prompt 变成旧缓存的前缀 → 整段重建。
                    # 保留本轮、追加纠正，历史只增不减，KV 严格扩展。
                    if not self._can_rewind_kv():
                        p = _redirect(hint, rec, resp, pending=_carry_task(hint),
                                      reset_guards=False)
                        if p is not None:
                            pending = p
                            self.log("[kernel] 保留 summary-only 本轮以维持 KV 前缀")
                            continue
                    self._rollback_turn(session)
                    pending = _carry_task(hint)
                    continue
                if event == "retry":
                    self._rollback_turn(session)
                    pending = _carry_task(
                        "[ERROR] 上一轮回复为空或流被截断，请重新生成；"
                        "如需操作必须显式调用工具。")
                    continue
                if event == "retry_tool":
                    if self._is_local_backend:
                        hint = (
                            "[ERROR] 检测到你输出了工具调用文本，但它没有被解析成可执行调用。"
                            "请**直接**按下列格式发起一个调用（不要写在思考过程里）：\n"
                            '<tool_call>{"name":"file_tools","arguments":{"op":"read",'
                            '"path":"..."}}</tool_call>\n'
                            "参数中的换行/引号必须正确转义；要写多行文件时，"
                            "先用 code_run 生成内容，不要直接塞进 JSON 字符串。")
                    else:
                        hint = (
                            "[ERROR] 检测到你只在正文/思考里描述了工具调用，"
                            "但没有真正发起 function call。"
                            "请直接使用工具调用（tool_calls）发起，"
                            "不要把调用写成正文文字。")
                    if not self._can_rewind_kv():
                        p = _redirect(hint, rec, resp, pending=_carry_task(hint),
                                      reset_guards=False)
                        if p is not None:
                            pending = p
                            self.log("[kernel] 保留工具格式错误本轮以维持 KV 前缀")
                            continue
                    self._rollback_turn(session)
                    pending = _carry_task(hint)
                    continue
                if event == "done_tool_parse":
                    # 重试额度用尽：给用户一条可见、可行动的说明，不能空着退场。
                    # 模型若还给了正文（可能是不完整但有用的内容），保留它。
                    final_text = (resp.content or "").strip() or (
                        "（检测到工具调用文本，但格式无法解析，已停止重试。"
                        "请检查模型输出格式，或换用支持 function calling 的模型。）")
                    session.finish_turn(rec, final_text, [], [],
                                        l2_summary(final_text),
                                        raw_content=resp.raw_content)
                    exit_reason = self._exit(ExitReason.DONE)
                    break
                if event == "reask":
                    self._reask_guard += 1
                    if self._reask_guard <= 1:
                        hint = (
                            "[System] 检测到你上轮主要内容是大段代码却未调用工具。"
                            "若这些代码需要执行/写入/分析，请显式调用 code_run / "
                            "file_tools；"
                            "若只是展示给用户的示例，请在回复中补充自然语言说明。")
                        # 第一次只是提醒：可回退后端整轮作废重来；不可回退
                        # 后端保留本轮（含代码块）并追加纠正，避免全量 prefill。
                        if not self._can_rewind_kv():
                            p = _redirect(hint, rec, resp,
                                          pending=_carry_task(hint),
                                          reset_guards=False)
                            if p is not None:
                                pending = p
                                self.log("[kernel] 保留未执行代码本轮以维持 KV 前缀")
                                continue
                        self._rollback_turn(session)
                        pending = _carry_task(hint)
                        continue
                    # 第二次不再纠缠：把这轮的正文当作最终答复收下。
                    # 注意必须在 finish_turn 之后再 break —— 回滚会把 rec 从
                    # session 摘掉，之后再 finish 写的是游离对象，等于丢轮。
                    final_text = resp.content
                    session.finish_turn(rec, resp.content, [], [],
                                        l2_summary(resp.content),
                                        raw_content=resp.raw_content)
                    exit_reason = self._exit(ExitReason.DONE)
                    break
                final_text = resp.content
                if not (final_text or "").strip() and (resp.reasoning or "").strip():
                    # 模型只产出思考、未产出独立最终答复（漏闭合 </think:6124c78e> / 答案
                    # 写进思考块）：用一次「关思考」的辅助生成把思考转写成真正的
                    # 最终答复，避免空回复或把内心独白当答案。失败退回原始思考。
                    self.log("[kernel] 模型未产出独立正文，触发关思考兜底作答")
                    final_text = self._recover_answer_from_reasoning(resp.reasoning, session)
                session.finish_turn(rec, final_text, [], [],
                                    l2_summary(final_text),
                                    raw_content=resp.raw_content)
                exit_reason = self._exit(ExitReason.DONE)
                break

            # ---- ACT ----
            self.state = self._advance("has_calls")
            tool_calls = resp.tool_calls
            # 真正发起工具调用 → 复读防护清零，避免上一轮的垃圾正文影响后续。
            self._repeat_retry = 0
            self._last_no_tool_norm = ""
            self._same_no_tool_streak = 0

            # ---- 规划前置门：先于执行 ----
            # 多步任务必须先 update_plan(create) 写入执行计划，再逐步执行；否则
            # 后续没有 plan 可跟踪（anchor_prompt 不回注、UI 面板空、反思门对
            # open_steps 无效）。软提示（规划门）之外这里硬拦一次：从未建过计划、
            # 也还没干过实际活，却要发出非 update_plan 的实际工具调用 → 回退该轮
            # 并强制先规划。本批若已含 update_plan 调用则放行（让 dispatch 先建计划）。
            # 首轮 + 简短无多步信号的指令视为简单任务，放行（读文件/问答这类
            # 一句话任务不该被卡住）。
            has_actual = any(tc.name != "update_plan" for tc in tool_calls)
            has_plan_op = any(tc.name == "update_plan" for tc in tool_calls)
            if (session.get_plan() is None
                    and not self._did_work
                    and has_actual and not has_plan_op
                    and not self._is_local_backend   # ③ 本地后端免强制建计划
                    and not self._resume
                    and self._tool_available("update_plan")):
                simple = (self._turns_used <= 1
                          and len(user_input or "") <= 60
                          and not _MULTISTEP_HINT.search(user_input or "")
                          and not _MULTISTEP_VERB_RE.search(user_input or ""))
                if not simple:
                    hint = (
                        "[System] 你准备执行实际工具，但还没有执行计划（Session 中 plan 为空）。"
                        "请先用 update_plan(op='create', goal='一句话目标', steps=[...]) 把目标与 "
                        "2~7 个可验证步骤规划好；创建后工具结果会指示『立即开始第一步』，"
                        "不要停下来问用户是否开始。计划每轮回注，是后续多步任务跟踪的依据，"
                        "必须先于执行写入。"
                    )
                    # ② 不 rollback：把本轮（含未执行的工具调用）正常落地，
                    # 纠正反馈同时作为 tool 结果与下一轮提示。历史追加式 →
                    # KV 前缀不再每轮分叉。① 同一提醒达上限则放行，不再拦。
                    p = _redirect(hint, rec, resp, tool_calls=tool_calls)
                    if p is not None:
                        pending = p
                        self.log("[kernel] 规划前置门：追加纠正反馈，要求先 update_plan(create)")
                        continue
                    self.log("[kernel] 规划前置门同一提醒达上限 → 放行执行")
                    # 上限耗尽：本轮仍由下方 dispatch 正常派发，无需 rollback

            # ---- 寒暄硬门禁：问候输入下拦截 ask_user 弹框 ----
            # 问候不需要任何信息；弹框追问「要做什么任务」是纯打扰（用户还得
            # 在弹出框里填空）。命中就把 ask_user 从实际派发中剔除、以纠正反馈
            # 占位（问候无文字答复时，下方问候熔断会直接文字收尾）。用严格判定
            # _is_greeting，「读文件」等短任务不受影响。
            blocked_asks: Dict[str, Any] = {}
            exec_calls = tool_calls
            if self._is_greeting(user_input) and any(
                    tc.name == "ask_user" for tc in tool_calls):
                self.log("[kernel] 问候场景拦截 ask_user 弹框（直接文字回应即可）")
                blocked_asks = {
                    tc.id: "[System] 寒暄/问候不需要向用户提问，更不该弹框追问"
                           "「要做什么任务」——直接用一两句自然的话回应即可。"
                    for tc in tool_calls if tc.name == "ask_user"
                }
                exec_calls = [tc for tc in tool_calls if tc.name != "ask_user"]

            # ---- rag_tools(op=search) 轮内硬上限（先总后分检索收敛）----
            # 提示词层面的「至多 3 次」对本地小模型不可靠（实测仍会连发无效
            # search），在派发层面强制：超过上限的 search 不执行，以纠正
            # 反馈占位，逼模型基于已有目录/【全书摘要】/已检索内容直接作答。
            _capped: List[ToolCall] = []
            for tc in exec_calls:
                # 同时认新名 rag_tools(op=search) 与旧名 rag_search：后者是
                # 合并前的调用，历史会话/技能 SOP 里仍可能出现，不该绕过上限。
                _is_rag_search = (
                    tc.name == "rag_search" or (
                        tc.name == "rag_tools"
                        and str((tc.args or {}).get("op", ""))
                        .strip().lower() == "search"))
                if _is_rag_search:
                    if self._rag_search_calls >= _RAG_SEARCH_MAX_PER_RUN:
                        blocked_asks[tc.id] = (
                            f"[System] 本轮 rag_tools 检索已达硬上限"
                            f"（{_RAG_SEARCH_MAX_PER_RUN} 次）。停止检索——"
                            "基于已获取的目录/【全书摘要】/已检索内容直接输出"
                            "最终回答；个别细节缺失就如实说明，不要继续检索。")
                        self.log("[kernel] rag_tools 检索达到轮内上限 %d，拦截"
                                 % _RAG_SEARCH_MAX_PER_RUN)
                        continue
                    self._rag_search_calls += 1
                _capped.append(tc)
            exec_calls = _capped
            try:
                _exec_results = (self.dispatcher.dispatch(exec_calls)
                                 if exec_calls else [])
            except Exception as e:
                self.log(f"[kernel] dispatcher error: {e}")
                # 按 tool_calls（而非 exec_calls）补齐：本批若含被门禁拦截的
                # ask_user / 超限 rag_search，旧实现结果数不足会让下面的
                # next() 抛 StopIteration，整个用户轮次直接异常中断。
                _exec_results = [None] * len(tool_calls)
            _exec_iter = iter(_exec_results)
            raw_results = []
            for tc in tool_calls:
                if tc.id in blocked_asks:
                    raw_results.append(blocked_asks[tc.id])
                else:
                    # 结果不足时补 None（_result_ok 明确判为失败），不再抛
                    # StopIteration，也不让 zip 静默截断后面的结果。
                    raw_results.append(next(_exec_iter, None))

            # 失败记账必须在拼装 pending 之前：步骤内失败数要在 update_plan
            # 把它重置之前，被「未充分尝试就 blocked」的守卫读走。
            step_fails_before = self._step_fails
            batch = self._track_failures(tool_calls, raw_results)
            # 建计划本身不算「开工」：只调 update_plan 就收尾 = 只规划不执行。
            if any(tc.name != "update_plan" for tc in tool_calls):
                self._did_work = True

            # ---- 重复调用检测（成功调用也要管）----
            # 失败记账只覆盖「调用失败」，但卡死更常见的形态是**反复调用同一个
            # 成功的工具**：模型不知道怎么推进，就一遍遍写同一个 checkpoint /
            # 用同样的参数重试。每轮都成功 → 反思门的「无工具调用」分支永远不
            # 触发，于是把 max_iterations 全耗在空转上（用户看到的就是一串一模
            # 一样的工具调用）。
            sigs = [self._call_sig(tc) for tc in tool_calls]
            # 同签名**累计**熔断（不要求连续）：实测「交替发 web_scan{url} +
            # web_scan{}（缺参）」会让批签名每轮不同 → 连续检测永不触发，
            # 同一 URL 被抓了 8+ 遍烧穿 max_iterations。同名同参在整个 run
            # 里出现 _SIG_TOTAL_LIMIT 次即判定空转收尾；参数每次都变的
            # code_run 迭代调试不受影响。
            for s in sigs:
                self._sig_counts[s] = self._sig_counts.get(s, 0) + 1
            _hot_sig, _hot_n = max(self._sig_counts.items(), key=lambda kv: kv[1]) \
                if self._sig_counts else ("", 0)
            if _hot_n >= _SIG_TOTAL_LIMIT:
                self.log("[kernel] 同一调用（%s）在本轮已累计 %d 次 → 空转收尾"
                         % (_hot_sig.split("(", 1)[0], _hot_n))
                if not (final_text or "").strip():
                    final_text = (resp.content or "").strip() or (
                        "（同一工具调用已重复多次，已停止本轮以避免空转。"
                        "请基于已获取的信息换一种做法，或换个说法再问一次。）")
                exit_reason = self._exit(ExitReason.DONE)
                break
            if sigs and sigs == self._last_call_sigs:
                self._repeat_streak += 1
            else:
                self._repeat_streak = 0
            self._last_call_sigs = sigs
            repeat_warn: Optional[str] = None
            if self._repeat_streak >= _REPEAT_CALL_WARN:
                self.log(
                    "[kernel] 连续 %d 次相同的工具调用（%s）→ 判定卡住"
                    % (self._repeat_streak + 1, tool_calls[0].name if tool_calls else "?"))
                if self._repeat_streak >= _REPEAT_CALL_LIMIT:
                    # 提醒已经给过，仍在原地打转 → 收尾，别再烧轮次。
                    self.log("[kernel] 重复调用达到上限，结束本轮")
                    # 必须给可见文本：空 final_text 会被 Agent.run 的兜底
                    # 解释成「模型连续多次返回空响应」，用户被误导，且计划
                    # 有 open 步时还会触发无意义续跑。
                    if not (final_text or "").strip():
                        final_text = (resp.content or "").strip() or (
                            "（检测到连续重复的工具调用，已停止本轮以避免空转。"
                            "请换一种做法或换个说法再问一次。）")
                    exit_reason = self._exit(ExitReason.DONE)
                    break
                # 只收集、不直接赋值 pending：pending 会在下面被
                # `pending = "\n".join(parts)` 整体覆盖（_to_outcomes 对每个
                # outcome 恒设 next_prompt="\n"，`if not next_prompts` 分支
                # 永不成立），直接赋值等于提醒被静默丢弃、模型从未被告知。
                repeat_warn = (
                    f"[System] 你已经连续 {self._repeat_streak + 1} 次调用**完全相同**的"
                    f"工具与参数（{tool_calls[0].name}）——这不会让任务前进哪怕一步。"
                    "立刻换一个动作：\n"
                    "1) 若这一步其实做不了/不需要工具，就用 update_plan(patch) 把它"
                    "标为 done（写明结论）或 skipped，然后进入下一步；\n"
                    "2) 若任务本身已经可以回答（例如只是问候/闲聊/缺少信息），"
                    "直接用文字回复用户结束本轮；\n"
                    "3) 若确实需要用户补充信息，用 ask_user 工具提问。\n"
                    "不要再次发出与上一轮相同的调用。"
                )

            outcomes = self._to_outcomes(tool_calls, raw_results)
            tool_results = [
                {"id": tc.id, "name": tc.name, "content": str(o.data or "")}
                for tc, o in zip(tool_calls, outcomes)
            ]
            summary = resp.summary or l2_summary(resp.content, [tc.name for tc in tool_calls])
            session.finish_turn(rec, resp.content, tool_calls, tool_results, summary,
                                raw_content=resp.raw_content)
            # 这一轮被真正提交了（不是被回滚的重试轮）→ 重置空回复/重问守卫。
            # 旧实现让它们跨轮累积：长任务后期一次偶发空回复/只吐代码块，就会被
            # 过早判成 "done" 收尾。
            self._reset_retry_guards()
            # 「必须输出 <summary>」的纪律提醒过去看 resp.summary 是否非空，而
            # l2_summary 对任何非空 content 都保证返回非空（最差也给「（空回复）」）
            # → has_summary 恒为 True，这条 TIPS 是死代码，L2 摘要纪律实际失效。
            # 改成直接问「模型有没有真的按协议写 <summary>」。
            has_summary = has_summary_tag(resp.content)

            # 改进 5/6：记忆层工具由 hooks 分类，内核只按标签强制动作。
            # 必须放在下面两个「提前 break」之前：模型在最后一轮写完 L2/L3
            # 就直接收尾，若把同步放在 parts 段，索引会永远不刷新。
            # 提示词约束对本地小模型不可靠（本项目多次验证），因此「读了 SOP
            # 就要把要点提炼进 key_info」「写完 L2/L3 要同步 L1」都在内核层强制。
            memory_sop_hint = ""
            try:
                kinds = [self.hooks.classify_tool_call(tc) for tc in tool_calls]
                ok = [(k, bool(getattr(r, "success", False)))
                      for k, r in zip(kinds, raw_results)]
                if any(k == "l23_write" and good for k, good in ok):
                    self.hooks.memory_written()
                if any(k == "sop_read" and good for k, good in ok):
                    memory_sop_hint = self.hooks.sop_hint()
            except Exception as e:
                self.log(f"[kernel] memory hooks error: {e}")

            if any(o.should_exit for o in outcomes):
                final_text = (resp.content or "").strip() or "（工具要求中断本轮。）"
                exit_reason = self._exit(ExitReason.INTERRUPT)
                break

            next_prompts = sorted({o.next_prompt for o in outcomes if o.next_prompt})
            if not next_prompts:
                final_text = (resp.content or "").strip() or "（本轮已结束。）"
                exit_reason = self._exit(ExitReason.DONE)
                break

            parts = list(next_prompts)
            if memory_sop_hint:
                parts.append(memory_sop_hint)
            if not has_summary:
                parts.append("[TIPS] 回复正文必须包含 <summary>…</summary>（≤30 字物理快照）。")
            # 失败恢复提示：计划步骤出错时不许停下等用户说「继续」——依据失败
            # 信息自动换方案，并防住原样重试与「未充分尝试就 blocked」。
            parts.extend(self._recovery_hints(tool_calls, raw_results, batch,
                                              step_fails_before))
            # 补建提示：已开始执行但 plan 仍空 → 提醒补建计划（兜底）。
            # 防止「首轮误执行」导致全程无 plan 可跟踪；最多提醒 _PLAN_NUDGE_MAX 次。
            if (self._did_work and session.get_plan() is None
                    and self._plan_nudged < _PLAN_NUDGE_MAX
                    and self._tool_available("update_plan")):
                # 补建提示对本地后端**保留**：模型常先动手后想收尾（实测「抓完
                # 新闻 57 字符直接结束」，计划面板全程空白）。该提示只是往
                # pending 追加一段文字，不拦不 rollback，无死循环风险；硬拦
                # 的 local 豁免仍在，不会回到每轮 rollback 的老路。
                self._plan_nudged += 1
                parts.append(
                    "[System] 你已经开始执行但 Session 中还没有执行计划（plan 为空）——"
                    "后续多步任务将没有进度可跟踪。请立即用 update_plan(op='create', "
                    "goal=..., steps=[...]) 把目标和已完成/待做步骤登记为计划；"
                    "之后每完成一步用 update_plan(op='patch', step_id=..., "
                    "status='done', note='结论') 更新进度。计划每轮回注，是跟踪推进的依据。"
                )
            # 重复调用提醒放在最后拼入（必须在 pending 赋值之前 append）。
            if repeat_warn:
                parts.append(repeat_warn)
            # 失败调用原样重试熔断：与成功调用的 _REPEAT_CALL_LIMIT 对等。
            # 模型对同一无效参数反复重试（如 update_working_checkpoint({}) 缺
            # key_info）只提示不收敛会烧满 max_iterations。连续相同失败签名
            # 达到上限 → 强制结束本轮（避免空转、用户久等）。
            fr = batch.get("fail_repeat_streak", 0)
            ft = batch.get("same_tool_fail_streak", 0)
            if fr >= _FAIL_REPEAT_LIMIT:
                self.log("[kernel] 连续 %d 次相同失败调用，结束本轮（避免空转）"
                         % (fr + 1))
                if not final_text:
                    final_text = (resp.content
                                  or "（工具调用持续失败，已停止当前回合）")
                exit_reason = self._exit(ExitReason.DONE)
                break
            elif ft >= _SAME_TOOL_FAIL_LIMIT:
                # 「同一工具连续失败（不论参数）」熔断：签名每次微变即可绕过
                # 上面的 fr 熔断，此处兜底（中途穿插成功会清零计数）。
                self.log("[kernel] %s 连续 %d 次失败（参数各异），结束本轮"
                         "（避免空转）" % (self._same_tool_fail_name, ft))
                if not final_text:
                    final_text = (resp.content
                                  or "（工具调用持续失败，已停止当前回合）")
                exit_reason = self._exit(ExitReason.DONE)
                break
            elif self._failed_total >= _FAILED_TOTAL_HARD_CAP:
                # 绝对兜底：失败-成功交替抖动时前两类熔断被穿插成功清零，
                # 单 run 失败总数仍持续累积，到此硬上限强制收尾，避免空转。
                self.log("[kernel] 单轮失败累计达 %d 次，结束本轮（避免空转）"
                         % self._failed_total)
                if not final_text:
                    final_text = (resp.content
                                  or "（工具调用持续失败，已停止当前回合）")
                exit_reason = self._exit(ExitReason.DONE)
                break
            elif (self._is_greeting(user_input)
                  and not (resp.content or "").strip()):
                # 严格问候（hi/你好/在吗…）却没有任何文字答复：本地弱模型常无视
                # 「寒暄禁止调工具」的指令，先成功写一次 checkpoint 把失败计数
                # ft 重置为 0，再发 update_working_checkpoint({}) 空参空转。原
                # 阈值要 ft>=2 才触发，被这次「成功→失败」恰好绕过。问候本身不需要
                # 任何工具，与其烧轮等它「自觉」，不如只要严格问候 + 无文字答复就直接
                # 构造一句礼貌文字回复并结束本轮（不论工具成功/失败）。注意用
                # _is_greeting（严格寒暄）而非 _is_simple_input（任何短输入），否则
                # 「读文件」等短任务会被误杀、丧失自我恢复机会。
                self.log("[kernel] 问候无文字答复，直接文字收尾（避免空转）")
                final_text = resp.content or "你好！有什么可以帮你的吗？"
                exit_reason = self._exit(ExitReason.DONE)
                break
            pending = "\n".join(parts)
            self.state = self._advance("continue")
        else:
            exit_reason = self._exit(ExitReason.MAX_TURNS)

        if exit_reason == ExitReason.MAX_TURNS and not final_text:
            final_text = (
                f"（已达到本轮最大轮次上限 {self.max_turns}，任务可能未完成。"
                f"请先总结已完成的进展，再询问用户是否继续。）"
            )
        # 提醒次数用尽后模型仍要收尾：尊重决定，但必须把「其实没做完」告诉用户，
        # 否则又是一个静默的半途而废。
        if exit_reason is ExitReason.DONE and self._finish_nudge:
            left = session.plan_open_steps()
            if left:
                todo = "; ".join(f"{s.get('id')}.{s.get('title')}" for s in left[:8])
                final_text = (final_text or "") + (
                    f"\n\n---\n⚠ 计划中仍有 {len(left)} 个未完成步骤：{todo}"
                    "（内核已多次要求继续执行仍未完成。若某步其实已做完，用 "
                    "update_plan 补标 done；若确实不可行，标 blocked 并写明原因。）"
                )

        # 任务正常完成且计划步骤已全部收尾时，自动清空执行计划（关闭计划面板），
        # 避免「计划 N/N 完成却一直挂在面板上关不掉」。仅在确实存在计划、且无未
        # 完成步骤时才清——中途放弃 / 达上限的未完成计划保持原样，便于续跑或复盘。
        # 必须先于 finished 钩子执行：钩子里的技能学习判定要读计划完成快照
        # （Session.clear_plan 写入）；旧顺序在 emit_finished=True 时永远读不到。
        if (exit_reason == ExitReason.DONE
                and session.get_plan() is not None
                and not session.plan_open_steps()):
            session.clear_plan()
            cb = getattr(self.callbacks, "on_plan_updated", None)
            if callable(cb):
                try:
                    cb(None)
                except Exception:
                    pass

        if emit_finished:
            try:
                self.hooks.finished(session, final_text)
            except Exception as e:
                self.log(f"[kernel] finished hook error: {e}")

        try:
            self._trace("kernel_exit", reason=str(exit_reason),
                        turns=int(self._turns_used),
                        failed_total=int(self._failed_total),
                        failed_streak=int(self._fail_streak),
                        text_len=len(final_text or ""))
        except Exception:
            pass

        return KernelResult(final_text, exit_reason, self._turns_used,
                            self.distill_requested)

    # ------------------------------------------------------------------
    # 转移判定
    # ------------------------------------------------------------------
    def _needs_consolidate(self) -> bool:
        # 仅当原文区真的越过预算才折叠。周期性折叠（每 N 轮）会重写历史 token
        # 序列，破坏多轮 KV 缓存前缀 → 每 N 轮退回全量预填充。预算充裕时保持
        # 历史追加式，KV 缓存稳定命中；预算溢出由 force_fold 成块折叠兜底
        # （两次折叠之间摘要块恒定，缓存可命中）。
        return bool(self.budget.raw_over)

    @staticmethod
    def _rollback_turn(session: Session) -> None:
        """空轮/无效轮不占历史，直接回退。"""
        if session.turns:
            session.turns.pop()
        session.turn_index = max(0, session.turn_index - 1)

    # ------------------------------------------------------------------
    # THINK：一次 LLM 调用
    # ------------------------------------------------------------------
    def _llm(self) -> Any:
        """解析 LLM 客户端（允许运行时被整体替换）。"""
        return self.llm() if callable(self.llm) else self.llm

    def _invalidate_kv(self) -> None:
        """丢弃本地后端的跨轮 KV 缓存（历史被改写时）。

        HTTP 后端没有该接口 → getattr 拿不到就静默跳过，零影响。
        """
        try:
            fn = getattr(self._llm(), "invalidate_kv_cache", None)
            if callable(fn):
                fn()
        except Exception as e:
            self.log(f"[kernel] invalidate_kv failed: {e}")

    def _calibrate_estimator(self, messages: List[Dict[str, Any]],
                             usage: Dict[str, Any]) -> None:
        """用 API 回传的 prompt_tokens 校准 estimate_tokens（见 budget 注释）。

        只在有真实 prompt_tokens 时生效；本地后端不回传该字段，系数保持 1.0。
        """
        actual = 0
        try:
            actual = int(usage.get("prompt_tokens") or 0)
        except (TypeError, ValueError):
            return
        if actual <= 0:
            return
        try:
            est = estimate_tokens_raw(json.dumps(messages, ensure_ascii=False,
                                                 default=str))
            est += estimate_tokens_raw(json.dumps(self.schemas() or [],
                                                  ensure_ascii=False))
            factor = calibrate_tokens(est, actual)
        except Exception as e:  # pragma: no cover - 校准失败不影响主流程
            self.log(f"[kernel] token 校准失败: {e}")
            return
        try:
            self._trace("calibrate", estimated=est, actual=actual, factor=factor)
        except Exception:
            pass

    def _can_rewind_kv(self) -> bool:
        """当前本地缓存能否安全回退一轮（决定回滚 vs append-only 纠正）。"""
        try:
            fn = getattr(self._llm(), "can_rewind_kv", None)
            if callable(fn):
                return bool(fn())
        except Exception as e:
            self.log(f"[kernel] can_rewind_kv failed: {e}")
        return True

    def _ask(self, messages: List[Dict[str, Any]]) -> Optional[LLMResponse]:
        content_buf: List[str] = []
        reasoning_buf: List[str] = []
        calls: List[Dict[str, Any]] = []
        usage: Dict[str, Any] = {}
        # 模型原始输出（双视图历史的第二视图），只在 done 事件里出现一次。
        raw_buf: str = ""
        ttfb: Optional[float] = None
        last_emit: Optional[float] = None
        live_est = 0
        attempt = 0
        t0 = time.time()
        cancelled = False
        seen_done = False

        while True:
            content_buf, reasoning_buf, calls, usage = [], [], [], {}
            # raw_buf 也必须随重试重置：旧实现漏了它。当前不会出错（got_any=False
            # 时不可能收到 done 事件），但属于脆弱点——一旦重试路径提前 break，
            # 上一轮的 raw_content 会污染本轮的双视图历史。
            raw_buf = ""
            ttfb = last_emit = None
            live_est = 0
            got_any = False
            seen_done = False
            stream_truncated = False
            try:
                llm = self._llm()
                # 网络后端在客户端内部做退避重试；退避期间也要响应「终止对话」。
                if hasattr(llm, "cancel_check"):
                    llm.cancel_check = self._cancelled
                stream = llm.chat_stream(
                    messages,
                    tools=self.schemas(),
                    temperature=getattr(self.config, "temperature", 0.7),
                )
                for ev in stream:
                    got_any = True
                    if self._cancelled():
                        cancelled = True
                        break
                    now = time.time()
                    if ttfb is None:
                        ttfb = now
                    t = getattr(ev, "type", "")
                    if t == "content":
                        content_buf.append(ev.content)
                        self._emit_ui("on_content", ev.content)
                        live_est += estimate_tokens(ev.content)
                    elif t == "reasoning":
                        reasoning_buf.append(ev.content)
                        self._emit_ui("on_reasoning", ev.content)
                        live_est += estimate_tokens(ev.content)
                    elif t == "done":
                        seen_done = True
                        stream_truncated = bool(getattr(ev, "truncated", False))
                        calls = getattr(ev, "tool_calls", None) or []
                        usage = getattr(ev, "usage", None) or {}
                        raw_buf = getattr(ev, "raw_content", "") or ""
                        # KV 命中可观测：reuse≈cached 即命中（只付增量），
                        # reuse=0 说明本轮全量预填充——用户报「这句特别慢」时
                        # UI 日志面板直接能看到原因，不用翻 /tmp 诊断文件。
                        kv_reuse = usage.get("kv_reuse")
                        kv_eval = usage.get("kv_eval")
                        if kv_reuse is not None and kv_eval:
                            self.log(f"[perf] KV reuse={kv_reuse} eval={kv_eval}"
                                     + ("（全量预填充）" if not kv_reuse else ""))
                        spec = usage.get("spec_decode")
                        if spec == "active":
                            self.log("[perf] 投机解码: active")
                        continue
                    # 无 EOS 熔断：模型漏 EOS / 退化复读时会一直生成到 max_tokens
                    # （本地 2B 实测单轮 4.7 万字 / 663s）。超阈值即中止流——
                    # 保留已生成内容直接收尾。刻意**不**追加 _TRUNCATION_MARKS
                    # 里的标记（否则 _no_tool_event 会按「流截断」整轮重试，
                    # 复读 × 3 更糟），也不计入空回复重试。
                    if live_est > self._max_single_gen_tokens:
                        self.log(f"[kernel] 单次生成超过 {self._max_single_gen_tokens} "
                                 "token 仍未结束（疑似漏 EOS/退化复读），中止并收尾")
                        try:
                            stream.close()   # 终止底层采样循环
                        except Exception:
                            pass
                        # 本地后端会把 <tool_call> 块从 content 通道抑制掉，且
                        # close() 后 done 事件不会到达——调用解析结果随之丢失。
                        # 取回本轮已生成原文，供下方统一兜底解析，避免「调用
                        # 已经生成却没执行」退化成空回复重试。
                        getter = getattr(self._llm(), "last_partial_text", None)
                        if callable(getter):
                            try:
                                raw_buf = getter() or ""
                            except Exception:
                                pass
                        break
                    if last_emit is None:
                        last_emit = now
                    elif live_est and now - last_emit >= 0.3:
                        gen = max(now - (ttfb or t0), 1e-6)
                        self._emit_ui("on_token_speed",
                                      self._total_tokens + live_est, live_est / gen)
                        last_emit = now
                break
            except Exception as e:
                # 只有「一个 chunk 都没收到」才重试：已吐过内容的流重试会拼接两段输出。
                if got_any or attempt >= _MAX_LLM_RETRIES:
                    raise
                if self._is_context_error(str(e)):
                    raise
                status = getattr(e, "status", None)
                if status is not None:
                    # HTTP 客户端已按状态码分类：4xx（除 429/408 等）重发只会
                    # 再烧一次额度；客户端内部已退避重试过的也不再叠加第二层，
                    # 否则一次 429 会被放大成 (1+3)×(1+2) 次请求。
                    if not getattr(e, "retryable", False) or getattr(e, "retried", 0):
                        raise
                elif re.search(r"HTTP 4\d\d", str(e)):
                    raise
                attempt += 1
                delay = _LLM_RETRY_BASE_DELAY * (2 ** (attempt - 1))
                self.log(f"[kernel] LLM 首字节前失败，{delay:.1f}s 后重试 ({attempt}): {e}")
                if self._cancelled():
                    raise
                # 分段休眠并轮询取消：一次性 time.sleep(delay) 最长 3s 完全不
                # 响应「终止对话」，用户点了取消还要干等。
                _slept = 0.0
                while _slept < delay:
                    if self._cancelled():
                        raise
                    time.sleep(min(0.1, delay - _slept))
                    _slept += 0.1

        if cancelled:
            return None

        reasoning_text = "".join(reasoning_buf)
        if stream_truncated or (not seen_done and ("".join(content_buf) or reasoning_text)):
            # 流被截断（网络断开 / 服务端提前结束）——必须留下可见痕迹。
            self.log("[agent] warning: LLM stream ended without 'done' event（可能截断）")

        if usage:
            try:
                self.callbacks.on_usage(usage)
            except Exception:
                pass
            self._calibrate_estimator(messages, usage)
            details = usage.get("completion_tokens_details") or {}
            api_reasoning = int(details.get("reasoning_tokens") or 0) if isinstance(details, dict) else 0
            est_reasoning = estimate_tokens(reasoning_text)
            api_total = int(usage.get("total_tokens") or 0)
            # API 的 total 可信（含 reasoning）时才直接用；否则补上估算值，
            # 否则推理密集型模型会显示低得离谱的 tok/s。
            if api_reasoning or not reasoning_text:
                self._total_tokens = getattr(self, "_total_tokens", 0) + api_total
            else:
                self._total_tokens = getattr(self, "_total_tokens", 0) + api_total + est_reasoning
            # 单段 run 的预算记账（见 GuardState.run_tokens）
            self._run_tokens += (api_total if (api_reasoning or not reasoning_text)
                                 else api_total + est_reasoning)
        completion = int(usage.get("completion_tokens") or 0)
        gen_elapsed = max(time.time() - (ttfb or t0), 1e-6)
        try:
            self.callbacks.on_token_speed(self._total_tokens,
                                          completion / gen_elapsed if completion else 0.0)
        except Exception:
            pass
        # 单步 LLM 指标：延迟/吞吐/截断是 harness 调优最直接的证据。
        try:
            self._trace(
                "llm_step",
                turn=int(self._turns_used),
                ttft_s=round((ttfb or t0) - t0, 3),
                total_s=round(time.time() - t0, 3),
                prompt_tokens=int(usage.get("prompt_tokens") or 0),
                completion_tokens=completion,
                total_tokens=int(self._total_tokens),
                truncated=bool(stream_truncated or not seen_done),
                tool_calls=len(calls),
            )
        except Exception:
            pass

        # 注意：这里**不能**重置 _empty_retry / _reask_guard。它们由
        # _no_tool_event 在「本轮回复不可用」时递增、在重试额度用尽时判 done；
        # 每次流式成功就清零会让重试永远触不到上限（空回复无限循环）。
        # 正确的重置点是「一轮被真正提交」之后（见 _reset_retry_guards）。

        text = "".join(content_buf)
        parsed = [self._to_tool_call(c) for c in calls]
        named = [tc for tc in parsed if tc.name]
        if len(named) != len(parsed):
            # 流被截断时 native tool_calls 可能只有空名字：静默保留会让
            # dispatcher 报「未知工具」，模型反复重发同一个空调用。
            self.log(f"[kernel] 丢弃 {len(parsed) - len(named)} 个缺少工具名的调用")
        resp = LLMResponse(
            content=text,
            reasoning=reasoning_text,
            tool_calls=self._unique_call_ids(named),
            usage=usage,
            raw_content=raw_buf,
            truncated=stream_truncated,
        )
        if not resp.tool_calls:
            # 后端（GGUF/HTTP 等）可能把调用写在正文/思考里且没解析成功。
            # 内核在这里做一次统一兜底解析：能救回就正常执行，救不回再交给
            # _no_tool_event 走格式纠正——避免「只输出调用但没执行」被当成
            # 普通空回复，连试 3 次后误导用户。
            blob = "\n".join(p for p in (raw_buf, text, reasoning_text) if p)
            if blob.strip() and _TOOL_MARKUP_RE.search(blob):
                try:
                    from ..local.llm import parse_tool_calls
                    names = [(s.get("function") or {}).get("name")
                             for s in (self.schemas() or [])
                             if isinstance(s, dict)]
                    recovered = [self._to_tool_call(c) for c in
                                 parse_tool_calls(blob, [n for n in names if n])]
                    recovered = [tc for tc in recovered if tc.name]
                    if recovered:
                        resp.tool_calls = self._unique_call_ids(recovered)
                        self.log("[kernel] 文本工具调用兜底解析成功："
                                 + ", ".join(tc.name for tc in resp.tool_calls))
                except Exception as e:
                    self.log(f"[kernel] 文本工具调用兜底解析失败: {e}")
        resp.summary = l2_summary(text, [tc.name for tc in resp.tool_calls]) if text else ""
        return resp

    @staticmethod
    def _unique_call_ids(calls: List[ToolCall]) -> List[ToolCall]:
        """批内 id 唯一化：模型偶尔给两条调用发同一个 id，而 blocked_asks
        以 id 为 key，同 id 会共享拦截占位并让结果错位。"""
        seen: set = set()
        n = 0
        for tc in calls:
            while tc.id in seen:
                n += 1
                tc.id = f"{tc.id}_dup{n}"
            seen.add(tc.id)
        return calls

    def _to_tool_call(self, raw: Dict[str, Any]) -> ToolCall:
        fn = (raw.get("function") or {}) if isinstance(raw, dict) else {}
        args_raw = fn.get("arguments", "")
        try:
            args = json.loads(args_raw) if isinstance(args_raw, str) and args_raw else {}
        except (json.JSONDecodeError, ValueError) as e:
            # 解析失败必须报回模型，静默当 {} 会变成莫名的「缺少必填参数」。
            args = {"__parse_error__": f"Invalid JSON in tool arguments: {e}",
                    "__raw__": args_raw}
        if not isinstance(args, dict):
            # 模型偶尔把 arguments 写成 JSON 数组/null/数字；静默当 {} 会让
            # registry 报「缺少必填参数」，模型随后原样重试形成循环。明确
            # 报回原文片段，让它知道该改的是 arguments 形状。
            args = {"__parse_error__": (
                "tool arguments 必须是 JSON 对象；实际为 "
                f"{type(args).__name__}: {str(args)[:200]}")}
        tid = str(raw.get("id") or "")
        if not tid:
            # 部分本地模型不发 id；没有 id 就无法把 tool 结果关联回去。
            # 前缀必须区别于模型常见的 "call_1"，否则同一轮内可能撞 id
            # （两条 tool 消息同 tool_call_id → API 4xx）。
            self._tc_counter = getattr(self, "_tc_counter", 0) + 1
            tid = f"kcall_{self._tc_counter}"
        return ToolCall(
            id=tid,
            name=str(fn.get("name") or ""),
            args=args,
            raw_arguments=args_raw if isinstance(args_raw, str) else "",
        )

    # ------------------------------------------------------------------
    # ACT：工具结果 → StepOutcome（L1 裁剪在这里发生）
    # ------------------------------------------------------------------
    def _to_outcomes(self, tool_calls: List[ToolCall],
                     raw_results: List[Any]) -> List[StepOutcome]:
        n = max(1, len(tool_calls))
        max_chars = self.budget.remaining_for_tool(n, self.max_tool_chars)
        out: List[StepOutcome] = []
        for tc, res in zip(tool_calls, raw_results):
            # ask_user 与普通工具同路径：用户回答作为 tool 结果落进历史，
            # 模型带着答案继续任务。之前把它特判成 INTERRUPT 会让整轮终止、
            # 用户答案被直接丢弃（回答进不了任何后续 LLM 调用）。
            if tc.name == "start_long_term_update":
                # 改进 6 门控：短任务被 REJECTED 时不触发终止边的 L4 蒸馏
                # （"短任务不许碰长期记忆"），否则绕过门控照样写知识图谱。
                if "REJECTED" not in self._result_text(res):
                    self.distill_requested = True
            # L0：先兜住病态长度（工具本身没上限时保护进程内存）；
            # L1：按 RAW 区余额裁剪，并套上不可信数据边界。denoise 只对
            # HTML/搜索类工具开启，file_read/code_run/MCP 原文必须保真。
            captured = l0_capture(self._result_text(res), hard_cap=_L0_HARD_CAP)
            denoise = tc.name in ("web_scan", "web_search", "search_tool")
            out.append(StepOutcome(
                data=l1_trim_result(tc.name, captured, max_chars,
                                    denoise=denoise),
                next_prompt="\n"))
        return out

    @staticmethod
    def _result_text(res: Any) -> str:
        if res is None:
            return "ERROR: 工具未返回结果"
        to_msg = getattr(res, "to_message", None)
        if callable(to_msg):
            try:
                return to_msg()
            except Exception:
                pass
        return str(res)

    # ------------------------------------------------------------------
    # ACT：失败记账与自动恢复提示
    #
    # 计划步骤失败时，内核不允许「自动停下等用户打继续」：失败信息必须转化为
    # 下一轮的恢复指令（换方案 / 先诊断），同时防住两种浪费——原样重试同一个
    # 失败调用、没试几次就把步骤标记 blocked。
    # ------------------------------------------------------------------
    def _advance(self, event: str) -> Any:
        """唯一的状态写入口；未知事件保持当前状态而非写入裸字符串。"""
        nxt = next_state(self.state, event)
        return nxt if isinstance(nxt, KernelState) else self.state

    def _exit(self, reason: ExitReason) -> ExitReason:
        """唯一的退出记账口：所有 `exit_reason = ...` 都走这里。"""
        try:
            self._trace.emit("kernel_exit", reason=str(reason))
        except Exception:
            pass
        return reason

    @staticmethod
    def _result_ok(res: Any) -> Tuple[bool, str]:
        """ToolResult → (是否成功, 错误摘要)。None/异常形态一律算失败。"""
        if res is None:
            return False, "工具未返回结果"
        if getattr(res, "success", True):
            return True, ""
        err = str(getattr(res, "error", "") or "") or "未知错误"
        return False, err[:300]

    @staticmethod
    def _call_sig(tc: ToolCall) -> str:
        """失败调用签名：工具名 + 参数。用于识别「原样重试」。"""
        try:
            args = json.dumps(tc.args, ensure_ascii=False, sort_keys=True)
        except (TypeError, ValueError):
            args = str(tc.args)
        return f"{tc.name}::{args[:500]}"

    def failure_snapshot(self) -> Dict[str, Any]:
        """导出失败上下文，供上层在「自动续跑」的段之间传递。

        段与段之间内核记账会被 run() 重置，失败信息随之中断——续跑段就不知道
        上一段卡在哪。上层把本快照用 ``seed_failures`` 注入下一段即可续上。

        跨段传递的键由 ``GuardState`` 的 ``carried`` 元数据决定：新增一道门禁
        时只需在 dataclass 里标一下，不必再在这里补一行（漏写正是历史上「续跑
        段凭空多出额度」的成因）。
        """
        return self._guards.snapshot()

    def seed_failures(self, snapshot: Optional[Dict[str, Any]]) -> None:
        """把上一段的失败上下文带进下一段 run()（自动续跑用）。

        除 ``_failed_total / _last_fail / _fail_sigs / _fail_streak`` 外，还带上
        各类防死循环 nudge 计数与 ``_did_work``：续跑段因此仍享有失败感知的
        反思门预算、提醒里能引用上一段的真实错误，且不会把「段内最多拦 N 次」
        放大成「每段各拦 N 次」。
        """
        self._seed_failures = dict(snapshot) if snapshot else None

    def _tried_approaches(self, limit: int = 5) -> str:
        """把近期失败过的调用压成「已试过且失败」的清单（提醒里点名排除）。

        模型反复停车的一大原因是它不知道自己已经试过什么，于是把同一个思路
        再讲一遍。把签名里已失败的工具/参数摆出来，它才能挑一个**没试过**的路。
        """
        seen: List[str] = []
        for sig in self._fail_sigs:
            name, _, args = sig.partition("::")
            if not name:
                continue
            short = args[:60].replace("\n", " ")
            item = f"{name}({short})" if short else name
            if item not in seen:
                seen.append(item)
        return "； ".join(seen[-limit:])

    def _track_failures(self, tool_calls: List[ToolCall],
                        raw_results: List[Any]) -> Dict[str, Any]:
        """ACT 态失败记账：连续失败、失败签名、当前步骤的失败次数。

        ``update_plan`` 的失败不计入步骤失败数（它是对计划的登记，不是对步骤
        本身的尝试）；但它**成功**时视为步骤边界，重置计数。返回本批摘要
        （含「原样重试」检测结果），供 ``_recovery_hints`` 使用。
        """
        failed: List[Tuple[ToolCall, str]] = []
        repeats: List[Tuple[str, str]] = []
        plan_mutated = False
        batch_fail_sigs: List[str] = []
        # 上一轮最后记录的失败签名：用于判断「连续相同失败签名」（原样重试）。
        # 必须在循环前取，循环内 self._fail_sigs 会被不断 append / 截断。
        prev_fail_sig = self._fail_sigs[-1] if self._fail_sigs else None
        for tc, res in zip(tool_calls, raw_results):
            ok, err = self._result_ok(res)
            # 用户取消/截止时间属于控制流信号，不是任务失败；不能污染
            # 失败记账、换方案提示和跨段 seed_failures。
            if ok or getattr(res, "cancelled", False) \
                    or getattr(res, "deadline_exceeded", False):
                if tc.name == "update_plan" and ok:
                    plan_mutated = True
                continue
            if tc.name == "update_plan":
                if ok:
                    plan_mutated = True
                continue
            if ok:
                continue
            failed.append((tc, err))
            self._fail_streak += 1
            self._failed_total += 1
            self._last_fail = (tc.name, err)
            self._step_fails += 1
            sig = self._call_sig(tc)
            batch_fail_sigs.append(sig)
            if sig in self._fail_sigs:
                repeats.append((tc.name, err))
            self._fail_sigs.append(sig)
            del self._fail_sigs[:-_MAX_FAIL_SIGS]
        if not failed:
            self._fail_streak = 0
            self._fail_repeat_streak = 0
            self._same_tool_fail_streak = 0
            self._same_tool_fail_name = None
        else:
            # 原「连续相同失败签名」计数（原样重试 → 必须熔断以免烧满
            # max_iterations）：仅签名完全一致的连续重试才累加；换参数/换
            # 工具探索不算，避免误伤自主任务的多方法尝试。
            if prev_fail_sig is not None and all(
                    s == prev_fail_sig for s in batch_fail_sigs):
                self._fail_repeat_streak += 1
            else:
                self._fail_repeat_streak = 1
            # 「同一工具连续失败」计数（不限参数是否相同）：弱模型在问候等
            # 简单场景常死磕同一个工具、只换参数（file_tools({}) →
            # file_tools({...}) 退化），签名每次略变但始终失败。这与
            # 「换工具/换方法探索」不同，应在问候场景尽快收尾。本轮失败若
            # 都来自同一个工具名且与上轮失败工具相同 → 累加；否则清零。
            names = {tc.name for tc, _ in failed}
            if len(names) == 1:
                tname = next(iter(names))
                if self._same_tool_fail_name == tname:
                    self._same_tool_fail_streak += 1
                else:
                    self._same_tool_fail_streak = 1
                    self._same_tool_fail_name = tname
            else:
                self._same_tool_fail_streak = 0
                self._same_tool_fail_name = None
        if plan_mutated:
            self._step_fails = 0
        return {"failed": failed, "repeats": repeats,
                "plan_mutated": plan_mutated,
                "fail_repeat_streak": self._fail_repeat_streak,
                "same_tool_fail_streak": self._same_tool_fail_streak}

    def _recovery_hints(self, tool_calls: List[ToolCall], raw_results: List[Any],
                        batch: Dict[str, Any], step_fails_before: int) -> List[str]:
        """依据本批失败信息生成「自动恢复」提示，拼进下一轮锚点。

        三个层次：
          1. 原样重试 → 禁止重复，必须换方法
          2. 连续失败 ≥2 → 停止同思路，先诊断再换方案
          3. 未充分尝试就把步骤标记 blocked → 恢复 doing 再试
        """
        hints: List[str] = []
        if batch["repeats"]:
            name, err = batch["repeats"][0]
            hints.append(
                f"[System] 检测到与之前完全相同的失败调用：`{name}`"
                f"（错误：{err[:160]}）。原样重试不会改变结果，禁止重复。"
                "请换参数/换工具/换思路；或用 code_run 写诊断脚本定位根因；"
                "确认此路不通后，把对应计划步骤标记 blocked 并继续后续步骤。"
            )
        elif self._fail_streak >= 2:
            name, err = self._last_fail or ("", "")
            tried = self._tried_approaches()
            hints.append(
                f"[System] 已连续失败 {self._fail_streak} 次"
                f"（最近：{name} → {err[:200]}）。"
                f"已试过且失败的方案：{tried or '（无记录）'}。\n"
                "不要停下来问用户是否继续——请依据错误信息自动修复：先读完整错误"
                "定位原因，再换一种**没试过**的方法重试（不同工具/不同参数/先用 "
                "code_run 写最小诊断脚本验证假设）。同一思路只允许试一次。"
            )
        elif batch["failed"]:
            # 首次失败也必须是「换方案」而不是「原样重发 / 停下报告」。
            # 旧实现只在连续失败 ≥2 次时才提示，第一次失败后模型最常见的反应
            # 就是原样重试或把错误念一遍给用户听。
            name, err = batch["failed"][0]
            hints.append(
                f"[System] 工具 `{name}` 调用失败：{err[:200]}。\n"
                "请**先完整读完错误**，判定是参数错误 / 路径不存在 / 权限 / "
                "依赖缺失 / 语法错误 / 网络不可达 中的哪一类，然后换一种方法达成"
                "同一步骤的目标（换工具、换参数，或先用 code_run 写最小诊断脚本"
                "验证假设）。不要原样重发同一个调用，不要停下来向用户报告失败——"
                "失败是给你定位用的信号，不是停车的理由。"
            )
        if self._premature_block(tool_calls, raw_results, step_fails_before):
            hints.append(
                f"[System] 步骤刚被标记 blocked，但本步骤至今只失败了 "
                f"{step_fails_before} 次——尝试不够。请先用 update_plan 把它恢复 "
                "doing，再依据上面的错误信息换**没试过**的方案重试（至少 3 种"
                "不同方法）；只有多种方法都确认不可行后，才标记 blocked 并写明"
                "原因，然后继续后续步骤。不要向用户确认「是否继续」。"
            )
        return hints

    def _premature_block(self, tool_calls: List[ToolCall], raw_results: List[Any],
                         step_fails_before: int) -> bool:
        """本批把某步骤标记为 blocked，且该步骤的失败尝试次数不足。

        命中即消耗一次提醒额度（``_block_nudge``）——守卫只提醒有限次，
        模型坚持放弃时最终尊重它的决定。
        """
        if self._block_nudge >= _BLOCK_NUDGE_MAX:
            return False
        if step_fails_before >= _MIN_ATTEMPTS_BEFORE_BLOCK:
            return False
        for tc, res in zip(tool_calls, raw_results):
            if tc.name != "update_plan":
                continue
            if str(tc.args.get("status", "")).strip().lower() != "blocked":
                continue
            ok, _ = self._result_ok(res)
            if ok:
                self._block_nudge += 1
                return True
        return False

    # ------------------------------------------------------------------
    # 无工具调用时的判定（对齐 GenericAgent 的 do_no_tool）
    # ------------------------------------------------------------------
    @staticmethod
    def _is_simple_input(user_input: str) -> bool:
        """一句话任务判定：短、且不含多步信号。

        与「规划前置门」里的 simple 判定同源（那里还要求首轮）。用于让问候、
        闲聊、单个小问题跳过强制规划——它们本来也不需要执行计划。
        """
        t = (user_input or "").strip()
        if not t:
            return True
        if len(t) > 60:
            return False
        return not (_MULTISTEP_HINT.search(t) or _MULTISTEP_VERB_RE.search(t))

    # 严格问候集合：只认真正的寒暄，与「任何短输入」的 _is_simple_input 区分开。
    # 熔断的「问候快速收尾」只能用它，否则会把「读文件」等短任务也误杀。
    _GREETING_SET = {
        "hi", "hello", "hey", "hiya", "yo", "sup", "howdy",
        "你好", "您好", "您好呀", "嗨", "在吗", "在么", "在不在", "在的",
        "有人吗", "在不在呀",
    }

    @classmethod
    def _smalltalk_fallback(cls, user_input: str) -> str:
        """短路轮的确定性文字答复：问候回一句招呼，能力类回能力概述。"""
        return ("你好！有什么可以帮你的吗？" if cls._is_greeting(user_input)
                else _SELF_QUERY_FALLBACK)

    @classmethod
    def _is_smalltalk_query(cls, user_input: str) -> bool:
        """纯寒暄 / 自我认知类问答：答案在系统提示里，不该调用任何工具。

        用严格判定而非「任何短输入」：误伤「读 a.txt」这类短任务会让它们
        丧失工具能力。含具体任务对象（路径/URL/帮我执行…）或多步信号时
        一律放行。
        """
        t = (user_input or "").strip()
        if not t or len(t) > 60:
            return False
        if cls._is_greeting(t):
            return True
        if _TASK_OBJECT_RE.search(t):
            return False
        if _MULTISTEP_HINT.search(t) or _MULTISTEP_VERB_RE.search(t):
            return False
        return bool(_SELF_QUERY_RE.search(t))

    @staticmethod
    def _is_greeting(user_input: str) -> bool:
        """严格问候判定（区别于 _is_simple_input 的『任何短输入』）。

        只为真正的寒暄打断强制收尾，不误伤「读文件」等短任务——它们失败两次
        也应给模型自我恢复的机会（换路径 / 问用户），不应被一句话回复截胡。
        """
        t = (user_input or "").strip().lower()
        if not t:
            # 空输入不是寒暄：否则会命中 ask_user 硬门禁与「无文字直接收尾」，
            # 把一个空/异常请求误判成问候。
            return False
        t = t.rstrip("。！？!?，,.、；; \t\n")
        return t in KernelLoop._GREETING_SET

    def _looks_like_asking_user(self, content: str) -> bool:
        """回复是否是在向用户追问完成任务所必需的信息。

        判定偏保守（宁可漏判也不要误判）：漏判只是多走一轮提醒，误判会让模型
        学会用「问一句」来逃避执行。两个信号任一命中即可：
          1. 结尾 200 字里有问号；
          2. 结尾命中索取信息的句式（_ASK_USER_RE）。
        """
        c = (content or "").strip()
        if not c:
            return False
        tail = c[-200:]
        if "？" in tail or "?" in tail:
            return True
        return bool(_ASK_USER_RE.search(tail))

    def _recover_answer_from_reasoning(self, reasoning: str, session) -> str:
        """模型只产出思考、未产出独立最终答复时的兜底作答。

        本地推理模型（Qwen3 + enable_thinking）对寒暄 / 自我认知等简单问题常只吐
        思考、不闭合 </think:6124c78e>、也不给独立答复，导致 ``content`` 为空、用户收到空
        回复。这里用一次「关闭思考」的辅助生成（``kv_group="aux"``，不污染主对话
        KV 缓存）把思考过程转写成应当呈现给用户的最终答复正文。任何异常或仍为空都
        退回原始思考——保证绝不对用户返回空回复。
        """
        reasoning = (reasoning or "").strip()
        if not reasoning:
            return ""
        try:
            client = self._llm()
            if client is None:
                return reasoning
            messages = [
                {"role": "system", "content":
                    "你是一个对话助手。下面是一段【内部思考过程】。请忽略其格式与"
                    "任何「根据协议」之类的内部措辞，只输出应当呈现给用户的【最终"
                    "答复】正文，不要包含任何思考过程或元说明。"},
                {"role": "user", "content": reasoning},
            ]
            parts: List[str] = []
            for ev in client.chat_stream(
                messages, enable_thinking=False, kv_group="aux", max_tokens=512
            ):
                if ev.type == "content":
                    parts.append(ev.content)
                elif ev.type == "done":
                    break
            text = "".join(parts).strip()
            if text:
                return text
        except Exception as e:  # 兜底失败也不能把内部思考泄露成最终答复
            self.log(f"[kernel] 关思考兜底作答失败: {e}")
        return ""

    def _is_degenerate_no_tool(self, resp: LLMResponse) -> bool:
        """无工具回复是否在成段复读 / 与上一轮完全相同。

        除了单轮内的句子复读，还记录跨轮「同样的长正文」：模型被反思门提醒后
        可能一字不改地重发同一段计划说明，这种情况同样视为空转。
        """
        text = strip_summary_tags(resp.content or "").strip()
        if not text:
            text = (resp.reasoning or "").strip()
        if _looks_degenerate_text(text):
            return True
        norm = re.sub(r"\s+", "", text)
        if len(norm) >= 80 and norm == self._last_no_tool_norm:
            self._same_no_tool_streak += 1
        else:
            self._same_no_tool_streak = 0
        self._last_no_tool_norm = norm
        return self._same_no_tool_streak >= 2

    def _no_tool_event(self, resp: LLMResponse) -> str:
        if getattr(resp, "truncated", False):
            self._empty_retry += 1
            self.log("[kernel] LLM 流未收到 [DONE]，按截断回复重试 "
                     f"({self._empty_retry}/{_MAX_EMPTY_RETRY})")
            return "retry" if self._empty_retry <= _MAX_EMPTY_RETRY else "done"
        content = (resp.content or "").strip()
        # 工具调用文本存在、但解析器没抽出结构化调用（格式不标准 / 未闭合 /
        # JSON 里有裸换行）。不能按普通空回复处理：给一次明确的格式纠正，
        # 超过上限则返回可见错误，而不是让用户看到「连续 3 次空响应」。
        raw = (resp.raw_content or content or (resp.reasoning or "")).strip()
        if raw and _TOOL_MARKUP_RE.search(raw):
            # 有实质正文（≥120 字）时不重试：正常回答/讲解里出现调用示例，
            # 打断重试反而会丢掉用户要的答案。真正的空转形态是正文为空、
            # 只有一句「我来调用」+ 调用文本。
            prose = strip_summary_tags(content).strip()
            if len(prose) < _TOOL_MARKUP_PROSE_MIN:
                self._tool_parse_retry += 1
                self.log("[kernel] 检测到工具调用文本但未解析成结构化调用 "
                         f"({self._tool_parse_retry}/{_MAX_TOOL_PARSE_RETRY})")
                if self._tool_parse_retry <= _MAX_TOOL_PARSE_RETRY:
                    return "retry_tool"
                return "done_tool_parse"
        if not content and not (resp.reasoning or "").strip():
            self._empty_retry += 1
            return "retry" if self._empty_retry <= _MAX_EMPTY_RETRY else "done"
        # 退化复读（本地小模型偶发）：协议片段在单轮输出里成百上千次重复
        # （如 <summary>×1000）。视为退化输出走空回复重试——通常一次重试即
        # 恢复；连续多次则收尾，避免把整轮烧在这种垃圾上。
        if (content.count("<summary>") >= _DEGENERATE_REPEAT_LIMIT
                or (resp.reasoning or "").count("<summary>")
                >= _DEGENERATE_REPEAT_LIMIT):
            self.log("[kernel] 检测到 <summary> 退化复读，按空回复处理重试")
            self._empty_retry += 1
            return "retry" if self._empty_retry <= _MAX_EMPTY_RETRY else "done"
        tail = content[-120:]
        # summary-only 判定改为「剥掉协议标签后无正文」：旧阈值 len<100 挡不住
        # 复述任务的长 summary（实测 216 字符的任务复述被当合法收尾，工具一次
        # 都不调）。合法输出是 <summary>…</summary> + 正文，剥掉后必有剩余。
        # 单独事件 + 专用重试提示：通用「回复为空」提示拉不回这种形态
        # （实测重试 3 次仍是 summary 复述）。
        body = strip_summary_tags(content).strip()
        if content.endswith("</summary>") and not body:
            self._empty_retry += 1
            if self._empty_retry <= _MAX_EMPTY_RETRY:
                return "retry_summary"
            return "done"
        if any(m in tail for m in _TRUNCATION_MARKS):
            self._empty_retry += 1
            return "retry" if self._empty_retry <= _MAX_EMPTY_RETRY else "done"
        if self._looks_like_unexecuted_code(content):
            return "reask"
        return "done"

    @staticmethod
    def _looks_like_unexecuted_code(content: str) -> bool:
        """恰好一个大代码块 + 结尾 + 正文几乎没有自然语言 → 疑似该执行却没执行。"""
        blocks = _CODE_BLOCK_RE.findall(content)
        if len(blocks) != 1:
            return False
        m = _CODE_BLOCK_RE.search(content)
        if not m or m.end() < len(content) - 2:
            return False
        residual = content.replace(m.group(0), "")
        residual = _TAG_STRIP_RE.sub("", residual)
        return len(re.sub(r"\s+", "", residual)) <= 30

    # ------------------------------------------------------------------
    def _cancelled(self) -> bool:
        try:
            return bool(self.callbacks.is_cancelled())
        except Exception:
            return False

    @staticmethod
    def _is_context_error(err: str) -> bool:
        e = (err or "").lower()
        return any(k in e for k in (
            "context_length", "context length", "context window",
            "maximum context", "prompt is too long", "prompt too long",
            "too many tokens", "token limit",
        ))
