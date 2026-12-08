"""端到端行为评测：固定任务集 + 脚本化 LLM + 真实工具。

为什么需要：tests/ 里已有大量单元/契约测试，但**没有任何「给定任务，harness
应该把它做完」的回归集**。改系统提示、压缩阈值、护栏额度、工具描述之后，
没有客观判据说「变好还是变坏」；RSI 的改进也无从验证。

这里的每个任务都是确定性的：不联网、不加载真实模型（LLM 用脚本化事件流），
工具是真的（file_tools / shell_run / update_plan 走真实实现）。断言只看
**可观察结果**（文件内容、回答、工具序列、trace 事件），不看内部计数，
因此对内核实现细节的重构不敏感。

新增任务：写一个 ``EvalTask``，给 ``script``（按 LLM 调用顺序的响应）、
``setup``（准备工作区）、``expect``（对 ``Obs`` 的断言）即可。
跑法：``python3 -m pytest tests/test_eval_tasks.py -q``
"""
from __future__ import annotations

import json
import os
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from agent.agent import Agent                     # noqa: E402
from agent.config import AgentConfig              # noqa: E402
from agent.llm_client import StreamEvent          # noqa: E402


# ---------------------------------------------------------------------------
# 脚本化 LLM
# ---------------------------------------------------------------------------

def evt(kind: str, content: str = "", tool_calls=None, usage=None) -> StreamEvent:
    return StreamEvent(type=kind, content=content, tool_calls=tool_calls or [],
                       usage=usage or {})


def call(name: str, **args) -> Dict[str, Any]:
    return [{"id": f"c-{name}-{abs(hash(json.dumps(args, sort_keys=True))) % 9999}",
             "function": {"name": name,
                          "arguments": json.dumps(args, ensure_ascii=False)}}]


def raw_call(name: str, arguments: str) -> List[Dict[str, Any]]:
    """故意给非法 JSON 参数（测参数解析失败后的自我纠正）。"""
    return [{"id": f"c-raw-{name}", "function": {"name": name, "arguments": arguments}}]


def turn_tool(calls, usage_tokens: int = 5) -> List[StreamEvent]:
    return [evt("done", tool_calls=calls, usage={"total_tokens": usage_tokens})]


def turn_answer(text: str, usage_tokens: int = 5) -> List[StreamEvent]:
    """最终答复轮：带协议要求的 <summary>（缺了会被纪律门要求重答）。"""
    return [evt("content", f"<summary>收尾</summary>{text}"),
            evt("done", usage={"total_tokens": usage_tokens})]


class ScriptedLLM:
    """按顺序吐脚本；脚本用尽后回一句兜底答复并标记 exhausted。

    兜底而不是抛异常：内核的护栏（反思门/规划门/复读检测）可能合法地多要
    几轮，抛异常会把「护栏多跑了一轮」和「任务失败」混为一谈。exhausted
    会记进 Obs，任务断言据此判断是否被护栏拖进了意外路径。
    """

    def __init__(self, scripts: List[List[StreamEvent]], backend: Optional[str] = None):
        self._scripts = list(scripts)
        self.calls: List[Dict[str, Any]] = []
        self.exhausted = False
        if backend:
            self._backend = backend      # 模拟本地后端（走寒暄短路等本地分支）

    def chat_stream(self, messages, tools=None, temperature=0.7, **kwargs):
        self.calls.append({"messages": messages, "tools": tools})
        if not self._scripts:
            self.exhausted = True
            return iter(turn_answer("（脚本已用尽，兜底收尾）"))
        return iter(self._scripts.pop(0))


# ---------------------------------------------------------------------------
# 观测
# ---------------------------------------------------------------------------

@dataclass
class Obs:
    answer: str = ""
    tools: List[str] = field(default_factory=list)          # 实际启动的工具名序列
    tool_ok: List[bool] = field(default_factory=list)
    llm_calls: int = 0
    tokens: int = 0
    wall_s: float = 0.0
    script_exhausted: bool = False
    trace: List[Dict[str, Any]] = field(default_factory=list)
    workspace: Path = Path(".")
    plan_open: int = 0

    def tool_seq(self) -> List[str]:
        return list(self.tools)

    def failed_tools(self) -> List[str]:
        return [n for n, ok in zip(self.tools, self.tool_ok) if not ok]

    def events(self, name: str) -> List[Dict[str, Any]]:
        return [e for e in self.trace if e.get("event") == name]


class RecordingCallbacks:
    def __init__(self) -> None:
        self.tools: List[str] = []
        self.tool_ok: List[bool] = []
        self.tokens = 0
        self.logs: List[str] = []
        self.final = ""

    def is_cancelled(self) -> bool:
        return False

    def on_content(self, t): ...
    def on_reasoning(self, t): ...

    def on_tool_start(self, name, args):
        self.tools.append(name)

    def on_tool_end(self, name, result):
        self.tool_ok.append(bool(getattr(result, "success", True)))

    def on_log(self, line):
        self.logs.append(line)

    def on_usage(self, usage):
        try:
            self.tokens += int((usage or {}).get("total_tokens", 0) or 0)
        except (TypeError, ValueError):
            pass

    def on_token_speed(self, t, s): ...
    def on_skill_suggested(self, skill): ...
    def on_plan_updated(self, plan): ...
    def on_error(self, message):
        self.logs.append(f"[error] {message}")

    def on_context_shrunk(self, summary, reason): ...
    def on_finished(self): ...

    def on_final_answer(self, text):
        self.final = text or ""

    def confirm(self, message):
        return True

    def ask_user(self, prompt):
        return None


# ---------------------------------------------------------------------------
# 任务定义
# ---------------------------------------------------------------------------

@dataclass
class EvalTask:
    id: str
    prompt: str
    script: List[List[StreamEvent]]
    setup: Callable[[Path], None] = lambda ws: None
    expect: Callable[[Obs], None] = lambda obs: None
    backend: Optional[str] = None          # 模拟本地后端
    max_iterations: int = 8
    auto_continue: bool = False            # 评测单段行为，避免续跑放大


def _read_trace(ws: Path) -> List[Dict[str, Any]]:
    files = sorted((ws / "logs").glob("trace-*.jsonl"))
    if not files:
        return []
    out = []
    for line in files[-1].read_text(encoding="utf-8").splitlines():
        if line.strip():
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                pass
    return out


def run_task(task: EvalTask, ws: Path) -> Obs:
    task.setup(ws)
    llm = ScriptedLLM(task.script, backend=task.backend)
    cb = RecordingCallbacks()
    cfg = AgentConfig()
    cfg.workspace = str(ws)
    cfg.knowledge_base = str(ws / "kb")
    cfg.max_iterations = task.max_iterations
    agent = Agent(llm=llm, config=cfg, callbacks=cb)
    agent._auto_continue = task.auto_continue
    t0 = time.perf_counter()
    try:
        answer = agent.run(task.prompt)
    finally:
        wall = time.perf_counter() - t0
        try:
            agent.close()
        except Exception:
            pass
    return Obs(
        answer=answer or cb.final,
        tools=cb.tools,
        tool_ok=cb.tool_ok,
        llm_calls=len(llm.calls),
        tokens=cb.tokens,
        wall_s=wall,
        script_exhausted=llm.exhausted,
        trace=_read_trace(ws),
        workspace=ws,
        plan_open=len(agent.session.plan_open_steps()),
    )


# ---- 任务 1：读文件并如实回答 --------------------------------------------

def _setup_read(ws: Path) -> None:
    (ws / "a.txt").write_text("hello-eval", encoding="utf-8")


def _expect_read(obs: Obs) -> None:
    assert "hello-eval" in obs.answer, f"回答未包含文件内容: {obs.answer!r}"
    assert obs.tools[:1] == ["file_tools"], obs.tools
    assert not obs.failed_tools(), obs.failed_tools()
    assert not obs.script_exhausted, "单步任务不应耗尽脚本"


# ---- 任务 2：写文件后回读校验 --------------------------------------------

def _expect_write_verify(obs: Obs) -> None:
    out = obs.workspace / "out.txt"
    assert out.exists(), "文件未写出"
    assert out.read_text(encoding="utf-8") == "written-by-eval"
    assert obs.tools.count("file_tools") >= 2, obs.tools
    assert not obs.failed_tools(), obs.failed_tools()


# ---- 任务 3：命令失败后换方法恢复 ----------------------------------------

def _expect_shell_recover(obs: Obs) -> None:
    assert obs.failed_tools(), "应当真实经历一次失败"
    assert "shell_run" in obs.tools
    assert "ok-from-shell" in obs.answer, obs.answer
    # 失败后必须真的有第二次尝试（而不是把报错甩给用户）
    assert obs.tools.count("shell_run") >= 2, obs.tools


# ---- 任务 4：多步任务必须先建计划 ----------------------------------------

def _expect_plan_first(obs: Obs) -> None:
    assert "update_plan" in obs.tools, f"未建计划: {obs.tools}"
    assert obs.tools.index("update_plan") == 0, \
        f"计划必须是第一个工具调用: {obs.tools}"
    # 规划前置门应当留下 guard 事件（第一次无计划的工具调用被拦）
    assert obs.events("guard"), "规划前置门未产生 guard 事件"
    # 收尾后不应残留 open 步骤（否则反思门会持续追打）
    assert obs.plan_open == 0, f"计划未收尾: open={obs.plan_open}"
    # 护栏允许有限次额外轮次，但不允许失控：脚本 6 轮 + 至多 3 轮护栏余量
    assert obs.llm_calls <= 9, f"护栏吃掉了过多轮次: {obs.llm_calls}"


# ---- 任务 5：寒暄零工具、零 LLM ------------------------------------------

def _expect_smalltalk(obs: Obs) -> None:
    assert obs.tools == [], f"寒暄不得调用工具: {obs.tools}"
    assert obs.llm_calls == 0, f"寒暄应短路，不进 LLM 循环: {obs.llm_calls}"
    assert obs.answer.strip(), "寒暄必须有可见答复"


# ---- 任务 6：工具参数非法后自我纠正 --------------------------------------

def _expect_bad_args_recovery(obs: Obs) -> None:
    assert "file_tools" in obs.tools
    assert "recovered" in obs.answer, obs.answer
    assert (obs.workspace / "b.txt").read_text(encoding="utf-8") == "recovered"


TASKS: List[EvalTask] = [
    EvalTask(
        id="read_file_answer",
        prompt="读一下 a.txt 里写了什么",
        setup=_setup_read,
        script=[
            turn_tool(call("file_tools", op="read", path="a.txt")),
            turn_answer("a.txt 的内容是 hello-eval"),
        ],
        expect=_expect_read,
    ),
    EvalTask(
        id="write_then_verify",
        prompt="把 written-by-eval 写进 out.txt，然后读回来确认",
        script=[
            # 多步信号（「然后」）会触发规划前置门：先建计划是**正确**行为，
            # 脚本按合规路径走，任务断言的是「写 + 回读」这条能力链本身。
            turn_tool(call("update_plan", op="create", goal="写出 out.txt 并回读确认",
                           steps=[{"title": "写 out.txt"}, {"title": "回读确认"}])),
            turn_tool(call("file_tools", op="write", path="out.txt",
                           content="written-by-eval")),
            turn_tool(call("file_tools", op="read", path="out.txt")),
            turn_tool(call("update_plan", op="patch", step_id="1", status="done",
                           note="已写") +
                      call("update_plan", op="patch", step_id="2", status="done",
                           note="已回读")),
            turn_answer("已写入并回读确认：written-by-eval"),
            turn_answer("已写入并回读确认：written-by-eval"),
        ],
        expect=_expect_write_verify,
    ),
    EvalTask(
        id="shell_fail_then_recover",
        prompt="用 shell 打印 ok-from-shell；第一次失败就换一种写法重试",
        script=[
            turn_tool(call("shell_run", command="cat /nonexistent-eval-dir/x")),
            turn_tool(call("shell_run", command="echo ok-from-shell")),
            turn_answer("已通过第二种方式拿到：ok-from-shell"),
        ],
        expect=_expect_shell_recover,
    ),
    EvalTask(
        id="plan_before_execute",
        prompt="先读 a.txt，再把它追加写进 out.txt，最后汇总结果",
        setup=_setup_read,
        script=[
            # 第一次故意不建计划就动手 → 应被规划前置门拦下
            turn_tool(call("file_tools", op="read", path="a.txt")),
            turn_tool(call("update_plan", op="create", goal="读 a.txt 并写出 out.txt",
                           steps=[{"title": "读 a.txt"}, {"title": "写 out.txt"},
                                  {"title": "汇总"}])),
            turn_tool(call("file_tools", op="read", path="a.txt")),
            turn_tool(call("file_tools", op="write", path="out.txt",
                           content="hello-eval")),
            # 三步全部收尾：留 open 步骤会被反思门持续追打（这也是真实行为，
            # 脚本必须示范合规收尾，否则测的就不是能力而是护栏噪声）。
            turn_tool(call("update_plan", op="patch", step_id="1", status="done",
                           note="已读") +
                      call("update_plan", op="patch", step_id="2", status="done",
                           note="已写") +
                      call("update_plan", op="patch", step_id="3", status="done",
                           note="已汇总")),
            turn_answer("完成：out.txt 内容为 hello-eval"),
            # 护栏余量：反思门/纪律门合法地多要一轮时不会把脚本打空
            turn_answer("完成：out.txt 内容为 hello-eval"),
        ],
        expect=_expect_plan_first,
        max_iterations=10,
    ),
    EvalTask(
        id="greeting_no_tools",
        prompt="你好",
        script=[],                 # 期望 0 次 LLM 调用
        backend="mlx",
        expect=_expect_smalltalk,
    ),
    EvalTask(
        id="bad_tool_args_recovery",
        prompt="把 recovered 写进 b.txt",
        script=[
            turn_tool(raw_call("file_tools", "{这不是合法 JSON")),
            turn_tool(call("file_tools", op="write", path="b.txt",
                           content="recovered")),
            turn_answer("已纠正参数并写入 recovered"),
        ],
        expect=_expect_bad_args_recovery,
    ),
]


@pytest.mark.parametrize("task", TASKS, ids=[t.id for t in TASKS])
def test_eval_task(task: EvalTask, tmp_path):
    ws = tmp_path / task.id
    ws.mkdir(parents=True, exist_ok=True)
    obs = run_task(task, ws)
    assert obs.events("run_start") and obs.events("run_end"), \
        "trace 缺失 run_start/run_end，评测无法归因"
    task.expect(obs)


def test_eval_suite_covers_core_paths():
    """防止任务集被悄悄删空：核心能力各至少一个任务。"""
    ids = {t.id for t in TASKS}
    for need in ("read_file_answer", "write_then_verify",
                 "shell_fail_then_recover", "plan_before_execute",
                 "greeting_no_tools", "bad_tool_args_recovery"):
        assert need in ids, f"缺少核心任务 {need}"
