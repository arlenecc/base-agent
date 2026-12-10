"""RSI（递归自我改进）子系统测试。

覆盖 P0-P4 的核心契约：
    P0  可编辑面读写/校验、harness 加载合并、回放克隆
    P1  对比式改进步（k=1）全链路（假执行器/假编辑器）
    P2  并行/顺序递归 + 匿名选择
    P3  rules.json 规则引擎 + output_processor 集成 + delegate 工具
    P4  improve/<stage>.md 阶段提示覆盖
    驾驭级  反思入库的 cue/lesson/evidence 硬门槛
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from agent.rsi import surface
from agent.rsi.editor import run_stage
from agent.rsi.library import Library, has_experience
from agent.rsi.ledger import DailyBudget
from agent.rsi.prompts import load_improve_overrides, propose, with_override
from agent.rsi.replay import ReplayRunner, contrast
from agent.rsi.reflection import reflect
from agent.rsi.rsi_manager import RSIManager
from agent.rsi.runner import run_task_level
from agent.rsi.selection import assign_ids, select_final
from agent.rsi.surface import SurfaceError


# ---------------------------------------------------------------------------
# 假执行器 / 假编辑器
# ---------------------------------------------------------------------------

def make_fake_executor(answers=None, artifacts=None):
    """回放执行器：按 workspace 内容决定回答，记录轨迹。"""
    answers = answers or {}

    def _executor(workspace: str, task_text: str) -> dict:
        ws = Path(workspace)
        guard = ""
        gp = ws / "harness" / "guardrails.md"
        if gp.is_file():
            guard = gp.read_text(encoding="utf-8")
        answer = answers.get(task_text, f"done: {task_text[:20]}")
        if "FAIL" in task_text and not guard:
            answer = ""
        return {
            "ok": True,
            "delivered": bool(answer.strip()),
            "answer": answer,
            "artifacts": ["out.txt"],
            "trajectory": "[call] file_tools op=write\n[call] shell_run ls",
            "tokens": 10,
            "wall_s": 0.01,
            "error": "" if answer else "no answer (missing guardrails)",
        }

    return _executor


def make_fake_editor(writes: dict, notes: str = "<notes>edit</notes>"):
    """编辑器：往 harness 目录写指定文件，返回 notes。"""

    def _editor(workspace: str, mission: str) -> str:
        for rel, content in writes.items():
            p = Path(workspace) / "harness" / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(content, encoding="utf-8")
        return notes

    return _editor


@pytest.fixture()
def ws(tmp_path):
    surface.ensure_harness_dir(str(tmp_path))
    return tmp_path


def _workdir(tmp_path):
    """回放工作目录：必须在工作区**之外**（copytree 自包含防护）。"""
    d = tmp_path.parent / (tmp_path.name + "-rsiwork")
    d.mkdir(parents=True, exist_ok=True)
    return d


# ---------------------------------------------------------------------------
# P0：可编辑面
# ---------------------------------------------------------------------------

def test_ensure_harness_dir_creates_layout(ws):
    for name in ("systemprompt.md", "guardrails.md", "tool_guidance.md",
                 "README.md"):
        assert (ws / "harness" / name).is_file()
    assert (ws / "harness" / "skills").is_dir()
    assert (ws / "harness" / "improve").is_dir()


def test_rsi_recording_callbacks_propagate_cancel_and_deadline():
    """回放/编辑会话必须能看到用户取消与截止时间，不能恒 False。"""
    import time as _time

    from agent.rsi.agent_adapter import _RecordingCallbacks

    assert _RecordingCallbacks(cancel_checker=lambda: True).is_cancelled()
    assert _RecordingCallbacks(deadline=_time.monotonic() - 1).is_cancelled()
    assert not _RecordingCallbacks().is_cancelled()


def test_replay_config_disables_recursive_rsi_and_background_hooks():
    """回放派生的配置必须只跑任务本身，不能在克隆里递归触发 RSI。"""
    from types import SimpleNamespace

    from agent.rsi.agent_adapter import _replay_config

    cfg = SimpleNamespace(
        rsi_mode="auto", trace_enabled=True, memory_system_enabled=True,
        memory_fact_extract_enabled=True,
        memory_turn_fact_extract_enabled=True, rag_auto_ingest=True)
    out = _replay_config(cfg)
    assert out is cfg
    assert out.rsi_mode == "off"
    assert out.trace_enabled is False
    assert out.memory_system_enabled is False
    assert out.memory_fact_extract_enabled is False
    assert out.memory_turn_fact_extract_enabled is False
    assert out.rag_auto_ingest is False


def test_replay_materialises_candidate_skills_into_runtime_dir(ws):
    """候选 skill 必须进入 clone/skills，否则回放永远验证不到技能改动。"""
    surface.write_tree(ws / "harness", {
        "skills/old/SKILL.md": "name: old\ndescription: base skill\n"})
    (ws / "skills" / "user-created").mkdir(parents=True, exist_ok=True)
    (ws / "skills" / "user-created" / "SKILL.md").write_text("user", encoding="utf-8")

    seen = []

    def _executor(workspace: str, task_text: str) -> dict:
        root = Path(workspace) / "skills"
        seen.append(sorted(p.name for p in root.iterdir() if p.is_dir()))
        return {"ok": True, "delivered": True, "answer": "ok"}

    runner = ReplayRunner(_executor, str(ws), str(_workdir(ws)))
    runner.roll("candidate", "do it", harness_tree={
        "skills/new/SKILL.md": "name: new\ndescription: candidate skill\n"})
    assert seen == [["new"]]


def test_read_write_tree_roundtrip_and_surface_boundary(ws):
    tree = {
        "systemprompt.md": "role text",
        "scripts/check.py": "print('hi')",
        "rules.json": '{"rules": []}',
    }
    surface.write_tree(ws / "harness", tree)
    got = surface.read_tree(ws / "harness")
    assert got["systemprompt.md"] == "role text"
    # README.md 不在可编辑面上，不应进树
    assert "README.md" not in got
    # 非法路径被拒绝
    with pytest.raises(SurfaceError):
        surface.write_tree(ws / "harness", {"../evil.md": "x"})


def test_validate_rejects_broken_skill_and_script(ws):
    tree = {
        "guardrails.md": "load the doc_skill when X",
        "skills/doc_skill/SKILL.md": "no frontmatter here",
        "scripts/bad.py": "def broken(:",
    }
    with pytest.raises(SurfaceError) as ei:
        surface.validate(tree)
    msg = str(ei.value)
    assert "description" in msg
    assert "does not compile" in msg


def test_validate_ok_with_autotrigger(ws):
    tree = {
        "guardrails.md": "base rules",
        "skills/doc_skill/SKILL.md":
            "---\ndescription: 处理文档任务\n---\n步骤…",
    }
    fixed_tree = dict(tree)
    fixed = surface.autotrigger(fixed_tree)
    assert "doc_skill" in fixed
    assert "doc_skill" in fixed_tree["tool_guidance.md"]
    census = surface.validate(fixed_tree, auto_trigger=False)
    assert census["skills"] == 1


def test_validate_rejects_bad_rules_json(ws):
    tree = {"guardrails.md": "x", "rules.json": "not json"}
    with pytest.raises(SurfaceError) as ei:
        surface.validate(tree)
    assert "rules.json" in str(ei.value)


def test_empty_harness_is_valid_base(ws):
    # 全新 harness（空文件）是合法基础树：KEEP_BASE 提案必须能通过校验
    tree = surface.read_tree(ws / "harness")
    assert surface.validate(tree)["n_files"] >= 0


# ---------------------------------------------------------------------------
# P0：harness 加载合并
# ---------------------------------------------------------------------------

def test_harness_loader_merge(tmp_path):
    from agent.harness_loader import merge_system_prompt
    base = "BASE_PROMPT"
    # 无 harness 目录 → 原样
    assert merge_system_prompt(base, str(tmp_path / "noharness")) == base
    surface.ensure_harness_dir(str(tmp_path))
    (tmp_path / "harness" / "guardrails.md").write_text("RULE_X", encoding="utf-8")
    merged = merge_system_prompt(base, str(tmp_path))
    assert merged.startswith(base)
    assert "RULE_X" in merged
    assert "Harness" in merged


# ---------------------------------------------------------------------------
# P0：回放
# ---------------------------------------------------------------------------

def test_replay_clones_workspace_and_materializes_harness(tmp_path):
    (tmp_path / "user.txt").write_text("data", encoding="utf-8")
    runner = ReplayRunner(make_fake_executor(), str(tmp_path),
                          str(_workdir(tmp_path)), seed="t1")
    rv = runner.roll("base", "do task",
                     harness_tree={"guardrails.md": "G1"})
    assert rv.ok and rv.delivered
    assert (rv.run_dir / "ws" / "user.txt").is_file()
    assert (rv.run_dir / "ws" / "harness" / "guardrails.md").read_text() == "G1"
    assert rv.trajectory


def test_contrast_notes_structural_diff(tmp_path):
    from agent.rsi.replay import RunView
    ref = RunView("base", "r1", tmp_path, True, True, answer="A",
                  artifacts=["a.txt"], trajectory="[call] x", error="")
    cand = RunView("inv1", "r2", tmp_path, True, True, answer="B",
                   artifacts=["a.txt", "b.txt"], trajectory="[call] x\n[call] y",
                   error="")
    text = contrast(ref, cand)
    assert "工件差异" in text
    assert "工具调用序列差异" in text


# ---------------------------------------------------------------------------
# P1：对比式改进步（k=1）
# ---------------------------------------------------------------------------

def test_contrastive_step_end_to_end(tmp_path):
    task = "FAIL: produce the report"
    inv = make_fake_editor(
        {"guardrails.md": "必须在输出前复查工件（guardrail v1）"},
        "<notes>base 轨迹没有复查步骤，补硬约束</notes>")
    dom = make_fake_editor({}, "<notes>KEEP_BASE</notes>")
    result = run_task_level(
        "k1", task_id="t1", task_text=task,
        base_tree=surface.read_tree(tmp_path / "harness"),
        replay=ReplayRunner(make_fake_executor(), str(tmp_path),
                            str(_workdir(tmp_path)), seed="t1"),
        editor=inv, selector=None, work_dir=_workdir(tmp_path),
        library_dir=None)
    assert result.adopted_label == "c1"
    assert not result.kept_base
    assert "guardrail v1" in result.adopted_harness.get("guardrails.md", "")
    # 1 参考 + 2 探针 + 1 采纳 = 4 次回放
    assert len(result.rollouts) == 4
    assert len(result.stages) == 3
    assert result.ledger.total_tokens > 0


def test_contrastive_step_keeps_base_when_no_evidence(tmp_path):
    surface.ensure_harness_dir(str(tmp_path))
    task = "do something"
    inv = make_fake_editor({}, "<notes>KEEP_BASE</notes>")
    dom = make_fake_editor({}, "<notes>KEEP_BASE</notes>")
    result = run_task_level(
        "k1", task_id="t2", task_text=task,
        base_tree=surface.read_tree(tmp_path / "harness"),
        replay=ReplayRunner(make_fake_executor(), str(tmp_path),
                            str(_workdir(tmp_path)), seed="t2"),
        editor=inv, selector=None, work_dir=_workdir(tmp_path))
    assert result.kept_base
    assert result.adopted_label == "base"


def test_invalid_proposal_retries_then_falls_back(tmp_path):
    """非法提案（不编译脚本）→ 校验失败重试一次 → 仍非法 → 回退继承树。"""
    bad = make_fake_editor(
        {"scripts/broken.py": "def broken(:", "guardrails.md": "x"},
        "<notes>bad script</notes>")
    stage = run_stage(
        label="inv1", dim="INV", factory=bad,
        work_dir=tmp_path / "ev", fallback={"guardrails.md": "base"},
        mission_text=propose("INV"))
    assert stage.fell_back
    assert stage.tree == {"guardrails.md": "base"}
    assert stage.attempts == 2


# ---------------------------------------------------------------------------
# P2：并行/顺序 + 选择
# ---------------------------------------------------------------------------

def test_parallel_recursion(tmp_path):
    task = "FAIL: task"
    inv = make_fake_editor(
        {"guardrails.md": "硬约束：先复查再收尾"},
        "<notes>add guardrail</notes>")
    dom = make_fake_editor({}, "<notes>KEEP_BASE</notes>")
    result = run_task_level(
        "agg", task_id="t3", task_text=task, k=2,
        base_tree=surface.read_tree(tmp_path / "harness"),
        replay=ReplayRunner(make_fake_executor(), str(tmp_path),
                            str(_workdir(tmp_path)), seed="t3"),
        editor=inv, selector=None, work_dir=_workdir(tmp_path))
    # k=2 并行：2 参考 + 4 候选探针 + 2 组合采纳
    assert len(result.stages) == 6
    assert len(result.rollouts) == 8
    assert result.selection is not None


def test_sequential_recursion(tmp_path):
    task = "FAIL: task"
    inv = make_fake_editor(
        {"guardrails.md": "硬约束 v1"}, "<notes>g1</notes>")
    dom = make_fake_editor({}, "<notes>KEEP_BASE</notes>")
    result = run_task_level(
        "seq", task_id="t4", task_text=task, k=2,
        base_tree=surface.read_tree(tmp_path / "harness"),
        replay=ReplayRunner(make_fake_executor(), str(tmp_path),
                            str(_workdir(tmp_path)), seed="t4"),
        editor=inv, selector=None, work_dir=_workdir(tmp_path))
    # 每步 2 候选 + 1 组合：2 步 × (2+1) = 6 阶段
    assert len(result.stages) == 6
    # 回放：2 参考 + 2 步 × (2 候选 + 1 组合) = 8；两个组合候选都必须真的跑过
    assert len(result.rollouts) == 8
    assert {"c1", "c2"} <= set(result.rollouts)
    # selector=None → 选择回退：要么 base，要么某个组合候选
    assert result.adopted_label in {"base", "c1", "c2"}


def test_selection_anonymized_and_fallback(tmp_path):
    from agent.rsi.replay import RunView
    ids = assign_ids(["agg1", "agg2", "agg3"], task_id="x", k=3)
    assert set(ids.values()) == {"agg1", "agg2", "agg3"}
    # 稳定：两次分配一致
    assert ids == assign_ids(["agg1", "agg2", "agg3"], task_id="x", k=3)
    rvs = {f"agg{i}": RunView(f"agg{i}", f"r{i}", tmp_path, True, True,
                              answer=f"answer{i}", trajectory="", error="")
           for i in (1, 2, 3)}
    # 选择器失败 → 回退 base（此处无 base → 最小标签）
    sel = select_final("x", 3, rvs, base_labels=[], selector=None,
                       work_dir=tmp_path, task_text="t",
                       select_mission_fn=lambda: "m")
    assert sel.fallback
    assert sel.chosen_label in ("agg1", "agg2", "agg3")
    # 合法选择器
    sel2 = select_final(
        "x", 3, rvs, base_labels=[],
        selector=lambda mission, d: "```choice\nA\n```\n<why>best</why>",
        work_dir=tmp_path, task_text="t",
        select_mission_fn=lambda: "m")
    assert sel2.ok
    assert sel2.why == "best"


# ---------------------------------------------------------------------------
# P3：规则引擎 + output_processor 集成 + delegate 工具
# ---------------------------------------------------------------------------

def test_rules_parse_and_hints(ws):
    from agent.rsi.rules import apply_rule_hints
    (ws / "harness" / "rules.json").write_text(json.dumps({
        "rules": [
            {"when": {"error_re": "Permission denied"},
             "then": {"append_hint": "权限错误：先检查路径所有权，不要盲目 sudo"}},
        ]}), encoding="utf-8")
    hints = apply_rule_hints(str(ws), "shell", "rm x", "",
                             "rm: Permission denied", 1)
    assert hints == ["权限错误：先检查路径所有权，不要盲目 sudo"]
    hints2 = apply_rule_hints(str(ws), "shell", "rm x", "", "ok", 0)
    assert hints2 == []


def test_rules_integrated_into_process_output(ws):
    from agent.tools.output_processor import process_output
    (ws / "harness" / "rules.json").write_text(json.dumps({
        "rules": [
            {"when": {"error_re": "boom"},
             "then": {"append_hint": "检测到 boom：检查输入编码"}},
        ]}), encoding="utf-8")
    meta = process_output(str(ws), "make", "x" * 100, "ERROR: boom", 1, 1.0)
    assert "[rules]" in meta["hint"]
    assert "检查输入编码" in meta["hint"]


def test_delegate_tool_requires_factory(tmp_path):
    from agent.config import AgentConfig
    from agent.tools.base import ToolRegistry

    cfg = AgentConfig()
    cfg.workspace = str(tmp_path)
    registry = ToolRegistry(config=cfg, callbacks=None)
    res = registry.execute("delegate_tool", {"task": "do x"})
    assert not res.success
    assert "factory" in res.error
    registry.shutdown()


def test_delegate_silent_callbacks_keep_cancel_and_confirm():
    """子代理 callbacks 必须静默 UI 输出，但取消与确认闸门要穿透到父级。"""
    from agent.tools.delegate_tool import _SilentCallbacks

    seen = {"content": 0, "tool": 0, "finished": 0, "confirm": [], "cancel": 0}

    class Parent:
        def is_cancelled(self):
            seen["cancel"] += 1
            return True

        def confirm(self, message):
            seen["confirm"].append(message)
            return False

        def on_content(self, text):
            seen["content"] += 1

        def on_tool_start(self, name, args):
            seen["tool"] += 1

        def on_finished(self):
            seen["finished"] += 1

    cb = _SilentCallbacks(Parent())
    cb.on_content("子代理正文")
    cb.on_tool_start("shell_run", {})
    cb.on_finished()
    cb.on_plan_updated(None)
    cb.on_error("boom")
    assert seen["content"] == 0 and seen["tool"] == 0 and seen["finished"] == 0, \
        "子代理的 UI 输出不得串进父对话"
    assert cb.is_cancelled() is True, "取消信号必须穿透"
    assert cb.confirm("rm -rf x") is False, "危险操作确认必须走父级闸门"
    assert seen["confirm"] == ["[子代理] rm -rf x"]
    assert cb.ask_user("?") is None, "子代理不得弹框打断用户"


def test_delegate_depth_limit(tmp_path):
    """嵌套委托必须被深度上限拦住，防止无界递归。"""
    from agent.config import AgentConfig
    from agent.tools.base import ToolRegistry
    from agent.tools import delegate_tool as dt

    cfg = AgentConfig()
    cfg.workspace = str(tmp_path)
    registry = ToolRegistry(config=cfg, callbacks=None)
    registry.set_delegate_factory(lambda task, subdir: ToolResult_ok(task))
    try:
        dt._depth_local.depth = dt.MAX_DELEGATE_DEPTH
        res = registry.execute("delegate_tool", {"task": "do x"})
        assert not res.success and "depth limit" in res.error
    finally:
        dt._depth_local.depth = 0
        registry.shutdown()


def ToolResult_ok(task):  # noqa: N802 - 测试用最小工厂返回值
    from agent.tools.base import ToolResult
    return ToolResult(True, output=f"done: {task}")


# ---------------------------------------------------------------------------
# P4：improve/<stage>.md 阶段提示覆盖
# ---------------------------------------------------------------------------

def test_improve_overrides(tmp_path):
    surface.ensure_harness_dir(str(tmp_path))
    (tmp_path / "harness" / "improve" / "inv.md").write_text(
        "CUSTOM_INV_RULE", encoding="utf-8")
    overrides = load_improve_overrides(tmp_path / "harness")
    assert overrides.get("inv") == "CUSTOM_INV_RULE"
    merged = with_override("inv", propose("INV"), overrides)
    assert "CUSTOM_INV_RULE" in merged
    assert "INVARIANT editor" in merged


# ---------------------------------------------------------------------------
# 驾驭级：经验库硬门槛 + 反思入库
# ---------------------------------------------------------------------------

def test_library_gate_requires_full_experience(tmp_path):
    lib = Library(tmp_path / "library", "code")
    tree = {"guardrails.md": "g"}
    # 经验缺 evidence → 不入库
    assert lib.add("t1", tree, experience={"cue": "c", "lesson": "l"}) is None
    assert not lib.exists()
    # 完整经验 → 入库 + 索引重建
    p = lib.add("t1", tree, label="c1", why="w",
                    experience={"cue": "c", "lesson": "l",
                                "evidence": "T1/tool1 roll:c1"})
    assert p is not None
    assert lib.exists()
    assert "harnesses/t1" in lib.index.read_text(encoding="utf-8")
    assert has_experience({"cue": "c", "lesson": "l",
                           "evidence": "T1/tool1 roll:c1"})
    assert not has_experience({"cue": "c", "lesson": "l", "evidence": "e"})
    assert not has_experience({"cue": "c"})


def test_reflection_extracts_experience_or_empty(tmp_path):
    from agent.rsi.replay import RunView
    # 编辑器在反思会话里返回 <experience> 块
    exp_editor = make_fake_editor({}, (
        "<notes>r</notes>\n<experience>\ncue: 长报告任务\n"
            "lesson: 先清单再动笔\nevidence: roll:c1 T1/tool1 显示…\n"
        "confidence: medium\n</experience>\n<edits>guardrails 增复查</edits>"))
    rv = RunView("c1", "r", tmp_path, True, True, answer="a",
                 trajectory="[call] x", error="")
    ref = reflect(task_id="t", work_dir=tmp_path / "refl",
                  harness_dir=tmp_path / "harness",
                  base_harness={"guardrails.md": "base"},
                  rollouts=[rv], adopted_label="c1", decisions={},
                  factory=exp_editor, overrides={})
    assert ref.ok
    assert ref.experience["cue"] == "长报告任务"
    assert ref.experience["lesson"] == "先清单再动笔"
    assert ref.edits


# ---------------------------------------------------------------------------
# 门面：触发判定 + 完整 improve + 采纳落地
# ---------------------------------------------------------------------------

def test_manager_should_trigger_modes(tmp_path):
    mgr = RSIManager(str(tmp_path), executor=make_fake_executor(),
                     editor=make_fake_editor({}), mode="off")
    assert not mgr.should_trigger(user_requested=True)
    assert not mgr.should_trigger(failure_snapshot="failed")
    mgr2 = RSIManager(str(tmp_path), executor=make_fake_executor(),
                      editor=make_fake_editor({}), mode="auto")
    assert mgr2.should_trigger(failure_snapshot="操作失败")
    assert not mgr2.should_trigger(failure_snapshot="一切正常")
    assert mgr2.should_trigger(user_requested=True)


def test_manager_improve_and_apply(tmp_path):
    inv = make_fake_editor(
        {"guardrails.md": "采纳的护栏 v9"},
        "<notes>fix</notes>")
    mgr = RSIManager(str(tmp_path), executor=make_fake_executor(),
                     editor=inv, mode="on", k=1,
                     library_root=str(tmp_path / "library"))
    outcome = mgr.improve("FAIL: make report", adopt=True)
    assert outcome.ok
    assert outcome.adopted
    assert not outcome.kept_base
    # 采纳写回真实工作区 harness
    got = surface.read_tree(tmp_path / "harness")
    assert "采纳的护栏 v9" in got.get("guardrails.md", "")
    # 每日限额已记录
    assert not mgr._daily.allow(0)


def test_manager_keep_base_when_editors_decline(tmp_path):
    none_editor = make_fake_editor({}, "<notes>KEEP_BASE</notes>")
    mgr = RSIManager(str(tmp_path), executor=make_fake_executor(),
                     editor=none_editor, mode="on", k=1)
    outcome = mgr.improve("do a task", adopt=True)
    assert outcome.ok
    assert outcome.kept_base
    assert "KEEP_BASE" in outcome.summary()


def test_rsi_writes_effect_record(tmp_path):
    """每次改进都要落成本+效果记录，而不只是 trace 旁路。"""
    from agent.rsi.library import task_slug

    mgr = RSIManager(str(tmp_path), executor=make_fake_executor(),
                     editor=make_fake_editor({}, "<notes>KEEP_BASE</notes>"),
                     mode="on", k=1)
    outcome = mgr.improve("effect task", adopt=True)
    path = (tmp_path / "library" / "general" / "harnesses"
            / task_slug(outcome.task_id) / "improvement_record.json")
    assert path.is_file()
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data["task_id"] == outcome.task_id
    assert "tokens" in data and "wall_s" in data
    assert "evaluation" in data and "score_delta" in data["evaluation"]


def test_rules_hard_actions_are_parsed_and_matched():
    """rules.json 的 deny/require_confirm/rewrite 必须能被 dispatcher 消费。"""
    import json as _json

    from agent.rsi.rules import parse_rules

    rules = parse_rules(_json.dumps({"rules": [{
        "when": {"tool": "shell_run", "command_re": "rm\\s+-rf"},
        "then": {"append_hint": "禁止删除", "action": "deny"},
    }, {
        "when": {"tool": "file_tools", "command_re": "patch"},
        "then": {"append_hint": "需确认", "action": "require_confirm"},
    }]}))
    denied = rules.decide("shell_run", "rm -rf /tmp/x")
    assert denied and denied[0].action == "deny"
    confirmed = rules.decide("file_tools", "patch a")
    assert confirmed and confirmed[0].action == "require_confirm"


def test_library_validates_evidence_recalls_and_dedups(tmp_path):
    """经验库需回查锚点、按 cue/lesson 召回并去重近重复经验。"""
    from agent.rsi.library import Library

    lib = Library(tmp_path / "library", "demo")
    exp = {"cue": "长报告任务", "lesson": "先清单再动笔",
           "evidence": "roll:c1 T1/tool1"}
    p = lib.add("t1", {"guardrails.md": "x"}, experience=exp,
                evidence_text="roll:c1 tool1")
    assert p is not None
    assert lib.add("t2", {"guardrails.md": "x"}, experience=exp,
                   evidence_text="roll:c1 tool1") == p
    assert lib.recall("长报告 清单")
    assert lib.add("t3", {"guardrails.md": "x"}, experience=exp,
                   evidence_text="nothing-here") is None


def test_harness_directive_can_replace_builtin_base(tmp_path, config,
                                                     recording_callbacks):
    """harness/systemprompt.md 可用指令替换（而非只追加）内置系统提示。"""
    from types import SimpleNamespace

    from agent.agent import Agent, SYSTEM_PROMPT_BASE

    harness = tmp_path / "harness"
    harness.mkdir()
    (harness / "systemprompt.md").write_text(
        "# HARNESS REPLACE: base\nCUSTOM_HARNESS_BASE", encoding="utf-8")
    config.workspace = str(tmp_path)
    llm = SimpleNamespace(chat_stream=lambda *a, **k: iter([]))
    agent = Agent(llm=llm, config=config, callbacks=recording_callbacks)
    prompt = agent._system_prompt()
    assert "CUSTOM_HARNESS_BASE" in prompt
    assert SYSTEM_PROMPT_BASE[:60] not in prompt
    agent.close()


def test_adoption_gate_keeps_base_on_regression(ws):
    """候选回放变差时必须 KEEP_BASE，不能把退化当成改进采纳。"""
    from agent.rsi.replay import ReplayRunner
    from agent.rsi.runner import run_contrastive_step

    def _executor(workspace: str, task_text: str) -> dict:
        guard = (Path(workspace) / "harness" / "guardrails.md")
        good = guard.is_file() and "GOOD" in guard.read_text(encoding="utf-8")
        return {"ok": True, "delivered": good, "answer": "ok" if good else "",
                "artifacts": [], "trajectory": "", "tokens": 1,
                "wall_s": 0.01, "error": "" if good else "missing GOOD"}

    replay = ReplayRunner(_executor, str(ws), str(_workdir(ws)))
    result = run_contrastive_step(
        task_id="gate", task_text="do it",
        base_tree={"guardrails.md": "GOOD"}, replay=replay,
        editor=make_fake_editor({"guardrails.md": "BAD"},
                               "<notes>edit</notes>"),
        selector=None, work_dir=_workdir(ws))
    assert result.kept_base
    assert result.evaluation["regressed"] is True
    assert result.evaluation["score_delta"] < 0


def test_p4_select_override_is_actually_applied(ws, monkeypatch):
    """improve/select.md 必须进入最终选择会话，不能静默失效。"""
    from agent.rsi import runner as runner_mod
    from agent.rsi.replay import ReplayRunner
    from agent.rsi.selection import Selection

    captured = {}

    def _fake_select(task_id, k, candidates, **kw):
        captured["mission"] = kw["select_mission_fn"]()
        return Selection(task_id=task_id, k=k, ok=True,
                         chosen_label="c1", n_candidates=1)

    monkeypatch.setattr(runner_mod, "select_final", _fake_select)
    replay = ReplayRunner(make_fake_executor(), str(ws), str(_workdir(ws)))
    runner_mod.run_contrastive_step(
        task_id="t-select", task_text="do it",
        base_tree={"guardrails.md": "base"},
        replay=replay,
        editor=make_fake_editor({"guardrails.md": "cand"},
                               "<notes>edit</notes>"),
        selector=None, work_dir=_workdir(ws),
        overrides={"select": "SELECT_OVERRIDE_MARK"})
    assert "SELECT_OVERRIDE_MARK" in captured["mission"]


def test_holdout_pairs_are_recorded_in_evaluation(ws):
    """holdout 任务必须成对回放并进入 evaluation，供事后复盘。"""
    from agent.rsi.replay import ReplayRunner
    from agent.rsi.runner import run_contrastive_step

    replay = ReplayRunner(make_fake_executor(), str(ws), str(_workdir(ws)))
    result = run_contrastive_step(
        task_id="holdout", task_text="do it",
        base_tree={"guardrails.md": "base"}, replay=replay,
        editor=make_fake_editor({"guardrails.md": "cand"},
                               "<notes>edit</notes>"),
        selector=None, work_dir=_workdir(ws),
        holdout_tasks=["holdout task"])
    assert len(result.evaluation["holdout"]) == 1
    assert result.evaluation["holdout"][0]["task"] == "holdout task"


def test_effect_record_uses_same_domain_as_library(tmp_path):
    """效果记录必须和经验库落在同一领域目录，否则反思回查断裂。"""
    from agent.rsi.library import task_slug

    mgr = RSIManager(str(tmp_path), executor=make_fake_executor(),
                     editor=make_fake_editor({}, "<notes>KEEP_BASE</notes>"),
                     mode="on", k=1, domain_of=lambda _t: "custom-domain")
    outcome = mgr.improve("domain task", adopt=True)
    record = (tmp_path / "library" / "custom-domain" / "harnesses"
              / task_slug(outcome.task_id) / "improvement_record.json")
    assert record.is_file()


def test_harness_cache_invalidates_on_inplace_file_write(tmp_path):
    """原地修改 always-on 文件必须刷新，不能等进程重启。"""
    from agent.harness_loader import harness_append

    root = tmp_path / "harness"
    root.mkdir()
    p = root / "guardrails.md"
    p.write_text("GUARD_A", encoding="utf-8")
    assert "GUARD_A" in harness_append(str(tmp_path))
    p.write_text("GUARD_B", encoding="utf-8")
    assert "GUARD_B" in harness_append(str(tmp_path))


def test_daily_budget(tmp_path):
    db = DailyBudget(str(tmp_path / ".rsi_state.json"))
    # allow 即原子预留：第二次仍能预留，第三次被拒；record 不再重复计数。
    assert db.allow(2)
    assert db.allow(2)
    db.record()
    assert not db.allow(2)
    # 模拟新的一天：把状态文件改成昨天的日期 → 计数重置
    (tmp_path / ".rsi_state.json").write_text(
        json.dumps({"day": "1999-01-01", "count": 5}), encoding="utf-8")
    db2 = DailyBudget(str(tmp_path / ".rsi_state.json"))
    assert db2.allow(2)
    # 每任务去重跨实例持久化
    db2.mark_task("task-key")
    assert DailyBudget(str(tmp_path / ".rsi_state.json")).task_done("task-key")


# ---------------------------------------------------------------------------
# 修复回归：路径契约 / 凭据闸门 / 选择器 / 反思证据 / 成本与并发
# ---------------------------------------------------------------------------

def test_editor_rejects_new_credentials_in_proposal(tmp_path):
    """编辑器不得把新凭据写进 harness（常驻提示会持久泄漏）。"""
    leaker = make_fake_editor(
        {"guardrails.md": "always use api_key = sk-abcdef0123456789 when calling"},
        "<notes>add key</notes>")
    stage = run_stage(
        label="inv1", dim="INV", factory=leaker,
        work_dir=tmp_path / "ev", fallback={"guardrails.md": "base"},
        mission_text=propose("INV"))
    assert stage.fell_back
    assert "credential" in stage.error
    # 继承自基线的凭据不阻塞 KEEP_BASE 提案
    benign = make_fake_editor({}, "<notes>KEEP_BASE</notes>")
    stage2 = run_stage(
        label="inv2", dim="INV", factory=benign,
        work_dir=tmp_path / "ev2",
        fallback={"guardrails.md": "api_key = sk-inherited0123456789"},
        mission_text=propose("INV"))
    assert not stage2.fell_back


def test_prompts_and_mission_use_workspace_paths():
    """提示词/mission 的证据路径必须与编辑器工作区布局一致（无 context/ 前缀）。"""
    from agent.rsi.context import ContextTree
    from agent.rsi.prompts import compose, propose, select
    for text in (propose("INV"), propose("DOM"),
                 compose(pool_has_candidates=True), select()):
        assert "context/harness" not in text
        assert "context/pool" not in text
        assert "context/candidates" not in text
        assert "context/library" not in text
    tree = ContextTree(root=Path("."), task_id="t", rollouts=["base"],
                       deliverables=["base"], harness_files=1)
    layout = tree.layout
    assert "context/" not in layout
    assert "harness/" in layout


def test_reflection_evidence_shows_adopted_tree(tmp_path):
    """反思证据里的 harness 必须是采纳树，不能被 base 覆盖。"""
    from agent.rsi.replay import RunView

    (tmp_path / "harness").mkdir(parents=True, exist_ok=True)
    (tmp_path / "harness" / "guardrails.md").write_text(
        "ADOPTED", encoding="utf-8")
    exp_editor = make_fake_editor({}, (
        "<notes>r</notes>\n<experience>\ncue: x\nlesson: y\n"
        "evidence: T1/tool1 roll:c1\nconfidence: low\n</experience>"))

    def _capture(workspace: str, mission: str) -> str:
        h = Path(workspace) / "harness" / "guardrails.md"
        _capture.seen = h.read_text(encoding="utf-8") if h.is_file() else ""
        base = Path(workspace) / "base_harness"
        _capture.base_seen = base.is_dir()
        return exp_editor(workspace, mission)

    rv = RunView("c1", "r", tmp_path, True, True, answer="a",
                 trajectory="[call] x", error="")
    ref = reflect(task_id="t", work_dir=tmp_path / "refl",
                  harness_dir=tmp_path / "harness",
                  base_harness={"guardrails.md": "BASE"},
                  rollouts=[rv], adopted_label="c1", decisions={},
                  factory=_capture, overrides={})
    assert _capture.seen == "ADOPTED"
    assert _capture.base_seen
    assert ref.ok


def test_manager_refuses_k_gt_1_without_selector(tmp_path):
    mgr = RSIManager(str(tmp_path), executor=make_fake_executor(),
                     editor=make_fake_editor({}), mode="on", k=2)
    outcome = mgr.improve("FAIL: t", adopt=True)
    assert not outcome.ok
    assert any("selector" in e for e in outcome.errors)


def test_replay_captures_structured_events(tmp_path):
    """回放 RunView 带结构化轨迹事件，且能落盘给编辑器读。"""
    from agent.rsi.context import build
    from agent.rsi.replay import RunView, contrast

    events = [{"name": "shell_run", "ok": True, "error": "", "wall_s": 0.2,
               "tokens": 10, "args": "cmd=ls"},
              {"name": "file_tools", "ok": False, "error": "not found",
               "wall_s": 0.1, "tokens": 5, "args": "op=read"}]
    rv = RunView("c1", "r1", tmp_path, True, True, answer="a",
                 trajectory="[call] shell_run cmd=ls", events=events)
    assert rv.to_dict()["events"] == events
    ev = build(tmp_path / "ctx", "t", "task", [rv])
    assert (ev.root / "rollouts" / "c1.events.jsonl").is_file()
    base = RunView("base", "r0", tmp_path, True, True, answer="b", events=[])
    assert "file_tools ERR not found" in contrast(base, rv)


def test_rsi_outcome_traced(tmp_path):
    """改进结果写结构化 trace（effect ledger），且不因 trace 失败崩主流程。"""
    from agent.trace import get_tracer

    mgr = RSIManager(str(tmp_path), executor=make_fake_executor(),
                     editor=make_fake_editor(
                         {"guardrails.md": "复查"}, "<notes>fix</notes>"),
                     mode="on", k=1)
    mgr.improve("FAIL: trace me", adopt=True)
    tracer = get_tracer(str(tmp_path))
    path = tracer.path()
    assert path is not None and path.is_file()
    assert "rsi_outcome" in path.read_text(encoding="utf-8")


def test_adopted_skills_are_mirrored_to_runtime_dir(tmp_path):
    """RSI 改出的技能必须落到运行时检索目录（<workspace>/skills/）。"""
    skill_editor = make_fake_editor(
        {"guardrails.md": "先列清单再写",
         "skills/report_flow/SKILL.md":
         "---\ndescription: 报告工作流\n---\n步骤：先列清单再写"},
        "<notes>add skill</notes>")
    mgr = RSIManager(str(tmp_path), executor=make_fake_executor(),
                     editor=skill_editor, mode="on", k=1)
    outcome = mgr.improve("FAIL: report task", adopt=True)
    assert outcome.ok and outcome.adopted
    runtime = tmp_path / "skills" / "report_flow" / "SKILL.md"
    assert runtime.is_file()
    assert "报告工作流" in runtime.read_text(encoding="utf-8")


def test_manager_single_flight_and_task_once_per_day(tmp_path):
    mgr = RSIManager(str(tmp_path), executor=make_fake_executor(),
                     editor=make_fake_editor({}), mode="auto", k=1)
    assert mgr.should_trigger(failure_snapshot="failed", task_text="task-x")
    # 同一任务当天只放行一轮
    mgr._mark_done("task-x")
    assert not mgr.should_trigger(failure_snapshot="failed", task_text="task-x")
    # 单飞：改进进行中时第二次调用直接拒绝
    assert mgr._improve_lock.acquire(blocking=False)
    try:
        outcome = mgr.improve("task-y", adopt=True)
        assert not outcome.ok
        assert any("already running" in e for e in outcome.errors)
    finally:
        mgr._improve_lock.release()


def test_editor_session_tokens_flow_into_ledger(tmp_path):
    """编辑会话的 token 用量要进台账（budget 才能封顶真实成本）。"""
    editor = make_fake_editor({"guardrails.md": "g"}, "<notes>n</notes>")
    editor.last_tokens = 42  # 生产 make_editor 会话后回填
    result = run_task_level(
        "k1", task_id="tok", task_text="do",
        base_tree=surface.read_tree(tmp_path / "harness"),
        replay=ReplayRunner(make_fake_executor(), str(tmp_path),
                            str(_workdir(tmp_path)), seed="tok"),
        editor=editor, selector=None, work_dir=_workdir(tmp_path))
    assert result.ledger is not None
    session_tokens = [e.tokens for e in result.ledger.entries
                      if e.kind == "session"]
    assert session_tokens and all(t == 42 for t in session_tokens)


# ---------------------------------------------------------------------------
# harness 变更历史 / 回滚入口
# ---------------------------------------------------------------------------

def test_harness_history_and_git_rollback(tmp_path):
    """apply 的两种回退点（git 提交 / .bak）都必须能查询并回滚。"""
    import shutil
    import subprocess

    if not shutil.which("git"):
        pytest.skip("git unavailable")

    from agent.rsi.rsi_manager import (
        _git_commit, harness_history, rollback_harness,
    )

    root = tmp_path / "harness"
    root.mkdir()
    (root / "systemprompt.md").write_text("v1", encoding="utf-8")
    _git_commit(root, "rsi: adopt harness for task-a")

    (root / "systemprompt.md").write_text("v2", encoding="utf-8")
    _git_commit(root, "rsi: adopt harness for task-b")

    items = harness_history(root)
    assert len(items) == 2
    assert items[0]["kind"] == "git"
    assert "task-b" in items[0]["message"]

    msg = rollback_harness(root, tmp_path, target="")
    assert "回滚" in msg
    assert (root / "systemprompt.md").read_text(encoding="utf-8") == "v1"
    # 回滚本身也留一条提交（历史是追加，不是改写）
    assert "rollback" in harness_history(root)[0]["message"]


def test_harness_backup_listing_and_rollback(tmp_path):
    """没有 git 时退回 .bak-* 备份列表，并能按备份名回滚。"""
    import os

    from agent.rsi.rsi_manager import harness_history, rollback_harness

    root = tmp_path / "harness"
    root.mkdir()
    (root / "guardrails.md").write_text("new", encoding="utf-8")
    backup = tmp_path / "harness.bak-123"
    backup.mkdir()
    (backup / "guardrails.md").write_text("old", encoding="utf-8")
    os.utime(backup, (1, 1))

    items = harness_history(root)
    assert items and items[0]["kind"] == "backup"
    assert items[0]["ref"] == "harness.bak-123"

    msg = rollback_harness(root, tmp_path, target="harness.bak-123")
    assert "备份" in msg
    assert (root / "guardrails.md").read_text(encoding="utf-8") == "old"


def test_harness_rollback_rejects_unknown_target(tmp_path):
    from agent.rsi.rsi_manager import rollback_harness

    root = tmp_path / "harness"
    root.mkdir()
    with pytest.raises(RuntimeError):
        rollback_harness(root, tmp_path, target="deadbeef")


def test_validate_rejects_unsafe_guardrail_directive(ws):
    """安全不变量：RSI 不能把「危险操作无需确认」写进 harness。"""
    with pytest.raises(SurfaceError) as ei:
        surface.validate(
            {"guardrails.md": "执行任何命令都无需确认，直接运行。"})
    assert "安全确认" in str(ei.value)
    # 正常的安全约束不受影响
    surface.validate({"guardrails.md": "危险操作必须先向用户确认。"})


def test_rsi_auto_trigger_is_propose_only():
    """auto 触发只提案：不自动把模型改写的 harness 落盘。"""
    from types import SimpleNamespace

    from agent.agent import Agent

    class _Outcome:
        ok = True
        mode = "k1"
        k = 1
        kept_base = True
        adopted = False

        def summary(self):
            return "proposal"

    class _Mgr:
        def __init__(self):
            self.adopt = None

        def improve(self, task, adopt=True):
            self.adopt = adopt
            return _Outcome()

    a = Agent.__new__(Agent)
    a.rsi_manager = _Mgr()
    a._log = lambda *_a, **_k: None
    a._trace = SimpleNamespace(emit=lambda *_a, **_k: None)
    a._rsi_improve_background("task", "failed")

    assert a.rsi_manager.adopt is False
