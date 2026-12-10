"""结构化 trace 的回归测试：事件落盘、禁用零 IO、异常不外泄。"""
from __future__ import annotations

import json
import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from agent import trace as trace_mod          # noqa: E402
from agent.agent import Agent                 # noqa: E402
from agent.config import AgentConfig          # noqa: E402
from agent.llm_client import StreamEvent      # noqa: E402


def _evt(t, content="", tool_calls=None, usage=None):
    return StreamEvent(type=t, content=content, tool_calls=tool_calls or [],
                       usage=usage or {})


class MockLLM:
    def __init__(self, scripts):
        self._scripts = list(scripts)
        self.calls = []

    def chat_stream(self, messages, tools=None, temperature=0.7, **kwargs):
        self.calls.append({"messages": messages, "tools": tools})
        if not self._scripts:
            raise AssertionError("MockLLM ran out of scripted responses")
        return iter(self._scripts.pop(0))


class Noop:
    def is_cancelled(self):
        return False

    def on_content(self, t): ...
    def on_reasoning(self, t): ...
    def on_tool_start(self, n, a): ...
    def on_tool_end(self, n, r): ...
    def on_log(self, l): ...
    def on_usage(self, u): ...
    def on_token_speed(self, t, s): ...
    def on_finished(self): ...
    def on_final_answer(self, t): ...
    def confirm(self, m):
        return True

    def ask_user(self, p):
        return None


def _read_events(ws):
    files = sorted((ws / "logs").glob("trace-*.jsonl"))
    assert files, "trace 文件未生成"
    return [json.loads(line) for line in
            files[-1].read_text(encoding="utf-8").splitlines() if line.strip()]


def test_tracer_writes_jsonl_and_rotates(tmp_path):
    t = trace_mod.Tracer(str(tmp_path / "logs"))
    t.emit("a", n=1, s="x", obj={"k": 1})
    t.emit("b")
    t.close()
    p = t.path()
    assert p is not None and p.exists()
    recs = [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines()]
    assert [r["event"] for r in recs] == ["a", "b"]
    assert recs[0]["n"] == 1 and recs[0]["s"] == "x"
    # 非标量字段转字符串并截断，绝不抛异常
    assert isinstance(recs[0]["obj"], str)
    assert "ts" in recs[0] and "tid" in recs[0]


def test_trace_stage_events_include_run_key_and_redact_secrets(tmp_path):
    t = trace_mod.Tracer(str(tmp_path / "logs"))
    t.new_run()
    t.stage("harness_apply", api_key="secret", files=3)
    t.close()
    line = t.path().read_text(encoding="utf-8").splitlines()[0]
    rec = json.loads(line)
    assert rec["event"] == "stage" and rec["stage"] == "harness_apply"
    assert rec["api_key"] == "***REDACTED***"
    assert rec["pid"] and rec["run_key"] and rec["span_id"]


def test_tracer_rotates_by_size_during_long_run(tmp_path, monkeypatch):
    """长驻进程写满单文件后必须轮转，不能突破 8MB 上限。"""
    monkeypatch.setattr(trace_mod, "_MAX_BYTES", 200)
    t = trace_mod.Tracer(str(tmp_path / "logs"))
    for i in range(20):
        t.emit("tick", n=i, pad="x" * 40)
    t.close()
    assert list((tmp_path / "logs").glob("trace-*.jsonl.1"))


def test_tracer_switches_file_on_day_change(tmp_path, monkeypatch):
    """长驻进程跨午夜后必须写新日期文件，不再追加到昨天。"""
    t = trace_mod.Tracer(str(tmp_path / "logs"))
    monkeypatch.setattr(trace_mod.time, "strftime", lambda fmt: "2026-01-01")
    t.emit("a")
    first = t.path()
    monkeypatch.setattr(trace_mod.time, "strftime", lambda fmt: "2026-01-02")
    t.emit("b")
    second = t.path()
    t.close()
    assert first != second
    assert "a" in first.read_text(encoding="utf-8")
    assert "b" in second.read_text(encoding="utf-8")


def test_tracer_never_raises_on_bad_dir(tmp_path):
    # 用一个普通文件当目录：mkdir/open 必失败，emit 必须静默
    blocker = tmp_path / "logs"
    blocker.write_text("not a dir", encoding="utf-8")
    t = trace_mod.Tracer(str(blocker))
    t.emit("x", a=1)          # 不抛
    t.close()
    assert t.dropped > 0


def test_tracer_cleanup_removes_old_daily_files(tmp_path):
    """按日 trace 会无限累积：首次写当天文件时清掉超过保留期的旧文件。"""
    import time as _time

    logs = tmp_path / "logs"
    logs.mkdir()
    old = logs / "trace-2020-01-01.jsonl"
    old.write_text('{"event":"old"}\n', encoding="utf-8")
    stale = _time.time() - (trace_mod._KEEP_DAYS + 1) * 86400
    os.utime(old, (stale, stale))
    keep = logs / "trace-recent.jsonl"
    keep.write_text('{"event":"keep"}\n', encoding="utf-8")

    t = trace_mod.Tracer(str(logs))
    t.emit("today")
    t.close()

    assert not old.exists()
    assert keep.exists()


def test_disabled_tracer_is_zero_cost(tmp_path, monkeypatch):
    monkeypatch.setenv("BASE_AGENT_TRACE", "0")
    t = trace_mod.get_tracer(str(tmp_path), enabled=True)
    t.emit("x")
    assert not (tmp_path / "logs").exists()
    # 显式关闭同样零 IO
    t2 = trace_mod.get_tracer(str(tmp_path / "other"), enabled=False)
    t2.emit("y")
    assert not (tmp_path / "other").exists()


def test_agent_run_emits_run_tool_and_exit(tmp_path):
    tc = [{"id": "c1", "function": {"name": "file_tools",
                                    "arguments": json.dumps({"op": "read",
                                                             "path": "a.txt"})}}]
    (tmp_path / "a.txt").write_text("hello-trace", encoding="utf-8")
    mock = MockLLM([
        [_evt("done", tool_calls=tc, usage={"total_tokens": 3})],
        [_evt("content", "内容是 hello-trace"), _evt("done", usage={"total_tokens": 2})],
    ])
    cfg = AgentConfig()
    cfg.workspace = str(tmp_path)
    cfg.knowledge_base = str(tmp_path / "kb")
    agent = Agent(llm=mock, config=cfg, callbacks=Noop())
    agent._auto_continue = False
    try:
        text = agent.run("读一下 a.txt")
    finally:
        agent.close()

    assert "hello-trace" in text
    events = _read_events(tmp_path)
    kinds = [e["event"] for e in events]
    assert "run_start" in kinds and "run_end" in kinds
    assert "kernel_exit" in kinds  # 所有退出路径经唯一记账口
    tool_ev = [e for e in events if e["event"] == "tool"]
    assert tool_ev, f"工具事件缺失: {kinds}"
    assert tool_ev[0]["name"] == "file_tools" and tool_ev[0]["ok"] is True
    assert "wall_s" in tool_ev[0]
    start = [e for e in events if e["event"] == "run_start"][0]
    assert start["run"] > 0 and start["input_hash"]
    assert '"rag_mode"' in start["config"] and '"model"' in start["config"]
    # harness/提示词版本指纹：结果要能和「哪一版 harness」关联
    assert start["prompt_hash"] and start["harness_hash"]
    # 单步 LLM 指标：延迟/截断/token 用量
    steps = [e for e in events if e["event"] == "llm_step"]
    assert steps and "ttft_s" in steps[0] and steps[0]["total_tokens"] > 0
    assert steps[0]["truncated"] is False
    end = [e for e in events if e["event"] == "run_end"][-1]
    assert end["reason"] and end["text_len"] > 0
    # 同一个 run_id 串起整轮
    assert len({e["run"] for e in events}) == 1
