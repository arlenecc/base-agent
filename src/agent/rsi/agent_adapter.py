"""生产适配器：用真实 Agent 实现 RSI 的回放执行器与编辑器会话。

关键点（对应设计文档护栏 1）：
    - 回放/编辑都在**克隆工作区**里跑（replay.py 已保证），Agent 的文件写
      护栏只允许写工作区内——隔离边界即安全边界；
    - 编辑会话的 Agent 用与主对话相同的 llm/config 构造、独立 session，
      用户消息 = mission 文本；它通过 file_tools 改 `context/harness/`，
      通过 shell_run 校验——与 Harness2 编辑器会话同构；
    - callbacks 用录制型实现，把工具调用序列记成轨迹、把最终回答与 token
      用量返回给 RunView。
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from ..tools.base import ToolResult  # noqa: F401  (re-export for callers)


class _RecordingCallbacks:
    """录制工具调用轨迹 + 最终回答 + token 用量（供 RunView 用）。

    ``events`` 是结构化轨迹：每个工具调用的 name / args 摘要 / 成功 / 错误
    签名 / 耗时 / 累计 token。回放对比读它，不再靠文本行前缀猜测。
    """

    def __init__(self, cancel_checker: Optional[Callable[[], bool]] = None,
                 deadline: float = 0.0) -> None:
        self._cancel_checker = cancel_checker
        self._deadline = float(deadline or 0.0)
        self.tool_calls: List[str] = []
        self.answers: List[str] = []
        self.tokens: int = 0
        self.errors: List[str] = []
        self.events: List[Dict[str, Any]] = []
        self._call_t0: Dict[str, float] = {}
        self._run_t0 = __import__("time").perf_counter()

    def _event(self, name: str) -> Dict[str, Any]:
        ev = {"name": name, "ok": True, "error": "", "wall_s": 0.0,
              "tokens": self.tokens, "args": "", "ended": False}
        self.events.append(ev)
        return ev

    # AgentCallbacks 兼容面（鸭子类型，全部可选）
    def is_cancelled(self) -> bool:
        if self._deadline and time.monotonic() >= self._deadline:
            return True
        if callable(self._cancel_checker):
            try:
                return bool(self._cancel_checker())
            except Exception:
                return False
        return False

    def on_content(self, text: str) -> None:
        pass

    def on_reasoning(self, text: str) -> None:
        pass

    def on_tool_start(self, name: str, args: Dict[str, Any]) -> None:
        self.tool_calls.append(f"[call] {name} {_brief(args)}")
        ev = self._event(name)
        ev["args"] = _brief(args)[:200]
        self._call_t0[name] = __import__("time").perf_counter()

    def on_tool_end(self, name: str, result: Any) -> None:
        ok = bool(getattr(result, "success", True))
        err = str(getattr(result, "error", "") or "")[:200]
        if not ok:
            self.tool_calls.append(f"[error] {name}: {err[:100]}")
            self.errors.append(f"{name}: {err}")
        ev = None
        for candidate in reversed(self.events):
            if candidate.get("name") == name and not candidate.get("ended"):
                ev = candidate
                break
        if ev is None:
            ev = self._event(name)
        ev.update(ok=ok, error=err, ended=True,
                  wall_s=round(__import__("time").perf_counter()
                               - self._call_t0.get(name, 0.0), 3))

    def on_final_answer(self, text: str) -> None:
        if text and text.strip():
            self.answers.append(text.strip())

    def on_usage(self, usage: Dict[str, int]) -> None:
        try:
            self.tokens += int(usage.get("total_tokens", 0) or 0)
        except (TypeError, ValueError):
            pass

    def on_finished(self) -> None:
        pass

    def confirm(self, message: str) -> bool:
        return True  # 克隆工作区内操作，自动确认

    def ask_user(self, prompt: str) -> Optional[str]:
        return None  # 回放会话不打断用户：模型收不到答案会自己兜底

    def on_error(self, message: str) -> None:
        self.errors.append(message)

    def on_log(self, line: str) -> None:
        pass


def _brief(args: Any) -> str:
    if not isinstance(args, dict):
        return ""
    return " ".join(f"{k}={str(v)[:40]}" for k, v in list(args.items())[:4])


def _replay_config(cfg):
    """把派生的 AgentConfig 收敛为“只跑任务本身”的回放配置。

    RSI 回放/编辑/选择都发生在克隆工作区里。若继承主会话的 ``rsi_mode``，
    一次普通失败就会在克隆里再起一轮 RSI：单飞锁与每日预算都不共享，既
    烧穿预算，也把行为对比污染成“候选 + 递归自改进”的结果。记忆抽取、
    L4 蒸馏、技能固化和 trace 写入同样会改变证据目录，这里一并关闭。
    """
    cfg.rsi_mode = "off"
    cfg.trace_enabled = False
    cfg.memory_system_enabled = False
    cfg.memory_fact_extract_enabled = False
    cfg.memory_turn_fact_extract_enabled = False
    cfg.rag_auto_ingest = False
    return cfg


def make_executor(llm_factory, config_factory, *, max_iterations: int = 15,
                  session_hooks=None,
                  cancel_checker: Optional[Callable[[], bool]] = None,
                  deadline: float = 0.0) -> Any:
    """构造回放执行器工厂：``executor(workspace, task_text) -> ExecResult dict``。

    ``llm_factory()`` 返回（可共享的）主模型客户端；``config_factory()`` 返回
    基础 AgentConfig（会按回放工作区复制一份）。
    """

    def _executor(workspace: str, task_text: str) -> Dict:
        import time
        from ..agent import Agent

        cfg = _replay_config(config_factory())
        cfg.workspace = workspace
        cfg.max_iterations = int(max_iterations)
        # 回放会话不弹确认/不写用户记忆：只跑任务本身
        cfg.always_confirm_code = False
        cb = _RecordingCallbacks(cancel_checker,
                                 getattr(_executor, "deadline", deadline))
        t0 = time.perf_counter()
        try:
            agent = Agent(llm=llm_factory(), config=cfg, callbacks=cb)
            try:
                answer = agent.run(task_text)
            finally:
                try:
                    agent.close()
                except Exception:
                    pass
        except Exception as exc:
            return {"ok": False, "delivered": False,
                    "error": f"{type(exc).__name__}: {exc}",
                    "trajectory": "\n".join(cb.tool_calls)}
        artifacts = _collect_artifacts(workspace)
        return {
            "ok": True,
            "delivered": bool((answer or "").strip()),
            "answer": answer or "",
            "artifacts": artifacts,
            "trajectory": "\n".join(cb.tool_calls),
            "events": cb.events,
            "tokens": cb.tokens,
            "wall_s": time.perf_counter() - t0,
            "error": "；".join(cb.errors[:5]),
        }

    return _executor


def make_editor(llm_factory, config_factory, *, max_iterations: int = 30,
                cancel_checker: Optional[Callable[[], bool]] = None,
                deadline: float = 0.0):
    """构造编辑器会话工厂：``editor(workspace, mission) -> reply text``。

    编辑器 Agent 的工作区即证据目录（含 harness/、rollouts/ 等）。会话结束后
    返回 Agent 的最终回复文本（内含 <notes>），文件改动已留在磁盘上。
    会话 token 用量挂在工厂函数的 ``last_tokens`` 属性上（run_stage 记账用）。
    """

    def _editor(workspace: str, mission: str) -> str:
        from ..agent import Agent

        cfg = _replay_config(config_factory())
        cfg.workspace = workspace
        cfg.max_iterations = int(max_iterations)
        cfg.always_confirm_code = False
        cb = _RecordingCallbacks(
            cancel_checker, getattr(_editor, "deadline", deadline))
        agent = Agent(llm=llm_factory(), config=cfg, callbacks=cb)
        try:
            reply = agent.run(mission)
        finally:
            try:
                agent.close()
            except Exception:
                pass
        _editor.last_tokens = cb.tokens
        return reply or ""

    _editor.last_tokens = 0
    return _editor


def make_selector(llm_factory, config_factory, *, max_iterations: int = 8,
                  cancel_checker: Optional[Callable[[], bool]] = None,
                  deadline: float = 0.0):
    """构造选择器会话工厂：``selector(mission, candidates_dir) -> reply text``。

    工作区取候选目录的父目录，使 mission 里的 ``candidates/<id>.md`` 可直接
    解析；回执须含 ```choice``` 块。token 用量同 make_editor 挂 ``last_tokens``。
    """

    def _selector(mission: str, candidates_dir: str) -> str:
        from ..agent import Agent

        cfg = _replay_config(config_factory())
        cfg.workspace = str(Path(candidates_dir).resolve().parent)
        cfg.max_iterations = int(max_iterations)
        cfg.always_confirm_code = False
        cb = _RecordingCallbacks(
            cancel_checker, getattr(_selector, "deadline", deadline))
        agent = Agent(llm=llm_factory(), config=cfg, callbacks=cb)
        try:
            reply = agent.run(mission)
        finally:
            try:
                agent.close()
            except Exception:
                pass
        _selector.last_tokens = cb.tokens
        return reply or ""

    _selector.last_tokens = 0
    return _selector


def _collect_artifacts(workspace: str) -> List[str]:
    """列出新增/修改的非目录工件（相对路径，限数量）。

    ReplayRunner 在执行前写入基线清单；没有清单时退化为"所有普通文件"，
    仅兼容旧的自定义执行器。
    """
    from .replay import _BASELINE_FILE as BASELINE

    baseline: Dict[str, List[int]] = {}
    try:
        with open(os.path.join(workspace, BASELINE), encoding="utf-8") as f:
            data = json.load(f)
        if isinstance(data, dict):
            baseline = data
    except Exception:
        pass

    out: List[str] = []
    for root, dirs, files in os.walk(workspace):
        dirs[:] = [d for d in dirs if d not in (".git", "__pycache__",
                                                 ".agent", "knowledge_base",
                                                 "library", "harness", "logs")]
        for f in files:
            if f == BASELINE:
                continue
            path = os.path.join(root, f)
            rel = os.path.relpath(path, workspace).replace(os.sep, "/")
            try:
                st = os.stat(path)
                sig = [st.st_mtime_ns, st.st_size]
            except OSError:
                continue
            if baseline and baseline.get(rel) == sig:
                continue
            out.append(rel)
            if len(out) >= 50:
                return out
    return out
