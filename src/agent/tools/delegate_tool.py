"""delegate_tool：C5 子代理——把有界子任务委托给独立上下文的 agent。

对应设计文档第 3 节 C5（Harness2 sub_agents）与 Phase 3。语义：
    - 子任务在自己的工作区子目录（<workspace>/.delegate/<sub>/）里执行，
      文件写护栏把副作用限制在子目录内；
    - 子 agent 拥有**独立会话/上下文**，只把最终回答返回给调用方——
      「输入大、答案小」的有界调查任务最划算；
    - agent 工厂由 Agent.__init__ 注入（复用同一 llm/config），未注入时
      工具返回明确错误（不静默失败）。
"""
from __future__ import annotations

import os
import shutil
import threading
import time
from typing import Any, Callable, Dict, Optional

from .base import Tool, ToolRegistry, ToolResult

# 子代理嵌套深度上限：子代理的注册表同样会被注入 delegate 工厂，不设上限
# 模型可以「委托一个委托」，每层再套一层上下文与轮数预算，形成无界递归。
MAX_DELEGATE_DEPTH = 2
_depth_local = threading.local()

# 子代理只做“有界调查”，不给调度/再委托/系统命令能力；否则代理链可以
# 在主会话之外创建持久任务或继续下钻，绕开父会话的治理边界。
DELEGATE_TOOL_ALLOW = (
    "file_tools", "code_run", "web_scan", "search_tool",
    "rag_tools", "skill_tools", "long_memory",
)

# ``<workspace>/.delegate/`` 下保留的子任务目录数。每次委托结束都清一次，
# 否则子任务工作区（可能含下载的网页、生成的中间文件）会无限堆积，而它们
# 既不进历史、也不被 RSI 回放克隆（见 rsi/replay.py 的 _CLONE_IGNORE）。
KEEP_DELEGATE_DIRS = 10


def prune_delegate_dirs(workspace: str, keep: int = KEEP_DELEGATE_DIRS) -> int:
    """按 mtime 保留最近 ``keep`` 个子任务目录，其余删除；返回删除数。

    只动 ``<workspace>/.delegate/`` 下的一级子目录，不碰其它路径；任何单点
    失败（权限、正在被占用）都跳过，绝不让清理反过来把委托结果变成错误。
    """
    root = os.path.join(workspace, ".delegate")
    if not os.path.isdir(root):
        return 0
    entries = []
    try:
        names = os.listdir(root)
    except OSError:
        return 0
    for name in names:
        path = os.path.join(root, name)
        try:
            if os.path.isdir(path):
                entries.append((os.path.getmtime(path), path))
        except OSError:
            continue
    entries.sort(reverse=True)
    removed = 0
    for _, path in entries[keep:]:
        try:
            shutil.rmtree(path, ignore_errors=True)
            removed += 1
        except Exception:  # pragma: no cover - 清理失败不影响主流程
            continue
    return removed


def _depth() -> int:
    return int(getattr(_depth_local, "depth", 0) or 0)


class _SilentCallbacks:
    """子代理专用 callbacks：静默 UI 输出，只保留两条必须穿透的通道。

    复用父 callbacks 会把子代理的流式正文、工具气泡、计划面板、技能建议、
    错误提示全部串进父对话——用户看到两套交织的气泡，既看不懂哪条属于谁，
    子代理的 ``on_finished`` 还会复位父 UI 的「思考中」状态。

    保留穿透的两条：
      - ``is_cancelled``：用户点「终止对话」必须能停掉正在跑的子代理；
      - ``confirm``：危险操作的安全闸门不能被子代理绕过，否则「把删文件
        的活委托给子代理」就成了一条免确认的提权路径。
    ``ask_user`` 返回 None：子代理不能弹框打断用户，缺信息就地兜底。
    """

    def __init__(self, parent: Any) -> None:
        self._parent = parent

    def is_cancelled(self) -> bool:
        try:
            return bool(self._parent.is_cancelled())
        except Exception:
            return False

    def confirm(self, message: str) -> bool:
        try:
            return bool(self._parent.confirm(f"[子代理] {message}"))
        except Exception:
            return False

    def ask_user(self, prompt: str) -> Optional[str]:
        return None

    def on_content(self, text: str) -> None: ...
    def on_reasoning(self, text: str) -> None: ...
    def on_tool_start(self, name: str, args: Dict[str, Any]) -> None: ...
    def on_tool_end(self, name: str, result: Any) -> None: ...
    def on_log(self, line: str) -> None: ...
    def on_usage(self, usage: Dict[str, int]) -> None: ...
    def on_token_speed(self, total_tokens: int, speed: float) -> None: ...
    def on_skill_suggested(self, skill: Any) -> None: ...
    def on_plan_updated(self, plan: Any) -> None: ...
    def on_error(self, message: str) -> None: ...
    def on_context_shrunk(self, summary: str, reason: str) -> None: ...
    def on_finished(self) -> None: ...
    def on_final_answer(self, text: str) -> None: ...


class DelegateTool(Tool):
    name = "delegate_tool"
    description = (
        "Delegate a bounded sub-task to a fresh agent that runs in its own "
        "context window and returns ONLY its final answer. Use for bounded "
        "investigations whose input is large and whose answer is small "
        "(e.g. 'scan these files and report which ones define function X'). "
        "The sub-agent works in a scratch subdirectory of the workspace and "
        "cannot see this conversation."
    )
    destructive = False
    parameters = {
        "type": "object",
        "properties": {
            "task": {
                "type": "string",
                "description": "The self-contained sub-task with everything the sub-agent needs to know.",
            },
            "subdir": {
                "type": "string",
                "description": "Optional scratch subdirectory name (defaults to a timestamped one).",
            },
        },
        "required": ["task"],
    }

    config: Any
    registry: ToolRegistry

    def bind(self, config: Any, registry: ToolRegistry) -> None:
        self.config = config
        self.registry = registry

    def run(self, task: str = "", subdir: str = "") -> ToolResult:
        task = str(task or "").strip()
        if not task:
            return ToolResult(False, error="task must not be empty")
        factory = getattr(self.registry, "_delegate_factory", None)
        if not callable(factory):
            return ToolResult(
                False,
                error="delegation unavailable: no agent factory injected "
                      "(registry._delegate_factory is unset)")
        if _depth() >= MAX_DELEGATE_DEPTH:
            return ToolResult(
                False,
                error=f"delegation depth limit reached ({MAX_DELEGATE_DEPTH}): "
                      "do the work yourself instead of delegating again")
        try:
            return factory(task, subdir)
        except Exception as exc:
            return ToolResult(
                False, error=f"delegate_tool failed: {type(exc).__name__}: {exc}")


def default_subdir(subdir: str) -> str:
    """子任务工作目录名：白名单字符 + 时间戳，拒绝路径穿越。"""
    safe = "".join(c for c in str(subdir or "").strip()
                   if c.isalnum() or c in "-_")[:40]
    return safe or f"task-{int(time.time())}"


def make_delegate_factory(parent_agent: Any) -> Callable[[str, str], ToolResult]:
    """构造注入 ToolRegistry 的委托工厂：用父 agent 的 llm/config 派生子 agent。

    子代理与父共享同一个 llm 客户端（本地后端再加载一份模型会翻倍显存），
    因此本地推理时子代理会与主对话争 ``_gen_lock``——这是有意的取舍：委托
    本就用于「输入大、答案小」的调查，不该在主对话正忙时高频发起。
    """

    def _factory(task: str, subdir: str = "") -> ToolResult:
        import copy

        from ..agent import Agent

        cfg = copy.copy(parent_agent.config)
        cfg.workspace = os.path.join(cfg.workspace, ".delegate",
                                     default_subdir(subdir))
        # 子任务给一半轮数预算，防子代理无限拖长主任务
        cfg.max_iterations = max(
            3, min(int(getattr(cfg, "max_iterations", 15) or 15) // 2, 20))
        callbacks = _SilentCallbacks(parent_agent.callbacks)
        child_registry = ToolRegistry(
            config=cfg, callbacks=callbacks, only=DELEGATE_TOOL_ALLOW)
        child = Agent(llm=parent_agent.llm, config=cfg, callbacks=callbacks,
                      tool_registry=child_registry)
        _depth_local.depth = _depth() + 1
        try:
            answer = child.run(task)
        finally:
            _depth_local.depth = _depth() - 1
            try:
                child.close()
            except Exception:
                pass
            # 清理过期的子任务工作区（保留最近 KEEP_DELEGATE_DIRS 个）。
            try:
                prune_delegate_dirs(parent_agent.config.workspace)
            except Exception:  # pragma: no cover - 清理失败不影响委托结果
                pass
        if not (answer or "").strip():
            return ToolResult(False, error="sub-agent returned no answer")
        label = default_subdir(subdir)
        return ToolResult(
            True,
            output=(f"[delegate:{label}] 以下是子代理二手结论，关键事实请自行核验：\n"
                    f"{answer}"))

    return _factory
