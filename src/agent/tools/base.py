"""Tool base class, registry, and exports."""
from __future__ import annotations

import concurrent.futures
import contextvars
import inspect
import json
import logging
import os
import threading
import time
import uuid
import weakref
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional

from ..config import AgentConfig

# 故障注入：仅通过 BASE_AGENT_FAILPOINTS 环境变量启用，格式
# {"tool_name:before": {"delay": 0.1, "error": "boom", "rate": 1.0}}
# 供 CI/预发验证重试、取消与降级路径；生产不设置时零开销。
def _load_failpoints() -> Dict[str, Dict[str, Any]]:
    try:
        raw = os.environ.get("BASE_AGENT_FAILPOINTS", "")
        data = json.loads(raw) if raw else {}
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


_FAILPOINTS = _load_failpoints()


def _failpoint(name: str, stage: str) -> None:
    import random

    fp = _FAILPOINTS.get(f"{name}:{stage}") or {}
    if not fp:
        return
    if float(fp.get("rate", 1.0)) < random.random():
        return
    delay = float(fp.get("delay", 0) or 0)
    if delay > 0:
        cancel_check = current_cancel_check()
        deadline = time.monotonic() + delay
        while time.monotonic() < deadline:
            if callable(cancel_check) and cancel_check():
                raise ToolCancelled("cancelled during injected delay")
            time.sleep(min(0.05, deadline - time.monotonic()))
    err = str(fp.get("error", "") or "")
    if err:
        raise RuntimeError(f"[failpoint:{name}:{stage}] {err}")

logger = logging.getLogger(__name__)

# 工具执行的横切上下文。用 ContextVar 而不是给 Tool.run 加参数：保持所有
# 现有工具签名不变，同时让工具在写入前能查询用户取消/父 deadline。
_cancel_check_var: contextvars.ContextVar = contextvars.ContextVar(
    "agent_tool_cancel_check", default=None)
_deadline_var: contextvars.ContextVar = contextvars.ContextVar(
    "agent_tool_deadline", default=None)


def current_cancel_check():
    return _cancel_check_var.get()


def current_deadline():
    return _deadline_var.get()


class ToolCancelled(RuntimeError):
    """工具在执行中观察到用户取消。"""


def raise_if_cancelled() -> None:
    """工具在关键副作用前调用：命中取消立即中断，不再落盘。"""
    check = current_cancel_check()
    if callable(check):
        try:
            if check():
                raise ToolCancelled("用户取消了工具执行")
        except ToolCancelled:
            raise
        except Exception:
            pass


def set_tool_execution_context(cancel_check=None, deadline=None):
    return (_cancel_check_var.set(cancel_check),
            _deadline_var.set(deadline))


def reset_tool_execution_context(tokens) -> None:
    for var, token in zip((_cancel_check_var, _deadline_var), tokens or ()):
        try:
            var.reset(token)
        except ValueError:
            pass

# 工具参数由模型提供，可能携带密钥/token/MCP env；日志与异常回执里不能
# 原样落盘（UI 的 kernel debug log 也走同一条 logger）。
_SENSITIVE_KEY = ("key", "token", "secret", "password", "auth",
                  "credential", "env", "cookie", "_raw_arguments")


def _redact_args(args: Any) -> Dict[str, Any]:
    """给日志用的参数摘要：敏感键打码、其余截断，避免整份参数落日志。"""
    if not isinstance(args, dict):
        return {"_": f"<{type(args).__name__}>"}
    out: Dict[str, Any] = {}
    for k, v in args.items():
        key = str(k)
        if any(s in key.lower() for s in _SENSITIVE_KEY):
            out[key] = f"<redacted:{type(v).__name__}>"
        else:
            s = str(v)
            out[key] = s[:120] + ("…" if len(s) > 120 else "")
    return out


@dataclass
class ToolResult:
    success: bool
    output: str = ""
    error: str = ""
    # 仅 UI 使用的旁路数据（如检索命中的文档切片），**绝不进模型上下文**：
    # to_message() 只返回 output/error，内核回灌与历史落盘都走它。
    attachments: List[Dict[str, Any]] = field(default_factory=list)
    # 控制流信号而非任务失败：内核据此跳过失败记账/换方案提示。
    cancelled: bool = False
    deadline_exceeded: bool = False

    def to_message(self) -> str:
        if self.success:
            return self.output
        return f"ERROR: {self.error}" if self.error else "ERROR: unknown"


class Tool:
    name: str = ""
    description: str = ""
    parameters: Dict[str, Any] = {}
    # destructive marks tools that *can* affect the system or files outside the
    # workspace. Workspace-locked file ops set this False (they cannot escape).
    destructive: bool = False
    # 编排声明：True = 可与其他工具并行（只读工具）；默认 False 保守。
    # dispatcher 的硬编码名单仍作兼容默认，工具显式声明后优先。
    parallel_safe: bool = False
    # 通用重试：仅对声明的工具生效，错误文本命中 retry_on 正则时最多重试
    # max_retries 次（指数退避 0.5/1/2s）。工具内部已有重试的不声明。
    retry_on: str = ""
    max_retries: int = 0
    # 治理声明：timeout_s 为 0 表示工具自管；permission_domains 用于最小权限
    # 审计；idempotent=False 的工具绝不自动重试（防重复副作用）。
    timeout_s: float = 0.0
    permission_domains: frozenset = frozenset()
    idempotent: bool = False

    def run(self, **kwargs) -> ToolResult:  # pragma: no cover - abstract
        raise NotImplementedError

    def should_confirm(self, args: Dict[str, Any]) -> bool:
        """Return True if this invocation needs user confirmation before running.

        Default policy: confirm iff `self.destructive` is set. Override for
        finer-grained control (e.g. confirm only when args target paths outside
        the workspace). Operations confined to the workspace never need
        confirmation, since they cannot harm the system or other files.
        """
        return self.destructive

    def schema(self) -> Dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }


class AliasTool(Tool):
    """同一实现的另一个名字。

    用于把 base-agent 的原生工具名对齐 GenericAgent 的原子工具命名
    （``file_modify`` → ``file_patch``、``webexec_js`` → ``web_execute_js``），
    不复制任何实现。schema 与 target 完全一致，因此不会产生行为分叉。
    """

    def __init__(self, target_name: str, alias: str, description: str = ""):
        self._target_name = target_name
        self.name = alias
        self.description = description or ""
        self.destructive = False

    def bind(self, config: "AgentConfig", registry: "ToolRegistry") -> None:
        self.config = config
        self.registry = registry

    @property
    def parameters(self) -> Dict[str, Any]:
        t = self.registry.get(self._target_name) if self.registry else None
        return getattr(t, "parameters", {}) or {"type": "object", "properties": {}}

    def should_confirm(self, args: Dict[str, Any]) -> bool:
        t = self.registry.get(self._target_name) if self.registry else None
        return bool(t.should_confirm(args)) if t else False

    def run(self, **kwargs) -> ToolResult:
        if not self.registry:
            return ToolResult(False, error=f"alias {self.name} not bound")
        return self.registry.execute(self._target_name, kwargs)


class _FanoutTool(Tool):
    """把多个原子工具合并成一个「门面」工具：``op`` 参数分发到子工具。

    用于按用户要求把一组同域工具收敛成单个工具（file_* → file_tools、
    memory_* → long_memory、skill_* → skill_tools、rag_* → rag_tools）。
    子类只需声明合并后的 ``name`` / ``description`` / ``parameters``，并
    在 ``__init__`` 里填 ``self._sub_tools = {op: 子工具实例}``。

    关键语义：
    - ``bind`` 会同时给所有子工具 bind（它们各自持有 config/registry 引用）；
    - ``should_confirm`` 按 op 分发到子工具（保留 rag_ingest 的破坏性确认、
      memory clear/delete_entity 的确认等细粒度策略）；
    - ``run`` 按 op 分发，子工具抛 TypeError（参数错误）时转成可读的错误，
      而不是被 execute() 误报成「工具内部缺陷」。

    参数隔离（合并工具的核心风险）：所有子工具的参数被平铺进**同一张**
    schema 表。若不校验，模型把 A op 的参数误传给 B op 时，带 ``**kwargs``
    的子工具会静默吞掉（模型以为生效），不带 ``**kwargs`` 的会抛 TypeError，
    行为不一致。因此子类声明 ``_op_params``：每个 op 允许的参数名集合，
    分发前统一拒绝越界参数并给出该 op 的正确参数表。
    """

    _op_key = "op"
    _sub_tools: Dict[str, Tool] = {}
    # 子类声明：{op: 该 op 允许的参数名集合}（不含 op 本身）
    _op_params: Dict[str, Any] = {}
    # 子类可选：合并前原子工具自身 op 参数的旧值域 → 提示如何改写成新形态。
    # 例：memory_graph(op="clear") → long_memory(op="graph", action="clear")
    _legacy_op_hints: Dict[str, str] = {}

    def bind(self, config: "AgentConfig", registry: "ToolRegistry") -> None:
        self.config = config
        self.registry = registry
        for sub in self._sub_tools.values():
            sub.bind(config, registry)

    def should_confirm(self, args: Dict[str, Any]) -> bool:
        op = str((args or {}).get(self._op_key, "") or "").strip().lower()
        sub = self._sub_tools.get(op)
        if sub is not None:
            return sub.should_confirm(args)
        return bool(self.destructive)

    def _validate_params(self, op: str, supplied: Dict[str, Any]):
        """拒绝不属于该 op 的参数；返回 ToolResult 错误或 None。"""
        allowed = self._op_params.get(op)
        if allowed is None:
            return None  # 子类未声明 → 不做白名单（保持宽松）
        extra = set(supplied) - set(allowed) - {self._op_key}
        if extra:
            return ToolResult(
                False,
                error=(f"Invalid arguments for {self._op_key}={op!r}: "
                       f"unexpected parameter(s) {', '.join(sorted(extra))}. "
                       f"For op={op!r} use only: {', '.join(sorted(allowed))}. "
                       f"(其它 op 的参数不能混用)"),
            )
        return None

    def _unknown_op_error(self, op: str) -> ToolResult:
        hint = self._legacy_op_hints.get(op)
        detail = (f"unknown {self._op_key} {op!r}; valid ops: "
                  f"{', '.join(sorted(self._sub_tools))}")
        if hint:
            # 合并前该值曾是某个原子工具自己的 op 值（如 clear / list），
            # 直接告诉模型新形态，避免它反复用旧值重试。
            detail += f"。{hint}"
        return ToolResult(False, error=detail)

    def run(self, op: str = "", **kwargs) -> ToolResult:
        op = str(op or "").strip().lower()
        sub = self._sub_tools.get(op)
        if sub is None:
            return self._unknown_op_error(op)
        err = self._validate_params(op, kwargs)
        if err is not None:
            return err
        try:
            return sub.run(**kwargs)
        except TypeError as e:
            # 子工具因缺参抛 TypeError：转成与 execute 签名预检一致的
            # 「Invalid arguments」措辞，避免被上层误读成「工具内部缺陷」。
            return ToolResult(
                False,
                error=f"Invalid arguments for {self._op_key}={op!r}: {e}",
            )


# ---------------------------------------------------------------------------
# 向后兼容别名：把合并前的旧工具名路由到新的门面工具 + 固定 op。
#
# 设计要点（模型可见面 vs 执行面分离）：
# - 这些别名**不进 schemas()/names()**：LLM 只看到 12 个合并工具，不会因
#   新旧两套名字混淆，也不重复占用 schema token。
# - 但已落盘的会话历史、L3 SOP / 技能里记录的旧调用，以及既有测试脚本，
#   仍可通过 get()/execute() 命中，避免「工具重命名后历史数据全部失效」。
# - should_confirm 委托给门面工具（按 op 分发到原子工具），因此 rag_ingest /
#   graph clear 等破坏性操作的确认策略不因合并而丢失。
# - webexec_js 按本次需求**彻底删除**（其渲染能力已并入 web_scan 的
#   render=true），刻意不设别名。
# ---------------------------------------------------------------------------
# (旧名, 门面工具名, 固定 op, 旧参数中需要改名的键, 需要从旧参数里丢弃的键)
_LEGACY_ALIASES = [
    ("file_read", "file_tools", "read", {}, ()),
    ("file_write", "file_tools", "write", {}, ()),
    ("file_append", "file_tools", "append", {}, ()),
    ("file_modify", "file_tools", "modify", {}, ()),
    ("file_patch", "file_tools", "patch", {}, ()),
    ("file_list", "file_tools", "list", {}, ()),
    ("file_delete", "file_tools", "delete", {}, ()),
    ("file_move", "file_tools", "move", {}, ()),
    ("file_copy", "file_tools", "copy", {}, ()),
    ("file_search", "file_tools", "search", {}, ()),
    ("memory_graph", "long_memory", "graph", {"op": "action"}, ()),
    ("memory_search", "long_memory", "search", {}, ()),
    ("skill_search", "skill_tools", "search", {}, ("op",)),
    ("skill_load", "skill_tools", "load", {}, ()),
    ("skill_semantic_search", "skill_tools", "semantic_search", {}, ()),
    ("skill_save", "skill_tools", "save", {}, ()),
    ("rag_search", "rag_tools", "search", {}, ()),
    ("rag_outline", "rag_tools", "outline", {}, ()),
    ("rag_status", "rag_tools", "status", {}, ()),
    ("rag_ingest", "rag_tools", "ingest", {}, ()),
]


class _LegacyAliasTool(Tool):
    """旧工具名的兼容入口：把调用规范化后交给门面工具执行。

    本身不出现在 schemas/names 里（``_legacy=True``），只服务于 get/execute。
    """

    _legacy = True

    def __init__(self, old_name: str, facade: str, op: str,
                 renames: Dict[str, str], drop: tuple):
        self.name = old_name
        self._facade = facade
        self._op = op
        self._renames = dict(renames)
        self._drop = tuple(drop)
        self.destructive = False
        self.description = f"(legacy alias) use {facade}(op={op!r}) instead."
        self.parameters = {"type": "object", "properties": {}}

    def bind(self, config: "AgentConfig", registry: "ToolRegistry") -> None:
        self.config = config
        self.registry = registry

    def _normalize(self, args: Dict[str, Any]) -> Dict[str, Any]:
        out: Dict[str, Any] = {}
        for k, v in (args or {}).items():
            if k in self._drop:
                continue
            if k == "op":
                # 旧调用的 op 是「原子工具自己的 op」（如 memory_graph 的
                # create_entity）：有改名规则就保留为 action，否则丢弃
                # （门面工具的 op 由 self._op 覆盖）。
                if "op" in self._renames:
                    out[self._renames["op"]] = v
                continue
            out[self._renames.get(k, k)] = v
        out["op"] = self._op
        return out

    def should_confirm(self, args: Dict[str, Any]) -> bool:
        facade = self.registry.get(self._facade)
        return facade.should_confirm(self._normalize(args)) if facade else False

    def run(self, **kwargs) -> ToolResult:
        return self.registry.execute(self._facade, self._normalize(kwargs))


class _AuxLLMProxy:
    """辅助模型懒解析代理（KG 查询期关键词抽取用）。

    每次调用都通过 getter 取当前辅助模型实例（UI 可随时加载/卸载）；
    未加载时 ``available`` 为 False、``batch_chat`` 返回空输出——KG 抽取
    降级（回退原始 query 向量）而不让检索崩溃。
    """

    def __init__(self, getter):
        self._getter = getter

    def _client(self):
        try:
            client = self._getter() if callable(self._getter) else None
            return client
        except Exception:
            return None

    @property
    def available(self) -> bool:
        return self._client() is not None

    def batch_chat(self, *args, **kwargs):
        client = self._client()
        if client is None:
            return [""]
        return client.batch_chat(*args, **kwargs)

    def __bool__(self) -> bool:
        return self._client() is not None

    def __repr__(self) -> str:
        return f"_AuxLLMProxy(loaded={self.available})"


class ToolRegistry:
    # run 的 Signature 缓存（按工具类）：工具集注册后固定，没必要每次
    # execute() 都重新构造 Signature 对象。
    # WeakKeyDictionary：类键弱引用——测试套件/cli 动态生成的工具子类被
    # 回收时缓存条目随之消失（旧实现是普通 dict，只增不减，长跑进程里
    # 每个临时子类泄露一条 Signature）。
    _signature_cache: "weakref.WeakKeyDictionary[type, inspect.Signature]" = (
        weakref.WeakKeyDictionary()
    )

    def __init__(self, config: AgentConfig, callbacks: "Any",
                 aux_llm_getter: "Any" = None, llm_getter: "Any" = None, *,
                 only: Optional[Sequence[str]] = None,
                 connect_mcp: bool = True):
        self.config = config
        self.callbacks = callbacks
        self._owner_id = uuid.uuid4().hex[:12]  # shutdown 只回收本 registry 的进程
        # 辅助模型客户端惰性获取器：由 Agent 注入（aux 在运行时才加载/可卸载），
        # RAG 工具用它把检索分片交给辅助模型先归纳精简。为 None 时跳过精简。
        self._aux_llm_getter = aux_llm_getter
        # 主模型惰性 getter：Knowledge Wiki 在辅助模型不可用时用它做隔离 KV 兜底。
        self._llm_getter = llm_getter
        # ``only``：只注册这些工具（RSI 编辑器/选择器会话用——它们只需要
        # file_tools，不该拿到 shell/code/RAG，也不必为每次会话新建 RAG 引擎）。
        # None = 全量注册。``connect_mcp``：后台会话（回放/编辑）不连 MCP——
        # 否则每次回放都会拉起一套 MCP 子进程且无人回收。
        self._only = set(only) if only is not None else None
        self._connect_mcp_enabled = bool(connect_mcp)
        self.config.ensure_workspace()
        self._tools: Dict[str, Tool] = {}
        self._mcp_clients: list = []  # MCPClient instances, for cleanup
        self._rag_engine = None  # lazy-initialized RAGEngine
        # 保护懒初始化的重资源单例（SkillRetriever / LongTermMemory）：
        # agent 线程与 UI 线程可能并发首次调用。
        self._singleton_lock = threading.RLock()
        self._retriever_lock = self._singleton_lock
        self._register_defaults()

    # ------------------------------------------------------------------
    def _register_defaults(self) -> None:
        from .file_ops import FileToolsTool
        from .code_run import CodeRunTool
        from .shell_run import ShellRunTool
        from .web import WebScanTool
        from .search import SearchTool
        from .doc_search import DocSearchTool
        from .interact import AskUserTool
        from .memory import LongMemoryTool
        from .skill_search import SkillToolsTool
        from .checkpoint import UpdateWorkingCheckpointTool, StartLongTermUpdateTool
        from .plan import UpdatePlanTool
        from .schedule_tool import ScheduleTool
        from .delegate_tool import DelegateTool

        tools_to_register = [
            # 合并后的门面工具（op 参数分发）
            FileToolsTool(),          # read/write/append/modify/patch/list/delete/move/copy/search
            LongMemoryTool(),         # graph/search
            SkillToolsTool(),         # search/load/semantic_search/save
            CodeRunTool(),
            ShellRunTool(),
            WebScanTool(),            # 唯一 web 抓取工具（含 render=true 浏览器渲染）
            # 多引擎并发聚合搜索：模型没有 URL、需要最新/多来源信息时用
            SearchTool(),
            # 长文档问答：标题优先语义切片 + ColBERT 残差量化 + MaxSim 召回
            DocSearchTool(),
            AskUserTool(),
            # 定时任务：对话直接创建/管理 cron/interval/一次性任务
            ScheduleTool(),
            # 沉淀态原子工具（对齐 GenericAgent）
            UpdateWorkingCheckpointTool(),
            StartLongTermUpdateTool(),
            # 规划态原子工具：目标 + 路径的一等公民表示
            UpdatePlanTool(),
            # C5 子代理：有界子任务委托（独立上下文，只回答案；见 rsi 设计）
            DelegateTool(),
        ]

        # 精简注册：只保留调用方点名的工具（None = 全量）。
        if self._only is not None:
            tools_to_register = [t for t in tools_to_register if t.name in self._only]
        for t in tools_to_register:
            t.bind(self.config, self)
            self._tools[t.name] = t

        # web_search 是 search_tool 的兼容别名：系统提示与用户口语常用这个名字。
        # 与其它兼容别名一样不进 schemas()/names()，模型只看到一个搜索工具，
        # 但历史会话/技能里写成 web_search 的调用仍能命中。
        if "search_tool" in self._tools:
            web_search = AliasTool("search_tool", "web_search",
                                   "Alias for search_tool (web search).")
            web_search._legacy = True  # type: ignore[attr-defined]
            web_search.bind(self.config, self)
            self._tools["web_search"] = web_search
        if "doc_search_tool" in self._tools:
            doc_search = AliasTool("doc_search_tool", "doc_search",
                                   "Alias for doc_search_tool.")
            doc_search._legacy = True  # type: ignore[attr-defined]
            doc_search.bind(self.config, self)
            self._tools["doc_search"] = doc_search

        # Register RAG tools（rag_tools 在这里注册，别名要等它就绪）
        # 精简注册且未点名 rag_tools 时跳过：RAGEngine 在这里同步构造，
        # 编辑器/选择器会话不需要它。
        if self._only is None or "rag_tools" in self._only:
            self._register_rag_tools()

        # 向后兼容别名：注册进 _tools（get/execute 能命中），但带 _legacy
        # 标记，不进 schemas()/names()——模型只看到合并后的工具集。
        for old, facade, op, renames, drop in _LEGACY_ALIASES:
            if facade in self._tools and old not in self._tools:
                a = _LegacyAliasTool(old, facade, op, renames, drop)
                a.bind(self.config, self)
                self._tools[old] = a

        # Register MCP tools from configured servers
        if self._connect_mcp_enabled:
            self._register_mcp_tools()

    def _register_mcp_tools(self) -> None:
        """Connect to configured MCP servers and register their tools.

        连接移到 daemon 后台线程：旧实现在构造函数里同步 `client.start()`
        （握手 timeout，默认 30s）+ `list_tools()`（再等一个 timeout），且
        `ToolRegistry.__init__` 跑在 **UI 主线程**（_rebuild_agent）——配置
        N 个 server 最坏 N×60s 冻结整个界面。改为后台连接：注册表先以内置
        工具可用，MCP 就绪后一次性并入（dict.update 原子），并通过
        ``on_mcp_tools_changed`` 回调让内核失效 schema 缓存（下一轮生效）。
        """
        mcp_servers = getattr(self.config, "mcp_servers", None) or []
        if not mcp_servers:
            return

        import threading
        threading.Thread(target=self._connect_mcp_servers, args=(mcp_servers,),
                         daemon=True, name="mcp-connect").start()

    def _drop_mcp_client(self, client) -> None:
        """异常路径回收 MCP 连接，避免 stdio 子进程/HTTP 会话泄漏。"""
        if client is None:
            return
        try:
            if client in self._mcp_clients:
                self._mcp_clients.remove(client)
        except Exception:
            pass
        try:
            client.stop()
        except Exception:
            pass

    def _connect_mcp_servers(self, mcp_servers: list) -> None:
        from .mcp_client import MCPClient, MCPError
        from .mcp_tool import MCPTool

        for server_cfg in mcp_servers:
            if not isinstance(server_cfg, dict):
                continue
            name = server_cfg.get("name", "")
            command = server_cfg.get("command", "")
            url = server_cfg.get("url", "")
            if not name or (not command and not url):
                # server_cfg 可能含 mcp_servers[].env / headers（整份 API
                # key/token），日志里只打印键名，绝不打印值。
                logger.warning(
                    "MCP server config missing name or command/url (keys=%s)",
                    list(server_cfg.keys()))
                continue

            client = None
            try:
                # command → stdio 子进程（旧配置，继续兼容）；url → fastmcp
                # 的 streamable-HTTP（默认）或 SSE 远程 server。transport /
                # headers / cwd / timeout 均为可选。
                client = MCPClient(
                    name=name,
                    command=command,
                    args=server_cfg.get("args", []),
                    env=server_cfg.get("env"),
                    timeout=float(server_cfg.get("timeout") or 30.0),
                    url=url,
                    transport=server_cfg.get("transport"),
                    headers=server_cfg.get("headers"),
                    cwd=server_cfg.get("cwd"),
                )
                client.start()
                self._mcp_clients.append(client)

                # 先并进 staging dict，最后一次性 update 进注册表：后台线程
                # 逐键写 `self._tools` 会与 worker 线程的 dispatch/schemas 读
                # 交错（半注册状态）。dict.update 单调用原子，读侧只会看到
                # 「全有或全无」。
                staged = {}
                registered = 0
                for tool_def in client.list_tools():
                    t = MCPTool(client, tool_def)
                    if not t.name:
                        continue
                    candidate = t.name
                    if candidate in self._tools or candidate in staged:
                        # 重名不再静默吞掉：用确定性命名空间保留第二个工具。
                        safe_server = ("".join(
                            c if c.isalnum() else "_" for c in name))[:40] or "server"
                        candidate = f"mcp__{safe_server}__{candidate}"
                        suffix = 2
                        while candidate in self._tools or candidate in staged:
                            candidate = f"mcp__{safe_server}__{t.name}_{suffix}"
                            suffix += 1
                        logger.warning(
                            "MCP tool %s from server '%s' renamed to %s "
                            "(name collision)", t.name, name, candidate)
                        t.name = candidate
                    t.bind(self.config, self)
                    staged[candidate] = t
                    registered += 1
                    logger.info("MCP tool registered: %s (server: %s)", candidate, name)
                if registered == 0:
                    # 一个工具都没注册上（全重名 / server 暴露空列表）→ 这条
                    # 连接（stdio 子进程 / HTTP 会话 + 后台 event loop 线程）
                    # 纯属白占。立刻停掉并不留在 _mcp_clients 里，否则要挂到
                    # shutdown 才回收。
                    logger.warning(
                        "MCP server '%s' 未注册任何工具（重名或空列表），停止该 server",
                        name,
                    )
                    self._mcp_clients.remove(client)
                    try:
                        client.stop()
                    except Exception:
                        pass
                    continue
                if staged:
                    self._tools.update(staged)
                    cb = getattr(self, "on_mcp_tools_changed", None)
                    if callable(cb):
                        try:
                            cb()
                        except Exception as e:
                            logger.warning("MCP tools-changed callback error: %s", e)
            except MCPError as e:
                logger.warning("MCP server '%s' init failed: %s", name, e)
                self._drop_mcp_client(client)
            except Exception as e:
                logger.warning("MCP server '%s' unexpected error: %s", name, e)
                self._drop_mcp_client(client)

    def _register_rag_tools(self) -> None:
        """Initialize RAG engine and register RAG tools."""
        kb = getattr(self.config, "knowledge_base", "") or ""
        # If knowledge_base is not explicitly set, default to
        # <workspace>/knowledge_base so that RAG tools are available out of
        # the box when users place documents there (or have previously
        # synced knowledge).  Without this, the agent never registers RAG
        # tools and cannot discover the local knowledge base.
        if not kb:
            kb = os.path.join(self.config.workspace, "knowledge_base")
            logger.info(
                "RAG: knowledge_base not configured, defaulting to %s", kb
            )

        # RAG 是可选能力：整段初始化（建目录 + 构造引擎 + 注册工具）都必须
        # 包在 try 里。否则知识库路径不可创建/引擎构造失败时，异常会冒泡到
        # ToolRegistry.__init__ → Agent 构造失败 → 文件读写、shell、web 等
        # **所有**工具一起失效。
        try:
            # Create the directory if it doesn't exist so that RAGEngine
            # initialization doesn't fail on a missing path.
            os.makedirs(kb, exist_ok=True)

            from ..rag.engine import RAGEngine, effective_embedding_model
            from ..rag.vector_store import DEFAULT_RERANK_MODEL
            from .rag_tool import RagToolsTool

            # 打印 RAG 管线「实际采用」的各模型：local 模式优先 *_local_* 字段，
            # 与 engine 的 effective_embedding_model 同口径；api 模式才用
            # fastembed 网络模型名。否则会出现「日志显示 nomic 实际跑 jina」这类误导。
            _cfg = self.config

            def _prov(field: str, default: str = "local") -> str:
                return str(getattr(_cfg, field, default) or default).strip().lower()

            # embedding：local → local_embedding_model；api → rag_embedding_model
            if _prov("embedding_provider") == "local":
                _emb_model = getattr(_cfg, "local_embedding_model", "") or ""
                _emb_prov = "local"
            else:
                _emb_model = getattr(_cfg, "rag_embedding_model", "nomic-ai/nomic-embed-text-v1.5-Q")
                _emb_prov = "api"
            if not _emb_model:
                _emb_model = "nomic-ai/nomic-embed-text-v1.5-Q"

            # reranker：local → local_reranker_model；api → rag_rerank_model
            if _prov("reranker_provider") == "local":
                _rr_model = getattr(_cfg, "local_reranker_model", "") or ""
                _rr_prov = "local"
            else:
                _rr_model = getattr(_cfg, "rag_rerank_model", "BAAI/bge-reranker-v2-m3-int8")
                _rr_prov = "api"
            _rr_enabled = bool(getattr(_cfg, "rag_rerank_enabled", True))

            # pdf 解析引擎 / OCR 后端+模型 / VLM
            _pdf = getattr(_cfg, "rag_pdf_engine", "docling") or "docling"
            _ocr_engine = getattr(_cfg, "rag_ocr_engine", "mlx-vlm") or "mlx-vlm"
            _ocr_model = getattr(_cfg, "rag_ocr_model_name", "") or ""
            _ocr = f"{_ocr_engine} / {_ocr_model}" if _ocr_model else _ocr_engine
            if _prov("vlm_provider") == "local":
                _vlm = getattr(_cfg, "local_vlm_model", "") or "(本地默认)"
            else:
                _vlm = "api (云端)"

            logger.info(
                "RAG: initializing engine\n"
                "  workspace : %s\n"
                "  kb        : %s\n"
                "  embedding : %s  [provider=%s]\n"
                "  reranker  : %s  [provider=%s, %s]\n"
                "  pdf       : %s\n"
                "  ocr       : %s\n"
                "  vlm       : %s",
                self.config.workspace, kb,
                _emb_model, _emb_prov,
                _rr_model, _rr_prov, "enabled" if _rr_enabled else "disabled",
                _pdf, _ocr, _vlm,
            )
            engine = RAGEngine(
                workspace=self.config.workspace,
                knowledge_base=kb,
                # 多知识分区（JSON；空串 = 单知识库模式）
                rag_partitions=str(getattr(self.config, "rag_partitions", "") or ""),
                rag_multi_decision_mode=bool(getattr(
                    self.config, "rag_multi_decision_mode", False)),
                embedding_model=_emb_model,
                rerank_model=getattr(self.config, "rag_rerank_model",
                                     DEFAULT_RERANK_MODEL),
                rerank_enabled=bool(getattr(self.config, "rag_rerank_enabled", True)),
                # 切片参数此前从未从 config 接线（引擎一直用自身默认 1000/50/5%），
                # rag_chunk_size / rag_chunk_overlap / rag_chunk_overlap_percent
                # 是死配置。补上传参，让切片大小/重叠真正可配置。
                # 单位 = token（估算器已按 bge-small-zh 校准：中文 1 字/token）。
                chunk_size=int(getattr(self.config, "rag_chunk_size", 800)),
                chunk_overlap=int(getattr(self.config, "rag_chunk_overlap", 50)),
                overlap_percent=float(getattr(self.config, "rag_chunk_overlap_percent", 0.05)),
                semantic_threshold=float(getattr(
                    self.config, "rag_chunk_semantic_threshold", 0.55)),
                use_semantic=bool(getattr(self.config, "rag_chunk_semantic", True)),
                # 窗口夹紧用实际生效的本地模型（local 模式取 local_embedding_model），
                # 避免 rag_embedding_model 的遗留值把 800 夹成 bge 的 510。
                clamp_model=effective_embedding_model(self.config),
                # 阈值此前只经 UI 的 configure_local_models 注入模块级全局，
                # 脚本/嵌入式/直接构造 Agent 的路径永远拿到硬编码 0.5。
                # 由引擎自己持有并显式下传（非法值在引擎构造里安全回退）。
                min_similarity=getattr(self.config, "rag_rerank_min_similarity", 0.5),
                # 知识图谱检索策略（naive/local/global/hybrid/mix，spec 第八步）。
                kg_strategy=getattr(self.config, "rag_kg_strategy", "naive"),
                # 三元组抽取方案（llm_raw/llm_pydantic/gliner，构建+检索共用）。
                kg_extractor=getattr(self.config, "rag_kg_extractor", "llm_raw"),
                # 单片抽取上限（prompt 约束 + 入库兜底）。
                kg_max_entities=getattr(self.config, "rag_kg_max_entities", 20),
                kg_max_relations=getattr(self.config, "rag_kg_max_relations", 50),
                kg_max_description_chars=getattr(
                    self.config, "rag_kg_max_description_chars", 100),
                kg_glean=bool(getattr(self.config, "rag_kg_glean_enabled", True)),
                kg_raw_json=bool(getattr(self.config, "rag_kg_llm_raw_json", False)),
                kg_constrained=bool(getattr(
                    self.config, "rag_kg_constrained_decode", True)),
                kg_raw_constrained_json=bool(getattr(
                    self.config, "rag_kg_raw_constrained_json", True)),
                kg_raw_constrained_delim=bool(getattr(
                    self.config, "rag_kg_raw_constrained_delim", False)),
                # 检索阅读模式：解析 Markdown 后旁路普通切片/embedding/向量库。
                # 是否启用由 rag_mode 决定（fast = 极速检索 = 阅读模式）。
                reading_mode=(
                    str(getattr(self.config, "rag_mode", "vector")
                        or "vector").strip().lower() == "fast"),
                reading_quant_bits=int(getattr(
                    self.config, "rag_reading_quant_bits", 4) or 4),
                reading_coarse_k=int(getattr(
                    self.config, "rag_reading_coarse_k", 50) or 50),
                reading_top_n=int(getattr(
                    self.config, "rag_reading_top_n", 3) or 3),
                reading_min_score=float(getattr(
                    self.config, "rag_reading_min_score", 0.61) or 0.0),
                reading_use_ann=bool(getattr(
                    self.config, "rag_reading_use_ann", False)),
                reading_model_dir=str(getattr(
                    self.config, "rag_reading_model_dir", "") or ""),
                reading_chunk_max=int(getattr(
                    self.config, "rag_reading_chunk_max", 3000) or 3000),
                reading_chunk_min=int(getattr(
                    self.config, "rag_reading_chunk_min", 2500) or 2500),
                reading_semantic_threshold=float(getattr(
                    self.config, "rag_reading_semantic_threshold", 0.55)),
                embed_background=bool(getattr(
                    self.config, "rag_embed_background", True)),
                # RAG 检索模式四选一（vector/fast/decision/wiki）+ 决策判定参数。
                rag_mode=str(getattr(self.config, "rag_mode", "vector") or "vector"),
                rag_wiki_dir=str(getattr(self.config, "rag_wiki_dir", "") or ""),
                wiki_two_stage=bool(getattr(
                    self.config, "rag_wiki_two_stage", True)),
                wiki_refine_delay_seconds=float(getattr(
                    self.config, "rag_wiki_refine_delay_seconds", 2.0) or 0),
                wiki_refine_batch=int(getattr(
                    self.config, "rag_wiki_refine_batch", 10) or 10),
                wiki_dream_enabled=bool(getattr(
                    self.config, "rag_wiki_dream_enabled", True)),
                wiki_dream_interval_hours=float(getattr(
                    self.config, "rag_wiki_dream_interval_hours", 24.0) or 0),
                wiki_dream_sample_size=int(getattr(
                    self.config, "rag_wiki_dream_sample_size", 5) or 0),
                wiki_dream_max_patches=int(getattr(
                    self.config, "rag_wiki_dream_max_patches", 10) or 0),
                wiki_aux_llm_getter=getattr(self, "_aux_llm_getter", None),
                wiki_main_llm_getter=getattr(self, "_llm_getter", None),
                rag_decision_model_backend=str(getattr(
                    self.config, "rag_decision_model_backend", "mlx-vlm") or "mlx-vlm"),
                rag_decision_model_path=str(getattr(
                    self.config, "rag_decision_model_path", "") or ""),
                rag_decision_coarse_k=int(getattr(
                    self.config, "rag_decision_coarse_k", 50) or 50),
                rag_decision_use_core_sentences=bool(getattr(
                    self.config, "rag_decision_use_core_sentences", True)),
                rag_decision_core_top=int(getattr(
                    self.config, "rag_decision_core_top", 3) or 3),
                rag_decision_top_n=int(getattr(
                    self.config, "rag_decision_top_n", 5) or 5),
            )
            self._rag_engine = engine
            # KG 查询期关键词抽取用辅助模型：工具注册时已持有 aux_llm_getter，
            # 每次调用取最新实例（辅助模型可能被 UI 加载/卸载）。
            if getattr(self, "_aux_llm_getter", None) is not None:
                engine.set_aux_llm(_AuxLLMProxy(self._aux_llm_getter))

            registered = []
            for t in [RagToolsTool(engine, aux_llm_getter=self._aux_llm_getter)]:
                if t.name not in self._tools:
                    t.bind(self.config, self)
                    self._tools[t.name] = t
                    registered.append(t.name)
            logger.info("RAG: tools registered: %s", ", ".join(registered))
        except Exception as e:
            logger.warning(
                "RAG 工具不可用（其余工具不受影响）: %s: %s", type(e).__name__, e
            )
            return

        # NOTE: auto-ingest is intentionally NOT performed here.
        # _register_rag_tools() runs in ToolRegistry.__init__, which is called
        # from the UI main thread (via _rebuild_agent). Synchronous ingest would
        # block the UI for minutes on first run (model download + parsing +
        # embedding of all files). The UI provides SyncKnowledgeWorker (async,
        # on a background thread) for this purpose. For non-UI usage, call
        # engine.ingest() explicitly after construction.

    def get_rag_engine(self):
        """Return the RAG engine instance, or None if not configured."""
        return self._rag_engine

    def get_skill_index(self):
        """Return the cached keyword SkillIndex (directory skills).

        与 ``get_skill_retriever``（语义检索）分开：这里只做关键词匹配，
        不加载 embedding 模型，适合每轮对话前做「是否有匹配技能」的轻量判断。
        """
        from .skill_search import _get_skill_index

        return _get_skill_index(self.config, self)

    def get_skill_hint_index(self):
        """Return the cached lightweight hint index over ``<workspace>/skills``.

        只读 SKILL.md frontmatter，不加载 embedding；用于每轮对话的自动提示。
        与 ``get_skill_index``（扫 ``.agent/skills``）互补。
        """
        skills_dir = os.path.join(self.config.workspace, "skills")
        cache = getattr(self, "_skill_hint_cache", None)
        if not isinstance(cache, dict):
            cache = {}
            setattr(self, "_skill_hint_cache", cache)
        idx = cache.get(skills_dir)
        if idx is not None:
            return idx
        with self._retriever_lock:
            idx = cache.get(skills_dir)
            if idx is not None:
                return idx
            from ..skill_hint import SkillHintIndex
            idx = SkillHintIndex(skills_dir)
            cache[skills_dir] = idx
            return idx

    def get_skill_retriever(self):
        """Return the shared SkillRetriever (hybrid skill search), lazily built.

        The retriever scans ``<workspace>/skills`` for SKILL.md files and builds
        a LanceDB table (embeddings + BM25).  Building is lazy: the first call
        triggers scanning + indexing (can be slow for thousands of skills), so
        it is cached on the registry and rebuilt on subsequent calls only if
        the skills directory changed.
        """
        # 缓存按 skills_dir 区分：「应用配置」切换 workspace 后，复用旧目录的
        # retriever 会检索到错误工作区的技能。
        skills_dir = os.path.join(self.config.workspace, "skills")
        cache = getattr(self, "_skill_retriever_cache", None)
        if not isinstance(cache, dict):
            cache = {}
            setattr(self, "_skill_retriever_cache", cache)
        retriever = cache.get(skills_dir)
        if retriever is not None:
            return retriever
        # 首次构建是重活（扫描 + LanceDB 建表 + embedding），且 agent 线程与
        # UI 线程可能并发首次调用：不加锁会各建一个 SkillRetriever，后写者
        # 覆盖属性，先建的 LanceDB 连接泄漏（shutdown 只回收缓存里的那个）。
        with self._retriever_lock:
            retriever = cache.get(skills_dir)
            if retriever is not None:
                return retriever
            db_path = os.path.join(self.config.workspace, ".agent", "skill_index.lancedb")
            from ..skill_retriever import SkillRetriever
            from ..rag.vector_store import get_or_create_embedding_function
            # 先把 config 的 embedding provider 同步到 vector_store（幂等）：
            # 本地模型（默认 jina MLX）在 provider 还停留在 api 时会被当成
            # FastEmbed 模型名，直接报 unsupported → 技能索引静默为空。
            # UI 启动时会调用 configure_local_models，但无头/测试入口不一定。
            try:
                from ..local.factory import configure_local_models
                configure_local_models(self.config)
            except Exception as e:
                logger.debug("skill embedding provider sync failed: %s", e)
            # 必须复用 RAG 配置里的 embedding 模型：SkillVectorStore 默认用
            # DEFAULT_EMBEDDING_MODEL，用户改了模型就会额外驻留第二个
            # FastEmbed 单例（各 ~137MB C++ 堆），且两侧索引不一致。
            # 失败时显式回退到默认模型单例（与 SkillVectorStore 内部 _get_ef
            # 的回退是同一个进程级单例），而不是传 None 让它悄悄自建。
            model_name = (getattr(self.config, "rag_embedding_model", "") or "").strip()
            try:
                ef = get_or_create_embedding_function(model_name or None)
            except Exception as e:
                logger.warning(
                    "skill embedding function init failed (%s); "
                    "falling back to default model", e,
                )
                try:
                    ef = get_or_create_embedding_function()
                except Exception:
                    ef = None
            retriever = SkillRetriever(
                skills_dir=skills_dir, db_path=db_path,
                embedding_function=ef,
            )
            cache[skills_dir] = retriever
            setattr(self, "_skill_retriever", retriever)
            return retriever

    def reload_rag(self) -> None:
        """Refresh the RAG engine's table handle so new sync data is visible.

        Call this after SyncKnowledgeWorker finishes — the agent's RAGEngine
        holds a stale LanceDB table snapshot that won't reflect newly written
        rows until the table is re-opened.
        """
        if self._rag_engine is not None:
            try:
                self._rag_engine.reload()
            except Exception as e:
                logger.warning("ToolRegistry.reload_rag error: %s", e)

    def shutdown(self) -> None:
        """Stop all MCP server subprocesses and release RAG engine resources.

        进程级操作：会 ``kill_all_running_procs()``——回收**本进程内所有**正在
        运行的 shell_run 子进程，包括别的 Agent 会话的。只应在整个应用退出 /
        重建主 Agent 时调用；后台会话（RSI 回放）回收自己的资源请用 ``release()``。
        """
        # 先回收在跑的 shell_run 子进程：start_new_session=True 让它们脱离
        # 主进程组，终端信号与 atexit 之外的路径都感知不到。旧实现只靠
        # atexit——「应用配置」重建 agent 时旧 registry 被 shutdown 丢弃，
        # 正在执行的 shell_run（默认 120s、上限 600s）子进程变成无人看管的
        # 孤儿，继续占 CPU/磁盘/端口直到自身超时。
        try:
            from .shell_run import kill_all_running_procs
            killed = kill_all_running_procs(self._owner_id)
            if killed:
                logger.info("ToolRegistry.shutdown: 回收 %d 个在跑的 shell_run 子进程", killed)
        except Exception as e:
            logger.warning("ToolRegistry.shutdown: 回收 shell_run 子进程失败: %s", e)
        self.release()

    def release(self) -> None:
        """只释放**本注册表自己**的资源（RAG 引擎、长期记忆、技能索引、MCP
        连接、http 连接池），不碰进程内其它会话。

        RSI 的回放/编辑会话各自构造独立注册表，结束时必须调用本方法——
        否则每次回放都会留下一份 RAG 引擎与 LanceDB 连接无人回收。不能调用
        ``shutdown()``：那会连带杀掉用户主对话正在运行的 shell 命令。
        """
        for client in self._mcp_clients:
            try:
                client.stop()
            except Exception:
                pass
        self._mcp_clients.clear()
        # Close shared httpx clients in web tools to release connection pools.
        for tool in self._tools.values():
            http_client = getattr(tool, "_http", None)
            if http_client is not None:
                try:
                    http_client.close()
                except Exception:
                    pass
        # Release the RAG engine's VectorStore (LanceDB connection + FastEmbed
        # ONNX model + BGE reranker). Without this, each _rebuild_agent() call
        # leaks ~600MB of C++ heap memory.
        if self._rag_engine is not None:
            try:
                logger.info("🔌 正在释放 RAG 引擎资源 (向量库连接 + 嵌入模型 + Reranker)...")
                self._rag_engine.close()
                logger.info("✅ RAG 引擎资源已释放")
            except Exception as e:
                logger.warning("⚠ RAG 引擎资源释放异常: %s", e)
            self._rag_engine = None
            # 工具对象仍持有刚 close 的引擎；若不摘掉，shutdown 后一次
            # execute() 会经 _get_store() 静默重建 LanceDB 连接并重新加载
            # embedding 权重（~600MB C++ 堆），且拿到半死引擎的状态。
            # 覆盖两种形态：合并后的 rag_tools 门面（引擎在 _sub_tools 里）
            # 与直接注册进 _tools 的 RAG 原子工具（含测试/兼容别名场景）。
            _seen: set = set()
            for _t in list(self._tools.values()):
                _candidates = [_t]
                _candidates.extend(getattr(_t, "_sub_tools", {}).values())
                for _cand in _candidates:
                    if id(_cand) in _seen:
                        continue
                    _seen.add(id(_cand))
                    if hasattr(_cand, "_engine"):
                        _cand._engine = None
        # Release the singleton LongTermMemory's GraphMemoryStore (LanceDB +
        # FastEmbed ONNX model ~137MB).  Without this, each _rebuild_agent()
        # call leaks the model loaded for the knowledge graph.
        #
        # 必须持 _singleton_lock（RLock）：_get_long_memory / get_skill_retriever
        # 的懒初始化也走这把锁。旧实现裸清属性，与 agent 线程的懒初始化竞态：
        # shutdown 清空后紧跟着一次新建 → 新实例不在任何缓存里，永不被 close
        # （每次「应用配置」泄漏 ~137MB ONNX + LanceDB 连接）。
        from .memory import _LONG_MEMORY_SINGLETON_ATTR
        with self._singleton_lock:
            lm = getattr(self, _LONG_MEMORY_SINGLETON_ATTR, None)
            if lm is not None:
                try:
                    lm.close()
                except Exception as e:
                    logger.warning("⚠ 长期记忆资源释放异常: %s", e)
                setattr(self, _LONG_MEMORY_SINGLETON_ATTR, None)
            # Release the SkillIndex singleton(s) (if any)
            setattr(self, "_skill_index", None)
            setattr(self, "_skill_index_cache", None)
            # Release the SkillRetriever (LanceDB connection). Note: it shares
            # the process-wide embedding function singleton, which we do NOT
            # close here.
            cache = getattr(self, "_skill_retriever_cache", None)
            retrievers = list(cache.values()) if isinstance(cache, dict) else []
            legacy = getattr(self, "_skill_retriever", None)
            if legacy is not None and legacy not in retrievers:
                retrievers.append(legacy)
            for skill_retriever in retrievers:
                try:
                    skill_retriever.close()
                except Exception as e:
                    logger.warning("⚠ skill retriever 资源释放异常: %s", e)
            setattr(self, "_skill_retriever", None)
            setattr(self, "_skill_retriever_cache", None)
        # 清空工具表：RAG 引擎与 skill 检索器都已关闭，RagSearchTool /
        # SkillSemanticSearchTool 等却仍持有对它们的引用。留着的话，shutdown
        # 之后任何工具调用都会打到已关闭的 LanceDB/ONNX 会话上，报的却是
        # 「client is closed」这种与根因无关的错误。清空后 get() 返回 None，
        # execute() 给出明确的 "Unknown tool"。
        self._tools.clear()

    def get(self, name: str) -> Optional[Tool]:
        return self._tools.get(name)

    def names(self) -> List[str]:
        # 兼容别名不对外暴露：模型只看到合并后的工具名。
        return [n for n, t in self._tools.items()
                if not getattr(t, "_legacy", False)]

    def schemas(self) -> List[Dict[str, Any]]:
        # 同上：别名不进下发给 LLM 的 schema（省 token、避免新旧名混淆）。
        return [t.schema() for t in self._tools.values()
                if not getattr(t, "_legacy", False)]

    def set_constrained_retry(self, callback) -> None:
        """注入「参数错误时用约束解码重生成」的回调。

        回调签名 ``(tool_name, bad_args, error, tool_schema) -> Optional[dict]``；
        返回修正后的参数 dict 则重试执行，返回 None 则沿用原错误回灌。
        未注入时零开销、零行为变化（不影响普通对话与普通工具调用）。
        """
        self._constrained_retry = callback

    def set_delegate_factory(self, factory) -> None:
        """注入 delegate_tool（C5 子代理）的 agent 工厂。

        ``factory(task, subdir) -> ToolResult``：由 Agent.__init__ 调用，
        复用父 agent 的 llm/config 派生独立会话的子 agent。未注入时
        delegate_tool 返回明确错误（不静默失败）。
        """
        self._delegate_factory = factory

    # ------------------------------------------------------------------
    @staticmethod
    def _preflight_result():
        """统一取消/截止时间检查；返回 ToolResult 表示不应启动工具。"""
        check = current_cancel_check()
        if callable(check):
            try:
                if check():
                    return ToolResult(success=False, error="用户取消了工具执行",
                                      cancelled=True)
            except Exception:
                pass
        deadline = current_deadline()
        if deadline is not None and time.monotonic() >= float(deadline):
            return ToolResult(success=False, error="工具执行超过本轮截止时间",
                              deadline_exceeded=True)
        return None

    @staticmethod
    def _wait_before_retry(delay: float):
        """可中断退避：取消或 deadline 到期立即返回控制流结果。"""
        end = time.monotonic() + max(0.0, delay)
        while True:
            abort = ToolRegistry._preflight_result()
            if abort is not None:
                return abort
            remaining = end - time.monotonic()
            if remaining <= 0:
                return None
            time.sleep(min(0.05, remaining))

    @staticmethod
    def _run_tool_once(tool: Tool, args: Dict[str, Any]) -> ToolResult:
        """按工具声明的 timeout_s 执行一次；超时返回错误（线程可能仍在跑）。"""
        _failpoint(str(getattr(tool, "name", "")), "before")
        timeout = float(getattr(tool, "timeout_s", 0) or 0)
        if timeout <= 0:
            return tool.run(**args)
        pool = concurrent.futures.ThreadPoolExecutor(max_workers=1)
        try:
            future = pool.submit(tool.run, **args)
            return future.result(timeout=timeout)
        except concurrent.futures.TimeoutError:
            return ToolResult(False, error=(
                f"{getattr(tool, 'name', 'tool')} exceeded declared timeout "
                f"{timeout:g}s (execution may still be running)"))
        finally:
            pool.shutdown(wait=False)

    def execute(self, name: str, args: Dict[str, Any]) -> ToolResult:
        tool = self._tools.get(name)
        if tool is None:
            return ToolResult(success=False, error=f"Unknown tool: {name}")
        if args is None:
            args = {}
        if not isinstance(args, dict):
            return ToolResult(
                success=False,
                error=f"Invalid arguments for {name}: expected a JSON object, "
                      f"got {type(args).__name__}",
            )

        abort = self._preflight_result()
        if abort is not None:
            return abort

        # 参数类型强转（基于工具 schema）：模型常把数字/布尔写成字符串
        # （"50"、"false"），Python 的签名 bind 不报错但工具内部语义错误。
        # 这里按 schema 的 type 做安全转换，只对明确可推断的类型动手。
        coerced, coercion_log = _coerce_args_by_schema(tool, args)
        if coerced is not None:
            args = coerced
            if coercion_log:
                logger.debug("tool %s 参数强转: %s", name, coercion_log)

        # 签名级预检：把「模型传错参数」和「工具内部抛 TypeError」区分开。
        # 旧实现靠捕获 run() 抛出的 TypeError 一律报 "Invalid arguments"——
        # 工具内部代码出 bug（比如对 None 调 .strip()）时模型会收到"参数
        # 无效"，于是反复重试同样的调用而不是上报问题。
        try:
            self._signature_of(tool).bind(**args)
        except TypeError as e:
            # 参数错误时先给「约束解码重试」一次机会（若 agent 注入了钩子）。
            # 只在签名预检失败的异常路径触发：正常对话/正常工具调用零开销、
            # 零行为变化。钩子失败/未注入则沿用原 usage_hint 自纠文案。
            retry_cb = getattr(self, "_constrained_retry", None)
            if callable(retry_cb) and not getattr(
                    self, "_in_constrained_retry", False):
                try:
                    self._in_constrained_retry = True
                    fixed = retry_cb(name, args, str(e), tool.schema())
                    if isinstance(fixed, dict):
                        # 用修正后的参数重新走一遍签名预检 + 执行
                        try:
                            self._signature_of(tool).bind(**fixed)
                            result = tool.run(**fixed)
                            if isinstance(result, ToolResult):
                                logger.info(
                                    "tool %s 约束解码重试成功（原参数错误: %s）",
                                    name, e)
                                return result
                        except Exception:
                            pass
                except Exception as cb_err:
                    logger.debug("约束解码重试钩子失败: %s", cb_err)
                finally:
                    self._in_constrained_retry = False
            # 参数错误最常见的后果是「模型原样重试 N 次」——它只看到
            # "missing a required argument: 'op'"，并不知道该怎么填。工具可
            # 选提供 usage_hint（一个能直接照抄的调用示例），在这里附上，
            # 让小模型有机会一次就自纠。
            msg = f"Invalid arguments for {name}: {e}"
            hint = getattr(tool, "usage_hint", "") or ""
            if hint:
                msg += f"\n正确用法（照抄这个形状）：{hint}"
            return ToolResult(success=False, error=msg)

        max_retries = max(0, int(getattr(tool, "max_retries", 0) or 0))
        retry_re = getattr(tool, "retry_on", "") or ""
        attempt = 0
        while True:
            try:
                result = self._run_tool_once(tool, args)
            except ToolCancelled as e:
                return ToolResult(False, error=str(e), cancelled=True)
            except TypeError as e:
                # 签名已通过 → 这里的 TypeError 是工具内部缺陷，如实报告。
                logger.exception("tool %s raised TypeError internally (args=%s)",
                                 name, _redact_args(args))
                return ToolResult(
                    success=False,
                    error=f"{name} failed internally (not an argument problem): "
                          f"{type(e).__name__}: {e}",
                )
            except Exception as e:  # pragma: no cover - defensive
                err = f"{type(e).__name__}: {e}"
                if (retry_re and attempt < max_retries
                        and bool(getattr(tool, "idempotent", False))):
                    import re as _re
                    if _re.search(retry_re, err, _re.I):
                        attempt += 1
                        abort = self._wait_before_retry(
                            min(2.0, 0.5 * (2 ** (attempt - 1))))
                        if abort is not None:
                            return abort
                        continue
                return ToolResult(success=False, error=err)

            if not isinstance(result, ToolResult):
                # 自定义/第三方工具忘了返回 ToolResult（返回 None 或 str）时，
                # 上层 `result.success` 会以 AttributeError 的形式炸开，且看不出
                # 是哪个工具的锅。这里归一成明确的错误。
                logger.error("tool %s returned %s instead of ToolResult",
                             name, type(result).__name__)
                return ToolResult(
                    success=False,
                    error=f"{name} returned {type(result).__name__} instead of ToolResult",
                )
            # 工具返回失败但声明了 retry_on：按错误文本决定是否再试。
            if (not result.success and retry_re and attempt < max_retries
                    and bool(getattr(tool, "idempotent", False))):
                import re as _re
                if _re.search(retry_re, result.error or "", _re.I):
                    attempt += 1
                    abort = self._wait_before_retry(
                        min(2.0, 0.5 * (2 ** (attempt - 1))))
                    if abort is not None:
                        return abort
                    continue
            if result.success:
                _failpoint(name, "after")
            return result

    @staticmethod
    def _signature_of(tool: "Tool") -> "inspect.Signature":
        """按工具类缓存 ``run`` 的 Signature。

        ``inspect.signature()`` 每次调用都重新构造 Signature 对象（10-30µs，
        对 AliasTool.parameters 这类 property 还有连带开销）。工具集在注册后
        固定，按 ``type(tool)`` 缓存即可（实例级 run 未被逐实例改写）。
        """
        key = type(tool)
        sig = ToolRegistry._signature_cache.get(key)
        if sig is None:
            sig = inspect.signature(tool.run)
            ToolRegistry._signature_cache[key] = sig
        return sig


def _coerce_args_by_schema(
    tool: "Tool", args: Dict[str, Any],
) -> tuple:
    """按工具 schema 的 type 做安全参数强转。

    模型（尤其小模型）常把数字/布尔写成字符串（``"50"`` / ``"false"``），
    这些值能通过签名 bind 但工具内部语义错误。schema 的 type 是明确的
    转换依据。只做**无损可推断**的转换；无法转换的原样保留（由签名预检
    或工具内部报错），绝不猜测语义（如把 "read" 改成 "modify"）。

    Returns ``(新args或None, 转换日志dict)``；无 schema 时返回 ``(None,{})``
    表示无需处理。
    """
    schema = getattr(tool, "parameters", None) or {}
    props = schema.get("properties") if isinstance(schema, dict) else None
    if not isinstance(props, dict) or not isinstance(args, dict):
        return None, {}
    out = dict(args)
    log: Dict[str, str] = {}
    for key, spec in props.items():
        if key not in out or not isinstance(spec, dict):
            continue
        val = out[key]
        typ = spec.get("type")
        # 字符串 → 数字（整数优先，保留浮点）
        if typ in ("integer", "number") and isinstance(val, str):
            s = val.strip()
            try:
                num = int(s) if typ == "integer" else float(s)
                if typ == "integer" and num != float(s):
                    continue   # "1.5" 不能塞进 integer
                out[key] = num
                log[key] = f"{val!r}→{num}"
            except (ValueError, OverflowError):
                pass
        # 字符串 → 布尔（严格白名单，避免把 "read" 之类误转）
        elif typ == "boolean" and isinstance(val, str):
            low = val.strip().lower()
            if low in ("true", "1", "yes", "on"):
                out[key] = True
                log[key] = f"{val!r}→True"
            elif low in ("false", "0", "no", "off"):
                out[key] = False
                log[key] = f"{val!r}→False"
        # 不做 string 反向转换：有些工具 schema 写 string 但 run 内部自己做
        # 类型判断（如兼容 "false"/False），强转反而可能破坏既有语义。
    return out, log


def parse_args(raw: str) -> Dict[str, Any]:
    """Parse a tool-call arguments JSON string.

    Returns ``{}`` for empty input (a model may legitimately call a no-arg
    tool with ``""``). For non-empty but malformed JSON, raises ``ValueError``
    with a clear message so the agent can report it back to the model —
    silently returning ``{}`` here would turn a JSON typo into a confusing
    "missing required argument" error one layer up, which the model cannot
    easily diagnose.
    """
    if not raw:
        return {}
    try:
        return json.loads(raw)
    except json.JSONDecodeError as e:
        raise ValueError(f"Invalid JSON in tool arguments ({e.msg} at pos {e.pos}): {raw[:200]!r}") from e
