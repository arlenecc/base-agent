"""Wiki 式长期记忆工具（long_memory 门面）。

记忆以 Markdown 词条存放在 ``<workspace>/memwiki/``，由 SQLite FTS5 表
``memory`` 做字段加权 BM25 检索；命中后返回对应 Markdown 原文供模型参考。

``long_memory`` 的 op：
  只读：search / read / list / profile / status
  写：write / archive / forget / restore / consolidate / clear
  兼容：graph（旧图谱 CRUD，底层同样是 memwiki 词条）

兼容别名 ``memory_search`` → op=search，``memory_graph`` → op=graph。
"""
from __future__ import annotations

import collections
import json
import logging
import os
import threading
from typing import Any, Dict, List

from ..config import AgentConfig
from ..memory import LongTermMemory, WorkMemory, memwiki_root_from_path
from .base import (
    Tool, ToolRegistry, ToolResult, _FanoutTool, raise_if_cancelled,
)

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Singleton WorkMemory — avoids atexit-handler accumulation.
# ---------------------------------------------------------------------------

_work_memory_by_path: "collections.OrderedDict" = collections.OrderedDict()
_work_memory_lock = threading.Lock()
_WORK_MEMORY_CACHE_MAX = 8


def _work_memory(config: AgentConfig) -> WorkMemory:
    path = os.path.join(config.workspace, ".agent", "work_memory.json")
    with _work_memory_lock:
        wm = _work_memory_by_path.get(path)
        if wm is not None:
            _work_memory_by_path.move_to_end(path)
            return wm
        wm = WorkMemory(path=path)
        _work_memory_by_path[path] = wm
        if len(_work_memory_by_path) > _WORK_MEMORY_CACHE_MAX:
            _old_path, old_wm = _work_memory_by_path.popitem(last=False)
            try:
                old_wm.flush(force=True)
            except Exception:  # pragma: no cover - best-effort
                pass
    return wm


# ---------------------------------------------------------------------------
# Singleton LongTermMemory — 缓存到 ToolRegistry，shutdown() 可回收。
# ---------------------------------------------------------------------------

_LONG_MEMORY_SINGLETON_ATTR = "_long_memory_instance"


def _memwiki_root(config: AgentConfig) -> str:
    configured = str(getattr(config, "memwiki_dir", "") or "").strip()
    return configured or memwiki_root_from_path(
        os.path.join(config.workspace, ".agent", "long_memory.json"))


def _get_long_memory(registry: "ToolRegistry", config: AgentConfig) -> LongTermMemory:
    """Return the singleton LongTermMemory, creating it on first access."""
    existing = getattr(registry, _LONG_MEMORY_SINGLETON_ATTR, None)
    if existing is not None:
        return existing
    with registry._singleton_lock:
        existing = getattr(registry, _LONG_MEMORY_SINGLETON_ATTR, None)
        if existing is not None:
            return existing
        lm = LongTermMemory(
            path=os.path.join(config.workspace, ".agent", "long_memory.json"),
            embedding_model=getattr(config, "rag_embedding_model", ""),
        )
        setattr(registry, _LONG_MEMORY_SINGLETON_ATTR, lm)
        return lm


def _long_memory(config: AgentConfig) -> LongTermMemory:
    """Deprecated: creates an UNMANAGED LongTermMemory (caller must close())."""
    global _long_memory_warned
    if not _long_memory_warned:
        _long_memory_warned = True
        logger.warning("tools.memory._long_memory is deprecated; use _get_long_memory")
    return LongTermMemory(
        path=os.path.join(config.workspace, ".agent", "long_memory.json"),
        embedding_model=getattr(config, "rag_embedding_model", ""),
    )


_long_memory_warned = False
_MAX_TOOL_OUTPUT_CHARS = 200_000


def _cap_output(text: str) -> str:
    if len(text) <= _MAX_TOOL_OUTPUT_CHARS:
        return text
    return (text[:_MAX_TOOL_OUTPUT_CHARS]
            + f"\n… [输出超过 {_MAX_TOOL_OUTPUT_CHARS} 字符，已截断]")


def _ok(payload: Any) -> ToolResult:
    return ToolResult(True, output=_cap_output(
        json.dumps(payload, ensure_ascii=False)))


# ---------------------------------------------------------------------------
# Read-only wiki ops
# ---------------------------------------------------------------------------


class MemWikiSearchTool(Tool):
    name = "memory_search_wiki"
    description = "FTS5 bm25 加权检索记忆 wiki，返回 Markdown 原文。"
    parameters = {"type": "object", "properties": {}}

    config: AgentConfig
    registry: ToolRegistry

    def bind(self, config: AgentConfig, registry: ToolRegistry) -> None:
        self.config = config
        self.registry = registry

    def run(self, query: str = "", top_k: int = 5,
            include_archived: bool = True, user: str = "",
            scope: str = "", types: Any = None, **kwargs) -> ToolResult:
        query = (query or "").strip()
        if not query:
            return ToolResult(False, error="请提供要回忆的内容（query）")
        try:
            top_k = max(1, min(int(top_k or 5), 20))
        except (TypeError, ValueError):
            top_k = 5
        lm = _get_long_memory(self.registry, self.config)
        hits = lm.store.search(
            query, top_k=top_k, include_archived=bool(include_archived),
            user=user or None, scope=scope or None, types=types)
        out = []
        for h in hits:
            out.append({
                "file_path": h["file_path"], "title": h["title"],
                "tags": h["tags"], "links": h["links"],
                "status": h["status"], "type": h["type"],
                "scope": h["scope"], "user": h["user"],
                "score": round(h["score"], 4),
                "known_at": h["known_at"], "effective_at": h["effective_at"],
                "expires_at": h["expires_at"], "usage_count": h["usage_count"],
                "text": h["text"],
            })
        return _ok(out)


class MemWikiReadTool(Tool):
    name = "memory_read"
    description = "按 file_path 读取记忆 wiki 的 Markdown 原文。"
    parameters = {"type": "object", "properties": {}}

    config: AgentConfig
    registry: ToolRegistry

    def bind(self, config: AgentConfig, registry: ToolRegistry) -> None:
        self.config = config
        self.registry = registry

    def run(self, file_path: str = "", **kwargs) -> ToolResult:
        file_path = (file_path or "").strip()
        if not file_path:
            return ToolResult(False, error="op 'read' requires 'file_path'")
        entry = _get_long_memory(self.registry, self.config).store.get_entry(file_path)
        if entry is None:
            return ToolResult(False, error=f"not found: {file_path}")
        return ToolResult(True, output=_cap_output(entry["text"]))


class MemWikiListTool(Tool):
    name = "memory_list"
    description = "列出记忆 wiki 词条（紧凑元数据）。"
    parameters = {"type": "object", "properties": {}}

    config: AgentConfig
    registry: ToolRegistry

    def bind(self, config: AgentConfig, registry: ToolRegistry) -> None:
        self.config = config
        self.registry = registry

    def run(self, status: str = "", type: str = "",
            limit: int = 100, profile_only: bool = False,
            **kwargs) -> ToolResult:
        store = _get_long_memory(self.registry, self.config).store
        entries = (store.profile_entries() if profile_only else
                   store.all_entries(include_forgotten=True))
        out = []
        for e in entries:
            if status and e["status"] != status:
                continue
            if type and e["type"] != type:
                continue
            out.append({
                "file_path": e["file_path"], "title": e["title"],
                "tags": e["tags"], "type": e["type"], "scope": e["scope"],
                "user": e["user"], "status": e["status"],
                "known_at": e["known_at"], "effective_at": e["effective_at"],
                "expires_at": e["expires_at"], "usage_count": e["usage_count"],
                "boost": e["boost"],
            })
        try:
            limit = max(1, min(int(limit or 100), 200))
        except (TypeError, ValueError):
            limit = 100
        return _ok(out[:limit])


class MemWikiStatusTool(Tool):
    name = "memory_status"
    description = "返回记忆 wiki 的统计信息。"
    parameters = {"type": "object", "properties": {}}

    config: AgentConfig
    registry: ToolRegistry

    def bind(self, config: AgentConfig, registry: ToolRegistry) -> None:
        self.config = config
        self.registry = registry

    def run(self, **kwargs) -> ToolResult:
        return _ok(_get_long_memory(self.registry, self.config).store.stats())


class MemWikiLintTool(Tool):
    name = "memory_lint"
    description = "记忆 wiki 质量校验（frontmatter/双时间轴/状态标签/敏感信息）。"
    parameters = {"type": "object", "properties": {}}

    config: AgentConfig
    registry: ToolRegistry

    def bind(self, config: AgentConfig, registry: ToolRegistry) -> None:
        self.config = config
        self.registry = registry

    def run(self, **kwargs) -> ToolResult:
        from ..memwiki.quality import lint_memwiki
        return _ok(lint_memwiki(
            _get_long_memory(self.registry, self.config).store))


# ---------------------------------------------------------------------------
# Write / lifecycle wiki ops
# ---------------------------------------------------------------------------


class MemWikiWriteTool(Tool):
    name = "memory_write"
    description = "写入或更新一条记忆 wiki 词条（YAML Frontmatter + Markdown）。"
    parameters = {"type": "object", "properties": {}}

    config: AgentConfig
    registry: ToolRegistry

    def bind(self, config: AgentConfig, registry: ToolRegistry) -> None:
        self.config = config
        self.registry = registry

    def run(self, title: str = "", body: str = "", tags: Any = None,
            aliases: Any = None, links: Any = None, type: str = "fact",
            scope: str = "general", user: str = "global", importance: int = 3,
            ttl_days: Any = None, known_at: str = "", effective_at: str = "",
            expires_at: str = "", status: str = "active", source: str = "",
            file_path: str = "", **kwargs) -> ToolResult:
        title = (title or "").strip()
        body = (body or "").strip()
        if not title or not body:
            return ToolResult(False, error="op 'write' requires 'title' and 'body'")
        store = _get_long_memory(self.registry, self.config).store
        rel = store.write_entry({
            "title": title, "body": body, "tags": tags or [],
            "aliases": aliases or [], "links": links or [],
            "type": type, "scope": scope, "user": user,
            "importance": importance, "ttl_days": ttl_days,
            "known_at": known_at, "effective_at": effective_at,
            "expires_at": expires_at, "status": status, "source": source,
        }, rel=file_path or None)
        return _ok({"file_path": rel, "written": True})


class MemWikiLifecycleTool(Tool):
    name = "memory_lifecycle"
    description = "记忆归档、遗忘、恢复、Dreaming 整理与清空。"
    parameters = {"type": "object", "properties": {}}

    config: AgentConfig
    registry: ToolRegistry

    def bind(self, config: AgentConfig, registry: ToolRegistry) -> None:
        self.config = config
        self.registry = registry

    def run(self, op: str = "", file_path: str = "", force: bool = False,
            **kwargs) -> ToolResult:
        store = _get_long_memory(self.registry, self.config).store
        if op in ("archive", "forget", "restore"):
            entry = store.get_entry(file_path)
            if entry is None:
                return ToolResult(False, error=f"not found: {file_path}")
            from ..memwiki.dream import _set_status
            from ..memwiki.store import STATUS_ACTIVE, STATUS_ARCHIVED, STATUS_FORGOTTEN
            target = {
                "archive": STATUS_ARCHIVED, "forget": STATUS_FORGOTTEN,
                "restore": STATUS_ACTIVE,
            }[op]
            _set_status(store, entry, target)
            return _ok({"file_path": file_path, "status": target})
        if op == "consolidate":
            from ..memwiki.dream import dream_consolidate
            cfg = self.config
            stats = dream_consolidate(
                store,
                enabled=bool(getattr(cfg, "memwiki_dream_enabled", True)),
                interval_hours=float(getattr(cfg, "memwiki_dream_interval_hours", 24.0)),
                archive_unused_days=float(getattr(cfg, "memwiki_archive_unused_days", 14.0)),
                force=bool(force),
            )
            return _ok(stats)
        if op == "clear":
            removed = store.clear()
            return _ok({"cleared": removed})
        return ToolResult(False, error=f"unknown lifecycle op: {op}")


# ---------------------------------------------------------------------------
# Legacy graph CRUD (backed by memwiki)
# ---------------------------------------------------------------------------


class MemoryGraphTool(Tool):
    """Compatibility graph CRUD over memwiki entries."""

    name = "memory_graph"
    description = "Legacy knowledge-graph CRUD backed by memwiki."
    parameters = {"type": "object", "properties": {}}

    config: AgentConfig
    registry: ToolRegistry

    def bind(self, config: AgentConfig, registry: ToolRegistry) -> None:
        self.config = config
        self.registry = registry

    def should_confirm(self, args: Dict[str, Any]) -> bool:
        return str((args or {}).get("op", "")).strip().lower() in (
            "clear", "delete_entity",
        )

    def run(self, op: str, name: str = "", entity_type: str = "",
            observations: List[str] = None, source: str = "",
            target: str = "", label: str = "") -> ToolResult:
        g = _get_long_memory(self.registry, self.config).graph
        if op == "create_entity":
            if not name:
                return ToolResult(False, error="op 'create_entity' requires 'name'")
            return _ok(g.create_entity(name, entity_type=entity_type,
                                       observations=observations or []))
        if op == "delete_entity":
            if not name:
                return ToolResult(False, error="op 'delete_entity' requires 'name'")
            return ToolResult(True, output="deleted" if g.delete_entity(name) else "not found")
        if op == "add_observations":
            if not name or not observations:
                return ToolResult(False, error="op 'add_observations' requires 'name' and 'observations'")
            if isinstance(observations, str) or not isinstance(observations, (list, tuple)):
                return ToolResult(
                    False,
                    error="'observations' must be a list of strings, "
                          f"got {type(observations).__name__}",
                )
            observations = [str(o) for o in observations if o and str(o).strip()]
            if not observations:
                return ToolResult(False, error="'observations' has no non-empty entry")
            return ToolResult(True, output=f"added {g.add_observations(name, observations)} observation(s)")
        if op == "create_relation":
            if not source or not target or not label:
                return ToolResult(False, error="op 'create_relation' requires 'source', 'target', 'label'")
            return ToolResult(True, output="created" if g.create_relation(source, target, label)
                              else "duplicate or invalid")
        if op == "list_entities":
            entities = g.list_entities()
            _MAX_LIST = 200
            summary = [
                f"{e['name']} ({e.get('type','?')}) [{len(e.get('observations',[]))} obs]"
                for e in entities[:_MAX_LIST]
            ]
            if len(entities) > _MAX_LIST:
                summary.append(f"… (共 {len(entities)} 个实体，仅显示前 {_MAX_LIST} 个；"
                               f"用 get_entity 查询具体实体)")
            return ToolResult(True, output=_cap_output(json.dumps(summary, ensure_ascii=False)))
        if op == "get_entity":
            if not name:
                return ToolResult(False, error="op 'get_entity' requires 'name'")
            e = g.get_entity(name)
            if isinstance(e, dict) and isinstance(e.get("observations"), list):
                kept, used = [], 0
                for o in e["observations"]:
                    if len(kept) >= 50 or used >= 4000:
                        break
                    s = str(o)
                    if len(s) > 400:
                        s = s[:400] + "…"
                    kept.append(s)
                    used += len(s)
                dropped = len(e["observations"]) - len(kept)
                if dropped > 0:
                    kept.append(f"… (其余 {dropped} 条观察已省略)")
                e = dict(e)
                e["observations"] = kept
            return ToolResult(True, output=_cap_output(
                json.dumps(e, ensure_ascii=False)) if e else "not found")
        if op == "snapshot":
            return ToolResult(True, output=g.snapshot(max_items=10) or "(empty)")
        if op == "clear":
            g.clear()
            return ToolResult(True, output="cleared")
        return ToolResult(False, error=f"unknown op: {op}")


class MemorySearchTool(Tool):
    """Legacy alias for wiki search (returns Markdown原文)."""
    name = "memory_search"
    description = "FTS5 weighted search over memwiki."
    parameters = {"type": "object", "properties": {}}

    config: AgentConfig
    registry: ToolRegistry

    def bind(self, config: AgentConfig, registry: ToolRegistry) -> None:
        self.config = config
        self.registry = registry

    def run(self, query: str, top_k: int = 5, **kwargs) -> ToolResult:
        sub = MemWikiSearchTool()
        sub.bind(self.config, self.registry)
        return sub.run(query=query, top_k=top_k)


# ---------------------------------------------------------------------------
# Unified long_memory facade
# ---------------------------------------------------------------------------

_WIKI_ACTIONS = (
    "create_entity", "delete_entity", "add_observations",
    "create_relation", "list_entities", "get_entity", "snapshot", "clear",
)


class LongMemoryTool(_FanoutTool):
    """长期记忆统一门面：基于 memwiki 的 Wiki 组织、BM25 检索与生命周期。

    只读 op 可并发；写 op 由 dispatcher 白名单排除。
    """

    parallel_safe = True
    name = "long_memory"
    description = (
        "Wiki memory (<workspace>/memwiki + FTS5 `memory`, weights [0,10,5,3,1]). "
        "search(query,top_k?,include_archived?,user?,scope?,types?) returns Markdown; "
        "read(file_path); list(status?,type?,limit?,profile_only?); profile; status; lint; "
        "write(title,body,tags?,aliases?,links?,type?,scope?,user?,importance?,"
        "ttl_days?,known_at?,effective_at?,expires_at?,file_path?); "
        "archive/forget/restore(file_path); consolidate(force?); clear; "
        "graph(action=...) legacy CRUD."
    )
    parameters = {
        "type": "object",
        "properties": {
            "op": {"type": "string", "enum": [
                "search", "read", "list", "profile", "status", "lint",
                "write", "archive", "forget", "restore",
                "consolidate", "clear", "graph",
            ]},
            "query": {"type": "string"},
            "top_k": {"type": "integer", "default": 5},
            "include_archived": {"type": "boolean", "default": True},
            "user": {"type": "string"},
            "scope": {"type": "string"},
            "types": {"type": "array", "items": {"type": "string"}},
            "file_path": {"type": "string"},
            "status": {"type": "string"},
            "type": {"type": "string"},
            "limit": {"type": "integer", "default": 100},
            "profile_only": {"type": "boolean", "default": False},
            "title": {"type": "string"},
            "body": {"type": "string"},
            "tags": {"type": "array", "items": {"type": "string"}},
            "aliases": {"type": "array", "items": {"type": "string"}},
            "links": {"type": "array", "items": {"type": "string"}},
            "importance": {"type": "integer", "default": 3},
            "ttl_days": {"type": "number"},
            "known_at": {"type": "string"},
            "effective_at": {"type": "string"},
            "expires_at": {"type": "string"},
            "source": {"type": "string"},
            "force": {"type": "boolean", "default": False},
            "action": {"type": "string", "enum": list(_WIKI_ACTIONS)},
            "name": {"type": "string"},
            "entity_type": {"type": "string"},
            "observations": {"type": "array", "items": {"type": "string"}},
            "target": {"type": "string"},
            "label": {"type": "string"},
        },
        "required": ["op"],
    }

    _op_params = {
        "search": {"query", "top_k", "include_archived", "user", "scope", "types"},
        "read": {"file_path"},
        "list": {"status", "type", "limit", "profile_only"},
        "profile": {"limit"},
        "status": set(),
        "lint": set(),
        "write": {"title", "body", "tags", "aliases", "links", "type", "scope",
                  "user", "importance", "ttl_days", "known_at", "effective_at",
                  "expires_at", "status", "source", "file_path"},
        "archive": {"file_path"},
        "forget": {"file_path"},
        "restore": {"file_path"},
        "consolidate": {"force"},
        "clear": set(),
        "graph": {"action", "name", "entity_type", "observations",
                  "source", "target", "label"},
    }
    _legacy_op_hints = dict.fromkeys(
        _WIKI_ACTIONS,
        "这是合并前 memory_graph 的 op 值；现在请用 long_memory(op='graph', "
        "action=<该值>)。",
    )

    def __init__(self):
        lifecycle = MemWikiLifecycleTool()
        self._sub_tools = {
            "search": MemWikiSearchTool(),
            "read": MemWikiReadTool(),
            "list": MemWikiListTool(),
            "profile": MemWikiListTool(),
            "status": MemWikiStatusTool(),
            "lint": MemWikiLintTool(),
            "write": MemWikiWriteTool(),
            "archive": lifecycle,
            "forget": lifecycle,
            "restore": lifecycle,
            "consolidate": lifecycle,
            "clear": lifecycle,
            "graph": MemoryGraphTool(),
        }

    def should_confirm(self, args: Dict[str, Any]) -> bool:
        op = str((args or {}).get("op", "") or "").strip().lower()
        if op == "clear":
            return True
        if op == "graph":
            action = str((args or {}).get("action", "") or "").strip().lower()
            return action in ("clear", "delete_entity")
        return False

    def run(self, op: str = "", **kwargs) -> ToolResult:
        raise_if_cancelled()
        op = (op or "").strip().lower()
        sub = self._sub_tools.get(op)
        if sub is None:
            return self._unknown_op_error(op)
        err = self._validate_params(op, kwargs)
        if err is not None:
            return err
        if op == "profile":
            return sub.run(profile_only=True, limit=kwargs.get("limit", 20))
        if op in ("archive", "forget", "restore", "consolidate", "clear"):
            return sub.run(op=op, file_path=kwargs.get("file_path", ""),
                           force=kwargs.get("force", False))
        if op == "graph":
            return sub.run(
                str(kwargs.get("action", "") or "").strip().lower(),
                name=kwargs.get("name", ""),
                entity_type=kwargs.get("entity_type", ""),
                observations=kwargs.get("observations"),
                source=kwargs.get("source", ""),
                target=kwargs.get("target", ""),
                label=kwargs.get("label", ""),
            )
        # search / read / list / profile / status / lint / write
        allowed = self._op_params.get(op, set())
        params = {k: v for k, v in kwargs.items() if k in allowed}
        return sub.run(**params)
