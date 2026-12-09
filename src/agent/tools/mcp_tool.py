"""MCP tool adapter – wraps an MCP server tool as a base-agent Tool."""
from __future__ import annotations

from typing import Any, Dict, TYPE_CHECKING

from .base import Tool, ToolResult, ToolRegistry

if TYPE_CHECKING:
    from .mcp_client import MCPClient


class MCPTool(Tool):
    """A Tool that delegates execution to an MCP server."""

    def __init__(self, mcp_client: "MCPClient", tool_def: Dict[str, Any]):
        self._client = mcp_client
        self._tool_def = tool_def

        self.name = tool_def.get("name", "")
        # 注册表 key 可因重名被加 server 前缀；远端必须仍用 server 暴露的原名。
        self._remote_name = self.name
        self.description = tool_def.get("description", "")
        # MCP uses JSON Schema for inputSchema; convert to OpenAI function-call
        # parameters format (they are compatible).
        # 畸形 inputSchema 要兜底：部分 server 会返回 "properties": null 或非
        # dict，原样发给 LLM API 会被整体拒绝（那一轮所有工具都不可用）。
        input_schema = tool_def.get("inputSchema") or {}
        if not isinstance(input_schema, dict):
            input_schema = {}
        properties = input_schema.get("properties")
        required = input_schema.get("required")
        self.parameters = {
            "type": input_schema.get("type") or "object",
            "properties": properties if isinstance(properties, dict) else {},
            "required": required if isinstance(required, list) else [],
        }
        # MCP 2025 annotations：只读工具并发且无需确认；未提供时保守处理。
        annotations = tool_def.get("annotations") or {}
        if isinstance(annotations, dict):
            read_only = bool(annotations.get("readOnlyHint", False))
            destructive_hint = bool(annotations.get("destructiveHint", False))
        else:
            read_only, destructive_hint = False, False
        self.destructive = destructive_hint or not read_only
        self.parallel_safe = read_only
        self.permission_domains = frozenset(
            {f"mcp:{getattr(self._client, 'name', '') or 'server'}"})

    def bind(self, config: Any, registry: ToolRegistry) -> None:
        pass

    def run(self, **kwargs) -> ToolResult:
        # run(**kwargs) 吞掉所有参数，base.execute() 的签名预检对它无效：
        # 缺 required 参数不会被拦下，而是原样发给远端。server 若不自己校验，
        # 就会静默产生错误结果（模型拿到的是「成功」）。这里按 schema 先本地
        # 校验，错误信息与 base.execute() 的口径一致，便于模型修正调用。
        missing = [k for k in (self.parameters.get("required") or []) if k not in kwargs]
        if missing:
            return ToolResult(
                success=False,
                error=f"Invalid arguments for {self.name}: "
                      f"missing required argument(s): {', '.join(missing)}",
            )
        # 模型多传的、schema 未声明的参数也要拦下：原样转发给严格校验的
        # server 会直接失败（错误信息还指向远端，模型难以自纠）。
        # properties 为空（server 没给 schema）时不过滤——那时没有任何
        # 依据判断哪些参数合法。
        properties = self.parameters.get("properties")
        if isinstance(properties, dict) and properties:
            unknown = [k for k in kwargs if k not in properties]
            if unknown:
                return ToolResult(
                    success=False,
                    error=f"Invalid arguments for {self.name}: "
                          f"unknown argument(s): {', '.join(sorted(unknown))}",
                )
        try:
            output = self._client.call_tool(self._remote_name, kwargs)
            return ToolResult(success=True, output=output)
        except Exception as e:
            return ToolResult(success=False, error=str(e))