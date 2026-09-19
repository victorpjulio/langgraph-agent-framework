"""Tool registry (§3): resolves config `tools:` entries into bound LangChain tools.

Native `@tool` functions are looked up by name from a registry the caller
populates. MCP servers (`type: mcp`) connect over stdio or HTTP (streamable-http
or SSE) via `langchain-mcp-adapters` and resolve to *every* tool the server
exposes — `name` labels the server binding, not a single tool. `type: a2a`
remote-agent bindings still raise `NotImplementedError` naming their milestone,
rather than disappearing silently — see PROJECT.md's note on the original
framework's MCP failures being silent; this one deliberately isn't.
"""

from __future__ import annotations

import asyncio

from langchain_core.tools import BaseTool, StructuredTool
from langchain_mcp_adapters.client import MultiServerMCPClient

from framework.config_schema import ToolBinding, ToolRef

_BINDING_MILESTONE = {"a2a": "v0.5 (A2A client)"}


def _bridge_to_sync(async_tool: BaseTool) -> BaseTool:
    """Wraps an async-only tool (every tool langchain-mcp-adapters returns —
    confirmed by hand: `StructuredTool.invoke()` on one raises
    `NotImplementedError: StructuredTool does not support sync invocation`) so
    it's callable from this framework's synchronous graph execution.

    Each sync call does its own `asyncio.run()` — safe here because nothing in
    this framework's call stack has an event loop already running, but it also
    means each invocation opens a fresh MCP session rather than reusing one.
    Confirmed by hand: two calls through the bridge each logged a fresh
    `ListToolsRequest` before their `CallToolRequest`. Correct, not fast — a
    persistent-session optimization is a reasonable later improvement, not a
    v0.2 requirement.
    """

    def sync_fn(**kwargs):
        return asyncio.run(async_tool.ainvoke(kwargs))

    return StructuredTool.from_function(
        func=sync_fn,
        coroutine=async_tool.coroutine,
        name=async_tool.name,
        description=async_tool.description,
        args_schema=async_tool.args_schema,
    )


def _build_connection(binding: ToolBinding) -> dict:
    """Builds the connection dict `MultiServerMCPClient` expects.

    ⚠️ The server-side transport literal (`FastMCP.run(transport=...)`) spells
    HTTP transport `'streamable-http'` (hyphen); the client-side connection
    literal here is `'streamable_http'` (underscore) — confirmed by hand, not
    assumed. Getting this wrong doesn't raise a clear error, it just fails to
    connect, so it's worth flagging loudly rather than only in a comment
    someone has to already know to look for.
    """
    if binding.command is not None:
        return {
            "transport": "stdio",
            "command": binding.command,
            "args": binding.args,
        }
    if binding.url is not None:
        return {"transport": binding.transport or "streamable_http", "url": binding.url}
    raise ValueError(
        f"mcp binding {binding.name!r} needs either 'command' (stdio) or 'url' "
        "(streamable_http/sse)"
    )


def _resolve_mcp_binding(binding: ToolBinding) -> list[BaseTool]:
    connection = _build_connection(binding)

    async def fetch() -> list[BaseTool]:
        client = MultiServerMCPClient({binding.name: connection})
        return await client.get_tools()

    tools = asyncio.run(fetch())
    return [_bridge_to_sync(t) for t in tools]


class ToolRegistry:
    """Maps native tool names to bound LangChain tools."""

    def __init__(self) -> None:
        self._native: dict[str, BaseTool] = {}

    def register(self, tool: BaseTool) -> None:
        self._native[tool.name] = tool

    def resolve(self, refs: list[ToolRef]) -> list[BaseTool]:
        resolved: list[BaseTool] = []
        for ref in refs:
            resolved.extend(self._resolve_one(ref))
        return resolved

    def _resolve_one(self, ref: ToolRef) -> list[BaseTool]:
        if isinstance(ref, ToolBinding):
            if ref.type == "mcp":
                return _resolve_mcp_binding(ref)
            raise NotImplementedError(
                f"tool binding type={ref.type!r} (name={ref.name!r}) is not wired "
                f"up until {_BINDING_MILESTONE[ref.type]} — see PROJECT.md §3"
            )
        try:
            return [self._native[ref]]
        except KeyError:
            raise KeyError(
                f"no native tool registered under name {ref!r}; register it with "
                "ToolRegistry.register() before resolving"
            ) from None
