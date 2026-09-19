"""Tool registry (§3): resolves config `tools:` entries into bound LangChain tools.

v0.1 scope: native `@tool` functions only, looked up by name from a registry the
caller populates. MCP servers and `type: a2a` remote-agent bindings (§3) both raise
NotImplementedError naming the milestone that adds them, rather than disappearing
silently — see PROJECT.md's note on the original framework's MCP failures being
silent; this one deliberately isn't.
"""

from __future__ import annotations

from langchain_core.tools import BaseTool

from framework.config_schema import ToolBinding, ToolRef

_BINDING_MILESTONE = {"mcp": "v0.2 (MCP)", "a2a": "v0.5 (A2A client)"}


class ToolRegistry:
    """Maps native tool names to bound LangChain tools."""

    def __init__(self) -> None:
        self._native: dict[str, BaseTool] = {}

    def register(self, tool: BaseTool) -> None:
        self._native[tool.name] = tool

    def resolve(self, refs: list[ToolRef]) -> list[BaseTool]:
        return [self._resolve_one(ref) for ref in refs]

    def _resolve_one(self, ref: ToolRef) -> BaseTool:
        if isinstance(ref, ToolBinding):
            raise NotImplementedError(
                f"tool binding type={ref.type!r} (name={ref.name!r}) is not wired "
                f"up until {_BINDING_MILESTONE[ref.type]} — see PROJECT.md §3"
            )
        try:
            return self._native[ref]
        except KeyError:
            raise KeyError(
                f"no native tool registered under name {ref!r}; register it with "
                "ToolRegistry.register() before resolving"
            ) from None
