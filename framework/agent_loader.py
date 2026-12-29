"""Agent loader: shared "load a config, build its tool registry, compile its
graph" logic — used by the CLI (§7) and, recursively, by the supervisor
topology (§2, v0.3) to compile each worker as its own independent agent.

Native tool implementations come from a colocated `<agent-dir>/tools.py`
exposing a `TOOLS: list`, loaded by file path rather than dotted import —
agent directory names aren't required to be valid Python identifiers
(`research-lookup` isn't), so `importlib.import_module` can't reach them.
"""

from __future__ import annotations

import importlib
import importlib.util
from pathlib import Path
from typing import Any

from langchain_core.tools import BaseTool
from langgraph.graph.state import CompiledStateGraph

from framework.config_schema import load_agent_config
from framework.tool_access import McpPolicy
from framework.tool_registry import ToolRegistry


def load_colocated_tools(agent_dir: Path) -> list[BaseTool]:
    tools_path = agent_dir / "tools.py"
    if not tools_path.exists():
        return []
    spec = importlib.util.spec_from_file_location(f"{agent_dir.name}_tools", tools_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)  # type: ignore[union-attr]
    return getattr(module, "TOOLS", [])


def build_tool_registry(
    agent_dir: Path, tools_module: str | None = None, *, mcp_policy: McpPolicy | None = None
) -> ToolRegistry:
    registry = ToolRegistry(mcp_policy=mcp_policy)
    if tools_module:
        module = importlib.import_module(tools_module)
        tools: list[BaseTool] = getattr(module, "TOOLS", [])
    else:
        tools = load_colocated_tools(agent_dir)
    for t in tools:
        registry.register(t)
    return registry


def load_and_compile_agent(
    config_path: Path, *, mcp_policy: McpPolicy | None = None, **compile_kwargs: Any
) -> CompiledStateGraph:
    """Loads `config_path`, builds its (colocated-tools-only — no
    `--tools-module` override at this level) tool registry, and compiles its
    graph. `mcp_policy` (§16) goes to `build_tool_registry`, not
    `compile_agent_graph` — `compile_kwargs` are forwarded to
    `compile_agent_graph` (e.g. `checkpointer=`, `reliability_tracker=`)."""
    from framework.graph_compiler import compile_agent_graph  # lazy: breaks the
    # graph_compiler <-> agent_loader cycle — the supervisor topology (§2) calls
    # this function to compile each worker, so graph_compiler.py can't import
    # this module at the top level without a circular import.

    config = load_agent_config(config_path)
    registry = build_tool_registry(config_path.parent, mcp_policy=mcp_policy)
    return compile_agent_graph(
        config, registry, agent_dir=config_path.parent, mcp_policy=mcp_policy, **compile_kwargs
    )
