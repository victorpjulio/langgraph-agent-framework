"""CLI (§7): `list` and `run` for v0.1. Interactive `-i` mode and `serve` are v0.5.

Agents live under `<agents-dir>/<name>/config.yaml` (default `./agents`, matching
how a standalone/embedded user of this library would lay out their own agents —
this framework doesn't ship any agents itself). Native tool implementations come
from a colocated `<agent-dir>/tools.py` exposing a `TOOLS: list`, loaded by file
path rather than dotted import — agent directory names aren't required to be
valid Python identifiers (`research-lookup` isn't), so `importlib.import_module`
can't reach them. `--tools-module` remains as an explicit dotted-path override
for anyone who *does* want to ship tools as a real installed package.
"""

from __future__ import annotations

import argparse
import importlib
import importlib.util
import sys
from pathlib import Path

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import HumanMessage
from langchain_core.tools import BaseTool

from framework.config_schema import load_agent_config
from framework.graph_compiler import compile_agent_graph
from framework.tool_registry import ToolRegistry

DEFAULT_AGENTS_DIR = Path("agents")


def discover_agents(agents_dir: Path) -> list[str]:
    if not agents_dir.is_dir():
        return []
    return sorted(p.parent.name for p in agents_dir.glob("*/config.yaml"))


def _load_colocated_tools(agent_dir: Path) -> list[BaseTool]:
    tools_path = agent_dir / "tools.py"
    if not tools_path.exists():
        return []
    spec = importlib.util.spec_from_file_location(f"{agent_dir.name}_tools", tools_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)  # type: ignore[union-attr]
    return getattr(module, "TOOLS", [])


def _load_tool_registry(agent_dir: Path, tools_module: str | None) -> ToolRegistry:
    registry = ToolRegistry()
    if tools_module:
        module = importlib.import_module(tools_module)
        tools: list[BaseTool] = getattr(module, "TOOLS", [])
    else:
        tools = _load_colocated_tools(agent_dir)
    for t in tools:
        registry.register(t)
    return registry


def run_agent(
    name: str,
    prompt: str,
    agents_dir: Path,
    tools_module: str | None = None,
    *,
    model: BaseChatModel | None = None,
) -> str:
    """`model` is a test-injection seam (mirrors compile_agent_graph's) — the
    real CLI path never passes it, so `run` always resolves a real model."""
    agent_dir = agents_dir / name
    config_path = agent_dir / "config.yaml"
    if not config_path.exists():
        raise FileNotFoundError(f"no agent named {name!r} under {agents_dir}")

    config = load_agent_config(config_path)
    registry = _load_tool_registry(agent_dir, tools_module)
    graph = compile_agent_graph(config, registry, model=model)
    result = graph.invoke({"messages": [HumanMessage(prompt)], "scratch": {}})
    return result["messages"][-1].content


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="langgraph-agent")
    parser.add_argument(
        "--agents-dir",
        type=Path,
        default=DEFAULT_AGENTS_DIR,
        help="directory containing <agent-name>/config.yaml subdirectories",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)
    subparsers.add_parser("list", help="list available agents")

    run_parser = subparsers.add_parser("run", help="run an agent once with a prompt")
    run_parser.add_argument("agent", help="agent name")
    run_parser.add_argument("prompt", help="prompt to send")
    run_parser.add_argument(
        "--tools-module",
        default=None,
        help="dotted path to a module exposing a TOOLS list of native tools",
    )

    args = parser.parse_args(argv)

    if args.command == "list":
        agents = discover_agents(args.agents_dir)
        if not agents:
            print(f"no agents found under {args.agents_dir}")
        for name in agents:
            print(name)
    elif args.command == "run":
        try:
            output = run_agent(args.agent, args.prompt, args.agents_dir, args.tools_module)
        except FileNotFoundError as exc:
            print(str(exc), file=sys.stderr)
            raise SystemExit(1) from exc
        print(output)
