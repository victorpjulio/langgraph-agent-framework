"""CLI (§7): `list` and `run` for v0.1. Interactive `-i` mode and `serve` are v0.5.

Agents live under `<agents-dir>/<name>/config.yaml` (default `./agents`, matching
how a standalone/embedded user of this library would lay out their own agents —
this framework doesn't ship any agents itself). Native tool implementations come
from a colocated `<agent-dir>/tools.py` exposing a `TOOLS: list`, loaded by file
path rather than dotted import — agent directory names aren't required to be
valid Python identifiers (`research-lookup` isn't), so `importlib.import_module`
can't reach them. `--tools-module` remains as an explicit dotted-path override
for anyone who *does* want to ship tools as a real installed package.

`--checkpoint-db` + `--thread-id` (v0.3, §5) give `run` real cross-invocation
persistence via `SqliteSaver` — confirmed by hand that a second `run_agent()` call
against the same db file and thread id sees the first call's messages, not just its
own. Omitting both keeps the original no-persistence behavior exactly as before.

`memory: true` (§13) gets an `InMemoryStore` built fresh in `main()` on every
invocation — unlike the checkpointer, this does **not** persist across separate
`run` calls (confirmed by hand: LangGraph's `InMemoryStore` has no disk
persistence at all, no `dump`/`load`). It's real within one invocation (a model
that calls `remember` then `recall` in the same turn sees its own write), and
real across threads in a long-running *embedded* process that keeps one `Store`
instance alive across multiple `graph.invoke()` calls — just not across two
separate CLI processes. `PostgresStore` is the real answer for that, out of
scope here the same way Postgres/Redis are out of scope for the checkpointer.
"""

from __future__ import annotations

import argparse
import sys
from contextlib import contextmanager
from pathlib import Path

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import HumanMessage
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.store.base import BaseStore
from langgraph.store.memory import InMemoryStore

from framework.agent_loader import build_tool_registry
from framework.config_schema import load_agent_config
from framework.graph_compiler import compile_agent_graph
from framework.skill_registry import SkillRegistry

DEFAULT_AGENTS_DIR = Path("agents")
DEFAULT_SKILLS_DIR = Path("skills")


def discover_agents(agents_dir: Path) -> list[str]:
    if not agents_dir.is_dir():
        return []
    return sorted(p.parent.name for p in agents_dir.glob("*/config.yaml"))


@contextmanager
def _checkpointer_context(checkpoint_db: str | None):
    """`SqliteSaver.from_conn_string` is itself a context manager — confirmed by
    hand. `nullcontext(None)` keeps the no-persistence path identical to before
    this existed: no checkpointer, no thread_id in config."""
    if checkpoint_db is None:
        yield None
    else:
        with SqliteSaver.from_conn_string(checkpoint_db) as saver:
            yield saver


def run_agent(
    name: str,
    prompt: str,
    agents_dir: Path,
    tools_module: str | None = None,
    *,
    model: BaseChatModel | None = None,
    checkpointer: BaseCheckpointSaver | None = None,
    thread_id: str | None = None,
    skill_registry: SkillRegistry | None = None,
    memory_store: BaseStore | None = None,
) -> str:
    """`model` is a test-injection seam (mirrors compile_agent_graph's) — the
    real CLI path never passes it, so `run` always resolves a real model.
    `checkpointer`/`thread_id` must both be set or both be None — see `main()`'s
    validation; this function itself doesn't re-check that combination.

    Unlike `framework.agent_loader.load_and_compile_agent` (used for
    supervisor workers, §2), this keeps its own loading here rather than
    delegating, specifically to support `--tools-module` — a CLI-only
    override workers don't need."""
    agent_dir = agents_dir / name
    config_path = agent_dir / "config.yaml"
    if not config_path.exists():
        raise FileNotFoundError(f"no agent named {name!r} under {agents_dir}")

    config = load_agent_config(config_path)
    registry = build_tool_registry(agent_dir, tools_module)
    graph = compile_agent_graph(
        config,
        registry,
        model=model,
        checkpointer=checkpointer,
        skill_registry=skill_registry,
        memory_store=memory_store,
        agent_dir=agent_dir,
    )

    invoke_config = {"configurable": {"thread_id": thread_id}} if thread_id else None
    # NOTE: no "scratch" key here, deliberately — omitting a state key on invoke()
    # preserves its checkpointed value rather than resetting it (confirmed by
    # hand); nothing reads state["scratch"] yet, so this is a no-op today but
    # would silently reset it every turn once something does, if it were passed.
    result = graph.invoke({"messages": [HumanMessage(prompt)]}, config=invoke_config)
    return result["messages"][-1].content


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="langgraph-agent")
    parser.add_argument(
        "--agents-dir",
        type=Path,
        default=DEFAULT_AGENTS_DIR,
        help="directory containing <agent-name>/config.yaml subdirectories",
    )
    parser.add_argument(
        "--skills-dir",
        type=Path,
        default=DEFAULT_SKILLS_DIR,
        help="directory containing <skill-name>/SKILL.md lazy-tier skills (§10)",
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
    run_parser.add_argument(
        "--checkpoint-db",
        default=None,
        help="SQLite file to persist conversation state in — requires --thread-id",
    )
    run_parser.add_argument(
        "--thread-id",
        default=None,
        help="conversation id to persist/resume — requires --checkpoint-db",
    )

    args = parser.parse_args(argv)

    if args.command == "list":
        agents = discover_agents(args.agents_dir)
        if not agents:
            print(f"no agents found under {args.agents_dir}")
        for name in agents:
            print(name)
    elif args.command == "run":
        if bool(args.checkpoint_db) != bool(args.thread_id):
            print(
                "--checkpoint-db and --thread-id must be used together", file=sys.stderr
            )
            raise SystemExit(1)
        try:
            with _checkpointer_context(args.checkpoint_db) as checkpointer:
                output = run_agent(
                    args.agent,
                    args.prompt,
                    args.agents_dir,
                    args.tools_module,
                    checkpointer=checkpointer,
                    thread_id=args.thread_id,
                    skill_registry=SkillRegistry(args.skills_dir),
                    # Fresh every invocation — does NOT persist across
                    # separate `run` calls, see this module's own docstring.
                    memory_store=InMemoryStore(),
                )
        except FileNotFoundError as exc:
            print(str(exc), file=sys.stderr)
            raise SystemExit(1) from exc
        print(output)
