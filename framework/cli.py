"""CLI (§7): `list`, `run`, and `serve` (§8, v0.5). Interactive `-i` mode and
`serve <agent> --port N` (standalone, one-agent) remain open.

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

`serve` (§8) is exactly that long-running embedded process — every agent under
`--agents-dir` is compiled *once*, at server startup, sharing one `Store` and
one checkpointer (`InMemorySaver` by default, or `SqliteSaver` if
`--checkpoint-db` is given) across every request for the server's lifetime.
This is the real, live-demonstrable case for `memory: true` crossing threads
that `run`'s one-shot process can't show.
"""

from __future__ import annotations

import argparse
import json
import sys
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import HumanMessage
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.store.base import BaseStore
from langgraph.store.memory import InMemoryStore
from langgraph.types import Command

from framework.agent_loader import build_tool_registry
from framework.config_schema import load_agent_config
from framework.graph_compiler import compile_agent_graph
from framework.observability import build_observability_callbacks
from framework.skill_registry import SkillRegistry
from framework.tool_access import McpPolicy, load_mcp_policy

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
    prompt: str | None,
    agents_dir: Path,
    tools_module: str | None = None,
    *,
    model: BaseChatModel | None = None,
    checkpointer: BaseCheckpointSaver | None = None,
    thread_id: str | None = None,
    skill_registry: SkillRegistry | None = None,
    memory_store: BaseStore | None = None,
    resume: dict | None = None,
    mcp_policy: McpPolicy | None = None,
    identity: str | None = None,
    workspace: str | None = None,
) -> str:
    """`model` is a test-injection seam (mirrors compile_agent_graph's) — the
    real CLI path never passes it, so `run` always resolves a real model.
    `checkpointer`/`thread_id` must both be set or both be None — see `main()`'s
    validation; this function itself doesn't re-check that combination.
    `prompt`/`resume` are mutually exclusive — see `main()`'s validation for
    that pairing too. `identity`/`workspace` (§15) are `configurable` keys an
    authorization-gated tool's `authorize` node reads — like `thread_id`,
    they're invoke-time data, never YAML config, so they're CLI flags here
    rather than fields on `AgentConfig`. `identity` is just a subject string
    at this layer (no claims) — enough to live-test and drive the CLI; a
    richer identity (claims, a real token) is for whoever wires this to an
    actual auth layer, same "model the shape, not a specific provider" split
    as §4's model providers.

    Unlike `framework.agent_loader.load_and_compile_agent` (used for
    supervisor workers, §2), this keeps its own loading here rather than
    delegating, specifically to support `--tools-module` — a CLI-only
    override workers don't need."""
    agent_dir = agents_dir / name
    config_path = agent_dir / "config.yaml"
    if not config_path.exists():
        raise FileNotFoundError(f"no agent named {name!r} under {agents_dir}")

    config = load_agent_config(config_path)
    registry = build_tool_registry(agent_dir, tools_module, mcp_policy=mcp_policy)
    graph = compile_agent_graph(
        config,
        registry,
        model=model,
        checkpointer=checkpointer,
        skill_registry=skill_registry,
        memory_store=memory_store,
        agent_dir=agent_dir,
        mcp_policy=mcp_policy,
    )

    configurable: dict[str, Any] = {}
    if thread_id:
        configurable["thread_id"] = thread_id
    if identity:
        configurable["identity"] = {"subject": identity}
    if workspace:
        configurable["workspace"] = workspace

    # §9: only attached when LangSmith tracing isn't already active (see
    # build_observability_callbacks()'s own docstring) — the same
    # config={"callbacks": [...]} shape callers already use, so this needed
    # no change to compile_agent_graph itself; callbacks set at the
    # top-level invoke() propagate to every nested model/tool call.
    invoke_config: dict[str, Any] = {}
    if configurable:
        invoke_config["configurable"] = configurable
    callbacks = build_observability_callbacks()
    if callbacks:
        invoke_config["callbacks"] = callbacks
    invoke_config = invoke_config or None
    # §6: resuming a paused approval gate uses Command(resume=...) as the
    # invoke input instead of a fresh HumanMessage — this is the invoker
    # telling the graph how to continue a run it already started, not a
    # node returning Command(goto=...) to pick its own next step, so it
    # doesn't conflict with Decision 2's exclusion of Command-based routing
    # from the declarative path.
    invoke_input = Command(resume=resume) if resume is not None else {"messages": [HumanMessage(prompt)]}
    # NOTE: no "scratch" key here, deliberately — omitting a state key on invoke()
    # preserves its checkpointed value rather than resetting it (confirmed by
    # hand); nothing reads state["scratch"] yet, so this is a no-op today but
    # would silently reset it every turn once something does, if it were passed.
    result = graph.invoke(invoke_input, config=invoke_config)
    if "__interrupt__" in result:
        # Confirmed by hand: an interrupted result's last message is the
        # AIMessage that made the gated tool call, not an answer — its
        # .content is empty, so returning it here would silently look like
        # a blank response instead of a pending approval.
        interrupt_value = result["__interrupt__"][0].value
        return (
            f"[paused for approval] {interrupt_value}\n"
            f"Resume with: run {name} --resume '{{\"approved\": true}}' "
            f"--checkpoint-db <same db> --thread-id {thread_id}"
        )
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
    parser.add_argument(
        "--mcp-policy-file",
        type=Path,
        default=None,
        help="§16: YAML file curating a global default-deny list per MCP server, "
        "keyed on the server's real command+args or url — see framework/"
        "tool_access.py. Omit for no global policy (agent/binding-level "
        "allowed_tools/disallowed_tools in config.yaml still apply).",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)
    subparsers.add_parser("list", help="list available agents")

    run_parser = subparsers.add_parser("run", help="run an agent once with a prompt")
    run_parser.add_argument("agent", help="agent name")
    run_parser.add_argument("prompt", nargs="?", default=None, help="prompt to send")
    run_parser.add_argument(
        "--resume",
        default=None,
        help="§6: JSON approval decision to resume a paused run, e.g. "
        '\'{"approved": true}\' — mutually exclusive with prompt, requires '
        "--checkpoint-db/--thread-id matching the paused run",
    )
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
    run_parser.add_argument(
        "--identity",
        default=None,
        help="§15: subject for configurable.identity — required if a bound tool "
        "declares authorization:",
    )
    run_parser.add_argument(
        "--workspace",
        default=None,
        help="§15: workspace for configurable.workspace — required if a bound "
        "tool declares authorization:",
    )

    serve_parser = subparsers.add_parser(
        "serve", help="serve every agent under --agents-dir over HTTP (§8)"
    )
    serve_parser.add_argument("--host", default="127.0.0.1")
    serve_parser.add_argument("--port", type=int, default=8000)
    serve_parser.add_argument(
        "--checkpoint-db",
        default=None,
        help="SQLite file for cross-restart persistence — omit for in-memory-only "
        "(real within the server's lifetime, gone on restart)",
    )
    serve_parser.add_argument(
        "--auth",
        choices=["none", "api-key", "oidc"],
        default="none",
        help="auth strategy (§8) — 'oidc' verifies a real JWT against a real JWKS",
    )
    serve_parser.add_argument(
        "--auth-token", default=None, help="required bearer token when --auth api-key"
    )
    serve_parser.add_argument(
        "--oidc-issuer", default=None, help="required expected `iss` claim when --auth oidc"
    )
    serve_parser.add_argument(
        "--oidc-audience", default=None, help="required expected `aud` claim when --auth oidc"
    )
    serve_parser.add_argument(
        "--oidc-jwks-url",
        default=None,
        help="required JWKS endpoint URL when --auth oidc — the provider's own "
        ".well-known/openid-configuration's jwks_uri, resolved by hand and passed "
        "in directly; this flag doesn't do discovery itself",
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
        if bool(args.prompt) == bool(args.resume):
            print("exactly one of prompt or --resume must be given", file=sys.stderr)
            raise SystemExit(1)
        resume = json.loads(args.resume) if args.resume else None
        mcp_policy = load_mcp_policy(args.mcp_policy_file)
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
                    resume=resume,
                    mcp_policy=mcp_policy,
                    identity=args.identity,
                    workspace=args.workspace,
                )
        except FileNotFoundError as exc:
            print(str(exc), file=sys.stderr)
            raise SystemExit(1) from exc
        print(output)
    elif args.command == "serve":
        if args.auth == "api-key" and not args.auth_token:
            print("--auth api-key requires --auth-token", file=sys.stderr)
            raise SystemExit(1)
        if args.auth != "api-key" and args.auth_token:
            print("--auth-token requires --auth api-key", file=sys.stderr)
            raise SystemExit(1)
        oidc_flags_given = bool(args.oidc_issuer or args.oidc_audience or args.oidc_jwks_url)
        if args.auth == "oidc" and not (args.oidc_issuer and args.oidc_audience and args.oidc_jwks_url):
            print(
                "--auth oidc requires --oidc-issuer, --oidc-audience, and "
                "--oidc-jwks-url",
                file=sys.stderr,
            )
            raise SystemExit(1)
        if args.auth != "oidc" and oidc_flags_given:
            print(
                "--oidc-issuer/--oidc-audience/--oidc-jwks-url require --auth oidc",
                file=sys.stderr,
            )
            raise SystemExit(1)

        # Lazy import: framework.server imports discover_agents from this
        # module, so importing it at module load time would be circular.
        import uvicorn

        from framework.server import ApiKeyAuth, NoAuth, OidcAuth, build_app

        if args.auth == "api-key":
            auth = ApiKeyAuth(args.auth_token)
        elif args.auth == "oidc":
            auth = OidcAuth(args.oidc_issuer, args.oidc_audience, args.oidc_jwks_url)
        else:
            auth = NoAuth()
        with _checkpointer_context(args.checkpoint_db) as checkpointer:
            app = build_app(
                args.agents_dir,
                skills_dir=args.skills_dir,
                auth=auth,
                checkpointer=checkpointer or InMemorySaver(),
                memory_store=InMemoryStore(),
                mcp_policy=load_mcp_policy(args.mcp_policy_file),
            )
            uvicorn.run(app, host=args.host, port=args.port)
