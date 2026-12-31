"""CLI (§7): `list`, `run`, and `serve` (§8, v0.5) — `serve <agent>` (v0.8)
serves just that one agent standalone, same `/agents/<name>/...` shape as
multi-agent `serve`. Interactive `run -i` mode remains open.

Agents live under `<agents-dir>/<name>/config.yaml` (default `./agents`, matching
how a standalone/embedded user of this library would lay out their own agents —
this framework doesn't ship any agents itself). Native tool implementations come
from a colocated `<agent-dir>/tools.py` exposing a `TOOLS: list`, loaded by file
path rather than dotted import — agent directory names aren't required to be
valid Python identifiers (`research-lookup` isn't), so `importlib.import_module`
can't reach them. `--tools-module` remains as an explicit dotted-path override
for anyone who *does* want to ship tools as a real installed package.

`--checkpoint-db` + `--thread-id` (v0.3, §5) give `run` real cross-invocation
persistence — `SqliteSaver` by default, or `PostgresSaver` (v0.7) if the value is a
`postgresql://`/`postgres://` URI, inferred from the string's own scheme, not a
separate flag. Confirmed by hand that a second `run_agent()` call against the same db
(SQLite file, or the same Postgres database) and thread id sees the first call's
messages, not just its own. Omitting both keeps the original no-persistence behavior
exactly as before.

`memory: true` (§13) gets an `InMemoryStore` built fresh in `main()` on every
invocation by default — unlike the checkpointer, this does **not** persist across
separate `run` calls (confirmed by hand: LangGraph's `InMemoryStore` has no disk
persistence at all, no `dump`/`load`). It's real within one invocation (a model that
calls `remember` then `recall` in the same turn sees its own write), and real across
threads in a long-running *embedded* process that keeps one `Store` instance alive
across multiple `graph.invoke()` calls — just not across two separate CLI processes,
unless `--store-db` (v0.7) points at a real Postgres database via `PostgresStore`, the
only other backend — there's no SQLite-backed `Store` at all, LangGraph doesn't ship
one.

`serve` (§8) is exactly that long-running embedded process — every agent under
`--agents-dir` is compiled *once*, at server startup, sharing one `Store` and one
checkpointer (`InMemorySaver`/`InMemoryStore` by default, or `SqliteSaver`/
`PostgresSaver`/`PostgresStore` per `--checkpoint-db`/`--store-db`) across every
request for the server's lifetime. This is the real, live-demonstrable case for
`memory: true` crossing threads that `run`'s one-shot process can't show — and, with
`--checkpoint-db`/`--store-db` both pointed at Postgres, the real case Postgres exists
for at all: state actually shared across more than one running `serve` process, which
neither SQLite nor `InMemoryStore` can ever do (each is scoped to one process).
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
from langgraph.checkpoint.postgres import PostgresSaver
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.store.base import BaseStore, IndexConfig
from langgraph.store.memory import InMemoryStore
from langgraph.store.postgres import PostgresStore
from langgraph.types import Command

from framework.agent_loader import build_tool_registry
from framework.config_schema import load_agent_config
from framework.agent_card import compile_agent_card_summary
from framework.config_schema import load_agent_config
from framework.graph_compiler import compile_agent_graph
from framework.observability import build_observability_callbacks
from framework.reliability import ReliabilityTracker
from framework.skill_registry import SkillRegistry
from framework.tool_access import McpPolicy, load_mcp_policy

DEFAULT_AGENTS_DIR = Path("agents")
DEFAULT_SKILLS_DIR = Path("skills")


def discover_agents(agents_dir: Path) -> list[str]:
    if not agents_dir.is_dir():
        return []
    return sorted(p.parent.name for p in agents_dir.glob("*/config.yaml"))


def _is_postgres_uri(value: str) -> bool:
    return value.startswith("postgresql://") or value.startswith("postgres://")


@contextmanager
def _checkpointer_context(checkpoint_db: str | None):
    """`SqliteSaver`/`PostgresSaver.from_conn_string` are themselves context
    managers — confirmed by hand. `checkpoint_db is None` keeps the
    no-persistence path identical to before Postgres support existed: no
    checkpointer, no `thread_id` required in config. Backend is inferred
    from the connection string's own scheme (`postgresql://`/`postgres://`
    -> Postgres, anything else -> a SQLite file path) rather than a separate
    `--checkpoint-backend` flag — the two schemes are never ambiguous with
    each other, so there's nothing a second flag would disambiguate.

    ⚠️ Confirmed by hand, the *opposite* of `SqliteSaver`: `PostgresSaver.
    setup()`'s own docstring says it "MUST be called directly by the user
    the first time checkpointer is used" — `SqliteSaver.setup()`'s says the
    opposite ("should not be called directly by the user ... called
    automatically when needed"). Idempotent (checks its own migrations
    table before doing anything), so calling it on every process start is
    correct, not just harmless."""
    if checkpoint_db is None:
        yield None
    elif _is_postgres_uri(checkpoint_db):
        with PostgresSaver.from_conn_string(checkpoint_db) as saver:
            saver.setup()
            yield saver
    else:
        with SqliteSaver.from_conn_string(checkpoint_db) as saver:
            yield saver


@contextmanager
def _store_context(
    store_db: str | None,
    *,
    index_dims: int | None = None,
    index_embed_provider: str | None = None,
    index_embed_model: str | None = None,
):
    """No SQLite backend for the `Store` at all, deliberately — LangGraph
    itself doesn't ship one, so the only real choices are in-memory or
    Postgres (unlike the checkpointer, which has both). `store_db` omitted
    -> a fresh `InMemoryStore` per process, same behavior as before Postgres
    support existed (does not persist across separate `run` calls — see
    this module's own docstring). A value that isn't a `postgresql://` URI
    is a real config error, not a silent fallback to in-memory — the same
    "misconfigured -> raise loudly" posture `--store-db` should hold, given
    the whole point of setting it is durable, shared state.

    Same `.setup()` requirement as `PostgresSaver` — confirmed by hand,
    `PostgresStore.setup()`'s own docstring uses the identical "MUST be
    called directly" language.

    `index_dims` (v0.13): if set, creates a `PostgresIndexConfig(dims=index_dims)`
    on the store, enabling vector search in the Postgres-backed store. Without
    an embedding function configured, `recall()` returns all items unranked
    (same as in-memory). The index is what enables semantic ranking once
    embeddings are wired up.

    `index_embed_provider`/`index_embed_model` (v0.14): if both are set,
    creates an `IndexConfig` with a real embedding function (`init_embeddings`),
    enabling semantic ranking in `recall()`. Without these, the index is
    dimension-only (semantic search is unranked)."""
    if store_db is None:
        yield InMemoryStore()
    elif _is_postgres_uri(store_db):
        index = None
        if index_dims is not None:
            from framework.knowledge_base import _resolve_embedding

            embed = None
            if index_embed_provider and index_embed_model:
                try:
                    embed = _resolve_embedding(
                        type(
                            "_EmbeddingConfig",
                            (),
                            {
                                "provider": index_embed_provider,
                                "model": index_embed_model,
                            },
                        )(),
                    )
                except Exception:
                    # Embedding setup is optional — the index exists
                    # (dims are set) but semantic ranking falls back to
                    # unranked returns until embedding config arrives.
                    embed = None
            index = IndexConfig(dims=index_dims, embed=embed) if index_dims else None
        with PostgresStore.from_conn_string(store_db, index=index) as store:
            store.setup()
            yield store
    else:
        raise ValueError(
            f"--store-db must be a postgresql://... URI, got {store_db!r} — "
            "the Store has no SQLite backend (LangGraph doesn't ship one); "
            "omit --store-db for in-memory-only, or point it at a real "
            "Postgres database"
        )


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
    reliability_tracker: ReliabilityTracker | None = None,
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
    as §4's model providers. `reliability_tracker` (§14, v0.7) is likewise a
    seam mirroring `model=`/`checkpointer=` — `main()` always constructs a
    real one, backed by whichever `Store` `--store-db` resolved to (§13),
    same "always present, Postgres only if configured" posture `memory_store`
    itself already has.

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
        reliability_tracker=reliability_tracker,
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
    subparsers.add_parser("list-cards", help="list agents with card summaries (name, description, categories)")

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
        help="SQLite file, or a postgresql://... URI (§5/§7), to persist "
        "conversation state in — requires --thread-id",
    )
    run_parser.add_argument(
        "--thread-id",
        default=None,
        help="conversation id to persist/resume — requires --checkpoint-db",
    )
    run_parser.add_argument(
        "--store-db",
        default=None,
        help="§13/§7: a postgresql://... URI for long-term memory (memory: "
        "true) — omit for in-memory-only (real within one invocation, gone "
        "after). No SQLite option; Postgres or in-memory only.",
    )
    run_parser.add_argument(
        "--store-index",
        default=None,
        type=int,
        help="§13 (v0.13): vector index dimension for --store-db Postgres store "
        "(e.g. 1536 for OpenAI text-embedding-3-small, 384 for bge-small). "
        "Enables vector index; without an embedding function, recall() returns "
        "all items unranked — this creates the index as the first step toward "
        "semantic ranking.",
    )
    run_parser.add_argument(
        "--store-embed-provider",
        default=None,
        help="§13 (v0.14): embedding provider for --store-db index (e.g. "
        "openai, ollama) — requires --store-embed-model; enables semantic "
        "ranking in recall() over the vector index",
    )
    run_parser.add_argument(
        "--store-embed-model",
        default=None,
        help="§13 (v0.14): embedding model name for --store-db index "
        "(e.g. text-embedding-3-small, nomic-embed-text); requires "
        "--store-embed-provider",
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
        "serve", help="serve every agent under --agents-dir over HTTP (§8), or one agent standalone"
    )
    serve_parser.add_argument(
        "agent",
        nargs="?",
        default=None,
        help="serve only this one agent (standalone mode) instead of every "
        "agent under --agents-dir — same /agents/<name>/... URL shape either way",
    )
    serve_parser.add_argument("--host", default="127.0.0.1")
    serve_parser.add_argument("--port", type=int, default=8000)
    serve_parser.add_argument(
        "--checkpoint-db",
        default=None,
        help="SQLite file, or a postgresql://... URI (§5/§7 — the real answer "
        "for state shared across multiple serve instances), for cross-restart "
        "persistence — omit for in-memory-only (real within the server's "
        "lifetime, gone on restart)",
    )
    serve_parser.add_argument(
        "--store-db",
        default=None,
        help="§13/§7: a postgresql://... URI for long-term memory (memory: "
        "true) shared across multiple serve instances — omit for "
        "in-memory-only (real within this server's lifetime, gone on "
        "restart, never shared across replicas). No SQLite option.",
    )
    serve_parser.add_argument(
        "--store-index",
        default=None,
        type=int,
        help="§13 (v0.13): vector index dimension for --store-db Postgres store "
        "(e.g. 1536 for OpenAI text-embedding-3-small, 384 for bge-small). "
        "Enables vector index; without an embedding function, recall() returns "
        "all items unranked — this creates the index as the first step toward "
        "semantic ranking.",
    )
    serve_parser.add_argument(
        "--store-embed-provider",
        default=None,
        help="§13 (v0.14): embedding provider for --store-db index (e.g. "
        "openai, ollama) — requires --store-embed-model; enables semantic "
        "ranking in recall() over the vector index",
    )
    serve_parser.add_argument(
        "--store-embed-model",
        default=None,
        help="§13 (v0.14): embedding model name for --store-db index "
        "(e.g. text-embedding-3-small, nomic-embed-text); requires "
        "--store-embed-provider",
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
    elif args.command == "list-cards":
        agents = discover_agents(args.agents_dir)
        if not agents:
            print(f"no agents found under {args.agents_dir}")
        for name in agents:
            agent_dir = args.agents_dir / name
            config = load_agent_config(agent_dir / "config.yaml")
            summary = compile_agent_card_summary(config)
            print(f"{summary['name']}: {summary['description']}")
            if summary['categories']:
                print(f"  categories: {', '.join(summary['categories'])}")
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
            with (
                _checkpointer_context(args.checkpoint_db) as checkpointer,
                _store_context(
                    args.store_db,
                    index_dims=args.store_index,
                    index_embed_provider=args.store_embed_provider,
                    index_embed_model=args.store_embed_model,
                ) as store,
            ):
                output = run_agent(
                    args.agent,
                    args.prompt,
                    args.agents_dir,
                    args.tools_module,
                    checkpointer=checkpointer,
                    thread_id=args.thread_id,
                    skill_registry=SkillRegistry(args.skills_dir),
                    # In-memory by default — does NOT persist across separate
                    # `run` calls unless --store-db points at real Postgres
                    # (§7/§13); see this module's own docstring.
                    memory_store=store,
                    # §14: always constructed, backed by the same store —
                    # real cross-restart circuit-breaker state only if
                    # --store-db points at Postgres, in-memory-per-process
                    # otherwise, same posture memory_store itself already has.
                    reliability_tracker=ReliabilityTracker(store=store),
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
        with (
            _checkpointer_context(args.checkpoint_db) as checkpointer,
            _store_context(
                args.store_db,
                index_dims=args.store_index,
                index_embed_provider=args.store_embed_provider,
                index_embed_model=args.store_embed_model,
            ) as store,
        ):
            try:
                app = build_app(
                    args.agents_dir,
                    skills_dir=args.skills_dir,
                    auth=auth,
                    checkpointer=checkpointer or InMemorySaver(),
                    memory_store=store,
                    mcp_policy=load_mcp_policy(args.mcp_policy_file),
                    only=args.agent,
                )
            except FileNotFoundError as exc:
                print(str(exc), file=sys.stderr)
                raise SystemExit(1) from exc
            uvicorn.run(app, host=args.host, port=args.port)
