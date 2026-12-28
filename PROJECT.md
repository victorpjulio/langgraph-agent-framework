# langgraph-agent-framework — project status

How to install, run and configure it is in [`README.md`](README.md). Per-component design (the "§N" that
code comments cite) is in [`docs/design.md`](docs/design.md). Hand-confirmed gotchas are in
[`CLAUDE.md`](CLAUDE.md). This file tracks status, milestones, decisions and open questions.

**Status as of 2026-12-28: v0.31 shipped. Static chat UI serves LGF logo via `StaticFiles` mount. Source links now work — `stream_events.py` unwraps `ToolResult` string representation before `candidates_from()` parses tool results for file paths. All 455 tests pass (36 skipped). Routing eval: Qwen3.6-35B on heldout set (8 questions × 3 runs): 21/24 routing correct, 0% FINISH.**

## Scope

A no-code, config-driven framework for building and running agents. It keeps the declarative-config idea
proven by an earlier agent framework but swaps the orchestration core for LangGraph and the model layer for
LangChain, so the same YAML can target Claude, GPT, Gemini, Bedrock or a local model by editing config.
General-purpose from the start: nothing SRE-specific belongs in the core.

**Non-goals:** not porting any proprietary auth, alert correlation or SRE runbook content (those are
consumers); not a hosted product (a library plus CLI, usable standalone or embedded); not pretending LangGraph
graphs are not Python objects — the job is compiling a declarative config into one.

## Component status

"Built" means implemented and exercised by tests, and (where noted in the milestones) run live.

| § | Component | Status | Module |
|---|---|---|---|
| 1 | Config schema and loader (`extends`, `${VAR}` / `${VAR:-default}` interpolation) | built | `config_schema.py` |
| 2 | Graph compiler | `single` and `supervisor` built, nested to any depth; a supervisor takes `default_depth`, `max_hops`, `scope` and `require_worker`, and is asked again once when it names a worker that does not exist; a single graph takes `require_tool_use` and `max_tool_calls` (README, "Depth" and following). **`pipeline` and custom graph-builder refs not built** (raise `NotImplementedError`) | `graph_compiler.py` |
| 3 | Tool registry: native, MCP (stdio, streamable-http, SSE), `type: a2a` client, `a2a_skills` server side; `ToolInputError` for recoverable argument errors | built. v0.10 (`graph_skill`) wraps the compiled graph as a callable A2A skill alongside per-tool `a2a_skills:` | `tool_registry.py` |
| 4 | Model providers: anthropic, openai, ollama, google_genai, google_vertexai, bedrock, bedrock_converse, plus fallback | built | `model_provider.py` |
| 5 | Persistence: SQLite and Postgres checkpointers | built | `cli.py` |
| 6 | Human-in-the-loop approval gates (`requires_approval`) | built over `/chat` and the CLI; **not over `/stream` or the chat UI** | `approval.py` |
| 7 | CLI: `list`, `run`, `serve`, standalone `serve <agent>` | built. **`run -i` not built** | `cli.py` |
| 8 | HTTP server: chat, SSE streaming, skills; `NoAuth`, `ApiKeyAuth`, `OidcAuth`; `depth` on `/chat` and `/stream`; `GET /agents/<name>` (graph kind and depth settings); `GET /agents/<name>/card` (structured agent card: name, description, categories, graph, skills list with tool descriptions, scopes from config.yaml — **built v0.10**); for an agent with `files:`, `GET /files/<agent>/<path>` (outside `--auth`: the signed, expiring query string is the authorisation) and a `sources` event after the answer | built | `server.py`, `file_links.py` |
| 9 | Observability: LangSmith, with an OpenTelemetry fallback | built | `observability.py` |
| 10 | Corpus: lazy skills, inlined skills, guidebooks. **Plugins tier not built**; per-tool skills tier deliberately not built | built (as noted) | `skill_registry.py`, `inlined_skills.py`, `guidebook.py` |
| 11 | Testing: fake models and embeddings, no real provider calls | in place | `tests/` |
| 12 | Secrets backend | **deferred** — env vars only | — |
| 13 | Memory and RAG: `knowledge_bases:` (`in_memory`, `pgvector`), long-term memory via `Store`. **`chroma`, `faiss`, `milvus` not built** (raise `NotImplementedError`) | built (as noted) | `knowledge_base.py`, `memory.py` |
| 14 | Dynamic model routing (`criteria`) with a shared `ReliabilityTracker` | built. `strategy: custom` tested (v0.26). | `model_router.py`, `reliability.py` |
| 15 | Resource authorization: identity propagation, pluggable `Authorizer`, `authorize` node | built. "Filter a result set by access" not built | `authorization.py` |
| 16 | Curated tool access: three static allow/deny layers | built | `tool_access.py` |
| 17 | Static chat UI served at `GET /` | built; renders Markdown (tables, lists, code, http(s) links) by building DOM nodes, never `innerHTML` (`tests/test_markdown_render.py`, needs Node); a Depth menu, shown only for a supervisor and starting at that agent's own `default_depth` (`tests/test_supervisor_depth.py`, needs Node), sent with every request while shown; a "Files" line of same-origin `/files/` links under an answer (`tests/test_file_links.py`, needs Node); works over plain `http://<network address>`: the conversation id no longer needs a secure context (`tests/test_chat_thread_id.py`, needs Node); serves a framework logo at `/logo-default.jpg` via `StaticFiles` mount (v0.30) | `static/`, `server.py` |
| 18 | HTTP health endpoint: `GET /agents/{name}/health` — runs a lightweight prompt through the agent chain, returns `{ok, answer, error}`; unauthenticated; default prompt per agent name (opie → DNS, libby → file listing) | built (2026-12-23) | `server.py` |
| 19 | `check_self` diagnostic tool: compiled into every agent at graph-compile time; reports name, graph type, model, workers, and framework version; no config needed | built (2026-12-23) | `check_self.py` |
| 12 | Runtime secrets: `secrets:` field in agent config validates required env vars at compile time, prevents duplicate env-name declarations, reports status in `check_self` (v0.14); resolves secrets once and binds them into tool arguments via `secret_binder.py` — tools declare dependencies via `@_bind_secrets()` decorator (v0.15); backwards compatible (unmigrated tools still read os.environ) | built (2026-12-23) | `secrets.py`, `secret_binder.py` |
| — | Scope measurement: `python -m framework.scope_check` asks a supervisor for its first decision only (no worker runs) on question sets whose sets carry a pass rule (`none`, `most`, `few`, `report`) | built; used on Libby and Opie | `scope_check.py` |
| — | File links: HMAC-signed, expiring links to files a tool result named and the answer mentions; `named_in()` is the rule for "the answer cites this file" | built; live on Libby | `file_links.py` |

| v0.14 | Runtime secrets (§12): `secrets:` field validates required env vars; `secret_binder.py` binds secrets into tool args via `@_bind_secrets()` | built (2026-12-23) | `secrets.py`, `secret_binder.py` |
| v0.15 | Test suite recovery (§19): `check_self` patch in `conftest.py` to fix `GenericFakeChatModel.bind_tools` breakage | built (2026-12-24) | `tests/conftest.py`, `tests/test_graph_compiler.py` |
| v0.16 | Secrets Phase 2: all 6 forgejo tools migrated to `@_bind_secrets()` pattern | built (2026-12-24) | `agents/opie/workers/network/workers/forgejo/tools.py` |
| v0.17 | Secrets Phase 3: remove all env fallbacks, params made required | built (2026-12-24) | `framework/secrets.py`, forgejo config |
| v0.18 | Tool-calling supervisor routing (§F-1): replaces `SupervisorDecision` structured output with `route_to_<worker>` tools returning `Command(goto=...)`; eliminates `_flatten_for_supervisor()` | built (2026-12-24) | `framework/graph_compiler.py`, tests |
| v0.19 | Supervisor routing eval harness (§F-2): `supervisor_routing_eval.py` with `--model` JSON override; shared question set | built (2026-12-24) | `scripts/eval/supervisor_routing_eval.py`, `evals/questions.json` |
| v0.20 | Nesting depth constraint (§F-3): `max_nesting` field on AgentConfig (default 3), enforced at compile time | built (2026-12-24) | `framework/config_schema.py`, `tests/test_supervisor_nesting.py` |
| v0.21 | Hierarchical depth (§F-4): `configurable.depth` flows through nesting chain; precedence: configurable > agent default > sub-supervisor default | built (2026-12-24) | `framework/graph_compiler.py` |
| v0.22 | Tool result protocol (§F-4): `ToolResult` dataclass, `@_bind_result` decorator, `validate_tool_results()` compile-time checker | built (2026-12-24) | `framework/tool_errors.py`, tests |
| v0.23 | Scratch turn-state validation (§F-6): 2 SqliteSaver tests proving `scratch.turn` resets `hops` between questions | built (2026-12-24) | `tests/test_scratch_turn_state.py` |
| v0.24 | Routing eval measurements: Qwen3.6-35B 21/24 (0% FINISH), Qwen3.8-27B 22/24 (0% FINISH). F-1, F-2, F-3 closed. | built (2026-12-24) | `scripts/eval/supervisor_routing_eval.py` |
| v0.25 | `strategy: custom` routing tested; `validate_tool_results()` wired into graph compiler | built (2026-12-24) | `tests/test_model_router.py`, `framework/graph_compiler.py` |
| v0.26 | Subgraph worker tool call events verified: `tool_start`/`tool_end` emitted in event stream, attributed to innermost worker | built (2026-12-26) | `framework/stream_events.py`, `tests/test_subgraph_tool_calls.py` |
| v0.27 | Entrypoint DNS fix: `docker-entrypoint.sh` no longer overwrites `/etc/resolv.conf` when `FIX_DNS` is unset | built (2026-12-27) | `docker-entrypoint.sh` |
| v0.28 | EventTranslator `agent` field in route events: translator includes `"agent"` when created with agent name | built (2026-12-28) | `framework/stream_events.py`, `framework/server.py` |
| v0.29 | Static assets: logo served via `StaticFiles` mount at `/logo-default.jpg` | built (2026-12-28) | `framework/static/`, `framework/server.py` |
| v0.30 | Source links fix (§17): `stream_events.py` unwraps `ToolResult` string, regex extracts `data` field for `candidates_from()` | built (2026-12-28) | `framework/stream_events.py` |

## Milestones (early)

| Phase | Deliverable | State |
|---|---|---|
| v0.1 | Config schema, single-agent ReAct graph, CLI `run`, fake-model tests | ✅ |
| v0.2 | Multi-provider model layer, tool registry (native, MCP over 3 transports), fallback models | ✅ |
| v0.3 | Supervisor topology, SQLite checkpointer, dynamic model routing with `ReliabilityTracker` | ✅ |
| v0.4 | Corpus (guidebooks, lazy/inlined skills), Memory and RAG (`in_memory` knowledge bases, long-term `Store`) | ✅ |
| v0.5 | `serve` with streaming and auth, approval gates, A2A client/server, `ops-triage` capstone | ✅ |
| v0.6 | `OidcAuth`, OTel observability fallback, resource authorization with A2A identity propagation | ✅ |
| v0.7 | Postgres checkpointer/Store, identity on HTTP surface, guidebook `remote_retriever:` | ✅ |
| v0.8 | `pgvector` backend, standalone `serve <agent>`, checkpointer threading into nested supervisors | ✅ |
| v0.9 | Static chat UI with per-token streaming, events stream, tool activity panel | ✅ |
| v0.10 | `graph_skill`: compile whole graph as one A2A skill; agent card discovery (`GET /agents/{name}/card`) | ✅ |
| Hardening | `${VAR}` interpolation, lazy `jwt` import (fixes `SIGILL`), DNS repair at container start, `ToolInputError` for recoverable tool errors | ✅ |

**Bugs that live runs caught but unit tests could not:** a missing `thread_id`
with an always-attached checkpointer raised on every request (v0.5); a bare-`**kwargs` tool schema silently
dropped every argument (v0.5); `guidebooks[].path` was not resolved relative to its config file (v0.5);
`ReliabilityTracker` had never been constructed by the CLI or server, so it had only ever run in tests (v0.7);
nested supervisors did not receive the checkpointer, so `requires_approval` anywhere inside one failed at
compile time (v0.8); the chat UI's SSE parser searched for `"\n\n"` but `sse_starlette` separates blocks with
`"\r\n"`, so nothing ever rendered despite a clean 200 (v0.9). Most have regression tests; the chat-UI parser
bug does not, because it lives in browser JS with no automated test. The general lessons are in `CLAUDE.md`.
A router proxy that only checked for `"token"` events to detect a successful stream silently dropped all
structured events (no `tool_start`, `tool_end`, or `route` were relayed through L.I.A.N.); the `seen_tokens` check
was replaced with `seen_events` that sets True on any non-empty SSE block.

## Examples

All under `examples/`; each exists to prove one capability.

| Example | Proves |
|---|---|
| `research-lookup` | Single agent with a native tool (`web_fetch`) and a skill — the first end-to-end agent |
| `local-echo` | A local model through an OpenAI-compatible server (currently oMLX) |
| `mcp-demo` | MCP tools over stdio |
| `triage-supervisor` | Supervisor topology with two workers |
| `curated-access-demo` | Three-layer tool allow/deny (§16) |
| `authorization-demo` | Identity-gated tools and an `Authorizer` (§15) |
| `approval-demo` | `requires_approval` with pause and resume (§6) |
| `memory-demo`, `a2a-consumer/a2a-demo` | Long-term memory, and the A2A client/server pair |
| `model-router-demo` | Criteria-based model routing (§14) |
| `skills-demo` | Lazy skill loading (§10) |
| `ops-triage` | The capstone: three agents over two `serve` processes, a wide tool set, guidebook, skills, remote memory and RAG |

## Not built, on purpose

Each has no forcing function yet; none is a forgotten gap.

- **`pipeline` topology and custom graph-builder refs** (§2). **`run -i` interactive mode** (§7).
- **Corpus plugins tier** (§10), and the per-tool skills tier, which has no shared named-tool directory to attach to.
- **`chroma`, `faiss`, `milvus` vector backends** (§13); only `in_memory` and `pgvector` exist.
- **Authorization: filtering a result set by access** (§15), group-based agent gating, and a request-time override lock.
- **A secrets backend** (§12). Env vars suffice for a local library; it becomes required once the server is hosted
  multi-tenant.
- **Approval resume over `/stream` and in the chat UI.** `/chat` has a `resume` field; `/stream` does not, and whether an
  interrupt even surfaces through the token stream is unverified. An agent that pauses mid-stream just stops.
- **Chat UI extras:** markdown rendering, history across a page reload, token streaming for single-graph agents (`events` mode shows their answer whole).
- **`graph_skill`** (v0.10), **agent card / discovery** (v0.11), and conformance with Google's actual A2A protocol (Decision 6).
- **Running outside the development network.** Resolved 2026-12-15: `Dockerfile` uses `python:3.11-slim-bookworm` from Docker Hub, `pyproject.toml` uses public PyPI, `uv.lock` re-resolved from scratch. Exact pins like `langchain-core==1.6.3` resolved successfully on public PyPI (verified by `uv lock --upgrade` and 392 unit tests passing). `docker-wheels/` directory exists but unused.
- **`memory: true` across separate CLI runs.** The in-memory `Store` has no disk persistence and `recall` returns facts
  unranked; cross-process memory needs `--store-db` pointing at Postgres.

## Known issues

- `tests/test_tool_registry.py::test_mcp_binding_over_real_http_transport` fails when no MCP HTTP server is listening:
  its reachability check reads a sandbox proxy's 502 ("nothing listening") as "reachable", so it fails instead of
  skipping. Understood, not fixed.
- **The guards are retries, not guarantees.** `require_tool_use`, `require_worker` and the wrong-worker retry ask the model again once; a model can still answer without a tool or finish first, and oMLX ignores `tool_choice: required`. Measured effects are in `langgraph-agent-libby`'s and `langgraph-agent-opie`'s `PROJECT.md`.
- `docs/design.md` narrates the design as it evolved and lags the code in places (§14 describes `strategy: custom` as a
  future escape hatch, though it is implemented). Where it disagrees with the code or this file, those win.
- **Fast depth sidesteps the above for the cost of review.** In fast depth the worker's closing text is the answer and the supervisor is not called again; its rewrite was 44 of 70 s in one measured Libby question, and the worker's text matched it on the six questions compared (Libby's `PROJECT.md`). A worker's wrong answer then reaches the user unreviewed, and a question that needs two workers gets only the first one's answer.
- **The supervisor's answer still travels in `task`.** The FINISH rules in its prompt took defect runs from 11/44 to
  0/44 on a local 9B model, but that is a prompt, not a structural guarantee: a model that ignores it reproduces the
  problem, and rewording the same rules (instead of using the validated text) gave 3/44 defects.

## Decisions

1. **Packaging: one repo, `framework/` is the importable package.** `examples/`, `skills/`, `tests/`, `templates/` and
   `docs/` are excluded from the wheel. Revisit once external users exist.
2. **Routing uses conditional edges for every built-in topology.** `Command`-based `goto` stays out of the declarative
   path: it embeds the routing decision in node code, which YAML cannot express. Resuming with `Command(resume=...)` is
   a different thing (the invoker continuing a run) and is fine.
3. **First example is a minimal research agent, not an SRE one**, so no domain assumptions leak into the core.
4. **The second example, `ops-triage`, reproduces a complex ops triage shape** (wide flat tool set, layered skills, a
   guidebook with RAG fallback) with memory and RAG pulled out as two remote agents over A2A, to exercise the client and
   server pair end to end.
5. **The chat UI reuses the SSE `/stream` endpoint; it does not add a WebSocket route** to match the earlier agent framework.
   A second transport would be duplication with no capability gain.
6. **`type: a2a` borrows the name and idea of Google's Agent2Agent protocol but does not implement it.** The real spec is
   JSON-RPC, an Agent Card, a `Task` lifecycle and `Message`/`Part`/`Artifact` envelopes; this is plain REST with no task
   concept. **v0.11 adds a simplified Agent Card as structured JSON over REST** — one `GET /agents/{name}/card` endpoint
   returning a static card compiled at startup from the agent's config (`scope.covers`, worker descriptions, tool
   docstrings). No JSON-RPC, no Task lifecycle, no `Message`/`Part`/`Artifact` envelopes. Enough for discovery and routing
   between sibling repos. Every caller and callee is a sibling repo under this project's control, so conformance has no
   forcing function, and `graph_skill` is orthogonal to the wire protocol. **Full conformance with Google's A2A protocol
   revisited only when an externally built agent must interoperate.**

**Conventions.**
- Pin exact versions for `langgraph` and `langchain-core`, to make API-shape breakage a deliberate bump rather than silent.
- Never write a version you have not seen `uv` resolve in this environment: add unpinned, `uv sync`, read back, then pin.
- A feature with no execution path raises `NotImplementedError` naming its milestone; it never silently no-ops.
- A tool raises `ToolInputError` only for arguments the model can fix next turn, with a message saying what would be valid.
  Every other exception ends the run, so a real bug is never reported to the model as its own mistake.

## Remediation backlog

All framework reliability items (F-1 through F-7) are built and closed.

## Open questions

- **Should the supervisor's final answer stop travelling in `task`?** A separate plain-text final-answer step would remove the overloaded field, at the cost of one extra model call per turn. Revisit if the prompt fix proves fragile.
- **Approval resume over `/stream`.** `/chat` has a `resume` field; `/stream` does not. Needs a check of whether an interrupt surfaces through `.astream()` at all.
- **Is a retry the right way to make a small model look?** `require_tool_use` retries once; oMLX ignores `tool_choice: required`. Re-test when oMLX changes.
