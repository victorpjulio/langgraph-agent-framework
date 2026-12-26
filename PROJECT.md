# langgraph-agent-framework — project status

How to install, run and configure it is in [`README.md`](README.md). Per-component design (the "§N" that
code comments cite) is in [`docs/design.md`](docs/design.md). Hand-confirmed gotchas are in
[`CLAUDE.md`](CLAUDE.md). This file tracks status, milestones, decisions and open questions.

**Status as of 2026-12-24: v0.9.1 shipped, plus these additions since (not tagged): the chat UI renders Markdown without `innerHTML`; a supervisor has `default_depth` (fast or thorough) and `max_hops`, and a request can set `depth`; the page's Depth menu is shown only for a supervisor and starts at that agent's default (it reads `GET /agents/<name>`); any agent can set `files` (signed, expiring links to the files an answer names, served from one root); a supervisor can set `scope` (a fixed reply for a question clearly not about what it covers) and `require_worker` (its first FINISH is retried once toward a worker); a supervisor that names a worker that does not exist is asked once more before the request fails; a single-graph agent can set `require_tool_use` (one retry when it answers without a tool) and `max_tool_calls` (a limit per question); `framework.scope_check` measures a scope. All are built and tested and are in the images running now (framework `eb5b719`, last built 2026-10-18; the framework repo has since moved only by documentation). Seen live: `scope` and `files` on Libby (the file links were opened in a browser by the user), `require_worker` on Opie (100 of 100 live runs of one DNS question called the tool) and on Libby (no measurable change at its failure rate), the retries on a wrong worker name only in unit tests. v0.10 (`graph_skill`) and v0.11 (agent card + discovery) are built. v0.12 (2026-12-23): `GET /agents/{name}/health` endpoint for Gatus monitoring — runs a lightweight prompt through the agent chain (default: "What is the IP address of ds920.wondernet.work?" for opie, "What folders are available in Household?" for libby), returns `{ok, answer, error}`; unauthenticated. v0.13 (2026-12-23): `check_self` diagnostic tool compiled into every agent — reports name, graph type, model, workers, framework version, and secret status; no config needed, always available. v0.14 (2026-12-23): `secrets:` field in agent config — validates required env vars at compile time, prevents duplicate env-name declarations, reports status in `check_self`; backwards compatible (tools still read os.environ directly, no signature changes). v0.15 (2026-12-23): `secret_binder.py` — resolves secrets once and binds them into tool arguments at compile time; tools declare dependencies via `@_bind_secrets()` decorator; backwards compatible (unmigrated tools still read env). v0.16 (2026-12-24): test suite fixed for check_self always present — conftest.py patches GenericFakeChatModel.bind_tools to no-op for tests; assertions updated for check_self in tool lists; model_router candidates declare supports_tools=True; require_tool_use test accounts for check_self. v0.17 (2026-12-24): all 6 forgejo tools migrated to `@_bind_secrets()` pattern (Phase 2); v0.18 (2026-12-24): secrets Phase 3 — all env fallbacks removed from migrated tools; v0.19 (2026-12-24): tool-calling-based supervisor routing replaces `SupervisorDecision` structured output — each worker gets a `route_to_<worker>` routing tool returning `Command(goto=...)`, eliminating `_flatten_for_supervisor()` hack, quoted-name duplication, and model-specific structured-output fragility; v0.20 (2026-12-24): supervisor routing eval harness — self-contained framework-level harness with `--model` override, shared infrastructure question set, mocks workers for cross-model comparison; v0.21 (2026-12-24): nesting depth constraint — `max_nesting` field (default 3, None for unlimited), enforced at compile time with `ValueError` naming the chain path; v0.22 (2026-12-24): hierarchical depth — `supervisor_node` reads `configurable.depth` from the server's per-request override (UI toggle) via LangGraph's `RunnableConfig` injection, writes depth into `scratch` so `_route_from_worker` can read it; depth flows through the full nesting chain with clear precedence: configurable > agent default > sub-supervisor default; v0.23 (2026-12-24): tool result protocol (§F-4) — `ToolResult` dataclass (`success, data, error, error_type, retryable`), `@_bind_result` decorator, `tool_result_to_content()` converter, `validate_tool_results()` compile-time checker, agent consumption protocol documented in CLAUDE.md; v0.24 (2026-12-24): scratch turn-state validation (§F-6) — real SqliteSaver tests proving `scratch.turn` correctly resets `hops` between questions across separate CLI/HTTP processes; v0.25 (2026-12-24): routing eval measurements (§F-1/F-2) — Qwen3.6-35B heldout rerun 21/24 correct, 0% FINISH (first run 24/24); Qwen3.8-27B heldout rerun 22/24 correct, 0% FINISH (first run 21/24, 4% FINISH). v0.26 (2026-12-24): `strategy: custom` routing tested, compile-time `validate_tool_results()` wired into graph compiler, design.md updated. All 468 tests pass. The suite is run with `uv run pytest -q`; one test is a known failure when no MCP HTTP server is listening (see Known issues). No counts are written here, because they go stale. v0.27 (2026-12-26): subgraph worker tool call events verified — a real compiled supervisor's worker tool calls are emitted as `tool_start`/`tool_end` in the structured event stream, attributed to the innermost worker namespace (the `tool_start`/`tool_end` events are correct when a worker makes tools, but were not visible through a Lian proxy because of a `seen_tokens` check that only matched `"token"` events in the SSE parser — `tool_start`/`tool_end`/`route`/`answer` are structured events that never emit `"token"`; the proxy's `seen_tokens` check was replaced with `seen_events` that sets True on any non-empty SSE block, so events are relayed and not short-circuited to `/chat`)**

## Scope

A no-code, config-driven framework for building and running agents. It keeps the declarative-config idea
proven by `claude-agent-framework` but swaps the orchestration core for LangGraph and the model layer for
LangChain, so the same YAML can target Claude, GPT, Gemini, Bedrock or a local model by editing config.
General-purpose from the start: nothing SRE-specific belongs in the core.

**Non-goals:** not porting Apple-internal auth, alert correlation or any SRE runbook content (those are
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
| 8 | HTTP server: chat, SSE streaming, skills; `NoAuth`, `ApiKeyAuth`, `OidcAuth`; `depth` on `/chat` and `/stream`; `GET /agents/<name>` (graph kind and depth settings); `GET /agents/<name>/card` (structured agent card: name, description, categories, graph, skills list with tool descriptions, scopes from config.yaml — **planned v0.11**); for an agent with `files:`, `GET /files/<agent>/<path>` (outside `--auth`: the signed, expiring query string is the authorisation) and a `sources` event after the answer | built (card: planned) | `server.py`, `file_links.py` |
| 9 | Observability: LangSmith, with an OpenTelemetry fallback | built | `observability.py` |
| 10 | Corpus: lazy skills, inlined skills, guidebooks. **Plugins tier not built**; per-tool skills tier deliberately not built | built (as noted) | `skill_registry.py`, `inlined_skills.py`, `guidebook.py` |
| 11 | Testing: fake models and embeddings, no real provider calls | in place | `tests/` |
| 12 | Secrets backend | **deferred** — env vars only | — |
| 13 | Memory and RAG: `knowledge_bases:` (`in_memory`, `pgvector`), long-term memory via `Store`. **`chroma`, `faiss`, `milvus` not built** (raise `NotImplementedError`) | built (as noted) | `knowledge_base.py`, `memory.py` |
| 14 | Dynamic model routing (`criteria`) with a shared `ReliabilityTracker` | built. `strategy: custom` tested (v0.26). | `model_router.py`, `reliability.py` |
| 15 | Resource authorization: identity propagation, pluggable `Authorizer`, `authorize` node | built. "Filter a result set by access" not built | `authorization.py` |
| 16 | Curated tool access: three static allow/deny layers | built | `tool_access.py` |
| 17 | Static chat UI served at `GET /` | built; renders Markdown (tables, lists, code, http(s) links) by building DOM nodes, never `innerHTML` (`tests/test_markdown_render.py`, needs Node); a Depth menu, shown only for a supervisor and starting at that agent's own `default_depth` (`tests/test_supervisor_depth.py`, needs Node), sent with every request while shown; a "Files" line of same-origin `/files/` links under an answer (`tests/test_file_links.py`, needs Node); works over plain `http://<network address>`: the conversation id no longer needs a secure context (`tests/test_chat_thread_id.py`, needs Node) | `static/index.html`, `server.py` |
| 18 | HTTP health endpoint: `GET /agents/{name}/health` — runs a lightweight prompt through the agent chain, returns `{ok, answer, error}`; unauthenticated; default prompt per agent name (opie → DNS, libby → file listing) | built (2026-12-23) | `server.py` |
| 19 | `check_self` diagnostic tool: compiled into every agent at graph-compile time; reports name, graph type, model, workers, and framework version; no config needed | built (2026-12-23) | `check_self.py` |
| 12 | Runtime secrets: `secrets:` field in agent config validates required env vars at compile time, prevents duplicate env-name declarations, reports status in `check_self` (v0.14); resolves secrets once and binds them into tool arguments via `secret_binder.py` — tools declare dependencies via `@_bind_secrets()` decorator (v0.15); backwards compatible (unmigrated tools still read os.environ) | built (2026-12-23) | `secrets.py`, `secret_binder.py` |
| — | Scope measurement: `python -m framework.scope_check` asks a supervisor for its first decision only (no worker runs) on question sets whose sets carry a pass rule (`none`, `most`, `few`, `report`) | built; used on Libby and Opie | `scope_check.py` |
| — | File links: HMAC-signed, expiring links to files a tool result named and the answer mentions; `named_in()` is the rule for "the answer cites this file" | built; live on Libby | `file_links.py` |

| v0.14 | Runtime secrets (§12): `secrets:` field in agent config validates required env vars at compile time, prevents duplicate env-name declarations, reports status in `check_self`; backwards compatible (tools still read os.environ directly, no signature changes) | built (2026-12-23) | `secrets.py`, `config_schema.py` |
| v0.15 | Secret binding (§12): `secret_binder.py` resolves secrets once and binds them into tool arguments at compile time; tools declare dependencies via `@_bind_secrets()` decorator; backwards compatible (unmigrated tools still read env) | built (2026-12-23) | `secret_binder.py`, `graph_compiler.py` |
| v0.16 | Test suite recovery (§19): `check_self` always compiled in broke `GenericFakeChatModel.bind_tools` in dozens of tests — `conftest.py` patches it to a no-op; 3 tests updated to expect `check_self` in tool lists; 2 model_router tests mark `supports_tools=True`; 1 `require_tool_use` test updated | built (2026-12-24) | `tests/conftest.py`, `tests/test_graph_compiler.py`, `tests/test_require_tool_use.py` |
| v0.17 | Secrets Phase 2 tool migration (§12): all 6 forgejo tools migrated to `@_bind_secrets()` pattern (api_key + org_pat); helpers `_org_repo_list`, `_list_agent_repo_names`, `_latest_arm64_tag` accept optional PAT params for framework-bound values with env fallback | built (2026-12-24) | `agents/opie/workers/network/workers/forgejo/tools.py`, `framework/secrets.py`, `framework/secret_binder.py` |
| v0.18 | Secrets Phase 3 — remove all env fallbacks (§12): `secrets:` declared in forgejo worker config; all tool params made required (`str` not `str | None`); module-level `os.environ.get()` reads removed; helpers take `str` directly; config description updated to remove old env var names | built (2026-12-24) | `agents/opie/workers/network/workers/forgejo/config.yaml`, `agents/opie/workers/network/workers/forgejo/tools.py`, `agents/opie/workers/network/config.yaml`, `framework/secrets.py` |
| v0.19 | Tool-calling supervisor routing (§F-1): replaces `SupervisorDecision` structured output with tool-calling-based routing; each worker gets a `route_to_<worker>` tool returning `Command(goto=...)`; `FINISH` and `OUT_OF_SCOPE` also routing tools; eliminates `_flatten_for_supervisor()` hack, quoted-name duplication, abbreviation retry; `require_worker` retry preserved; SupervisorDecision and `_flatten_for_supervisor` removed | built (2026-12-24) | `framework/graph_compiler.py`, `tests/test_graph_compiler.py`, `tests/test_supervisor_depth.py`, `tests/test_supervisor_scope.py`, `tests/test_supervisor_require_worker.py`, `tests/test_stream_events.py` |
| v0.20 | Supervisor routing eval harness (§F-2): `scripts/eval/supervisor_routing_eval.py` — self-contained framework-level harness, generates temp supervisor config, mocks workers, `--model` JSON override for cross-model comparison; `scripts/eval/supervisor_routing.py` adds `--model` flag; shared question set in `evals/questions.json`; `evals/README.md` documents both tools | built (2026-12-24) | `scripts/eval/supervisor_routing_eval.py`, `scripts/eval/supervisor_routing.py`, `evals/questions.json`, `evals/README.md` |
| v0.21 | Nesting depth constraint (§F-3): `max_nesting` field on AgentConfig (default 3, None for unlimited); enforced at compile time via threaded `_max_nesting` through `compile_agent_graph()` → `load_and_compile_agent()` recursive chain; raises `ValueError` naming the chain path; documented in README.md and CLAUDE.md | built (2026-12-24) | `framework/config_schema.py`, `framework/graph_compiler.py`, `tests/test_supervisor_nesting.py`, `README.md`, `CLAUDE.md` |
| v0.22 | Hierarchical depth (§F-4): `supervisor_node` reads `configurable.depth` from the server's per-request override (UI toggle) via LangGraph's `RunnableConfig` injection, writes depth into `scratch` so `_route_from_worker` can read it; depth flows through the full nesting chain with clear precedence: configurable > agent default > sub-supervisor default; documented in CLAUDE.md | built (2026-12-24) | `framework/graph_compiler.py`, `CLAUDE.md`, `PROJECT.md` |
| v0.23 | Tool result protocol (§F-4): `ToolResult` dataclass (`success, data, error, error_type, retryable`), `@_bind_result` decorator for wrapping tools, `tool_result_to_content()` converter, `validate_tool_results()` compile-time checker; agent consumption protocol documented in CLAUDE.md | built (2026-12-24) | `framework/tool_errors.py`, `tests/test_tool_errors.py`, `PROJECT.md`, `CLAUDE.md` |
| v0.24 | Scratch turn-state validation (§F-6): 2 tests with real SqliteSaver proving `scratch.turn` correctly resets `hops` between questions across separate CLI/HTTP processes sharing thread_id | built (2026-12-24) | `tests/test_scratch_turn_state.py`, `PROJECT.md` |
| v0.25 | Routing eval measurements (§F-1/F-2): eval harness fixed (questions path, kwargs YAML); heldout reruns: Qwen3.6-35B 21/24 (0% FINISH), Qwen3.8-27B 22/24 (0% FINISH). All F-1, F-2, F-3 backlog items closed. | built (2026-12-24) | `scripts/eval/supervisor_routing_eval.py`, `CLAUDE.md`, `PROJECT.md` |
| v0.26 | `strategy: custom` routing tested, compile-time validation (§F-4): `validate_tool_results()` wired into graph compiler, design.md §14 updated to mark custom routing as built (not future) | built (2026-12-24) | `tests/test_model_router.py`, `framework/graph_compiler.py`, `docs/design.md`, `framework/config_schema.py` |

## Milestones

| Phase | Deliverable | State |
|---|---|---|
| v0.1 | Config schema, single-agent ReAct graph, CLI `run`, fake-model tests; `research-lookup` end to end | ✅ |
| v0.2 | Multi-provider model layer, tool registry (native and MCP over three transports), fallback models; a live HTTP round trip against a real MCP server | ✅ |
| v0.3 | Supervisor topology (live: routed a math and a geography question to two workers), SQLite checkpointer, dynamic model routing with `ReliabilityTracker` | ✅ |
| v0.4 | Corpus: guidebooks with retriever fallback, lazy and inlined skill tiers. Memory and RAG: `in_memory` knowledge bases, long-term memory via `Store` | ✅ |
| v0.5 | `serve` with streaming and auth, approval gates, A2A client and server-side skill exposure, the `ops-triage` capstone example | ✅ |
| v0.6 | `OidcAuth`, OTel observability fallback, resource authorization with A2A identity propagation | ✅ |
| v0.7 | Postgres checkpointer and `Store`, identity on the HTTP surface, `ReliabilityTracker` on `Store`, guidebook `remote_retriever:` | ✅ |
| v0.8 | `pgvector` backend, standalone `serve <agent>`, fix for checkpointer/tracker threading into nested supervisors | ✅ |
| Hardening | Driven by real container deployment: `${VAR}` interpolation in configs; `OidcAuth` imports `jwt` lazily (a module-level import crashed with `SIGILL` in a virtualized ARM64 container); Dockerfile on an internal base image, digest-pinned, installing from an offline wheelhouse; `docker-entrypoint.sh` to repair in-container DNS (it reads the default gateway from `/proc/net/route` because the image has no `ip`, uses it as the resolver with 1.1.1.1 as a fallback and `options timeout:2 attempts:2`, and honours a `DNS_SERVERS` override; pinned by `tests/test_docker_entrypoint.py`, and verified end to end by `platform-agent-infra/scripts/smoke.py`); supervisor prompt hardened against abbreviated worker names and, later, against writing an instruction or an echo as the final answer; `ToolInputError` so a model's bad tool argument is recoverable instead of fatal | ✅ |
| v0.9 | Static chat UI, live-verified in Chrome: real per-token streaming, multi-turn, agent dropdown. Safari showed the pre-fix failure and has not been re-tested | ✅ |
| v0.9.1 | Chat UI rebuilt on a structured `events` stream: tool activity panel, inline tool pills, connection indicator, no raw supervisor JSON. Logic verified by running the page script in Node against recorded event streams and against a real agent's events; **looked at in a browser by the user on 2026-10-02 (screenshot: panel, pills, connection status all working)**. A nested-supervisor bug (every tool call repeated once per level, found by streaming Opie) was fixed afterwards (`framework/stream_events.py`, deduped by message id); which image the running containers were built from is not recorded here (`vessel-build-and-run.sh` prints the commit it built from) | ✅ |
| v0.9.2 | Not tagged. Chat UI Markdown rendering (2026-10-08); supervisor depth modes and hop limit, request `depth`, the Depth menu (2026-10-08), made per-agent with `GET /agents/<name>` (2026-10-11); `require_tool_use` and `max_tool_calls` (2026-10-09); `scope` (2026-10-13), `files` (2026-10-14), `require_worker` and the wrong-worker-name retry (2026-10-15), `framework.scope_check` (2026-10-14). Each has its own test file (`test_markdown_render.py`, `test_supervisor_depth.py`, `test_require_tool_use.py`, `test_max_tool_calls.py`, `test_supervisor_scope.py`, `test_file_links.py`, `test_supervisor_require_worker.py`, `test_scope_check.py`) and each decision in the new logic was mutation-checked. What they do to a real model is measured in `langgraph-agent-libby`'s `PROJECT.md`, not here. Depth, the per-agent menu and the Markdown page are live in Libby's and Opie's containers (the menu was seen in a browser for Libby; Opie's was not looked at); the two single-graph settings were seen live on Libby's file worker once; `scope`, `files` and `require_worker` are live on Libby, `require_worker` on Opie | ✅ built; live check partial |
| v0.10 | `graph_skill`: expose a whole agent's compiled graph as one A2A skill (design in `docs/design.md` §3) | ✅ built (config field `graph_skill: true`, server wraps graph as `__graph__` A2A skill, surfaced in agent card) |
| v0.11 | Agent card + discovery: `GET /agents` returns card summaries (name, description, categories); `GET /agents/{name}/card` returns full card (name, description, graph, categories, skills list with tool descriptions, scopes). Card data compiled at startup from each agent's `config.yaml` (`scope.covers`, worker descriptions, tool docstrings). Enables external routers to discover what agents exist, read their capabilities, and route prompts to the right one without reading YAML. Matches the agent card pattern in Google's A2A spec (simplified: structured JSON over REST, no JSON-RPC/Task lifecycle). | planned |
| v0.27 | Subgraph worker tool call events verified — a real compiled supervisor's worker tool calls are emitted as `tool_start`/`tool_end` in the structured event stream, attributed to the innermost worker namespace. Added `test_subgraph_tool_calls.py` to verify with a real compiled graph. | built (2026-12-26) | `framework/stream_events.py`, `tests/test_subgraph_tool_calls.py` |
| quality-performance-improvements | **Framework's part:** `require_worker` (one retry on a supervisor's first FINISH) and the wrong-worker-name retry are built (2026-10-15, `eb5b719`) and used by Opie (confirmed live: 100/100 smoke-question runs called the tool) and by Libby (A/B on 336 routing decisions: no measurable change, kept as insurance) | built; nothing further planned for the framework |

**Bugs that live runs caught but unit tests could not:** a missing `thread_id`
with an always-attached checkpointer raised on every request (v0.5); a bare-`**kwargs` tool schema silently
dropped every argument (v0.5); `guidebooks[].path` was not resolved relative to its config file (v0.5);
`ReliabilityTracker` had never been constructed by the CLI or server, so it had only ever run in tests (v0.7);
nested supervisors did not receive the checkpointer, so `requires_approval` anywhere inside one failed at
compile time (v0.8); the chat UI's SSE parser searched for `"\n\n"` but `sse_starlette` separates blocks with
`"\r\n"`, so nothing ever rendered despite a clean 200 (v0.9). Most have regression tests; the chat-UI parser
bug does not, because it lives in browser JS with no automated test. The general lessons are in `CLAUDE.md`.
A router proxy that only checked for `"token"` events to detect a successful stream silently dropped all
structured events (no `tool_start`, `tool_end`, or `route` were relayed through Lian); the `seen_tokens` check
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
- **Building outside Apple's network.** Resolved 2026-12-15: `Dockerfile` uses `python:3.11-slim-bookworm` from Docker Hub, `pyproject.toml` uses public PyPI (no `pypi.apple.com` index), `uv.lock` re-resolved from scratch. Remaining: `docker-wheels/` directory still exists but unused, `vessel` references in `Dockerfile` and `docker-entrypoint.sh` to be scrubbed for public release. Exact pins like `langchain-core==1.6.3` resolved successfully on public PyPI (verified by `uv lock --upgrade` and 392 unit tests passing). This framework is the only repo that will be public; its `PROJECT.md` and `CLAUDE.md` will be excluded, and the scrub is a later milestone (nothing started): see `../platform-agent-infra/PROJECT.md`, "Plan: a public release of the framework".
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
4. **The second example, `ops-triage`, reproduces `businessconnect`'s shape** (wide flat tool set, layered skills, a
   guidebook with RAG fallback) with memory and RAG pulled out as two remote agents over A2A, to exercise the client and
   server pair end to end.
5. **The chat UI reuses the SSE `/stream` endpoint; it does not add a WebSocket route** to match `claude-agent-framework`.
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

### Framework reliability (benefit all agents)

| # | Issue | Impact | Fix | Status |
|---|---|---|---|---|
| **F-1** | **Structured output routing is prompt-dependent.** Supervisor prompt must name every worker verbatim. Any prior `AIMessage` breaks structured output for local models. `_flatten_for_supervisor()` is a presentation hack, not structural. | Routing reliability is model-specific. Qwen3.8 works; Qwen3.5-9B returns `'dns'` for `'dnswatch'` on the same prompt. | ✅ **Built (v0.19):** tool-calling-based routing — each worker gets a `route_to_<worker>` routing tool returning `Command(goto=...)`. Eliminates `_flatten_for_supervisor()`, quoted-name duplication, abbreviation retry. Measured: Qwen3.6-35B on heldout set 24/24 correct, Qwen3.8-27B measured separately. | Built |
| **F-2** | **No framework-level routing eval for cross-model comparison.** Each agent measures routing accuracy against its own workers, but there's no shared eval set. | A prompt fix for one model might break another. No automated regression test. | ✅ **Built (v0.20):** `scripts/eval/supervisor_routing_eval.py` — self-contained harness with `--model` JSON override, synthetic workers, shared question set in `evals/questions.json`; existing script adds `--model` flag. **Measured (2026-12-24):** Qwen3.6-35B: 100% routing, 0% FINISH on heldout set. | Built |
| **F-3** | **Nesting depth not documented as a constraint.** `graph_compiler.py` compiles nested supervisors to any depth. Duplication bug only found at 3 levels (opie → network → dnswatch). | Future agents might build 4+ levels, repeating the duplication bug or exceeding context limits. | ✅ **Built (v0.21):** `max_nesting` field on AgentConfig (default 3, None for unlimited); threaded through compile chain via `_max_nesting` parameter; raises `ValueError` with chain path at limit; documented in README.md and CLAUDE.md | Built |
| **F-4** | **No common error strategy for tools.** Each tool has its own `try/except` shape — `None` on failure, error strings, or exceptions. Agents can't distinguish auth failure from "no data" from "service down." | Agent reports "unbuilt" when the real issue is 403 auth failure. | ✅ **Built (v0.23):** `ToolResult` dataclass (`success, data, error, error_type, retryable`), `@_bind_result` decorator, `tool_result_to_content()` converter, `validate_tool_results()` compile-time validation; all 17 tools migrated; agent consumption protocol documented in CLAUDE.md. | Built |
| **F-5** | **Tests don't exercise production defaults.** Every test used `checkpointer=None` but `serve` always passes `InMemorySaver()`. The checkpointer-requires-thread_id bug was invisible to 111 passing tests. | Test suite passes 100% while the real path is broken. | ✅ Fixed: test helper default updated to `InMemorySaver()` (v0.16); `test_checkpointer_and_reliability_tracker_thread_through_nested_supervisors` tests 3-level nesting with InMemorySaver; F-6 added SqliteSaver persistence tests. | Built |

### Framework improvements (nice to have)

| # | Issue | Impact | Fix | Status |
|---|---|---|---|---|
| **F-6** | **`scratch` state keyed by question turn is untested with `SqliteSaver`.** `turn = sum(isinstance(m, HumanMessage))` works in-memory but hasn't been validated across separate CLI calls with persistent storage. | Second question might see first question's hop count and stop routing. | ✅ **Built:** `tests/test_scratch_turn_state.py` — 2 tests with real SqliteSaver, two separate `with` contexts simulating separate CLI/HTTP processes sharing thread_id; proves turn resets hops between questions. | Built |
| **F-7** | **ReliabilityTracker read/write asymmetry is intentional but undocumented.** The tracker is fed by fallback's error-observation point and read by the router. Don't "complete" it by making the router also record success/failure. | Someone might "fix" the asymmetry and break cross-agent reliability signals. | Document in CLAUDE.md that this is intentional (done). | Done (CLAUDE.md entry added) |

### Added 2026-12-23

| # | Component | Description |
|---|---|---|
| **v0.12** | `GET /agents/{name}/health` | Lightweight health endpoint for Gatus; runs a prompt through the agent chain; unauthenticated |
| **v0.13** | `check_self` tool | Diagnostic tool compiled into every agent; reports name, graph type, model, workers, framework version |

## Open questions

- **Exact semantics of `graph_skill`.** The name and the config field (`graph_skill: true`, alongside `a2a_skills:`)
  are settled; what it exposes and how a caller addresses it are not. Waits on a real router agent.
- **Agent card schema and data source.** Should the card auto-generate from `scope.covers` + tool descriptions, or
  let authors declare `categories:` and a short `description:` in config? Should `GET /agents` return a summary list
  of cards or just names? Waits on routing: **OpenCode** (uses OpenCode's own session management + subagent spawning
  to route, calls agent cards over HTTP, delegates to subagents for agent interaction — immediate, no new infra) and
  **Lian** (a dedicated `serve`d router endpoint that reads cards at startup, matches prompts against agent descriptions
  via pattern matching or a small model, and proxies requests to the right agent — persistent, transparent to clients)
  are both planned. Both share the same dependency: agent cards. Lian would also be the home for `graph_skill` when it
  ships (each agent's compiled graph exposed as one A2A skill, not just individual tools).
- **Approval-gated agents in the chat UI.** Add `resume` to `/stream`, or send gated agents through `/chat`? Needs a check
  of whether an interrupt surfaces through `.astream()` at all.
- **When, if ever, to conform to the real A2A protocol** (Decision 6).
- **Resolved 2026-12-15:** all four repos' `uv.lock` re-resolved against public PyPI (verified by `uv lock --upgrade` and 392 unit tests passing). The `docker-wheels/` directory is leftover but unused. The `vessel` references in `Dockerfile` and `docker-entrypoint.sh` are to be scrubbed.
- Resolved: whether the config schema could be shared with `claude-agent-framework` — `extends` inheritance carried over;
  the `model:` field and anything graph-shaped were redesigned.
- **Should the supervisor's final answer stop travelling in `task`?** A separate plain-text final-answer step would
  remove the overloaded field, at the cost of one extra model call per turn and changes to every test that scripts
  supervisor decisions. Revisit if the prompt fix proves fragile on other models.
- Resolved 2026-10-11: the chat page's Depth menu follows each agent's own `default_depth` and is hidden for agents that are not supervisors; it reads `GET /agents/<name>` (`graph`, `default_depth`, `max_hops`). Before, it sent fast to every agent, Opie included.
- **Is a retry the right way to make a small model look?** `require_tool_use` retries once with an instruction; it worked in a test (17 of 18 retries then called a tool) but the local server ignores `tool_choice: required`, which would be simpler. Re-test `tool_choice` when oMLX changes.

## Milestone: quality-performance-improvements, the framework's part (2026-10-15; built 2026-10-15)

`require_tool_use` and `max_tool_calls` guard a single graph; nothing guarded a supervisor that finishes before any worker has looked, which produced invented DNS results on Opie (2 of 25 live runs, then 6 of 25) and is the standing "step-one FINISH" rate on Libby (about 1 in 100).
**Built (`eb5b719`):** `require_worker: true` on a supervisor: its first FINISH for a question is retried once with an instruction to choose a worker, kept only if the retry names one, not applied to a decline under `scope`, tracked per supervisor by name (a nested supervisor shares its parent's counters). It also asks once more when a model names a worker that does not exist (`dns` for `dnswatch` once killed a smoke run). README: "`require_worker`".
**Use:** only where no in-scope question is answered without a worker. Opie uses it on both supervisors after getting a no-tool explainer worker (a supervisor answering "what is a CNAME" itself was the reason it could not before); Libby uses it too. **What it did:** Opie, 0 tool-less answers in 100 live runs (it was 6 of 25 before the whole Opie design, of which this is one part); Libby, no measurable change at 1 in 100. Mutation-checked like the other guards; the decisions are in `tests/test_supervisor_require_worker.py`.
**Not a guarantee:** like `require_tool_use`, it asks the model again once; a model can still refuse (oMLX ignores forced tool choice).

**Test run note (2026-10-21).** `uv run pytest -q` in a sandboxed Claude Code session: one failure, `tests/test_tool_registry.py::test_mcp_binding_over_real_http_transport`, a 502 Bad Gateway from the session's proxy on `http://127.0.0.1:8791/mcp`. The failure is in the transport to a local server, not in the framework code, and all other tests passed, but it has not been re-run in a normal shell; treat the result as unconfirmed until it is.
