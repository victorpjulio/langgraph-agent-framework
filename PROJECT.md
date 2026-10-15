# langgraph-agent-framework — project status

How to install, run and configure it is in [`README.md`](README.md). Per-component design (the "§N" that
code comments cite) is in [`docs/design.md`](docs/design.md). Hand-confirmed gotchas are in
[`CLAUDE.md`](CLAUDE.md). This file tracks status, milestones, decisions and open questions.

**Status as of 2026-10-14: v0.9.1 shipped, plus seven additions since (not tagged): the chat UI renders Markdown without `innerHTML`; a supervisor has `default_depth` (fast or thorough) and `max_hops`, a request can set `depth`; the page's Depth menu is shown only for a supervisor and starts at that agent's default (it reads the new `GET /agents/<name>`); any agent can set `files` (signed, expiring links to the files an answer names, served from one root); a supervisor can set `scope` (a fixed reply for a question clearly not about what it covers); a single-graph agent can set `require_tool_use` (one retry when it answers without a tool) and `max_tool_calls` (a limit per question). All are built, tested and in the images running now (framework `4bcc12f`, built 2026-10-14; `scope` and `files` seen live on Libby, the file link opened in a browser by the user); the two single-graph settings have been seen live only on Libby's file and document workers, once for the file worker. v0.10 (`graph_skill`) is planned with no forcing function yet. The suite is run with `uv run pytest -q`; one test is a known failure when no MCP HTTP server is listening (see Known issues). No counts are written here, because they go stale.**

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
| 2 | Graph compiler | `single` and `supervisor` built, nested to any depth; a supervisor takes `default_depth` and `max_hops`, a single graph `require_tool_use` and `max_tool_calls` (README, "Depth" and following). **`pipeline` and custom graph-builder refs not built** (raise `NotImplementedError`) | `graph_compiler.py` |
| 3 | Tool registry: native, MCP (stdio, streamable-http, SSE), `type: a2a` client, `a2a_skills` server side; `ToolInputError` for recoverable argument errors | built. `graph_skill` not built (v0.10) | `tool_registry.py` |
| 4 | Model providers: anthropic, openai, ollama, google_genai, google_vertexai, bedrock, bedrock_converse, plus fallback | built | `model_provider.py` |
| 5 | Persistence: SQLite and Postgres checkpointers | built | `cli.py` |
| 6 | Human-in-the-loop approval gates (`requires_approval`) | built over `/chat` and the CLI; **not over `/stream` or the chat UI** | `approval.py` |
| 7 | CLI: `list`, `run`, `serve`, standalone `serve <agent>` | built. **`run -i` not built** | `cli.py` |
| 8 | HTTP server: chat, SSE streaming, skills; `NoAuth`, `ApiKeyAuth`, `OidcAuth`; `depth` on `/chat` and `/stream`; `GET /agents/<name>` (graph kind and depth settings) | built | `server.py` |
| 9 | Observability: LangSmith, with an OpenTelemetry fallback | built | `observability.py` |
| 10 | Corpus: lazy skills, inlined skills, guidebooks. **Plugins tier not built**; per-tool skills tier deliberately not built | built (as noted) | `skill_registry.py`, `inlined_skills.py`, `guidebook.py` |
| 11 | Testing: fake models and embeddings, no real provider calls | in place | `tests/` |
| 12 | Secrets backend | **deferred** — env vars only | — |
| 13 | Memory and RAG: `knowledge_bases:` (`in_memory`, `pgvector`), long-term memory via `Store`. **`chroma`, `faiss`, `milvus` not built** (raise `NotImplementedError`) | built (as noted) | `knowledge_base.py`, `memory.py` |
| 14 | Dynamic model routing (`criteria`) with a shared `ReliabilityTracker` | built. **`strategy: custom` is implemented but its routing path is untested** (only its config validation is) | `model_router.py`, `reliability.py` |
| 15 | Resource authorization: identity propagation, pluggable `Authorizer`, `authorize` node | built. "Filter a result set by access" not built | `authorization.py` |
| 16 | Curated tool access: three static allow/deny layers | built | `tool_access.py` |
| 17 | Static chat UI served at `GET /` | built; renders Markdown (tables, lists, code, http(s) links) by building DOM nodes, never `innerHTML` (`tests/test_markdown_render.py`, needs Node); a Depth menu (fast preselected) sent with every request | `static/index.html`, `server.py` |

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
| v0.9.2 | Not tagged. Chat UI Markdown rendering (2026-10-08); supervisor depth modes and hop limit, request `depth`, the Depth menu (2026-10-08), made per-agent with `GET /agents/<name>` (2026-10-11); `require_tool_use` and `max_tool_calls` (2026-10-09). Each has its own test file (`test_markdown_render.py`, `test_supervisor_depth.py`, `test_require_tool_use.py`, `test_max_tool_calls.py`) and each decision in the new logic was mutation-checked. What they do to a real model is measured in `langgraph-agent-libby`'s `PROJECT.md`, not here. Depth, the per-agent menu and the Markdown page are live in Libby's and Opie's containers (the menu was seen in a browser for Libby; Opie's was not looked at); the two single-graph settings are in the same build and were seen live on Libby's file worker once | ✅ built; live check partial |
| v0.10 | `graph_skill`: expose a whole agent's compiled graph as one A2A skill (design in `docs/design.md` §3) | planned |
| quality-performance-improvements | **Next milestone (2026-10-15, not started), the framework's part:** a supervisor guard for "finished before any worker looked" (`require_worker`, one retry on a first-decision FINISH), if the measurements in `platform-agent-infra/PROJECT.md` still call for it; nothing is built | planned |

**Bugs that live runs caught but unit tests could not:** a missing `thread_id`
with an always-attached checkpointer raised on every request (v0.5); a bare-`**kwargs` tool schema silently
dropped every argument (v0.5); `guidebooks[].path` was not resolved relative to its config file (v0.5);
`ReliabilityTracker` had never been constructed by the CLI or server, so it had only ever run in tests (v0.7);
nested supervisors did not receive the checkpointer, so `requires_approval` anywhere inside one failed at
compile time (v0.8); the chat UI's SSE parser searched for `"\n\n"` but `sse_starlette` separates blocks with
`"\r\n"`, so nothing ever rendered despite a clean 200 (v0.9). Most have regression tests; the chat-UI parser
bug does not, because it lives in browser JS with no automated test. The general lessons are in `CLAUDE.md`.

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
- **`graph_skill`** (v0.10), and conformance with Google's actual A2A protocol (Decision 6).
- **Building outside Apple's network.** Several things are internal, not just the package index: the `Dockerfile` base image
  (`docker.apple.com/base-images/...`), `[[tool.uv.index]]` in `pyproject.toml` (`pypi.apple.com`, default), the URLs recorded in
  `uv.lock`, the `docker-wheels/` wheelhouse built from that index, and `vessel`-specific notes in the `Dockerfile` and
  `docker-entrypoint.sh`. Exact pins such as `langchain-core==1.6.3` may not exist on public PyPI; it would need re-resolving from
  scratch, not a different index URL. This framework is the only repo that will be public; its `PROJECT.md` and
  `CLAUDE.md` will be excluded, and the scrub is a later milestone (nothing started): see `../platform-agent-infra/PROJECT.md`, "Plan: a public release of the framework".
- **`memory: true` across separate CLI runs.** The in-memory `Store` has no disk persistence and `recall` returns facts
  unranked; cross-process memory needs `--store-db` pointing at Postgres.

## Known issues

- `tests/test_tool_registry.py::test_mcp_binding_over_real_http_transport` fails when no MCP HTTP server is listening:
  its reachability check reads a sandbox proxy's 502 ("nothing listening") as "reachable", so it fails instead of
  skipping. Understood, not fixed.
- **`strategy: custom` routing has no test** beyond validating that `custom_router` is required. The code path exists
  (`model_router.py`) but has never been exercised.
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
   concept. Every caller and callee is a sibling repo under this project's control, so conformance has no forcing function,
   and `graph_skill` is orthogonal to the wire protocol. Revisit only when an externally built agent must interoperate.

**Conventions.**
- Pin exact versions for `langgraph` and `langchain-core`, to make API-shape breakage a deliberate bump rather than silent.
- Never write a version you have not seen `uv` resolve in this environment: add unpinned, `uv sync`, read back, then pin.
- A feature with no execution path raises `NotImplementedError` naming its milestone; it never silently no-ops.
- A tool raises `ToolInputError` only for arguments the model can fix next turn, with a message saying what would be valid.
  Every other exception ends the run, so a real bug is never reported to the model as its own mistake.

## Open questions

- **Exact semantics of `graph_skill`.** The name and the config field (`graph_skill: true`, alongside `a2a_skills:`)
  are settled; what it exposes and how a caller addresses it are not. Waits on a real router agent.
- **Approval-gated agents in the chat UI.** Add `resume` to `/stream`, or send gated agents through `/chat`? Needs a check
  of whether an interrupt surfaces through `.astream()` at all.
- **When, if ever, to conform to the real A2A protocol** (Decision 6).
- **Whether to re-resolve dependencies against public PyPI,** so the images can be built off the internal network. Part of the plan above.
- Resolved: whether the config schema could be shared with `claude-agent-framework` — `extends` inheritance carried over;
  the `model:` field and anything graph-shaped were redesigned.
- **Should the supervisor's final answer stop travelling in `task`?** A separate plain-text final-answer step would
  remove the overloaded field, at the cost of one extra model call per turn and changes to every test that scripts
  supervisor decisions. Revisit if the prompt fix proves fragile on other models.
- Resolved 2026-10-11: the chat page's Depth menu follows each agent's own `default_depth` and is hidden for agents that are not supervisors; it reads `GET /agents/<name>` (`graph`, `default_depth`, `max_hops`). Before, it sent fast to every agent, Opie included.
- **Is a retry the right way to make a small model look?** `require_tool_use` retries once with an instruction; it worked in a test (17 of 18 retries then called a tool) but the local server ignores `tool_choice: required`, which would be simpler. Re-test `tool_choice` when oMLX changes.

## Milestone: quality-performance-improvements, the framework's part (2026-10-15; not started)

`require_tool_use` and `max_tool_calls` guard a single graph; **nothing guards a supervisor that finishes before any worker has looked**, which produced invented DNS results on Opie (2 of 25 live) and is the standing "step-one FINISH" rate on Libby (about 1 in 100). A `require_worker: true` option on a supervisor (one retry with a nudge when the first decision is FINISH; keep the retry only if it names a worker; not applied when the decision is OUT_OF_SCOPE) is the candidate, usable only where no in-scope question is answered without a worker (Libby yes, Opie as it is no).
Build it only if the exit measurements in `platform-agent-infra/PROJECT.md` (step-one FINISH 0 in 100 on Libby's routing sets) are not met another way; test it with a mutation check like the other guards. Not built.
