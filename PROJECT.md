# langgraph-agent-framework — project status

How to install, run and configure the framework is in [`README.md`](README.md).
Per-component architecture is in [`docs/design.md`](docs/design.md).

## Scope

A no-code, config-driven framework for building and running agents. One `config.yaml` per agent is compiled into a LangGraph state machine at startup. Supports single-agent ReAct loops, multi-agent supervisor routing, MCP tools, streaming, persistence, and long-term memory.

**Non-goals:** not a hosted product (this is a library + CLI, usable standalone or embedded); not porting any proprietary auth or alerting infrastructure; not pretending LangGraph graphs are not Python objects — the framework's job is compiling a declarative config into one.

## Component status

"Built" means implemented and exercised by tests.

| Component | Status | Module |
|---|---|---|
| Config schema and loader | `extends`-based inheritance, `${VAR}` / `${VAR:-default}` env interpolation | `config_schema.py` |
| Graph compiler | `single` (ReAct) and `supervisor` (multi-worker routing) topologies built. `pipeline` and custom graph refs raise at config-load time. | `graph_compiler.py` |
| Tool registry | Native tools, MCP (stdio, streamable-http, SSE), A2A client/server, per-tool auth, allow/deny layers | `tool_registry.py`, `tool_access.py` |
| Model providers | `openai`, `ollama`, `anthropic` wired. `google_genai`, `google_vertexai`, `bedrock`, `bedrock_converse` accepted in schema but validated at config-load time. | `model_provider.py` |
| Persistence | SQLite (per-thread) and Postgres (cross-process) checkpointers | `cli.py` |
| Human-in-the-loop | Approval gates with interrupt/resume over `/chat` and CLI | `approval.py` |
| HTTP server | Chat, SSE streaming, skills API, OIDC/API-key/none auth, signed file links | `server.py`, `file_links.py` |
| Observability | LangSmith tracing (auto), OpenTelemetry fallback (manual) | `observability.py` |
| Skills | Lazy (on-demand `load_skill` tool) and inlined (concatenated into system prompt) | `skill_registry.py`, `inlined_skills.py` |
| Guidebooks | Structured runbooks with confidence-based retrieval + vector fallback | `guidebook.py` |
| Memory & RAG | `remember`/`recall` long-term memory via LangGraph Store; `knowledge_bases:` with `in_memory` and `pgvector` backends | `memory.py`, `knowledge_base.py` |
| Model routing | Criteria-based routing (`context_window`, `speed_tier`, `handles` tags) with cross-agent reliability tracking | `model_router.py`, `reliability.py` |
| Authorization | Pluggable `Authorizer`, identity propagation across A2A calls, per-request identity/workspace | `authorization.py` |
| Chat UI | Single-page chat with tool activity panel, depth menu, file links, Markdown rendering | `static/`, `server.py` |
| Health check | Lightweight prompt probe per agent at `GET /agents/{name}/health` | `server.py` |
| Diagnostics | `check_self` tool compiled into every agent (name, graph type, model, workers, framework version) | `check_self.py` |
| Secrets | Runtime `secrets:` field validates required env vars at compile time; `@_bind_secrets()` decorator | `secrets.py`, `secret_binder.py` |

## Releases

| Version | Highlights |
|---|---|
| 0.32 | Secondary phrase matching in source-file links |
| 0.31 | `sources` event, `ToolResult` unwrapping in stream events |
| 0.30 | Source file links in chat UI |
| 0.29 | Static assets (logo) served via `StaticFiles` |
| 0.28 | `agent` field in route events |
| 0.27 | Container entrypoint DNS fix |
| 0.26 | Subgraph worker tool call events |
| 0.18 | Tool-calling supervisor routing (replaces structured output) |
| 0.22 | `ToolResult` dataclass with typed error reporting |
| 0.14 | Runtime secrets validation at compile time |

## Design principles

- **No orchestration code.** Everything is config-driven. The framework compiles YAML into LangGraph.
- **Silent failure is worse than loud failure.** Unimplemented features raise `ValueError` at config-load time.
- **No default services.** The framework never configures a `TracerProvider`, never picks an embedding model, never decides auth. The deploying application makes all those choices.
- **One compile, many requests.** `serve` compiles every agent once at startup, sharing checkpointer and Store across all requests.
- **Exact version pins** for core dependencies (`langgraph`, `langchain-core`) to avoid silent API breakage.

## Roadmap

- Knowledge base backends: Chroma, FAISS, Milvus
- `pipeline` graph topology and custom graph builders
- Approval resume over `/stream`
- Per-user auth for non-OIDC scenarios (current `ApiKeyAuth` has no user identity)
- Per-tool skills directory
- Vector index for `recall()` with semantic ranking

## Not built, on purpose

- **`pipeline` topology and custom graph-builder refs.** Not a forgotten gap — no forcing function yet.
- **Chroma, FAISS, Milvus vector backends.** Only `in_memory` and `pgvector` are wired.
- **Authorization: result-set filtering by access.** Group-based agent gating and request-time override locks are also not built.
- **A secrets backend.** Env vars suffice for a local library; it becomes required once the server is hosted multi-tenant.
- **Approval resume over `/stream` and the chat UI.** `/chat` has a `resume` field; `/stream` does not.
- **Agent Card / conformance with Google's A2A protocol.** The `type: a2a` binding borrows the name and idea but implements plain REST, not JSON-RPC. A simplified Agent Card exists for discovery.
- **`memory: true` across separate CLI runs.** The in-memory `Store` has no disk persistence. Cross-process memory needs `--store-db` pointing at Postgres. `recall` returns facts unranked without a vector index.

## Known issues

- `require_tool_use`, `require_worker` and the wrong-worker retry ask the model again once. A model can still answer without a tool or finish first. Some local models ignore `tool_choice: required`.
- The supervisor's final answer still travels in the `task` field. A prompt fix reduced defects significantly but is not a structural guarantee — a model that ignores the prompt reproduces the problem.
- In `fast` depth the worker's closing text is the answer and the supervisor is not called again. A worker's wrong answer then reaches the user unreviewed.
- `docs/design.md` narrates the design as it evolved and may lag the code in places. Where it disagrees with the code or this file, those win.
