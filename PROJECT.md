# langgraph-agent-framework

## Why

`claude-agent-framework` (Apple maps-data-sre) proved the shape: config-driven agents
(YAML + Markdown, no hand-written orchestration code) wired to MCP tools, with layered
skill/runbook injection and multi-agent composition. It's hard-locked to Anthropic
because it's built directly on `claude-agent-sdk`, which only drives the Claude Code
CLI.

This project keeps the declarative config idea but swaps the orchestration core for
**LangGraph** (state-graph engine) and the model layer for **LangChain**'s chat-model
abstraction, so the same config format can target Claude, GPT, Gemini, Bedrock, or a
local model — swapped in config, not in code. It is general-purpose from the start:
nothing SRE-specific belongs in the core.

## Non-goals (for v0)

- Not porting Apple-internal auth (`ac_auth`), the alert-correlation subsystem, or any
  SRE runbook *content*. Those are consumers of the framework, not part of it — the
  runbook *mechanism* (structured, section-matched guidebooks with a retrieval
  fallback) does generalize and is kept; see §10.
- Not a hosted product. This is a library + CLI, usable standalone or embedded.
- Not trying to make LangGraph "no-code" in the way the CLI SDK's agent loop is —
  LangGraph graphs are Python objects. The framework's job is to compile a declarative
  config into that graph, not to pretend graphs don't exist.

## Core components

### 1. Config schema & loader
YAML agent/tool definitions with `extends`-based inheritance and environment profiles
(dev/staging/prod), same ergonomics as the original. Each agent config declares:
- `model` / `fallback_model` — any LangChain-supported provider+model id, not a Claude
  model string (`provider: anthropic|openai|google_genai|bedrock|ollama`, `model: <id>`).
- `tools` — named tool bindings (see §3).
- `graph` — either a named built-in topology (`single`, `supervisor`, `pipeline`) or a
  reference to a custom graph builder function for advanced cases.
- `prompts` / `skills` — layered system-prompt fragments: framework defaults → shared
  skills → agent-local overrides, same precedence rule the original uses.

### 2. Graph compiler (the hard part) — **`single` and `supervisor` built; `pipeline` still open**
Translates a config into a `langgraph.graph.StateGraph`: builds the typed state schema,
registers nodes (LLM call, tool-call, router, subgraph-as-node for composed agents),
and wires edges including conditional routing. This is the piece with no direct analog
in `claude-agent-sdk` — there, the agent loop is implicit; here it must be constructed.
Ship a small set of built-in topologies (single-agent ReAct loop, supervisor +
worker sub-agents, linear pipeline) before supporting fully custom graphs, so most
users never write graph code.

**Supervisor topology, reconciled with Decision 2, built as sketched.** The idiomatic
LangGraph supervisor pattern routes via `Command(goto=...)`, which Decision 2 excludes
from built-ins. The conditional-edge equivalent, exactly as designed: the supervisor
node's output is forced into structured form (`{next: <worker_name>, task: str}`, a
Pydantic `SupervisorDecision`), written to `scratch["next"]` (not a new top-level state
field — §5's `scratch` was already earmarked for exactly this), and one generic
conditional-edge function reads it to pick the destination. Workers come entirely from
config (`workers: [{name, config: <path to the worker's own config.yaml>}]`) — each
worker is compiled via `framework/agent_loader.py`'s `load_and_compile_agent()` (the
same loader the CLI itself now uses, extracted from `cli.py` to avoid duplicating
tool-loading logic) and added as a compiled subgraph node directly — confirmed by hand
that a compiled `StateGraph` works as a node in a parent `StateGraph` with zero
state-shape translation, exactly what §5's "punt full subgraph-state-mapping" decision
was betting on.

⚠️ **A second, worse instance of the "bind before `.with_fallbacks()` wraps" bug
(§4) — this one doesn't raise, it silently drops the fallback.** `.with_structured_
output()` on a `RunnableWithFallbacks` doesn't crash the way `.bind_tools()` does; it
just returns `primary.with_structured_output(...)` and drops the fallback runnable
entirely — confirmed by hand: invoking it with primary rigged to fail propagated the
raw exception instead of trying the fallback. Same fix, same rule, generalized: bind
`with_structured_output` to *each* candidate before `.with_fallbacks()` wraps them.
The tracked-fallback wiring itself (§14) got factored out of `model_provider.py` into
a shared `wrap_with_tracked_fallback()` so the supervisor's own model resolution
doesn't duplicate that try/except.

⚠️ **Two real, live findings, not code bugs — the second is the deeper one, and the
first fix alone wasn't sufficient.** Confirmed by hand against `qwen3.8`:

1. **A small local model needs an explicit system prompt naming the valid `next`
   values, or it happily returns syntactically-valid-but-semantically-wrong
   structured output.** With no system message — just the `SupervisorDecision`
   schema's field names for guidance — the model returned a full sentence, and on
   a repeat run the literal computed answer, in the `next` field instead of a
   worker name. Both were valid JSON matching the schema; neither was a valid
   routing decision. Fixed by prepending a `SystemMessage` naming every worker and
   the `FINISH` sentinel explicitly, not persisted into shared message history
   (each supervisor turn gets it fresh, ephemeral to that one call).
2. **That fix alone wasn't enough — the real, deeper bug only showed up on the
   *second* supervisor call, once a worker had already responded.** Isolated,
   fully outside any graph: a plain message list `[system, human, one AIMessage]`
   sent to `.with_structured_output()` reliably breaks `qwen3.8`'s tool-calling
   output (a bare word like `"FINISH"`, or an empty completion) — confirmed it's
   **any** prior `AIMessage` in history, not just consecutive ones, and confirmed
   `.with_retry()` doesn't help (the same broken input produces the same broken
   output every attempt; retrying a deterministic failure mode changes nothing).
   The fix that actually worked, confirmed 6/6 in isolation and 8/8 live through
   the real CLI after: recast every `AIMessage` as a `HumanMessage`-shaped
   "Progress so far: ..." note before it reaches the supervisor's own structured-
   output call (`_flatten_for_supervisor()`) — presentation-only, applied to what
   the supervisor *sees* for its own decision, never to what's stored in shared
   state. After both fixes, the same live model routed a math question to `math`
   and a geography question to `research` correctly, both producing correct final
   answers, with no `ANTHROPIC_API_KEY` anywhere, across 8 consecutive live runs
   with zero failures.

This is the same class of finding as `llama3.2:1b`'s tool-calling unreliability
(§14) — reliability isn't one global property of a model, it's task-shape- *and*
message-shape-dependent; `qwen3.8` is a fine tool-caller and a fine chat model but
needed both real prompt engineering *and* a real fix to what conversation shape it
was asked to route on before it became a reliable router. Worth knowing before
assuming any single-turn test of a local model's structured output generalizes to
multi-turn use — it doesn't, and the two failure modes here required two different
fixes, not one.

### 3. Tool registry — **built**: MCP (stdio + streamable-http + SSE) and `type: a2a` both built
Wraps both MCP servers (via `langchain-mcp-adapters`) and plain LangChain `@tool`
functions under one registration surface, mirroring `tools/<name>/` from the original.
Per-agent tool sets are named bindings in config, not code. `name` on an `mcp` binding
labels the *server*, not one tool — resolving it returns every tool that server
exposes, mirroring the original's `tools: "*"` per-server pattern rather than a
per-tool filter.

⚠️ **Every tool `langchain-mcp-adapters` returns is async-only — confirmed by hand,
not assumed.** `StructuredTool.invoke()` on one raises `NotImplementedError:
StructuredTool does not support sync invocation`. Since this framework's graph
execution is synchronous end to end, `tool_registry.py` wraps each MCP tool in a sync
bridge (`asyncio.run(async_tool.ainvoke(...))` inside a rebuilt `StructuredTool`).
Confirmed safe here because nothing in this call stack has an event loop already
running — but confirmed *not free*: each bridged call opens a fresh MCP session
(logged a new `ListToolsRequest` before every `CallToolRequest` in testing), not a
reused persistent one. Correct, not fast; a persistent-session optimization is a
reasonable later improvement, not a v0.2 requirement.

⚠️→✅ **stdio, streamable-http, and SSE are all wired up now.** `command` + `args`
connect to a real local subprocess; `url` (+ optional `transport: sse`, defaulting to
`streamable_http`) connects over HTTP. One real gotcha, confirmed by hand: the
*server*-side transport literal (`FastMCP.run(transport=...)`) spells it
`'streamable-http'` (hyphen); the *client*-side connection literal
(`langchain-mcp-adapters`) spells it `'streamable_http'` (underscore) — genuinely
different strings for the two sides of the same transport, not a typo either side
could get away with copying from the other.

⚠️→✅ **The HTTP paths are now verified live, not just "reaches real connection
code and fails correctly."** This sandbox denies binding a listening TCP socket at
all (confirmed by hand: even a bare `socket.bind()` on localhost raises
`PermissionError: Operation not permitted`) — so the user started `tests/fixtures/
mcp_http_echo_server.py streamable-http` manually, outside this sandbox, same
pattern as `ollama pull`. Once it was up: real tool discovery, a real invocation
through `ToolRegistry` directly, and a real invocation through a full compiled
graph with `ToolNode` dispatch — all against the actual running server, no mocking.
The negative case stays covered too: a resolve attempt against a genuinely unlisted
port still fails with a real `ExceptionGroup` from actual client connection code,
now on a dedicated port distinct from the live server's so the two tests can't
collide depending on whether that server happens to be up.

⚠️ **A second instance of the same class of restriction, this time hitting our own
test code, not a third-party binary.** Confirmed by hand: `socket.create_connection`
(raw, low-level) raises the same `PermissionError` as `socket.bind()`, even when the
target is genuinely reachable — proven seconds apart by a real MCP round trip
succeeding through `httpx` (what our actual client code uses) against the exact
same port a raw socket connect couldn't reach. This is the identical pattern already
documented for the `ollama` CLI's blocked raw dial, just discovered a second time
via a test's own reachability probe rather than a third-party binary. The live-HTTP
test's `_http_mcp_server_reachable()` helper uses `urllib.request` (stdlib, goes
through whatever this sandbox's proxying actually is) instead of raw sockets for
exactly this reason.

**RAG and memory are both just tool bindings, not special-cased.** A knowledge-base
retriever or a memory read/write pair can be either a native `@tool` or an MCP server —
the registry already treats both identically, so this needs no new mechanism. See §13
for which shape fits which case.

**A third binding kind: `type: a2a` — calling another agent as a tool. Built (v0.5).**
Not every composed capability is a plain function or an MCP server; it can be a whole
other `langgraph-agent-framework` agent, `serve`d (§8) and called over a real HTTP
call — `framework/tool_registry.py`'s `_resolve_a2a_binding`. The binding is still just
an entry in `tools:` (`{type: a2a, name: <n>, url: <agent-url>, skill: <a2a-skill-name>}`)
— the graph compiler needs no new node type, since the A2A call is just another
tool function under the hood, a plain synchronous `httpx.Client` (no
`asyncio.run()`/sync-bridge needed the way MCP's async-only tools require — confirmed
by hand `ToolNode` already dispatches every sync tool call, this one included, through
its own worker thread, same finding §6/§8 already made).

`binding.url` is the *specific remote agent's own* base URL — the same path
`server.py`'s `/chat`/`/stream` endpoints live under (e.g.
`http://host:8000/agents/memory-demo`), whether that remote is multi-agent-hosted or
standalone-served (`serve <agent> --port N`, v0.8 — §7) — the base is opaque either
way, so a binding never needs to know or care which mode the remote runs in.
`binding.skill` names which of that remote agent's own `a2a_skills` to call.

⚠️ **Resolution fetches the real remote schema first, at resolve/compile time — a real
bug found and fixed before this worked at all.** `StructuredTool.from_function` with no
`args_schema` infers one from a bare `**kwargs` function signature, but that produces a
schema with one field literally named `"kwargs"`, not "accept any top-level key" — a
real call like `{"query": "x"}` silently resolved to an empty call, no error, no data,
confirmed by hand. A permissive `extra="allow"` pydantic model with zero *declared*
fields has the identical problem. The fix: `_resolve_a2a_binding` does a real `GET
.../skills/<skill>/schema` first (mirroring MCP's own `client.get_tools()` discovering
real schemas over the wire) and builds a matching concrete schema via `pydantic.
create_model` from the real field names/types, confirmed by hand this forwards
correctly. This is also *why* the remote agent's server has to already be up before a
caller resolves an A2A tool pointing at it — a real ordering constraint, not just a
style choice; see the `a2a-demo`/`memory-demo` example below for how this plays out
with two `serve` processes.

**Server side, §8: `a2a_skills: [...]` exposes named, already-resolved tools directly
— bypassing that agent's own model/graph entirely.** `GET /skills/{skill}/schema` (the
tool's real JSON schema) and `POST /skills/{skill}` (calls `tool.ainvoke()` on it
directly) — a plain passthrough, per this section's own "default to native tools ... a
dumb passthrough" framing (§13), just reached over HTTP. A name in `a2a_skills` not
matching any resolved tool raises at `build_app()` time — same reasoning as
`requires_approval`'s loud validation (§6): a skill someone believes is exposed but
isn't is a materially worse failure than an error at startup. Resolving a served
agent's tools once, directly (via the same `resolve_agent_tools()` `_compile_single_
graph` itself calls), and handing that *same* resolved list into `compile_agent_graph`
via a `precomputed_tools` seam avoids resolving every MCP server/knowledge base this
config names twice — once for `a2a_skills` exposure, once more inside compilation.

**Verified two ways.** A `TestClient`-driven round trip with fakes: a real `httpx.
Client` (only its transport swapped for one dispatching straight into the same
in-process ASGI app, not a real socket) doing a real schema `GET` then a real skill
`POST`, both sides of the loop, no mocking of `tool_registry.py`'s own logic. And a
real example, `examples/agents/memory-demo` (`a2a_skills: [remember, recall]`) +
`examples/a2a-consumer/a2a-demo` (`type: a2a` pointing at it) — kept in **separate**
agent directories deliberately: both under one `--agents-dir` would mean `a2a-demo`'s
own compile-time schema fetch happens before `serve`'s `uvicorn.run()` even starts
listening, a real bootstrapping problem, not a hypothetical one. A `docker-compose.yml`
at repo root orchestrates the correct order for local dev — `memory-provider` first
(with a healthcheck, not just `depends_on` alone, which only waits for the container to
*start*, not the app inside it to answer), `a2a-consumer` second, sharing its network
namespace (`network_mode: "service:memory-provider"`) so the consumer's config can
keep pointing at a plain `127.0.0.1` URL. ⚠️ Unverified — sketched, not run: no Docker
in the environment that wrote this, same caveat as README's earlier container section.

**Named gap, not yet built: a `graph_skill` — `a2a_skills:` exposes a resolved
*tool*, never a whole agent's own compiled graph.** Surfaced by a real downstream
need (`platform-agent-infra`'s two independent agent repos, `langgraph-agent-libby`/
`langgraph-agent-opie` — see that repo's own `PROJECT.md`): a genuine router agent
that decides, per-turn, whether to hand a user's question to Libby or to Opie,
*without* merging their separate repos into one `--agents-dir` (a real, deliberate
decision in both those repos' own Decision 1, not being reopened here). A2A today
can only expose one of Libby's *leaf* tools (`search_media_library`, say) remotely —
calling it bypasses Libby's own top-level supervisor entirely (`call_skill()`'s own
docstring: "bypasses this agent's own graph entirely ... a plain passthrough"). What
a router agent actually needs — a **`graph_skill`** — is the equivalent of `/chat`'s
own `graph.ainvoke({"messages": [...]})` call exposed as *one* callable A2A skill
per agent: "ask Libby a question, get back whatever her own supervisor-mediated
answer is," not "call one of Libby's internal tools directly." No forcing function
yet (no router agent has actually been built), so this stays a named, deliberately-
deferred gap — the same posture this file already uses for `pipeline` topology (§2)
and the other still-open items below, not a forgotten one. Building it for real
would mean a new config field, `graph_skill: true`, that wraps the agent's own
compiled graph in a `BaseTool`-shaped callable, alongside its existing per-tool
`a2a_skills:` mechanism rather than replacing it — deliberately not `a2a_skills:
[self]` (would overload a list-of-tool-names field with a special sentinel value)
and not a bare `agent_skill` (reads as related to the unrelated corpus `skills:`/
`SkillRegistry` concept, §10, which this isn't).

⚠️ **This whole mechanism borrows the name and general idea from Google's real
Agent2Agent protocol; it is not an implementation of that protocol** (no JSON-RPC,
no Agent Card, no `Task` lifecycle) — a deliberate decision, not an oversight. See
Decision 6 for the full reasoning and the condition that would actually change it.

### 4. Model provider layer — **built: every `Provider` literal value resolves to something real**

Thin adapter over LangChain's `init_chat_model` so config only ever needs `provider` +
`model` + optional per-provider kwargs (temperature, max_tokens, region for Bedrock,
etc.). `resolve_agent_model(config, tools)` assembles the full runnable an agent node
calls: primary model, tools bound, fallback model (also tools-bound) chained via
`.with_fallbacks()` if configured. `anthropic`, `ollama`, `openai`, `google_genai`,
`google_vertexai`, `bedrock`, and `bedrock_converse` (AWS's newer unified Converse
API, kept alongside legacy `bedrock` rather than replacing it) are all wired up now.
`ChatVertexAI`/`ChatBedrock`/`ChatBedrockConverse` all confirmed constructible with
no real credentials (`project`+`location` for Vertex, `region_name` for both Bedrock
variants) — same lazy-credential class as `ChatAnthropic`/`ChatOllama`, not
`ChatOpenAI`/`ChatGoogleGenerativeAI`'s eager-validation class.

📌 **Future hook for §14: fallback's try/except boundary is the natural place to feed
a shared reliability tracker**, once §14's `ReliabilityTracker` exists — recording
success/failure there requires no change to fallback's own behavior (it still always
tries primary first, every time), it just also reports outcomes for the *router* to
read before its own future calls. Not built yet; noted here so whoever touches
`resolve_agent_model()` next knows this seam is expected.

⚠️ **Tools must bind *before* `.with_fallbacks()` wraps, never after — confirmed by
hand, not assumed.** `RunnableWithFallbacks.bind_tools` proxies to the wrapped runnable
via a `typing.get_type_hints` introspection that raises a bare `NameError`
(`BaseTool` unresolved) under this stack's langchain-core/Python 3.14 combination.
Binding first, then wrapping, sidesteps it entirely rather than working around it.

⚠️ **`ChatOpenAI` validates credentials eagerly at construction; `ChatAnthropic`/
`ChatOllama` don't.** Building a `ChatOpenAI` with no `OPENAI_API_KEY` and no explicit
`api_key` kwarg raises `openai.OpenAIError` immediately — before `.with_fallbacks()`,
before any invocation. So a misconfigured `openai` fallback fails at graph-compile
time, not at the moment the primary actually fails and the fallback would be needed.
Worth knowing before assuming "no error at startup" means a fallback is wired
correctly — it doesn't confirm the *primary* path, only that the fallback object could
be constructed. `ChatGoogleGenerativeAI` (`google_genai`) is in the same eager-
validation camp — confirmed by hand: a `pydantic.ValidationError` immediately with no
key set, same class of gotcha as `ChatOpenAI`.

⚠️ **`fallback_model` assumes a comparable capability tier, not identical behavior.**
`bind_tools()` normalizes per-provider tool schemas, but parallel-tool-calls and
forced-tool-choice semantics genuinely differ across providers — a fallback firing
mid-conversation can change how tool calls come back, not just which model answers.
Document this as a known limitation rather than building a translation layer for it.

### 5. State & persistence — **checkpointer persistence built (v0.3), Postgres built (v0.7)**
LangGraph requires an explicit state schema (TypedDict/Pydantic). **v0.1–v0.3 default:
one shared flat schema for the whole graph** — `messages` (LangGraph's `add_messages`
reducer) plus a generic `scratch: dict[str, Any]` namespaced by node name for private
working memory. This punts full subgraph-state-mapping (explicit per-node read/write
transforms between parent and child schemas) until a real multi-agent example actually
needs isolation — a shared schema means workers can technically read each other's
scratch space, which is an accepted v0 tradeoff, not an oversight. Checkpointing uses
LangGraph's `BaseCheckpointSaver` interface: `SqliteSaver` (real, file-backed,
cross-process persistence — confirmed live: a second CLI process, same db file and
`--thread-id`, correctly recalled a fact from the first process's turn) when
`--checkpoint-db`+`--thread-id` are both given on `run`, no checkpointer (today's
original behavior, unchanged) otherwise.

**Postgres closed (v0.7).** `--checkpoint-db` now also accepts a `postgresql://`/
`postgres://` URI — backend is inferred from the string's own scheme, not a separate
`--checkpoint-backend` flag, since the two schemes are never ambiguous with each
other. This is the real answer to the gap this section itself named: SQLite covers
"persists across CLI invocations on one machine," not "shared across multiple running
`serve` instances," which is what a real deployment (§8) needs — `PostgresSaver`
does. ⚠️ **A real, opposite-of-SQLite requirement, confirmed by hand, not assumed:**
`PostgresSaver.setup()`'s own docstring says it "MUST be called directly by the user
the first time checkpointer is used" — `SqliteSaver.setup()`'s says the opposite
("should not be called directly ... called automatically when needed"). Missing this
would silently work on SQLite and silently fail (missing tables) on Postgres if the
same code path assumed both backends behaved identically; `_checkpointer_context`
calls `.setup()` unconditionally on the Postgres branch (idempotent — it checks its
own migrations table first). **Verified as far as this sandbox honestly allows**: this
sandbox has `libpq`'s client tools (`psql`/`initdb`/`pg_ctl`) but not the `postgres`
server binary itself — confirmed by hand (`initdb` fails: `program "postgres" ... was
not found`) — so no real live Postgres round trip could run here, the same class of
constraint already documented for Docker and real listening sockets. The honest
ceiling reached instead: real unit tests confirming correct URI-based dispatch and
that `.setup()` is actually called (only `from_conn_string` itself swapped, same "swap
only the real-network step" pattern as this repo's OIDC/A2A tests), plus a real,
*unmocked* connection attempt against a genuinely unreachable host — confirmed by hand
this fails with a clean `psycopg.OperationalError`, not a confusing unrelated
traceback, i.e. it reaches real connection code and fails correctly.

⚠️ **A real footgun found while wiring this: omitting a state key on `.invoke()`
preserves its checkpointed value; passing it resets it — confirmed by hand.** The CLI
used to unconditionally pass `"scratch": {}` on every call. Once persistence exists,
that would silently wipe `scratch` every single turn instead of leaving it alone.
Nothing reads `state["scratch"]` yet, so this was a latent bug, not (yet) an active
one — fixed by dropping the key from the invoke call entirely rather than special-
casing it only for checkpointed runs.

### 6. Human-in-the-loop — **built** (v0.5)
Feature the original doesn't have: LangGraph's `interrupt()` gives a real pause/resume
point for approval gates (e.g. "confirm before this tool runs"). `framework/approval.py`:
`requires_approval: [<tool name>, ...]` (a top-level `AgentConfig` field, not nested
under `tools:` — a name here can be *any* resolved tool, not just a `config.tools:`
entry, since gates apply once every tool — native, MCP, knowledge base, guidebook,
memory, `load_skill` — is already assembled) wraps each named tool so calling it first
calls `interrupt({"tool": name, "args": kwargs})`; only once resumed with
`{"approved": true}` does the real tool logic run at all.

⚠️ **Resuming requires a checkpointer — enforced loudly at compile time, not discovered
mid-conversation.** `interrupt()`/resume state is checkpoint-persisted, keyed by
`thread_id`; `compile_agent_graph()` raises `ValueError` immediately if
`requires_approval` is set and no checkpointer was given. The CLI's `run` only attaches
one when `--checkpoint-db`+`--thread-id` are both given, so an approval-gated agent
requires both — `serve` always has a checkpointer, so this never blocks there.

⚠️ **`Command(resume=...)` as an invoke-time input is not the same thing Decision 2
excludes.** Decision 2 excludes a *node* returning `Command(goto=...)` to pick its own
next step, because that embeds a routing decision in node code no YAML could express.
Resuming a paused run is the *invoker* telling an already-started run how to continue —
structurally the same category as passing `{"messages": [...]}` in the first place, not
a node's own control-flow decision. Both `cli.py`'s `run --resume` and `server.py`'s
`POST /chat` with a `resume` body use it this way.

**Verified live, twice, against a real local model (`qwen3.8`, `examples/agents/
approval-demo`, a `delete_file` tool needing approval) — both outcomes, not just the
happy path:** approved, the file was reported deleted; denied (a separate thread), the
model correctly reported it was *not* approved and did not delete it. Also verified
over real HTTP, end to end: `POST /chat` returns `{"interrupt": {...}, "thread_id":
...}` (not `response`) when paused, and a second `POST /chat` with `{"resume": {...},
"thread_id": ...}` completes the run — `ChatResponse` now always echoes back whichever
`thread_id` was actually used (even one the caller never supplied), specifically so a
caller has something to resume with; a real, small gap found and fixed while wiring
this, not designed in from the start.

⚠️ **`interrupt()` called from inside a tool function, itself running inside
`ToolNode`'s worker thread, composes cleanly — confirmed by hand, not assumed.**
Interrupt/resume is checkpoint- and `thread_id`-based, not event-loop based, so it's
unaffected by the same `ThreadPoolExecutor` dispatch the MCP sync bridge (§3) already
relies on — no special-casing needed between the two, the same finding §8 already made
for `asyncio.run()` inside that same worker thread.

### 7. CLI — `serve` **built** (v0.5), standalone `serve <agent> --port N` **built** (v0.8); `run -i` still open
`list` / `run <agent> "<prompt>"` / `run <agent> -i` (interactive, not built) / `serve`
(single FastAPI app hosting all agents — built) / `serve <agent> --port N` (standalone,
**built**, v0.8 — an optional positional `agent` argument restricts `serve` to just that
one, same `/agents/<name>/...` URL shape as multi-agent hosting; no new routes needed).
Same surface as the original's `framework` module so the migration story is familiar.

### 8. Server — **built** (v0.5); `OidcAuth` **built** (v0.6)
FastAPI app (`framework/server.py`) exposing chat (`POST /agents/{name}/chat`) and a
streaming endpoint (`POST /agents/{name}/stream`, `mode: tokens|steps`) — LangGraph
supports both natively via `stream_mode`, confirmed by hand what each actually yields
before wiring this: `messages` (`tokens`) gives real `(AIMessageChunk, metadata)`
per-token deltas; `updates` (`steps`) gives one `{node_name: {...}}` dict per completed
graph step. Auth is a pluggable strategy interface — `NoAuth`, `ApiKeyAuth` (bearer
token, `--auth-token`), and now `OidcAuth` are all built. `OidcAuth` verifies a real JWT
against a real JWKS via `PyJWT`'s `PyJWKClient` (`pyjwt[crypto]`, added for this) —
`--auth oidc` requires `--oidc-issuer`, `--oidc-audience`, and `--oidc-jwks-url` (the
provider's own `.well-known/openid-configuration`'s `jwks_uri`, resolved by hand and
passed in directly; this class doesn't do discovery itself, deliberately — one more
real HTTP call a config author can just as easily resolve once and hardcode).
`PyJWKClient` handles fetching/caching signing keys by the token's own `kid` header, so
provider-side key rotation needs no code change here.

**Verified with real cryptography, not mocked signatures**: a real RSA keypair
generated in-process, a real JWK built from the public key (`jwt.algorithms.
RSAAlgorithm.to_jwk`), a real JWT signed with the private key, and real `jwt.decode()`
verification against it — covering acceptance, missing header, wrong signing key,
wrong audience, wrong issuer, and expired-token rejection, one test per failure mode.
Only the outermost real-network call (`PyJWKClient.fetch_data`, which would otherwise
hit `jwks_url` over HTTP) is swapped for the real, in-memory-built JWKS document — same
"swap only the real-network step, keep everything else genuine" pattern §3's A2A tests
already use for `httpx.Client`. ⚠️ Confirmed by hand, a real environment finding, not a
code gap: `PyJWKClient`'s actual unpatched fetch against a real public JWKS endpoint
(`googleapis.com`) failed with a real `403` from this sandbox's own proxy — external
domains need an allowlist entry the same way any other non-`*.apple.com` host does;
producing a validly-signed token from a real IdP to close the loop fully would also
need a real login flow this sandbox has no credentials for, so the real-crypto unit
tests are the honest ceiling of live-ness achievable here, not a shortcut taken instead
of a fuller check.

Every agent under `--agents-dir` is compiled **once**, at server startup, not per
request — sharing one `SkillRegistry`, one checkpointer (`InMemorySaver` by default, or
`SqliteSaver` if `--checkpoint-db` is given), and one memory `Store` across every
request for the server's whole lifetime. This is the real point, not an optimization:
it's what finally lets `memory: true` (§13) demonstrate genuine cross-*request*
persistence — the CLI's one-shot `run` process structurally can't show that, only
cross-*thread*-within-one-process (already verified there). Verified here two ways: a
`TestClient`-driven integration test proving one `InMemoryStore` shared across two
independently-built `build_app()` calls round-trips a fact, and (separately) that
LangGraph's `ToolNode` executes sync tool calls in a worker thread, not the event loop
thread — confirmed by hand with a forced MCP tool call driven through `.astream()`
inside a running event loop, no crash — so the MCP sync bridge (`tool_registry.py`'s
`asyncio.run()`) needed no special-casing for the server's async request handling.

⚠️ **This sandbox denies binding a listening TCP socket — the same restriction already
documented for the MCP HTTP test fixture, now hit by `serve` itself, not just a test
server.** `uvicorn.run()` raised `[Errno 1] error while attempting to bind ... operation
not permitted` here — same "user starts it outside the sandbox" pattern as
`mcp_http_echo_server.py`. Once the user did: **real bug found and fixed.** Every
`POST /chat` with no `thread_id` returned 500 — confirmed from both sides (curl through
this sandbox's proxy, and curl from the user's own unproxied terminal, ruling out the
proxy as the cause before chasing the real one) and diagnosed from the server's own
traceback: `ValueError: Checkpointer requires one or more of the following
'configurable' keys: thread_id, checkpoint_ns, checkpoint_id`. Every served agent
always has a checkpointer attached (that's the whole design — one shared checkpointer
across requests), but `_invoke_config` passed `config=None` whenever a request omitted
`thread_id`, and LangGraph now *requires* a `configurable.thread_id` the moment a
checkpointer exists at all. Fixed: `_invoke_config` always supplies one, generating a
fresh `uuid.uuid4()` when the caller doesn't care about continuing a conversation.

**The test suite's own gap that let this ship:** every existing `test_server.py` test
built its app with `checkpointer=None` (the parameter's own default), so none of them
ever exercised the one invariant `cli.py`'s real `serve` always holds — a checkpointer
is *always* attached. Fixed by making the test helper default to a real
`InMemorySaver()`, matching production, plus an explicit regression test naming the
exact scenario. A test suite that doesn't mirror a real caller's actual defaults can
pass 100% while the real path is broken — confirmed here, not hypothetical.

**Verified live, for real, after the fix** — chat, streaming, and the actual point of
compiling once at startup, all against a real running `uvicorn` process the user
started, not just `TestClient`: a plain chat request; token-by-token SSE streaming
(`mode: tokens`) producing the real incremental deltas; and, the definitive one, two
fully independent `POST /chat` requests to `memory-demo` with no `thread_id` shared
between them — the second correctly recalled a fact the first had remembered,
confirming real cross-*request* persistence through an actual server process, the exact
scenario this design was for and the CLI's one-shot `run` structurally cannot show.

**Server and client sides of A2A, both needed. Both built (v0.5).** Every `serve`d
agent is already an A2A *server* — `a2a_skills: [...]` (see §3) exposes its own named
tools directly. §3's `type: a2a` tool binding is the corresponding A2A *client* — one
agent calling another agent's endpoint the same way the original's `agent_url` +
`a2a_skills` fields imply, just made explicit as a tool-registry concern instead of an
implicit config field. Both directions ship together; there's no case where a
framework agent serves A2A but can't also consume it.

### 9. Observability — **built** (v0.6)
LangSmith tracing is a native fit for LangGraph and is the default whenever it's
configured — `LANGSMITH_TRACING=true` (or the legacy `LANGCHAIN_TRACING_V2`) plus an
API key makes every graph/model/tool call trace to LangSmith automatically, via
LangChain's own global tracer registration. Nothing in this framework needs to do
anything for that path; `framework/observability.py` exists purely for the *fallback*
— structured logging + real OpenTelemetry spans — active only when LangSmith tracing
isn't configured, via the real `langsmith.utils.tracing_is_enabled()` (not
reimplemented: confirmed by reading its own source that it checks both the
`LANGSMITH_*` and legacy `LANGCHAIN_*` env-var namespaces, so this framework can never
drift from whatever LangSmith itself actually checks).

⚠️ **`langsmith.utils.get_env_var` is `@lru_cache`'d — confirmed by hand, a real gotcha
for anything that changes these env vars mid-process (tests, mainly).** Setting
`LANGSMITH_TRACING` after the first check doesn't take effect until
`get_env_var.cache_clear()` is called; every test touching these env vars clears it
both before and after, so a cached value can't leak across tests regardless of order.
In a real deployed process this is a non-issue — env vars are set once at startup, not
changed mid-run.

**Only the OTel API is a core dependency, never the SDK** — `ObservabilityCallback
Handler` calls `get_tracer()`/`start_span()`, which are safe no-ops without a configured
`TracerProvider`. Configuring a real `TracerProvider`/exporter (console, OTLP,
whatever) is the deploying application's decision, never a default this framework
picks silently — same posture as §15's `Authorizer.fail_open_on_unavailable` and §16's
global MCP policy file. `opentelemetry-sdk` is dev-only, needed only for tests to
install a real in-memory exporter and assert on real finished spans.

**One handler, attached to the `config={"callbacks": [...]}` every invoke-config-
building call site already constructs** (`cli.py`'s `run_agent`, `server.py`'s
`_invoke_config`) — no change to `compile_agent_graph` itself needed, since callbacks
set at the top-level `.invoke()`/`.stream()` call propagate to every nested model/tool
call inside the graph automatically. One real OTel span per chain/llm/tool run,
correctly nested via the callback protocol's own `run_id`/`parent_run_id` — confirmed
by hand, not assumed, against a full compiled graph (not just an isolated model/tool
call): LangGraph's own node invocations fire `on_chain_start` with a real `name`
*keyword argument* equal to the node's own name (`serialized.get("name")` is often
`None` for LangGraph's internal wrapper `Runnable`s, but the `name` kwarg is
`"agent"`/`"tools"` for this framework's own node names and `"LangGraph"` for the
top-level graph invocation itself) — confirmed with full, non-truncated UUIDs that
`run_id`/`parent_run_id` really do form the graph's own call tree, not coincidentally
similar-looking values.

**Verified live, no mocking at the OTel layer or the model layer**: a real
`TracerProvider` + `ConsoleSpanExporter`, driving `examples/agents/curated-access-demo`
(§16 — real local `qwen3.8`/Ollama, a real MCP tool) through the actual CLI — real
spans printed for `LangGraph` (top-level), `agent`, `tools_condition` (the conditional-
edge routing function itself gets traced too, an honest side-effect of instrumenting
the real callback protocol rather than hand-picking which nodes to cover), `tools`,
`read_file` (the real MCP tool, nested correctly inside `tools`), and `ChatOllama` (the
real model call) — a genuine, correctly-nested span tree from an actual running
process, not a unit test. Also confirmed live: `LANGSMITH_TRACING=true` makes
`build_observability_callbacks()` return `[]`, live, not just in a unit test.

**Also unit/integration-tested** (`tests/test_observability.py`): LangSmith detection
across both env-var namespaces, the empty-callback-list gate, real span creation/
nesting through a real compiled graph (a real tool call, asserting the tool span's
parent really is the `tools` node's own chain span by comparing real OTel span-context
IDs), and real error recording on a tool that raises.

⚠️ **A real, install-version-specific finding this test caught, not assumed from
memory:** this repo's pinned `langgraph==1.2.11` `ToolNode`'s default
`handle_tool_errors` **re-raises** a tool's exception rather than swallowing it into a
`ToolMessage` — confirmed by hand (`_default_handle_tool_errors` calls `raise e`), so a
raising tool propagates the exception all the way out of `graph.invoke()` itself.
`on_tool_error` still fires, and this handler still records the real error onto the
real span, before that propagation continues — the span's error status doesn't depend
on whether the caller happens to catch the exception afterward.

### 10. Corpus structure (skills, guidebooks, plugins) — skills (lazy + inlined) and the guidebook fallback all **built**; plugins still open

The original's corpus is two mechanisms wearing one name: an **SDK-native lazy tier**
(`.claude/skills/`, discovered and loaded on-demand by the Claude Code CLI itself via
its own `Skill()` tool) and a **framework-native inlined tier** (agent → tool → common,
always concatenated into the system prompt by `skill_loader.py`). The lazy mechanism is
Claude-CLI-specific — it has no LangChain/LangGraph equivalent — so it has to be
rebuilt rather than ported, while the inlined tiers carry over almost unchanged.

**Lazy tier — rebuilt, not ported. Built (v0.4).** `framework/skill_registry.py`'s
`SkillRegistry` scans `<skills_dir>/<name>/SKILL.md` (`--skills-dir`, default `./skills`
— same relative-to-cwd convention as `--agents-dir`) once at construction and keeps
only the frontmatter (`name` + `description`) in context, injected as one `SystemMessage`
listing every skill the agent's `config.skills.agent` names *and* the registry actually
has — confirmed by hand (a real compiled graph, a recording fake model) that this
listing is genuinely the first message the model receives on every call, not just
present somewhere in the graph. Any node with at least one resolved skill gets one
generic `load_skill(name: str)` tool bound to it — deliberately scoped to only the
names *that node* declared, not every name in the registry, so one agent's config can't
accidentally grant access to a skill meant for a different agent. Verified live, no
mocking: a real local model (`qwen3.8`, `examples/agents/skills-demo`) genuinely called
`load_skill("execution_planning")` before answering a planning question, and visibly
followed the loaded skill's exact prescribed structure (numbered steps, a `Summary:`
line) in its final answer — confirmed by inspecting the full message trace, not just
trusting the output shape. Because this is a plain LangChain tool rather than a
CLI-native feature, it works identically across every provider — this is the one place
where being provider-agnostic actually simplifies the port.

⚠️ **A name in `config.skills.agent` absent from the lazy registry is not an error —
deliberately, for now.** `examples/agents/research-lookup`'s `citation_style` lives
under the *inlined* agent-local path (`examples/agents/research-lookup/skills/
citation_style.md`), not this tier's `skills/<name>/SKILL.md` shape, and its own config
comment already said "parsed but not yet loaded" before this milestone — that stayed
true until the inlined tiers below landed, which finally makes it real.

**Inlined tiers — same precedence, same mechanism. Built.** First match wins, content
is string-inlined into the node's system prompt at graph-build time, via
`framework/inlined_skills.py`:
- `agents/<agent>/skills/*.md|.py` (agent-local) — built
- `tools/<tool>/skills/*.md|.py` (per-tool) — **not built, deliberately, not an
  oversight.** This framework has no first-class, shared, named "tool" directory to
  hang a skill off of: a native tool is either a colocated `<agent_dir>/tools.py`
  function (no shared identity across agents) or an external MCP/A2A binding (no local
  files at all). Inventing a `tools/<name>/` convention just to give this one tier
  somewhere to live would be structure the rest of the framework doesn't use, not a
  real gap being filled — revisit only if an actual per-tool skill need shows up.
- `skills/*.md|.py` (repo-root common) — built, in the *same* directory the lazy tier
  scans for `<name>/SKILL.md` subdirectories; a flat file there is inlined-common, a
  subdirectory is lazy — confirmed by hand (a real test) this distinction holds even
  when both tiers share one physical directory.

`.md` files use the same frontmatter shape as the lazy tier's `SKILL.md` (`name` +
`description`, then a body — `citation_style.md` already had this shape before this
milestone even existed). `.py` files export module-level `NAME`/`BODY` — loaded via
`importlib.util.spec_from_file_location`, the same non-dotted-import pattern
`agent_loader.py`'s `load_colocated_tools` already uses for `tools.py`.

A skill only needs the lazy tier's `SKILL.md` frontmatter shape if it's meant to be
model-triggered; anything always relevant to a node belongs in an inlined tier instead.

⚠️ **Precedence between the lazy and inlined tiers, made explicit (carried over from
the original, confirmed by a real compiled graph, not just the resolver's own unit
tests):** the lazy tier is checked first. If a name is registered under
`skills/<name>/SKILL.md`, it is tool-callable only via `load_skill` and is *not* also
inlined — verified live: a name declared in both tiers produced the lazy tier's
listing message and bound `load_skill` tool, with the inlined body nowhere in the
prompt at all. Only names absent from the lazy registry (or given no `skill_registry`
at all — gated on the same single "skills enabled for this compile" toggle as the lazy
tier, not available independently) fall through to the agent-local/common inlined
search — `graph_compiler.py`'s `_compile_single_graph` computes this as `config.skills.
agent` minus whatever the lazy registry actually resolved.

⚠️ **Confirmed live against the framework's own pre-existing `research-lookup`
example, whose `citation_style` skill had sat dormant since v0.1** ("parsed by
config_schema but not yet loaded into the system prompt," its own config comment
said). Running it for real (a live `apple.com` fetch — `example.com` returns a
sandbox-proxy 403 in this dev environment, unrelated to the framework) with a real
model showed the citation instruction reaching the model correctly (confirmed by
patching `BaseChatModel.invoke`, not `Runnable.invoke` — the latter is a naive
monkeypatch trap: chat models override `invoke` themselves, so patching the higher
base class silently intercepts nothing and produces a false "not injected" reading)
and, once actually followed, the exact prescribed `(source: <url>)` format appeared in
the answer. `qwen3.8` didn't always cite unprompted — same class of model-following
variability already documented for the supervisor and memory nudges, not a framework
defect.

**Guidebooks — the runbook mechanism, generalized. Built (v0.4), in an interim shape.**
`framework/guidebook.py`: `guidebooks:` is a list of `GuidebookConfig` (`path`,
`confidence_threshold` default `0.90`, `retriever: KnowledgeBaseConfig`). Flat Markdown
files, sections headed by a generic `### `-prefixed marker (`### Case:` / `###
Scenario:` instead of `### Alert:`), split by `guidebook.py`'s `split_sections()` on
that marker. Not preloaded — each configured guidebook gets a real `read_<name>` tool
whose returned text is the *entire* file plus an explicit instruction naming the
confidence threshold and the fallback tool's real name; the model reads it and decides
for itself whether its own section match clears that bar. Below threshold (a judgment
call this framework doesn't score — the model self-assesses), it calls the paired
retriever tool instead, which searches the *same* sections by similarity.

**Interim, not final, and said so deliberately: this is a plain always-on tool pair
today, not the lazy skill §10 originally specified.** The design calls for exposing the
reader through `local_guidebook`, a *lazy* skill loaded on demand — `SkillRegistry`/
`load_skill` now exist (above), but `guidebook.py` hasn't been rewired to register its
reader through them yet; that's a distinct, still-open integration, not something
landing the lazy tier did automatically. Building the retrieval-fallback logic first,
in the shape available now (an always-on tool, same as `knowledge_bases:`), means
nothing about `guidebook.py`'s actual fallback mechanism has to change when that
rewiring happens — only how the reader tool gets bound will.

Guidebooks are optional per agent: a config with no `guidebooks:` key simply has no
structured fallback, and the framework core makes no assumption that any exist.

⚠️ **The retriever fallback is a special case of the general `knowledge_bases:` tool in
§13, confirmed exactly as anticipated** — `guidebook.py` calls `knowledge_base.py`'s
`build_vector_store`/`build_retriever_tool` directly, reusing the *same* `VectorStore`
plumbing rather than a second retrieval code path. The one new piece guidebooks needed
that a plain knowledge base doesn't: **self-indexing.** A knowledge base's content comes
from wherever the caller's own `ingest_texts()` call puts it; a guidebook's content is
already fully declared in config (`path`), so `guidebook.py`'s `_ensure_indexed()`
reads the file and chunks+ingests it automatically the first time a fresh (empty) store
is built — confirmed by hand idempotent across recompiles via `InMemoryVectorStore`'s
own public `.store` dict (empty only when freshly constructed, not when loaded from an
existing `persist_path`). This is the *local* fallback shape (`retriever:`); a second,
mutually-exclusive *remote* shape (`remote_retriever:`, an already-resolved tool name,
typically a `type: a2a` skill) closed in v0.7 — see the `ops-triage` write-up below for
the real gap it fixes.

**Plugins — same 3-tier precedence, no lazy tier needed** (plugin discovery is a
compile-time concern): `agents/<agent>/plugins/foo/` → `tools/<tool>/plugins/foo/` →
`plugins/foo/`, each requiring a manifest so its tools/skills auto-register onto the
graph.

**`templates/` and `docs/` stay scaffolding/dev-docs only** — never read by a running
agent, same as the original.

### 11. Testing strategy

Pulled forward into v0.1 rather than left implicit until "docs + example agents":

- **Config layer** — unit tests for schema validation and `extends` merging. No LLM
  calls.
- **Graph compiler** — unit tests that compile a config to a graph and assert node/edge
  shape, run using LangChain's `GenericFakeChatModel`/`FakeListChatModel` so control
  flow (including the supervisor routing pattern in §2) is verified without hitting any
  real provider API.
- **Integration/eval** — the example configs (§ Decisions) run end-to-end against one
  cheap real model, asserting on tool-call sequence and output shape, not exact text.

### 12. Secrets & credentials — deferred, not solved

No pluggable secrets-backend abstraction for v0. Interim convention: each provider's
own standard env var (`ANTHROPIC_API_KEY`, `OPENAI_API_KEY`, boto3's default AWS
credential chain for Bedrock), a `.env` loader at CLI startup, and tool configs
referencing an env var name (`env: SPLUNK_TOKEN`) resolved at tool-registration time.
This is sufficient for a locally-run library/CLI; it stops being sufficient the moment
§8 Server is actually hosted multi-tenant, at which point a real secrets-backend
interface becomes required, not optional — revisit then, don't build it speculatively
now.

### 13. Memory & RAG — both halves **built** (v0.4); `pgvector` backend **built** (v0.8)

Two distinct capabilities, easy to conflate, both fitting the existing tool registry
(§3) rather than needing a new subsystem:

- **Short-term / thread-scoped memory is already covered by §5** — the checkpointer
  persists `messages` + `scratch` per thread. Nothing new needed here.
- **RAG (retrieval-augmented generation) — built.** `framework/knowledge_base.py`:
  a `knowledge_bases: [...]` entry in config (`name`, `backend`, `embedding: {provider,
  model}`, `persist_path`, `top_k`), backed by a config-selectable `VectorStore`,
  exposed as a plain retriever tool `graph_compiler.py` always appends to a node's
  tools — not opt-in-by-name via `tools:` the way native/MCP tools are, since a
  knowledge base only exists to be retrieved from by the agent that owns it. Real
  `VectorStore` backends: **`in_memory`** (v0.4, `langchain_core.vectorstores.
  InMemoryVectorStore` — already a `langchain-core` dependency, no new package
  needed), persisted across process runs via its own real `.dump()`/`.load()` to a
  JSON file at `persist_path`; **`pgvector`** (v0.8, `langchain_postgres.PGVector`,
  addressed by a new `connection_string` field — required for this backend,
  validated at config-load time). `backend` accepts `chroma`/`faiss`/`milvus` too
  (same forward-declare-then-raise pattern as `type: a2a`) — `build_vector_store()`
  raises `NotImplementedError` naming the gap for any of those until a later
  milestone actually wires one up. Embeddings resolve via LangChain's
  `init_embeddings` (the embeddings analogue of `init_chat_model`) —
  confirmed by hand its supported-provider set is a **different, overlapping-but-not-
  identical** list from chat's `Provider` literal (`bedrock_converse` and `google_genai`
  aren't embedding providers at all), which is why `EmbeddingConfig.provider` is a plain
  `str`, not `Provider`. This *generalizes* the guidebook fallback in §10, which is now
  wired as one real caller of it (`framework/guidebook.py`, built — see §10).

  ⚠️ **Two real, hand-caught findings building the `pgvector` backend (v0.8), neither
  assumed from the checkpointer/`Store`'s own Postgres integrations (§5/§13, v0.7).**
  First: `PGVector.__post_init__` calls `create_vector_extension()`/
  `create_tables_if_not_exists()`/`create_collection()` automatically at construction,
  every time (idempotent) — there is no separate `.setup()` to call, the *opposite* of
  `PostgresSaver`/`PostgresStore`'s explicit-setup requirement. Second, a real driver
  mismatch: `PGVector` builds a plain SQLAlchemy engine from `connection`, and
  SQLAlchemy's bare `postgresql://` scheme defaults to the `psycopg2` DBAPI — confirmed
  by hand, `ModuleNotFoundError: No module named 'psycopg2'`, a package this project
  never depends on (only `psycopg` v3, added in v0.7, which the checkpointer/`Store`
  talk to directly and never go through SQLAlchemy at all). `postgresql+psycopg://` is
  SQLAlchemy's real scheme for psycopg v3 — confirmed by hand this reaches real
  connection code and fails with a genuine `psycopg.OperationalError` against an
  unreachable host, the same honest failure shape §5/§13 already established.
  `knowledge_base.py`'s `_normalize_pgvector_connection_string()` rewrites a bare
  `postgresql://`/`postgres://` prefix internally, so `connection_string:` accepts the
  exact same convention `--checkpoint-db`/`--store-db` already do, not a second,
  SQLAlchemy-specific one a config author would otherwise have to learn by hand.
  General lesson, same one v0.7 already drew from `PostgresSaver`/`PostgresStore`
  themselves differing from `SqliteSaver`: **two Postgres-backed integrations sharing
  a milestone are not guaranteed to share setup/connection conventions — check each
  one, don't assume from a sibling.**

  **Verified as far as this sandbox honestly allows** — same constraint §5/§13 (v0.7)
  already documented: no real Postgres server binary here, only `libpq`'s client
  tools. Real unit tests confirm correct dispatch (only `PGVector`'s own constructor
  swapped, same "swap only the real-network step" pattern this repo's other Postgres/
  OIDC/A2A tests use) and the connection-string normalization; a real, fully unmocked
  `build_vector_store()` call against a genuinely unreachable host reaches real
  connection code and fails with a clean `psycopg.OperationalError`. The shipped
  `ops-triage` example's own `rag-agent` stays on `in_memory` deliberately — switching
  it to `pgvector` would make a currently zero-infra-runnable example require a real
  reachable Postgres+pgvector instance this sandbox doesn't have; a real, commented
  `pgvector:` block sits alongside the live config instead, confirmed correct against
  the same code path, not run end-to-end for lack of a reachable server.

- **Long-term / cross-thread memory — built.** `framework/memory.py`: uses LangGraph's
  `Store` interface (`InMemoryStore` for local dev, `PostgresStore` for anything
  long-running) — separate from the checkpointer, because a checkpoint is scoped to one
  thread and this needs to survive across threads (user preferences, facts learned in a
  past session). Scoped to **explicit tool call only**, as planned — a `remember(fact:
  str)` / `recall(query: str)` tool pair the model calls deliberately, not automatic
  summarization or write-every-turn. Opt-in per agent (`memory: true`); a caller that
  didn't provide a `memory_store` (same "opted in, no backing resource" shape as
  `skill_registry=None`) gets no tools bound, silently, not an error.

  ⚠️ **Confirmed by hand, live, twice: a real local model (`qwen3.8`) needed an explicit
  system-prompt nudge to ever call `recall` at all.** Without one, asked a question in a
  brand-new conversation that depended on a fact remembered in a *different* one, it
  just answered "I don't have memory of past conversations" and never even tried the
  tool — the tool's own `description` field wasn't enough, the same class of finding as
  the supervisor needing an explicit system prompt naming valid workers (§2). Fixed by
  `_compile_single_graph` prepending a `SystemMessage` telling the model it has
  long-term memory and to call `recall` when a question might depend on it — after
  which the same live model correctly called `recall` and answered from a fact
  remembered in a completely separate `compile_agent_graph()`/`invoke()` call, twice,
  with two different facts.

  ⚠️ **`InMemoryStore` has no disk persistence at all — confirmed by hand, a real,
  load-bearing limitation, not a theoretical one.** Checked its real method list: no
  `dump`/`load`, unlike `knowledge_base.py`'s `InMemoryVectorStore`. So this only
  demonstrates real cross-*thread* memory within one long-running process (verified:
  two separate `compile_agent_graph()` + `invoke()` calls sharing one `Store` instance,
  no checkpointer involved at all) — it does **not** survive across two separate CLI
  `run` invocations, each of which builds a fresh, empty store (`cli.py`'s own
  docstring says so explicitly), unless `--store-db` points at a real Postgres
  database (v0.7, below).

  **`PostgresStore` closed (v0.7).** `--store-db` (new flag, both `run` and `serve`)
  accepts a `postgresql://`/`postgres://` URI — the real answer for cross-process
  memory this section itself deferred, the same "SQLite not Postgres/Redis" call §5's
  checkpointer already made, resolved the same way. Unlike the checkpointer, there's
  no SQLite option at all for the `Store` — LangGraph doesn't ship one, so the only two
  real choices are in-memory (default, unchanged) or Postgres; a non-Postgres,
  non-`None` value raises rather than silently falling back to in-memory, since the
  entire point of setting `--store-db` is durability. Same `.setup()`-must-be-called
  requirement as `PostgresSaver` (confirmed by hand, `PostgresStore.setup()`'s own
  docstring uses identical language) — `_store_context` calls it unconditionally.
  **Verified as far as this sandbox honestly allows** — see §5's identical note on why
  no real live Postgres round trip could run here (only `libpq`'s client tools are
  installed, not the `postgres` server binary): real unit tests on dispatch + `.setup()`
  invocation, plus a real unmocked connection attempt against an unreachable host
  confirmed to fail with a clean `psycopg.OperationalError`.

  ⚠️ **`BaseStore.search()`'s `query=` parameter is a silent no-op without an `index=`
  (embeddings) config on the `Store` — confirmed by hand.** `recall`'s query argument
  currently returns every remembered fact in the namespace, unranked, not a filtered
  subset (verified: a nonsense query returned everything anyway). Honest v0 limitation
  for a small number of personal facts, not a bug being papered over — semantic ranking
  would need the same `EmbeddingConfig`/`init_embeddings` machinery `knowledge_base.py`
  already has, wired into an `IndexConfig` on the `Store`; not done, since `memory:` has
  no embedding config field today (`memory: true` is still a plain bool, matching every
  design reference to it in this doc).

**Tool vs. MCP server vs. remote agent, for either capability:** the registry (§3)
treats all three identically at the binding level, so this is not an architecture
decision, just a per-integration choice. RAG is stateless from the caller's side (query
in, chunks out) — native tool, MCP server, or a remote agent (`type: a2a`) all work; MCP
or a remote agent is worth it once the knowledge base should be shared across other
agents, not just this one. v0.4 built it as a plain native tool, as planned. Long-term
memory is different: it only wires cleanly to LangGraph's own `Store` (and therefore to
the same persistence semantics as §5) if it's a **native tool** closing over that
`Store` instance directly — an MCP memory server or a remote memory *agent* both run
out-of-process and own their own persistence, so choosing either means deliberately
using an external memory service *instead of* LangGraph's `Store`, not alongside it. The
tradeoff for going remote specifically (over MCP-server-shaped): a remote **agent** can
add real reasoning on top of the raw store/retrieve call — deduping or curating facts
before writing, rewriting or re-ranking a query before retrieving — where a plain MCP
tool or Store call is a dumb passthrough. Default to native tools for both in v0; the
`ops-triage` example below is the case for going remote once there's more than one
consumer.

### 14. Dynamic model routing — **built** — pick a provider based on task criteria, not fixed config

Distinct from two things already built, worth stating plainly since it's easy to
conflate with either:

- **Not fallback (§4).** Fallback is *reactive to failure* — it only fires once the
  primary provider's call actually errors. This is *proactive* — picking a provider
  before any call happens, based on what the task looks like. They stay separate
  mechanisms even where they share data — see the reliability tracker below.
- **Not the `supervisor` topology (§2, v0.3).** Supervisor routes between **worker
  agents/nodes**, each with its own fixed model in its own config. This routes between
  **providers for one agent's own model call**. Routing-between-agents and routing-
  between-providers are orthogonal — landing them in the same milestone (below) is for
  scheduling convenience only, not because they're related; conflating them the way
  "family" and "group" got conflated elsewhere is exactly the mistake to avoid here.

**Granularity: per model-call, not per graph-compile.** `compile_agent_graph` runs
once; `call_model(state)` runs every time the agent node is visited. Routing has to
live inside `call_model`, not in the one-time setup before it, because only there does
the router have real conversation content (`state["messages"]`) to route on — at
compile time there's no task yet to evaluate criteria against. This means tool binding
also has to move from a one-time `bound_model = model.bind_tools(tools)` to happening
fresh inside `call_model` when a router is configured — `bind_tools` is cheap and pure,
so this is a performance non-issue, but it's a real structural change to how
`graph_compiler.py` builds the node closure.

**Four *declared* criteria, decided on discussion, each mapped to something
mechanically computable — no LLM classifier call needed for v0 — plus a fifth that's
*empirical, not declared* (below):**

| Criterion | How it's evaluated, without calling a model |
|---|---|
| Context window & input size | Estimate `state["messages"]`'s size (character count / 4 as a rough token proxy — not exact tokenization, which is provider-specific and out of scope) against each candidate's declared `context_window`. **Hard filter**: a candidate whose window can't fit the input is never chosen, not just deprioritized. |
| Specialist tool availability | If the agent has tools bound, a candidate must declare `supports_tools: true` to be eligible at all. **Hard filter**, not a preference — this is directly informed by this session's own finding that a bad tool-caller (`llama3.2:1b`) isn't "worse but usable," it's actively wrong. |
| Task complexity & capability | Each candidate declares `handles: [tags]`; score by how many tags match a lightweight keyword scan of the latest human message. **Soft rank** among whatever survives the hard filters above — this is the one criterion closest to "content-aware," and keyword-matching is the honest limit of what's inferable without an LLM call. |
| Speed & latency needs | Each candidate declares a `speed_tier` (`fast`/`medium`/`slow`) as a static property, not inferred per-message — latency preference isn't really something you read out of message text. **Tiebreaker** after capability-tag scoring: among equally-good matches, prefer the faster tier. |
| Reliability | **Not declared in config at all** — a rolling, runtime-observed track record per candidate. See the shared tracker below; it's a filter stage of its own, not a fifth static field. |

⚠️ **Reliability and "confidence" aren't the same kind of thing as the other four, and
"confidence" specifically doesn't reduce to something computable without cost.** The
first four are static properties someone declares in YAML. Reliability can only be
known by observing actual outcomes over time — it's a track record, not a fact. A
uniform, cross-provider "confidence" score doesn't exist to read: chat APIs don't
expose calibrated confidence consistently (Anthropic doesn't surface log-probs the way
OpenAI does, and log-probs are a poor correctness proxy even where available), and
models are notoriously bad at calibrated self-reported confidence even when asked
directly. Getting a real confidence signal means a self-assessment or grader call —
the same cost/latency tradeoff already excluded from v0 as the `custom_router` escape
hatch's job, not a built-in's. So this design folds "confidence" into reliability as
one empirically-tracked metric, rather than building a second, weaker mechanism next
to it.

**A shared `ReliabilityTracker`, owned by neither fallback nor the router.** Per-
candidate rolling outcome counts. **Store-backed persistence closed (v0.7)**: an
optional `store=` (the same `Store` `memory: true` already uses, a different
namespace) gives cross-restart/cross-replica persistence — the "natural fit for §13's
`Store` once it exists" this section named at v0.3. `store=None` (the default)
keeps the original in-memory-only-for-this-process behavior exactly as before.

⚠️→✅ **A real gap this pass found and closed, distinct from the Store work itself:
`cli.py`/`server.py` never actually constructed a `ReliabilityTracker` at all before
v0.7** — `compile_agent_graph` always accepted and threaded `reliability_tracker`
correctly, but neither real entry point ever passed one in; every test exercising it
did so via direct injection. So the feature was fully built and fully tested but
never actually *ran* outside a test, in either the CLI or `serve`. Fixed: `main()`'s
`run` branch and `server.py`'s `build_app()` now always construct one, backed by
whichever `Store` is already in play (`--store-db` if given, else the same throwaway
`InMemoryStore` `memory: true` would get) — cheap to construct even when unused (no
I/O until `record_success`/`record_failure`/`is_open` are actually called), so every
agent gets one uniformly, matching how `checkpointer`/`memory_store` are already
shared.

**This surfaced the tracker's real read/write asymmetry, confirmed as intentional, not
a bug**: only the *static* fallback path (`wrap_with_tracked_fallback`, used by
`model:`+`fallback_model:`) ever calls `record_success`/`record_failure` — the dynamic
`model_router` path only ever calls `is_open()`, never records anything itself. This
matches this section's own original framing exactly ("fed by fallback's error-
observation point, read by the router") — a deliberate cross-agent signal design: one
agent's static fallback observing a real failure should inform a *different* agent's
router decision, if they share one tracker. Before v0.7's wiring fix, this could never
actually happen in `serve`/`run`, since no shared tracker ever existed to carry the
signal between agents in the first place.

**Verified live, no mocking anywhere**: a real local model setup — one agent with a
genuinely nonexistent `ollama` model name as its primary (a real invocation, a real
failure) and a real `qwen3.8` fallback; a second, separately-compiled `model_router`
agent, its own independent `ReliabilityTracker` instance sharing only the same real
`Store` object, listing that exact failing `(provider, model)` pair as a candidate
tagged to match the test prompt. The router agent correctly skipped it and used
`qwen3.8` instead — a real routing decision changed by a real failure recorded by a
completely different agent, through real persisted state, not asserted from mocks.
Also unit/integration-tested (`tests/test_reliability.py`, extended
`tests/test_graph_compiler.py`): real `Store` round trips (`InMemoryStore`, not
mocked), rolling-window truncation surviving a reload from a wider-configured
tracker's own persisted history, and the no-`store` default behaving exactly as
before.

Two mechanically-detectable signals feed the tracker, deliberately excluding
anything that would need a grader call:

- **API/transport errors** — timeouts, auth failures, non-2xx responses.
- **Tool-call schema validation failures** — a tool call whose args don't match the
  tool's schema is a concrete, mechanically-detectable event, and it's the closest
  computable proxy to what `llama3.2:1b` actually did wrong (it *didn't* error — it
  produced a wrong-but-well-formed answer, which this can't catch; only a grader call
  could, and that's explicitly out of scope).
- **What it can't see, and shouldn't pretend to**: semantic correctness of a free-text
  answer — the actual `research-lookup`/`mcp-demo` failure mode this session ("uvg"
  instead of "uryyb") was well-formed and error-free. No mechanically-computable
  signal catches that; only a grader call or human feedback would, and both are
  out-of-band mechanisms, not something this tracker does.

Who touches it:
- **Fallback (§4) feeds it, unchanged.** The only place a success/failure outcome is
  actually *observed* today is inside `.with_fallbacks()`'s try/except boundary in
  `resolve_agent_model()` — that's already the natural recording point, so this adds
  an observation hook there without changing fallback's own behavior at all. Fallback
  still always tries primary first, every time; it just also reports what happened.
- **The router (§14) reads it**, as a filter stage: a candidate whose rolling error
  rate crosses a threshold is treated as temporarily ineligible (circuit-breaker
  style — "open"), with periodic re-probing ("half-open") to check recovery, rather
  than being permanently excluded or silently left in the rotation.

**Config shape, matching this project's own established pattern of "declarative
built-ins, code escape hatch"** (the same shape `graph:` already uses for topologies):

```yaml
model_router:
  strategy: criteria   # or: custom
  candidates:
    - provider: ollama
      model: qwen3.8
      context_window: 32000
      speed_tier: fast
      supports_tools: true
      handles: [simple, summarize, translate]
    - provider: google_genai
      model: gemini-2.0-flash
      context_window: 1000000
      speed_tier: fast
      supports_tools: true
      handles: [long-context, summarize]
    - provider: anthropic
      model: claude-sonnet-4-6
      context_window: 200000
      speed_tier: medium
      supports_tools: true
      handles: [complex, code, debug, refactor]
      default: true        # exactly one candidate must set this
```

Algorithm, in order — deterministic and declarative, no model call before the real one:
1. **Filter**: drop any candidate whose `context_window` can't fit the estimated input
   size, and (if the agent has tools) any candidate with `supports_tools: false`.
2. **Filter (reliability)**: drop any candidate the `ReliabilityTracker` currently
   considers "open" (error rate over threshold), unless *every* candidate is open, in
   which case fall through rather than leaving the agent with nothing — see the error
   case in step 5.
3. **Rank** survivors by `handles`-tag match count against the latest human message.
4. **Tiebreak** by `speed_tier` (fast > medium > slow).
5. If *no* candidate survives step 1 (input too large for everything, or no tool-capable
   candidate exists), raise a clear error naming which constraint failed — never
   silently pick something that will truncate or break, consistent with this project's
   "raise loudly, don't degrade quietly" pattern (§4's `NotImplementedError`s, §3's MCP
   binding errors). The `default: true` candidate is the tiebreak-of-last-resort *among
   filter survivors*, not an override of the hard filters.

- **`strategy: criteria`** (the only built-in for v0) — the four-criteria pipeline
  above. No classifier model, no extra latency, no new dependency — fully declarative,
  consistent with Decision 2's reasoning for why `single`/`supervisor`/`pipeline` stay
  conditional-edge-driven instead of code.
- **`strategy: custom`** + `custom_router: <dotted path to a function
  (list[BaseMessage]) -> ModelConfig>` — the escape hatch, mirroring §2's custom
  graph-builder reference exactly. This is where an LLM-based classifier router
  belongs (real semantic task classification, not keyword-tag matching) — deliberately
  **not** a v0 built-in, since it means a whole extra model call before the real one on
  every turn. Real value, real added cost/latency; buildable later without needing a
  built-in for it now.
- **Mutually exclusive with `model`/`fallback_model`.** One agent, one model-selection
  strategy — config validation should reject setting both `model_router` and `model` on
  the same agent, rather than defining a precedence rule between two overlapping
  mechanisms.

**Lives in a new `framework/model_router.py`, not folded into `model_provider.py`** —
"decide which model to use based on content" and "resolve one already-decided model"
are different concerns, the same reason `tool_registry.py` is separate from
`model_provider.py` rather than merged into it.

**Built as sketched, `ReliabilityTracker` included, verified three ways:** a real
`ReliabilityTracker` (`framework/reliability.py`) with a rolling per-candidate window,
fed from `resolve_agent_model()`'s fallback try/except (§4, unchanged behavior
otherwise) and read by `select_candidate()` as the circuit-breaker filter stage.
Verified: unit tests for the criteria pipeline (hard filters, tag ranking, speed
tiebreak, the "everyone's open" fallthrough), a real compiled-graph test proving two
separate `graph.invoke()` calls against the *same* compiled graph route to two
different fake models based on each prompt's content (not resolved once at compile
time), and a live CLI run against `examples/agents/model-router-demo/config.yaml`
with no `ANTHROPIC_API_KEY` set — a "summarize" prompt correctly answered from the
local `ollama`/`qwen3.8` candidate, and a "debug" prompt correctly routed to the
`anthropic` candidate and failed at exactly the expected point (the missing key),
proving the routing decision itself was real, not defaulting to whichever candidate
happened to work.

### 15. Resource authorization — identity propagation + a pluggable `Authorizer` — **built** (v0.6)

Prompted by a real system's shape (Apple-internal, referred to here only generically —
nothing in this section is specific to it beyond the interface it informed): a
service-per-resource authorization model where every call carries an end-user
identity, and a decision combines a **role check** (does this subject hold a role on
this resource satisfying the requested action, directly or via group membership) with
a separate **ownership/topology check** owned by a different system entirely. The
framework only needs to model the *shape* of that interaction, never the specifics —
same relationship as §4 to Anthropic/OpenAI/etc.

**Two things to build, not one — they were originally conflated as "add OPA support"
and aren't the same problem:**

1. **Identity has nowhere to live today, and `AgentState` (§5) is the wrong place for
   it — and it turns out to be two identity concepts, not one.** Confirmed by hand:
   `graph.invoke(input, config={"configurable": {...}})` delivers `configurable` to
   any node function accepting a `config: RunnableConfig` parameter, and —
   critically — `configurable` is **not** part of checkpointed state. That's exactly
   right for identity: "who is running this turn" is a property of the invocation, not
   conversation content, and it shouldn't get persisted into a checkpoint alongside
   `messages` or be replayable/resumable as if it were history. But a real integration
   guide for the system this section is informed by draws a hard line between two
   token types with different failure modes if confused: a **user token** (the actual
   end-user's credential, used for permission checks — "does *this person* have
   access") and a **service token** (the framework's own bot identity, derived from
   its own certificate, used for lifecycle/system operations done *as the service
   itself*, not on the end user's behalf). Conflating them is a named failure mode in
   that guide, not a hypothetical — so `configurable` needs both (plus `workspace`,
   introduced in point 2 below — `configurable` ends up carrying three keys, not two):
   `{"identity": ..., "service_identity": ..., "workspace": ...}`, read by whichever
   node needs which one. `authorize`-style checks (below) always use `identity`;
   anything a tool does that isn't gated on the end user's own permissions
   (registering a resource it just created, say) would use `service_identity`
   instead. None of these are a new `AgentState` field — all three live in
   `configurable`, for the same reason identity alone did.
2. **A pluggable `Authorizer` interface, called per-tool, not per-agent.** Only tools
   that declare an authorization requirement get checked; a generic tool like
   `web_fetch` has no "resource" concept and is never gated. This mirrors the real
   system's own client shape almost exactly — its `authorize()` call takes flat
   `resource_type` + `resource_id` + `action` parameters and builds the full
   `{subject, resource, action}` triple internally — so the framework-side interface
   is deliberately just as flat, **plus one parameter this design was missing until a
   closer look at the source: `workspace`.** Every real call is workspace-scoped —
   authorization is always evaluated *within* a workspace, and a role granted in one
   workspace implies nothing in another. `workspace` isn't tool-binding config (a
   `read_notebook` tool doesn't have one fixed workspace — the calling context does),
   so it's sourced from `configurable` alongside `identity`, not from YAML. The *role*
   check itself is binary (`allow: bool`, no third "needs approval" state — the real
   policy returns exactly that, no more: `allow` plus a debug `context` object,
   nothing tri-state; an earlier sketch of this section speculated a `needs_approval`
   outcome tying into §6's `interrupt()`, which the real system doesn't have at the
   policy layer, so this design doesn't invent one either). The *separate*
   ownership/topology check that combines with it is genuinely **four-state**, not
   binary and not the two-state `bool | None` an earlier pass here used — the real
   integration distinguishes an *expected* no-check (`SKIPPED`, for workspace-level
   operations like list/create that have no specific resource yet) from a *failed*
   check (`UNAVAILABLE`, the topology system is down but the role check still
   answered) from an actual found/not-found answer. Collapsing skipped and
   unavailable into one `None` value was throwing away real information:

```python
from enum import Enum

class ResourceVerification(str, Enum):
    VERIFIED = "verified"          # role check passed AND resource confirmed to
                                    # belong to this workspace
    NOT_VERIFIED = "not_verified"  # resource doesn't belong to this workspace —
                                    # 404-worthy, not 403-worthy
    SKIPPED = "skipped"            # workspace-level operation, no resource_id to
                                    # verify — expected, not a failure
    UNAVAILABLE = "unavailable"    # the topology/ownership system itself is down;
                                    # the role check still answered. Fail-open vs.
                                    # fail-closed here is a decision for whoever
                                    # configures the Authorizer, not a default this
                                    # framework should pick quietly.

class AuthorizationDecision(BaseModel):
    allow: bool                                # the role check — binary, no third state
    resource_verification: ResourceVerification
    reason: str | None = None

class Authorizer(Protocol):
    def check(
        self,
        identity: Identity,
        workspace: str,
        resource_type: str,
        resource_id: str | None,     # None for workspace-level checks — see below
        action: str,                 # owner | editor | executor | viewer — the real
                                      # role hierarchy; "readonly" is a deprecated
                                      # alias for "executor", not a fifth peer value
    ) -> AuthorizationDecision: ...

class Identity(BaseModel):
    subject: str                       # opaque to the framework — an OMA-style
                                        # adapter would pass this straight through
                                        # as its own `subject` field, unmodified
    claims: dict[str, Any] = {}        # anything else an Authorizer needs; the
                                        # framework never reads this itself
```

**Config shape** — authorization metadata lives on the tool binding, not the agent.
`resource_id_from` is optional: omitting it means a workspace-level check (no specific
resource yet — list, "can I create"), matching `resource_id=None` above and the real
integration's own `resource_id=""` convention for that case:

```yaml
authorizer: myproject.auth:oma_authorizer   # dotted ref, agent-level, optional
tools:
  - name: read_notebook
    authorization:
      resource_type: notebook
      action: viewer                 # owner|editor|executor|viewer
      resource_id_from: notebook_id  # which tool-call arg supplies the resource id
  - name: create_notebook
    authorization:
      resource_type: notebook
      action: editor                 # workspace-level check: no resource_id_from,
                                      # nothing exists yet to check ownership of —
                                      # the authorize node passes resource_id=None
                                      # and expects resource_verification=SKIPPED
  - name: web_fetch    # no `authorization:` block -> never checked
```

**Where the check happens, structurally:** a new `authorize` node inserted between
`agent` and `tools` — only when at least one bound tool declares `authorization:`, so
agents with no protected tools get the exact same graph shape as today. For each
pending tool call in the latest AI message: no `authorization:` config → pass through
unchanged; otherwise extract `resource_id` via `resource_id_from` (or pass `None` if
absent — a workspace-level check), call `Authorizer.check(identity, workspace,
resource_type, resource_id, action)`. `allow=False` is an unconditional deny — **don't
call the real tool at all**, synthesize a `ToolMessage` saying access was denied so the
agent can react (apologize, try something else) without the real tool ever executing.
`resource_verification=UNAVAILABLE` is *not* automatically a deny — the `authorize`
node reads the `Authorizer`'s own configured fail-open/fail-closed policy to decide,
rather than this framework silently picking one on the config author's behalf;
`SKIPPED` is not a failure at all and never gates anything on its own. This keeps the
role check a hard gate, not an advisory one, the same "raise/deny loudly, don't degrade
quietly" posture as everything else unbuilt-but-guarded in this codebase — while still
leaving room for the parts of this that are genuine, named-in-the-source policy
choices rather than correctness questions.

⚠️ **A third pattern this design doesn't address at all, named here so it isn't
mistaken for already-covered: filtering a result set by access, not gating one call.**
A real "list resources in a workspace" flow is: one workspace-level role check, then a
*paginated, filtered* query against the topology/ownership system for which resources
the caller can actually see, then a domain-data fetch scoped to just those IDs. That's
structurally different from "check once, then allow or deny one tool call" — it's
authorization-scoped *filtering of a collection*, not a binary gate on a single
resource. Forcing it through the `authorize` node above would be the wrong shape
entirely (there's no single `resource_id` to check before the tool runs — the whole
point is discovering which ids are visible). A `list_*`-style tool needs its own
integration path, likely calling something registry-shaped directly rather than going
through `Authorizer.check()` at all. Not designed here — deliberately left as a named
gap rather than bent to fit the single-resource shape above.

⚠️→✅ **Real cross-milestone dependency, same shape as §14's tie to §13's `Store` —
resolved.** Identity needed a wire format to reach a remote agent across a `type: a2a`
tool call (§3/§8, v0.5); it now does. `tool_registry.py`'s `_resolve_a2a_binding` reads
`identity`/`workspace` from the calling context's own `configurable` (confirmed by hand
that a plain function-based tool — not just a graph node — really does receive its own
invocation's `RunnableConfig` when its underlying function declares a `config:
RunnableConfig` parameter, through `ToolNode`'s threaded dispatch, inside a real
compiled graph) and forwards them as two real HTTP headers, `X-A2A-Identity` (JSON) and
`X-A2A-Workspace` — headers, not the JSON body, so a tool's own argument schema never
has to make room for them. `server.py`'s `/skills/{skill}` endpoint parses the same two
header names into `configurable`, available to whatever the invoked tool's own function
does with it — this bypasses the remote agent's graph entirely (same as it already did
before this pass; a2a_skills is a passthrough), so this is data *availability*, not
enforcement. If a calling context has no identity/workspace at all, no headers are sent
— same "opt-in, no backing data -> absent, not an error" shape used elsewhere in this
framework.

⚠️ **A real, live-caught bug this pass found and fixed: passing `config=None` to
`.ainvoke()` doesn't start a clean, isolated config.** LangChain's own contextvar-based
propagation (`var_child_runnable_config`) means `config=None` inherits whatever
*ambient* config happens to be active in the current context instead — confirmed by
hand with a minimal repro (set an ambient config via the contextvar, `config=None`
inherited it verbatim; `config={"configurable": {}}` didn't). Caught live: a real local
model (`qwen3.8`) calling a real `type: a2a` tool with no identity supplied raised
`PydanticSerializationError: Unable to serialize unknown type: <class 'function'>` —
the "remote" `/skills/{skill}` endpoint's own `config=None` had inherited the *calling*
agent's own live Pregel runtime object (genuinely containing live function/method
references) from the ambient contextvar, because the live-check harness ran both sides
in the same process/thread (no real second `serve` process — binding a real listening
socket is still denied in this sandbox, the same constraint the original A2A feature
hit). Fixed by always passing an explicit `{"configurable": configurable}`, never
`None`, in `call_skill`. A regression test reproduces the exact leakage shape (an
ambient config set via the same contextvar before the request) and is confirmed by hand
to fail without the fix.

**Also new: a safety net against a genuinely silent gap this pass would otherwise have
left.** `a2a_skills` bypasses the graph's `authorize` node entirely (it always has —
that's the "plain passthrough" §13 already documents), so exposing a tool that declares
`authorization:` via `a2a_skills` would silently skip the only enforcement point that
config named. `build_app()` now raises at startup if any name in `a2a_skills` also
appears in the agent's own `tool_authorizations` — same "misconfigured safety-relevant
field must not silently degrade" posture as `requires_approval`'s own compile-time
checkpointer validation.

**Verified live, no mocking of the model or the A2A/HTTP code path**: a real local
model (`qwen3.8`) making its own decision to call a real `type: a2a` tool, routed
through a `TestClient`-backed "remote" agent (`identity-echo-agent`, a new test
fixture whose one tool echoes back its own `configurable`) — non-A2A traffic (the
model's own real Ollama calls) passed through to the real network unmodified, only the
A2A endpoint's own host was intercepted. With `identity`/`workspace` supplied at invoke
time, the model reported back exactly what the remote received — the real values,
round-tripped through real HTTP headers. With none supplied, confirmed (after the fix)
an empty object, not a leak.

**Also unit/integration-tested** (`tests/test_tool_registry.py`, `tests/test_server.py`):
headers sent when identity/workspace are present and their exact values, no headers
sent when absent, the body still carrying only the tool's own declared args, the
ambient-config-leakage regression test, and the `build_app()` startup raise for an
authorization-gated skill exposed via `a2a_skills`.

**Resolved: how a native tool reference attaches an `authorization:` block.**
`ToolBinding.type` now defaults to `"native"` — a config author writes `{name:
read_notebook, authorization: {...}}` with no `type:` field at all, matching this
section's own config example exactly; a bare string in `tools:` still resolves
identically but has no room for `authorization:`, which is the whole reason this
binding shape exists. Rejected outright on `type: mcp` (a `ValueError` at config-load
time, not a silent no-op): one MCP binding resolves to every tool its server exposes,
so a single `authorization:` block can't say which one it gates — use `type: native`
or `type: a2a`, one binding per authorization-gated tool. A binding that sets a
connection field (`url`/`command`/`skill`/`transport`/`args`) while typed (by default)
as `native` also raises — catches the real mistake of forgetting `type: mcp`/`type:
a2a`, which would otherwise silently resolve as a native-tool lookup and fail later
with a confusing `KeyError` instead of a clear error up front.

**Where the check happens, structurally — built exactly as sketched.** The `authorize`
node (`framework/authorization.py`'s `build_authorize_node`) is inserted between
`agent` and `tools` only when at least one bound tool declares `authorization:` —
confirmed by hand: `add_conditional_edges`'s `path_map` parameter redirects
`tools_condition`'s unchanged `"tools"`/`"__end__"` return values to `"authorize"`/
`END` respectively (`END`'s own literal value **is** `"__end__"`, confirmed by hand,
so the map is exhaustive), so the prebuilt condition function needed no
reimplementation. A denied call is dropped from the `AIMessage`'s own `tool_calls`
(rewritten via `.model_copy()`, replacing the message in state through `add_messages`'s
id-based merge — confirmed by hand this replaces rather than duplicates) and a
synthesized `ToolMessage` explaining the denial takes its place; `ToolNode` itself
confirmed by hand to safely no-op on an `AIMessage` with zero `tool_calls` (the
"every gated call denied" case), so no second conditional edge is needed to skip it.

⚠️ **A real bug this design's own testing caught: a node function's second parameter
must be type-hinted `RunnableConfig`, not a plain `dict`, or LangGraph never delivers
`config` to it at all** — `TypeError: authorize_node() missing 1 required positional
argument: 'config'` on the very first real compiled-graph test, even though the
*first* confirmation-by-hand (a standalone node with the same shape) worked fine with
no type hint at all. The difference: that standalone check happened to still receive
`config` — LangGraph's own `RunnableCallable` inspects the annotation, and a bare
`dict` isn't recognized as the special `config` parameter the way `RunnableConfig`
is. Fixed by importing and annotating with the real type; recorded in `CLAUDE.md` so
it isn't rediscovered by hand again.

`Authorizer.check()`'s `identity` argument accepts either a real `Identity` instance
or a plain dict (coerced via `Identity.model_validate`) — `configurable["identity"]`
arrives as a plain dict from the CLI's own `--identity <subject>` flag (§7, new in
v0.6 — invoke-time data, so a flag, never YAML), and this keeps a caller that already
has a real `Identity` object free to pass it through directly too.

**Verified live, end to end, no mocking**: `examples/agents/authorization-demo/` (a
real local `qwen3.8`/Ollama model, a real `NotebookAuthorizer` at `examples/
authorization_demo/authorizer.py` — outside the hyphenated agent directory
deliberately, since `config.authorizer`'s dotted-ref is a real Python import and
`authorization-demo` isn't a valid module path segment) — four real runs through the
actual CLI: `bob` asking to delete notebook `nb-1` (owned by `alice`) is denied with an
honest explanation and the real `delete_notebook` tool function never runs (confirmed
by a call counter in the unit-test version of this same scenario, `tests/
test_graph_compiler.py`); `alice` deleting the same notebook succeeds, the real tool
runs; `bob` *reading* the same notebook succeeds (`action: viewer` is unrestricted in
this simple demo's `Authorizer`); and omitting `--identity`/`--workspace` entirely
raises the real `ValueError` above, live, through a real compiled graph — not just in
a unit test.

**Also unit/integration-tested** (`tests/test_authorization.py`, `tests/
test_graph_compiler.py`, `tests/test_config_schema.py`, `tests/test_tool_registry.py`):
the allow/deny composition rule (`decision_permits` — role-check `allow=False` is an
unconditional deny regardless of verification; `NOT_VERIFIED` always denies even if
`allow=True`; `SKIPPED` never gates anything; `UNAVAILABLE` defers to the `Authorizer`'s
own `fail_open_on_unavailable`, never a default this framework picks), dotted-ref
loading (success, no-colon, unknown-attribute), the `type: native` default and its two
validators, workspace-level checks (`resource_id_from` omitted -> `resource_id=None`),
an ungated tool passing through untouched alongside a gated one in the same message,
and the loud raise when `authorization:` is declared with no `authorizer:` configured.

**Identity propagation into `server.py`'s HTTP surface — closed (v0.7).**
`ChatRequest`/`StreamRequest` (§8) now carry optional `identity`/`workspace` fields,
built into `configurable` by `_invoke_config` the same way `cli.py`'s `run_agent`
already did (a plain subject string, no claims, at this layer) — a real HTTP client
hitting `serve` can drive the `authorize` node exactly like the CLI's
`--identity`/`--workspace` always could. Verified through a real compiled graph and a
real `/chat`/`/stream` HTTP request cycle (`TestClient`, not a live socket — this
sandbox still can't bind one): a gated tool call correctly receives whichever
identity/workspace the request body supplied, and omitting both while a gated tool is
called still raises the `authorize` node's own real error through the HTTP path, not
a silent pass-through — confirmed with `TestClient(app, raise_server_exceptions=
False)`, since the default `TestClient` re-raises a server-side exception into the
test process rather than returning the real HTTP 500 a genuine client would see
(a real gotcha this caught, documented in `CLAUDE.md`).

**Not built, deliberately, beyond what's named above:**
- **The "filtering a result set by access" pattern** named in this section's own
  original sketch — a `list_*`-style tool needs its own integration path, likely
  calling something registry-shaped directly rather than `Authorizer.check()`. Not
  designed, not built.

### 16. Curated tool access — **built**: three static, config-time allow/deny layers

Distinct from §15's `Authorizer` above — that's a *runtime*, per-call, identity-based
decision ("does this end user have this role on this resource"); this is a *static*,
compile-time decision about which tools an agent is even allowed to have bound at all,
independent of who's talking to it. Prompted directly by reading
`claude-agent-framework`'s real, hard-won pattern (`agent_factory.py`'s
`MUTATING_K8S_TOOLS`/`_with_k8s_mutation_denies`, `AgentConfig.allowed_tools`/
`disallowed_tools`, `input_guard.py`'s request-time lock) and asking what the
equivalent should look like in a config-driven framework rather than a code-driven one.

**Three layers, most-specific-wins, same "explicit allow beats deny" rule at every
layer** (`framework/tool_access.py`'s `apply_allow_deny` — one shared function, not
three separate implementations):

1. **Global** — a YAML policy file (`framework/tool_access.py`'s `McpPolicy`), loaded
   once via a new top-level CLI flag, `--mcp-policy-file`, and threaded through
   `ToolRegistry`/`build_tool_registry`/`load_and_compile_agent`/`compile_agent_graph`
   down to wherever an MCP binding actually resolves — including recursively into each
   `graph: supervisor` worker, which builds its *own* tool registry, so the policy has
   to be passed down explicitly rather than picked up implicitly the way a single
   graph's already-built registry carries it. **Deliberately not a hardcoded Python
   tuple the way `claude-agent-framework`'s `MUTATING_K8S_TOOLS` is** — this
   framework's whole positioning is config-driven, not code (§1). **Deliberately keyed
   on a binding's real connection identity — `command`+`args` for stdio, `url` for
   HTTP — not on the config author's locally-chosen `name:`.** This is a genuine
   improvement over the reference implementation, not just a style choice:
   `claude-agent-framework`'s policy is keyed on a chosen alias, which is *why* it has
   an alias-bypass problem at all (`K8S_TOOL_ALIASES`, two tool-agents fronting the
   same real MCP server under different names, each getting its own
   `mcp__<alias>__*` namespace — a deny on one doesn't cover the other, caught only by
   a dedicated test guarding the alias list by hand). Keying on the real target instead
   means two bindings pointing at the same server are *always* covered by the same
   rule, with nothing to keep in sync.
2. **Agent** (`AgentConfig.allowed_tools`/`disallowed_tools`) — a direct port of
   `claude-agent-framework`'s own field names and precedence rule. Applies across
   *every* resolved tool (native, MCP, knowledge base, guidebook, memory, load_skill),
   same scope `requires_approval` (§6) already uses — filtered inside
   `resolve_agent_tools()`, right before the approval-gate stage: a denied tool is
   unavailable outright, a materially different restriction from an allowed tool that
   needs per-call consent, so deny has to resolve first. Unlike `requires_approval`, an
   unmatched name here is a silent no-op, not a raise — a deny for a name that doesn't
   currently exist doesn't create a false sense of security the way a silently-
   unenforced approval gate would (see `apply_approval_gates`'s own docstring for that
   asymmetry).
3. **Binding ("skill" level)** (`ToolBinding.allowed_tools`/`disallowed_tools`) — the
   part of this design that needed a real decision rather than a direct port, since
   `claude-agent-framework`'s own "skill" narrows a tool-agent's *documentation*/prompt
   content, and this framework's MCP bindings have no equivalent per-tool skill-doc
   layer to narrow. Resolved to: a single `type: mcp` entry in `tools:` gets its own
   `allowed_tools`/`disallowed_tools`, narrower than the whole agent — the direct
   structural analogue of "restrict a tool-agent to a subset of its own capabilities,"
   just without a mediating skill-file layer. Combined with the global layer inside
   `_resolve_mcp_binding` itself, since only there does the code still know which
   specific binding produced a given tool list; agent-level filtering happens
   separately, later, in `resolve_agent_tools()`, across the whole combined tool set.

**Config shape:**
```yaml
tools:
  - type: mcp
    name: k8s
    command: python3
    args: [k8s_mcp_server.py]
    disallowed_tools: [delete_pod, delete_deployment]  # binding ("skill") level
allowed_tools: []       # agent level — empty means "no explicit override"
disallowed_tools: []    # agent level
```
```yaml
# mcp_policy.yaml — global, passed via --mcp-policy-file
policies:
  - match:
      command: python3
      args: [k8s_mcp_server.py]   # omit args to match this command with any args
    disallowed_tools: [delete_pod, delete_deployment, exec_pod]
  - match:
      url: "https://internal-k8s-mcp.example.com/mcp"
    disallowed_tools: [delete_pod, delete_deployment]
```

**Verified**: real unit tests against `framework/tool_access.py`'s filter and YAML
loading, plus real MCP round trips through a genuine two-tool stdio server (`tests/
fixtures/mcp_multi_tool_server.py`) proving binding-level deny, binding-level allow-
overrides-deny, global deny matched by real connection identity (not by the binding's
chosen name), a non-matching global rule leaving both tools intact, and binding-level
allow overriding a global deny — the full three-layer precedence chain, not just each
layer in isolation. Agent-level filtering verified through a real compiled graph via
`resolve_agent_tools()` directly, mirroring the existing `requires_approval` tests'
own shape.

⚠️→✅ **Live-verified end to end against a real MCP server and a real local model
(`qwen3.8`/Ollama, `examples/agents/curated-access-demo`) — and this is what found a
real bug the unit tests above didn't catch.** Structural checks (real `ListToolsRequest`
against the server, inspecting the actual resolved tool list) confirmed binding-level
`disallowed_tools: [delete_file]` drops the tool; a real prompt asking the model to
delete a file got "I don't have the ability to delete files" — not a refusal, an
honest report, because `delete_file` was never in its tool schema at all. The same
prompt against the same server with no curated access produced a real `CallToolRequest`
and a real deletion. A global `--mcp-policy-file` denying by connection identity alone
(no binding-level field set) blocked it the same way. But layering agent-level
`allowed_tools: [delete_file]` *on top of* that global deny did **not** re-enable it —
the model still reported no delete capability. Root cause: `_resolve_mcp_binding` only
ever checked `binding.allowed_tools` against the global+binding deny set it computed;
`resolve_agent_tools()`'s later agent-level filtering runs on whatever's left, and by
then the tool was already gone — there was nothing left for an agent-level allow to
override. Fixed by threading the agent's own `allowed_tools` down into resolution
itself (`ToolRegistry.resolve(..., agent_allowed_tools=config.allowed_tools)` ->
`_resolve_mcp_binding`'s `extra_allowed` parameter), so "explicit allow wins" is
evaluated against every deny source at once, not per-layer in isolation. Re-run live
after the fix: the same allowed_tools override produced a real `CallToolRequest` and a
real deletion, confirmed by a real model's response. A regression test
(`test_agent_level_allowed_tools_overrides_a_global_mcp_policy_deny`) reproduces this
exact scenario against the real MCP fixture and fails without the fix — confirmed by
hand by reverting it and watching the test fail before re-applying it.

**Not built, deliberately out of scope for this pass:** no `groupids`-style identity/
group-based agent gating (`claude-agent-framework`'s AC-group field) — this framework's
only access control at the *agent* level today is `serve`'s single shared secret via
`NoAuth`/`ApiKeyAuth` (§8), unrelated to which tools an agent has. No request-time
override lock analogous to `input_guard.py` — moot today since `ChatRequest`/
`StreamRequest` (§8) simply never expose a tool/permission field at all, so there's
nothing for a caller to override in the first place; if a future request field ever
lets a caller influence tool selection, this section is where that lock belongs.

### 17. Static chat UI — **built and live-verified** (v0.9)

No frontend exists anywhere in this repo today — every real interaction so far has
been the CLI (`langgraph-agent run`) or the HTTP API directly (`curl` against
`/agents/{name}/chat`/`stream`, used throughout `platform-agent-infra`'s live
verification). This section plans a minimal browser UI against the server's
existing routes — no new backend capability beyond one new unauthenticated route to
serve the page itself.

**Reference point, not a template to copy wholesale:** `claude-agent-framework`
(a sibling, unrelated repo) has a real, working static chat UI —
`static/index.html`, a single self-contained HTML/CSS/JS file with no build step,
served directly by its own FastAPI app, talking to a `/ws/chat` **WebSocket** route.
That proves the *shape* (one static file, no separate frontend deployment) but not
the *transport*: this framework already has a working, tested SSE streaming
endpoint (§8's `/agents/{name}/stream`), so building a second, redundant WebSocket
route to match `claude-agent-framework` exactly would be unnecessary duplication —
Decision 5 below.

**Where the file lives, and why — confirmed by hand, not assumed:**
`framework/static/index.html`, *inside* the `framework/` package, not a repo-root
`static/` sibling directory (`claude-agent-framework`'s own convention). Checked
directly rather than assumed: `pyproject.toml`'s `[tool.hatch.build.targets.wheel]`
only lists `packages = ["framework"]` (Decision 1) — a sibling top-level `static/`
would never make it into the built wheel at all, and the Docker image's `ENTRYPOINT`
runs the *installed* package from site-packages, not the repo checkout, so it would
silently 404 in exactly the deployment this framework actually ships to. Verified
directly: built a real wheel with a test file at `framework/static/index.html` and
confirmed via `zipfile` that hatchling's default `packages` mode bundles non-`.py`
files inside the package directory automatically — no extra `pyproject.toml`
config, no separate `Dockerfile` `COPY` step needed (`pip install .` already picks
it up). `_STATIC_DIR = Path(__file__).resolve().parent / "static"` inside
`server.py` resolves correctly whether running from an editable dev checkout or the
real installed wheel — same robustness property `_STATIC_DIR` needs in
`claude-agent-framework`, confirmed here rather than copied on faith.

**New route: `GET /`, deliberately outside `_require_auth`.** The HTML page itself
carries no secrets — only the API calls the page's own JS makes need
authentication, the same split `claude-agent-framework` already uses (its page
loads freely; its WebSocket takes a token). Returns the static file's contents as
`text/html`.

**Transport: the existing `/stream` SSE endpoint, not a new WebSocket route, and
not the plain `/chat` endpoint either.** `/chat` would be simpler (one request, one
response, no client-side parsing) but gives up real per-token streaming, which
`/stream` already does correctly (§8). The real complication, resolved here rather
than left for implementation to discover: **the browser's native `EventSource` API
cannot send a POST body at all**, and `/stream` is a `POST` carrying a JSON
`StreamRequest` — so the page cannot use `new EventSource(url)` the way a GET-only
SSE endpoint would allow. The plan is a small hand-written SSE parser over
`fetch()`'s own `response.body` `ReadableStream` (`event: <name>\ndata:
<payload>\n\n` blocks, exactly what `sse-starlette`'s `EventSourceResponse` already
emits) — more client code than a bare `EventSource`, but the only way to reach a
POST endpoint with a streaming response from a browser without adding a second
server-side transport.

**`thread_id`: minted client-side, not learned from the server.** `/stream`'s SSE
events (`token`/`step`/`done`) never carry a `thread_id` back — unlike `/chat`'s
`ChatResponse.thread_id`, which exists specifically because a caller that didn't
supply one has no other way to learn what `_resolve_thread_id` picked (§8's own
`ChatResponse` docstring). Rather than adding a `thread_id` field to every SSE event
(a real backend change, and unnecessary complexity for what a browser can already
do), the page generates its own UUID via `crypto.randomUUID()` the moment a
conversation starts and sends it explicitly on every `/stream` call from then on —
the checkpointer only needs a stable opaque string, it was never required to be
server-minted, and `_resolve_thread_id`'s fallback path exists for exactly the
callers (`curl`, this UI otherwise) that don't supply one.

**Deliberately out of scope for the first version — approval-gate resume
(§6).** `/chat`'s `ChatRequest.resume` field has no `/stream` equivalent, and
whether a paused-graph interrupt even surfaces through `.astream()`'s token/step
chunk stream the way it does through `.ainvoke()`'s final result dict is genuinely
unverified — confirming that would mean either a real change to `/stream` or a
second, `/chat`-based code path in the page just for this one case. Rather than
build a partial or silently-broken resume flow, v1 explicitly does not support it:
an agent that hits `requires_approval` (§6) mid-stream will simply stop producing
tokens with no interrupt UI. This is a named, deliberate gap — not a bug to
discover later — revisit only if a real deployment needs an approval-gated tool
reachable from this page specifically.

**Auth: one token input, sent as a plain `Authorization: Bearer` header** — no new
server code, since every `AuthStrategy` (§8: `NoAuth`/`ApiKeyAuth`/`OidcAuth`)
already just checks that header. Left blank, requests carry no header at all
(correct for the `NoAuth` default). Stored in `localStorage` so a real deployment's
user doesn't have to re-paste a long-lived token on every page reload — the page
carries no secret of its own, only whatever the user chooses to type into it.

**Multi-agent aware**: fetches `/agents` on load and offers every agent `build_app`
compiled as a dropdown — this framework already serves multiple agents from one
process (§8), so a single-agent-only page would be a real regression from what the
API already supports.

**Explicitly not built in v1**: markdown rendering of assistant responses (plain
text is enough to prove the transport works), a "steps" (`mode=steps`) view toggle
(tokens-only for v1; `/stream`'s `mode` field already supports this if it's ever
wanted), and any persistence of conversation history across a page reload beyond
the auth token itself.

## Engineering conventions

- **Pin exact versions for `langgraph` and `langchain-core`** (`==`, not `>=`) rather
  than floating on a range. The project already had to make an API-shape decision
  (Decision 2) *because* of LangGraph API churn — floating dependency versions would
  make that kind of breakage silent instead of a deliberate, reviewed bump.

## Suggested milestones

| Phase | Deliverable |
|---|---|
| v0.1 ✅ | Config schema + single-agent ReAct graph + CLI `run`, one model provider (Anthropic, since that's the known-good baseline), config/graph-compiler unit tests (§11) using a fake chat model — done, including `research-lookup` running end to end |
| v0.2 ✅ | Multi-provider model layer, tool registry (MCP + native tools), fallback models — all seven providers (§4), real `.with_fallbacks()` chaining, and MCP over stdio + streamable-http + SSE (§3) done, **including a live HTTP round trip** (a real server started outside this sandbox, then a real tool discovery + invocation through `ToolRegistry` and a full compiled graph) — v0.2's last loose end is closed. |
| v0.3 ✅ | ~~Supervisor/subgraph composition (multi-agent)~~ ✅ (§2 — verified live: a real two-worker supervisor, real local models, no mocking, correctly routes a math question to one worker and a geography question to the other, both producing correct final answers), ~~checkpointer persistence~~ ✅ (§5, SQLite), ~~dynamic model routing~~ ✅ (§14, `framework/model_router.py` + `ReliabilityTracker` — verified live: the same real config routes a "debug" prompt to Anthropic and a "summarize" prompt to a local ollama model, with no ANTHROPIC_API_KEY set, failing only on the candidate that genuinely needed it) |
| v0.4 ✅ | Corpus: ~~guidebooks + retriever-node fallback~~ ✅ (`framework/guidebook.py` — self-indexing reader + fallback retriever tool pair, interim always-on shape ahead of the lazy skill tier), ~~`SkillRegistry`/`load_skill` lazy tool~~ ✅ (`framework/skill_registry.py` — verified live against a real local model, which genuinely called `load_skill` and followed the loaded skill's structure), ~~inlined skill tiers~~ ✅ (`framework/inlined_skills.py` — agent-local + repo-root-common, verified live against `research-lookup`'s `citation_style` skill, dormant since v0.1, and precedence-tested against the lazy tier through a real compiled graph; `tools/<tool>/` per-tool tier deliberately not built — no shared named-tool-directory concept exists to hang it off); Memory & RAG (§13): ~~`knowledge_bases:` retriever tool~~ ✅ (`in_memory` backend, real disk persistence, verified through both direct tool invocation and a full compiled graph with `ToolNode` dispatch), ~~opt-in long-term memory via LangGraph `Store`~~ ✅ (`framework/memory.py` — verified live, twice, against a real local model recalling a fact across two independent `compile_agent_graph()` calls sharing one `Store`, no checkpointer involved) |
| v0.5 ✅ | ~~`serve` + streaming API~~ ✅ (`framework/server.py` — chat + `tokens`/`steps` streaming, pluggable auth, every agent compiled once at startup sharing one `Store`/checkpointer; verified live against a real running `uvicorn` process — chat, real token streaming, and two independent requests round-tripping a remembered fact with no thread shared, after finding and fixing a real bug: missing `thread_id` + an always-attached checkpointer raised on every request until `_invoke_config` was fixed to always supply one), ~~human-in-the-loop approval gates~~ ✅ (`framework/approval.py` — `requires_approval: [...]` wraps a named tool with `interrupt()`; verified live twice against a real local model, both approved and denied, plus a real HTTP pause/resume round trip that also surfaced and fixed a real gap — `ChatResponse` didn't echo back the `thread_id` a caller needs to resume with), ~~A2A client~~ ✅ (`type: a2a` tool binding, `tool_registry.py` — real schema discovery + a real synchronous `httpx` call; found and fixed a real bug along the way where a bare-`**kwargs` tool schema silently dropped every argument) + ~~server-side skill exposure~~ ✅ (`a2a_skills: [...]`, `server.py` — a real HTTP round trip verified both with `TestClient` and, sketched via a new `docker-compose.yml`, two real `serve` processes), ~~`ops-triage` complex example~~ ✅ (Decision 4 — `examples/ops-triage/`, three agents across two `serve` processes; found and fixed one more real bug, `guidebooks[].path` never getting the same relative-path resolution `workers[].config` already had; verified via the real committed configs and, live, two real `serve` processes plus a real `claude-sonnet-4-6` triage session exercising every tool, the guidebook, both skills, and cross-thread memory together — the model caught a real, documented limitation of `find_root_cause_tool`'s own output instead of trusting it blindly) |
| v0.6 ✅ | ~~Auth plugin interface~~ ✅ (§8 — `OidcAuth`, real JWT/JWKS verification via `PyJWT`, live-verified with real cryptography per §8's own notes), ~~LangSmith/OTel observability~~ ✅ (§9 — real OTel spans as the fallback when LangSmith tracing isn't configured, live-verified via a real console exporter against a real local model and a real MCP tool), docs + example agents; ~~resource authorization~~ ✅ (§15 — identity-in-config + pluggable `Authorizer` + `authorize` node, live-verified against a real local model and a real `Authorizer` through the actual CLI; A2A-identity-propagation remains a named, deliberately open sub-piece) |
| v0.7 ✅ | **Theme: production persistence + closing this cycle's own named follow-ups.** ~~Postgres-backed checkpointer~~ ✅ (§5) and ~~`Store`~~ ✅ (§13): SQLite/`InMemoryStore` persist across CLI invocations on one machine, not across multiple running `serve` instances sharing state, which is exactly what a real multi-process deployment needs — both sections named this gap explicitly when they shipped; closed via `--checkpoint-db`/`--store-db` accepting a `postgresql://` URI, backend inferred from the string's own scheme. ~~Identity into `server.py`'s HTTP surface~~ ✅ (§8/§15): `ChatRequest`/`StreamRequest` gained `identity`/`workspace` fields — the smaller follow-up §15 itself named the moment the CLI-only `--identity`/`--workspace` path shipped, now closed the same way A2A propagation closed the other named identity gap. ~~`ReliabilityTracker` migrated onto `Store`~~ ✅ (§14): in-memory-only before this, explicitly flagged as "a natural fit for `Store` once it exists" — it now does; also found and fixed a bigger gap along the way — `cli.py`/`server.py` never actually constructed one at all before v0.7, so the feature had never run outside a test. ~~The `ops-triage` guidebook fallback gap~~ ✅ (§10/Decision 4): its below-threshold retriever was a local `KnowledgeBaseConfig`, not the remote `knowledge_base` A2A skill the original sketch called for and its own comment claimed — closed via `GuidebookConfig`'s new `remote_retriever:` field, and the real, committed `ops-triage` config now uses it. Deliberately excludes several other named-open items with no forcing function yet: `pipeline` topology (§2), `run -i`/standalone `serve <agent> --port N` (§3/§7), the corpus plugins tier (§10), `strategy: custom` model routing (§14), §15's "filter a result set by access" pattern, and §12 secrets (still gated on real multi-tenant hosting, which persistence alone doesn't constitute) — each stays a named, deliberately-deferred gap, not a forgotten one. |
| v0.8 ✅ | **Theme: a real `pgvector` backend + standalone single-agent `serve`.** ~~`pgvector` for `knowledge_base.py`~~ ✅ (§13): `build_vector_store()` had raised `NotImplementedError` for it since v0.4 ("same forward-declare-then-raise pattern as `type: a2a` ... until a later milestone actually wires one up") — closed via `langchain_postgres.PGVector`, reusing v0.7's own Postgres/`psycopg` plumbing, plus a new `connection_string` field (normalized to the exact same `postgresql://` convention `--checkpoint-db`/`--store-db` already use, not a second SQLAlchemy-specific one). Found and fixed two real, hand-caught findings along the way (documented in §13/`CLAUDE.md`): `PGVector` self-manages its own setup at construction, the *opposite* of `PostgresSaver`/`PostgresStore`'s explicit-`.setup()` requirement; and a real driver mismatch (SQLAlchemy's bare `postgresql://` wants `psycopg2`, not a dependency here). The `ops-triage` sketch-vs-build gap stays deliberately open — the shipped `rag-agent` example keeps `in_memory` (a real, reachable Postgres+pgvector instance doesn't exist in this sandbox, and switching would break the example's zero-infra-runnable property), with a real, commented `pgvector:` block alongside it instead. Standalone `serve <agent> --port N` (§3/§7/§8): named as open since v0.5, and not just idle — A2A's own URL convention (`binding.url` = a specific remote agent's base path under a multi-agent `--agents-dir` process) is *predicated* on standalone serving not existing yet ("multi-agent hosting is all `serve` builds today ... so this is the URL shape that's actually reachable" — §3). ~~Building it is also a real design question to resolve during implementation, not before: does a standalone-served agent keep the same `/agents/<name>/...` URL shape for wire compatibility with existing A2A configs, or drop the `<name>` segment now that there's only ever one agent to address?~~ ✅ Resolved: kept the same shape — confirmed no new routes or server code path were needed at all, only `build_app(only=<name>)` restricting which agent(s) get compiled/mounted (server.py's own docstring had already predicted this outcome since v0.5). `serve`'s new optional positional `agent` argument threads straight through; an unknown name raises `FileNotFoundError` at startup (caught, clean `SystemExit(1)`), not a silent zero-agent server. Live-verified against a real example agent (`local-echo`) and a real local Ollama model (`llama3.2:1b`) through a real compiled graph: standalone-served at `/agents/local-echo/chat`, a sibling agent (`research-lookup`) correctly not compiled/served (404), same URL shape a multi-agent-hosted A2A config would already expect. Deliberately excludes, still with no forcing function: `pipeline` topology (§2), `run -i` interactive mode (§7), the corpus plugins tier (§10), `strategy: custom` model routing (§14), §15's "filter a result set by access" pattern, §12 secrets, and `chroma`/`faiss`/`milvus` (only `pgvector` had a named sketch-vs-build discrepancy motivating it; the other three stay forward-declared). Found and fixed one more real bug while scoping a sibling consumer's own two-level nested-supervisor design (§2): `_compile_supervisor_graph`'s recursive `load_and_compile_agent` call never threaded `checkpointer`/`reliability_tracker` down to nested workers — harmless for a plain worker, but a real compile-time failure (`resolve_agent_tools` raises "needs a checkpointer to resume from") for any worker using `requires_approval` (§6) anywhere inside a supervisor's worker tree, one level deep or two. Confirmed by hand with a real `InMemorySaver`, a real two-level nested supervisor, and a real interrupt()/resume round trip before and after the fix — closed by threading both params through, live-verified again after. |
| v0.9 ✅ | **Theme: a minimal static chat UI (§17).** Built: `framework/static/index.html` (single file, no build step) + one new unauthenticated `GET /` route in `server.py`. Reuses the existing SSE `/stream` endpoint rather than adding a WebSocket route (Decision 5). Live-verified in a real browser against a real oMLX-backed model (`local-echo`, `examples/agents/local-echo`) — real per-token streaming, multi-turn conversation via a client-minted `thread_id`, agent-list dropdown, all working. Found and fixed one real bug along the way, live: the browser-side SSE parser searched for `"\n\n"` as the block separator, but `sse_starlette.EventSourceResponse`'s actual `DEFAULT_SEPARATOR` is `"\r\n"` (confirmed by reading `sse_starlette/sse.py` directly) — `"\r\n\r\n"` never contains the literal substring `"\n\n"`, so the parser silently never found a single block boundary; nothing crashed, no console error, the request just completed with the button re-enabling and zero visible tokens, since everything was buffered until the connection closed and the loop exited having parsed nothing. Chrome DevTools' own dedicated EventStream inspector (which parses the wire format itself, independent of page JS) showing the real events arriving correctly, while the page showed nothing, was the key diagnostic that isolated this to client-side parsing rather than the server or the model. Fixed by normalizing `\r\n` → `\n` immediately after decoding each chunk. Deliberately excludes approval-gate resume (no `/stream` equivalent to `/chat`'s `resume` field exists yet, and whether an interrupt even surfaces through the token/step chunk stream is unverified) — named as a real, deliberate gap, not silently missing. |
| v0.10 | **Theme: `graph_skill` — expose a whole agent's own compiled graph as one A2A skill, not just its individual tools (§3).** Planned, not yet built — surfaced by a real need: a router agent that decides per-turn whether to hand a question to `langgraph-agent-libby` or `langgraph-agent-opie` (separate repos, separate `serve` processes, deliberately not merged into one `--agents-dir`), the same way today's supervisor topology (§2) picks a worker, but across a process boundary A2A's *tool*-level exposure can't cross. No forcing function yet — no router agent has actually been built to need this. |

## Decisions

1. **Packaging: one repo, `framework/` is the importable package.** No split into a
   separate examples repo yet — `examples/agents/*` lives alongside `framework/` in
   this repo but is excluded from the built wheel (`pyproject.toml` `packages`/
   `include`). Revisit only once external users exist to benefit from a split.
2. **Graph routing: conditional edges for every built-in topology.** `Command`-based
   `goto` routing stays out of the declarative path entirely — it's an escape hatch
   inside custom graph-builder functions only. Reasoning: a `Command` return value
   embeds the routing decision in node code, which can't be expressed in YAML;
   conditional edges keep the routing function separate from the node, so the built-in
   topologies (`single`, `supervisor`, `pipeline`) can be generated wholesale from
   config — which is the actual point of not writing orchestration code.
3. **First example agent: a minimal research/lookup agent, not an SRE agent.** One
   model provider, one bound tool (web search), one lazy skill (a "how to cite
   sources" note) — enough to exercise the model layer, tool registry, and skill
   loader in a single config with no domain framing that could leak SRE assumptions
   back into the core. See `examples/agents/research-lookup/` sketch below.
4. **Second example agent: a `businessconnect`-shaped complex example, deliberately
   with a multi-agent twist the original doesn't have.** Investigated the two most
   complex agents in `claude-agent-framework` (`businessconnect`, `data-places`) as a
   reference point — neither uses sub-agent orchestration at all; both get complexity
   from a wide flat tool set (13–14 MCP tools), a layered skill stack, a structured
   guidebook with a RAG fallback, and hook-based approval gates on a single agent. The
   `ops-triage` example below reproduces that same wide-single-agent shape, but with
   memory and RAG deliberately pulled out as two **remote** agents (`memory-agent`,
   `rag-agent`) reached via the `type: a2a` binding (§3/§8) instead of local tools —
   both to exercise the A2A client/server pair end-to-end, and because a fleet of
   domain agents sharing one memory/RAG service is a real reason to go remote (§13).
5. **The static chat UI (§17) reuses the existing SSE `/stream` endpoint; it does
   not add a WebSocket route to match `claude-agent-framework`'s own chat UI.**
   That sibling repo's `/ws/chat` is real and works, but this framework already has
   a working, tested streaming transport (§8) — adding a second one to imitate a
   different repo's implementation choice would be duplication with no capability
   gain, just a different wire format for the same real-time-token requirement.
6. **`type: a2a`/`a2a_skills:` (§3) borrows the name and general idea from Google's
   real Agent2Agent protocol; it deliberately does not implement that protocol, and
   staying that way is a decision, not an oversight.** The real spec is JSON-RPC 2.0
   over HTTP, discovery via a published Agent Card (`/.well-known/agent.json`-style),
   a stateful `Task` lifecycle addressed by `taskId`/`contextId`, and structured
   `Message`/`Part`/`Artifact` envelopes. This framework's version is plain REST (a
   schema `GET`, a body-in/body-out `POST`) with no task concept at all — every
   caller and callee today is a sibling repo under this project's own control
   (`langgraph-agent-libby`/`langgraph-agent-opie`, and eventually a router agent),
   never an agent built by a different team or vendor. Real protocol conformance
   only pays for itself the moment that stops being true — interoperating with an
   agent this framework didn't build — and building it now, speculatively, would
   mean absorbing a still-evolving external spec's churn for a capability nothing
   here needs yet. `graph_skill` (v0.10, §3) doesn't require resolving this either:
   exposing a whole compiled graph as one callable skill is a question of *what*
   gets exposed, orthogonal to *which wire protocol* carries the call — it can be
   built on the current custom REST scheme exactly as it could on real A2A. Revisit
   only when a genuine external-interop need actually shows up, not before.

### Repo layout (reflects decision 1)

```
langgraph-agent-framework/
  framework/              # the importable package
    cli.py
    config_schema.py
    graph_compiler.py
    model_provider.py
    tool_registry.py
    skill_registry.py
    server.py
  skills/                 # common-tier skills (see §10)
  examples/
    agents/
      research-lookup/
        config.yaml
        skills/
      memory-agent/
        config.yaml
      rag-agent/
        config.yaml
      ops-triage/
        config.yaml
        guidebooks/
  templates/              # scaffolding, not loaded at runtime
  docs/                   # dev docs, not loaded at runtime
  pyproject.toml          # packages = ["framework"]; examples/ excluded from wheel
```

### Example: `examples/agents/research-lookup/config.yaml` — **built, v0.1 complete**

```yaml
name: research-lookup
model:
  provider: anthropic
  model: claude-sonnet-4-6
fallback_model:
  provider: ollama    # a real, key-free fallback — falls through to a local
  model: qwen3.8      # model if Anthropic is unreachable or unauthenticated.
                       # Not llama3.2:1b (tried first): reliable at tool calls
                       # and at relaying results correctly — see below.
graph: single          # built-in ReAct topology, conditional-edge router
tools:
  - web_fetch           # fetches a URL and returns stripped/truncated text —
                         # renamed from the originally-sketched web_search, since
                         # a fetch tool needs no search-API key to be self-contained
skills:
  agent:
    - citation_style    # examples/agents/research-lookup/skills/citation_style.md
```

Built exactly as sketched, with changes made while wiring it for real:

- **`fallback_model` was dropped, then added back once real.** §4's fix (resolving the
  silent no-op) meant `resolve_agent_model()` raised `NotImplementedError` if it was
  set, so it couldn't ship in a v0.1 config meant to actually run. Once v0.2 wired real
  `.with_fallbacks()` chaining, it went back in — using a local `ollama` model rather
  than a second paid provider, since a fallback that costs nothing to actually exercise
  is worth more here than a second cloud provider would be.
- **Tool loading needed a real fix, not just a registration call.** Agent directory
  names aren't required to be valid Python identifiers — `research-lookup` isn't —
  so `--tools-module`'s dotted `importlib.import_module` path can't reach it. §7's
  CLI now loads a colocated `<agent-dir>/tools.py` by file path
  (`importlib.util.spec_from_file_location`) as the default, with `--tools-module`
  kept as an explicit override for anyone shipping tools as a real installed
  package instead.

Verified three ways: unit tests for `web_fetch`'s HTML-stripping/truncation/error
handling, an integration test running the real config + real `tools.py` through
`run_agent()` with only `httpx.get` and the model faked (§11 — no real provider API,
no real network), and a real CLI subprocess run that fails at exactly the expected
point (a missing `ANTHROPIC_API_KEY` at the real Anthropic call), not a bug in the
framework code.

**The `fallback_model` addition got a fourth, dual-real-provider verification** —
`resolve_agent_model()` called directly with no `ANTHROPIC_API_KEY` set: the primary
call genuinely failed, `.with_fallbacks()` caught it, and the local fallback answered
for real ("2 + 2 equals 4."). This is the strongest verification in the repo so far —
two real providers, no mocks, no fakes, the actual `.with_fallbacks()` mechanics.

⚠️→✅ **Running the same fallback through the CLI with `web_fetch` in play first
surfaced a real, separate finding, not a framework bug, then got fixed by picking a
better model — worth recording both halves.** The fallback originally used
`llama3.2:1b` (1B params): it called `web_fetch` persistently — even for "what is
2+2, don't use tools" — sometimes with a malformed URL (`httpx.UnsupportedProtocol`)
or a URL blocked by this machine's egress proxy (`httpx.ProxyError: 403`); and on the
`mcp-demo` ROT13 test (below) it called the tool correctly but then garbled its own
final answer relaying a correct result. Swapping the fallback to `qwen3.8` (16GB,
pulled and verified live) fixed both: correct tool-call args, no spurious tool calls
when told not to use one, and correct relay of the tool's result. A 1B local model is
simply an unreliable tool-caller; this isn't a framework limitation, it's a model-
capability tradeoff worth knowing about before picking a "free/local" fallback for an
agent that has tools — and worth re-checking whenever a better small model becomes
available, since the fix here was model-swap, not code.

### Example: `examples/agents/local-echo/config.yaml` — **built, proves local-model support**

```yaml
name: local-echo
model:
  provider: ollama
  model: llama3.2:1b
graph: single
```

Added `ollama` to `model_provider.py`'s `_SUPPORTED_PROVIDERS` ahead of the rest of
v0.2's multi-provider work, since `Provider` already included it (§1) and
`init_chat_model` already dispatches to `ChatOllama` the same clean way it dispatches
to every other provider — there was no reason to wait. `langchain-ollama` added as a
core `dependencies` entry (not an `examples` extra like `httpx` — it's a real provider
this package supports, not something only example code uses), pinned via the same
resolve-then-pin discipline (`==1.1.0`, confirmed against live PyPI, not guessed).

No tools needed — the point is proving the model-provider path, not exercising §3
again. Verified three ways: a faked-model integration test (§11 — this pytest suite
still never depends on a real provider or a locally-running server, Ollama included);
a real, unfaked CLI run against the actual Ollama server running on this machine
(`localhost:11434`, confirmed serving via a plain `curl`) before the model was pulled —
reached the real server and failed with a clean `ollama._types.ResponseError: model
'llama3.2:1b' not found (status code: 404)`, the correct failure point for a resource
nobody's provisioned yet, same shape as `research-lookup`'s missing-`ANTHROPIC_API_KEY`
failure; and, after `ollama pull llama3.2:1b`, a fully live run producing a real
generated reply — the path has no remaining gap between config and actual inference.

### Example: `examples/agents/mcp-demo/config.yaml` — **built, proves MCP tool support**

```yaml
name: mcp-demo
model:
  provider: anthropic
  model: claude-sonnet-4-6
fallback_model:
  provider: ollama
  model: qwen3.8   # reliable tool-caller — replaced llama3.2:1b, see below
graph: single
tools:
  - type: mcp
    name: text-tools
    command: python3
    args:
      - examples/agents/mcp-demo/mcp_server.py
```

`mcp_server.py` is a real, minimal MCP server (`mcp.server.fastmcp.FastMCP`, stdio
transport, one `rot13` tool) — self-contained, no external service, so this example
needs nothing provisioned beyond what's already in the repo. Deliberately not the same
file as `tests/fixtures/mcp_echo_server.py`: an example shouldn't depend on a test
fixture even a trivial one.

Verified live end to end, no `ANTHROPIC_API_KEY` set: the CLI run fell through to the
`ollama` fallback (§4), which called the real MCP tool (a genuine subprocess spawn,
real MCP protocol) and got the correct result back, and correctly relayed it: *"The
ROT13 of 'hello' is **uryyb**."* — confirmed independently by invoking the tool
directly (`ToolRegistry().resolve([binding])[0].invoke(...)` → `"uryyb"`, the correct
ROT13 of `"hello"`).

This example's fallback was originally `llama3.2:1b`, which exposed the exact
unreliability documented under `research-lookup`: it called the tool correctly but then
garbled its own final sentence ("uvg" instead of relaying "uryyb"). The framework's
part of the chain (config → fallback → MCP subprocess → tool result) was provably
correct throughout even then — only the small model's summary of a correct result was
wrong. Swapping the fallback to `qwen3.8` fixed the relay too; both examples now use it.


Also confirmed as a second local-model path, requiring no code changes: `ModelConfig.
kwargs` already passes through to `init_chat_model`, so `provider: openai` +
`kwargs: {base_url: "http://localhost:8000/v1"}` reaches any OpenAI-compatible local
server (vLLM, LM Studio, Ollama's own OpenAI-compat endpoint) once `openai` itself is
unrestricted in v0.2 — `ollama` isn't the only way into a local model, just the first
one wired up.

### Example: `examples/agents/triage-supervisor/` — **built, proves the supervisor topology**

```yaml
# examples/agents/triage-supervisor/config.yaml
name: triage-supervisor
model: {provider: ollama, model: qwen3.8}
graph: supervisor
workers:
  - name: math
    config: workers/math_worker.yaml
  - name: research
    config: workers/research_worker.yaml
```

Each worker (`workers/math_worker.yaml`, `workers/research_worker.yaml`) is a
complete, independent `graph: single` agent config in its own right — nothing about
being a "worker" changes its shape, which is exactly the point of compiling workers
via the same `load_and_compile_agent()` the CLI itself uses (§2/§7).

Verified live end to end, no `ANTHROPIC_API_KEY` anywhere, no mocking at all — the
model, the routing decision, and both workers are the real local `ollama`/`qwen3.8`:
`"What is 15% of 40?"` correctly routed to `math` and answered correctly;
`"what is the capital of France?"` correctly routed to `research` and answered
correctly — both confirmed across 8 consecutive live runs with zero failures. Getting
there needed two real fixes, not just a passing test (full diagnosis in §2 above):
an explicit system prompt naming the workers and the `FINISH` sentinel (fixes
syntactically-valid-but-semantically-wrong output on the *first* call), and — the
deeper bug, only visible once a worker had actually responded — recasting prior
`AIMessage` history as `HumanMessage`-shaped progress notes before the supervisor's
own structured-output call, confirmed by hand fully outside any graph that even one
prior assistant-role turn reliably breaks `qwen3.8`'s tool-calling output on Ollama.
Same shape as `research-lookup`'s and `mcp-demo`'s `llama3.2:1b` finding: a real gap
surfaced by testing against an actual model, not a fake one, and fixed with a real
code change, not just documented as a known limitation — except this one needed
isolating the exact message shape that broke it before the fix was even findable.

### Example: `ops-triage` — the complex, `businessconnect`-shaped example (Decision 4) — **built and verified live, in `examples/ops-triage/`**

Three agents. Real directory layout, not the flat sketch below — `memory-agent` and
`rag-agent` (the two A2A providers) live under `examples/ops-triage/providers/`,
`ops-triage` (the consumer) under `examples/ops-triage/consumer/`, in **separate**
`--agents-dir` trees deliberately: `ops-triage`'s A2A tools fetch their real schemas
over HTTP *at compile time* (§3), which needs the providers' server already listening
— two agents that call each other can never share one `serve` process. `docker-
compose.yml` at repo root orchestrates the same two-service ordering already built for
the simpler `a2a-demo` example, extended with a third service; ⚠️ unverified, no
Docker in the environment that wrote this, same caveat as everywhere else it's used.

```yaml
# examples/ops-triage/providers/memory-agent/config.yaml — built
name: memory-agent
model: {provider: ollama, model: qwen3.8}   # real, key-free — not anthropic (the
graph: single                                # original sketch), so this runs live
memory: true                                  # §13 — Store-backed remember/recall
a2a_skills: [remember, recall]
# port: 8101 named in the original sketch for standalone serving
# (serve <agent> --port N) — not built; reached via whatever port
# hosts examples/ops-triage/providers instead.
```

```yaml
# examples/ops-triage/providers/rag-agent/config.yaml — built
name: rag-agent
model: {provider: ollama, model: qwen3.8}
graph: single
knowledge_bases:
  - name: retrieve       # named to match a2a_skills directly below — the exposed
    backend: in_memory     # skill name is this tool's own real name, not a second
    embedding: {provider: ollama, model: nomic-embed-text}   # indirection layer
    persist_path: /tmp/ops_kb.json
    top_k: 4
a2a_skills: [retrieve]
```

```yaml
# examples/ops-triage/consumer/ops-triage/config.yaml — built
name: ops-triage
model: {provider: anthropic, model: claude-sonnet-4-6}
fallback_model: {provider: ollama, model: qwen3.8}   # real, key-free — not openai
graph: single                                          # (the original sketch)
tools:
  - splunk_search
  - tigergraph_query
  - k8s_inspect
  - kafka_lag
  - pagerduty_incidents
  - github_lookup
  - find_root_cause_tool     # examples/ops-triage/consumer/ops-triage/tools.py
  - {type: a2a, name: memory_recall, url: http://127.0.0.1:8100/agents/memory-agent, skill: recall}
  - {type: a2a, name: memory_write, url: http://127.0.0.1:8100/agents/memory-agent, skill: remember}
  - {type: a2a, name: knowledge_base, url: http://127.0.0.1:8100/agents/rag-agent, skill: retrieve}
skills:
  agent: [execution_planning, audit_trail]   # local_guidebook dropped — see below
guidebooks:
  - path: guidebooks/ops-triage.md
    retriever: {name: ops_triage_guidebook, backend: in_memory, embedding: {...}}
```

**Three real, honest deviations from the original sketch, each because the sketch
described a capability this milestone doesn't build:**

1. **`local_guidebook` dropped from `skills.agent`.** The original design routed the
   guidebook reader through the *lazy skill tier* (§10). `framework/guidebook.py`'s
   actual, built mechanism is its own always-on tool pair, not wired through
   `SkillRegistry`/`load_skill` at all — listing `local_guidebook` there would name a
   skill that doesn't exist and (per §6's loud-validation precedent, not applied here
   since this isn't `requires_approval`) just silently resolve to nothing. `guidebooks:`
   already wires the real mechanism directly; nothing needs restating in `skills:`.
2. ⚠️→✅ **The guidebook's below-threshold fallback was a *local* retriever, not the
   remote `knowledge_base` A2A tool — closed (v0.7).** The sketch's own comment said
   the opposite; `framework/guidebook.py` didn't support routing its fallback to a
   remote skill instead of a local `KnowledgeBaseConfig` until now. `GuidebookConfig`
   gained a second, mutually-exclusive fallback shape, `remote_retriever: <tool name>`
   — the name of an already-resolved tool from this same agent's own `tools:`
   (`resolve_agent_tools()` validates the name matches something real, same
   loud-on-misconfiguration posture `a2a_skills`/`requires_approval` already use, not
   the `skill_registry`-style silent-no-op leniency). `examples/ops-triage/consumer/
   ops-triage/config.yaml` now sets `remote_retriever: knowledge_base`, pointing at
   the `type: a2a` binding already in its own `tools:` — no local index, no embedding
   call, the config the original sketch actually wanted. Removed a now-dead test fake
   this closed as a side effect: `tests/test_ops_triage_example.py`'s
   `_fake_embeddings` existed only because the old local-retriever guidebook self-
   indexed eagerly at compile time; confirmed by hand (removed it, tests still passed)
   that nothing in either test forces a real embedding call anymore.
3. **`backend: pgvector`, `provider: anthropic` for the satellites, and `fallback_model:
   openai` are all swapped for what's actually buildable/runnable with no credentials**
   — `in_memory` (the only real `knowledge_base.py` backend) and `ollama`/`qwen3.8`
   throughout, same "real, key-free fallback" convention every other example in this
   repo already uses.

⚠️ **A real, previously-invisible bug this example found: `guidebooks[].path` was never
given the same relative-path resolution `workers[].config` already gets in
`config_schema.py`'s `_load_merged_raw`.** Every prior guidebook test used an absolute
path (`tmp_path`-based), so a path relative to the config file's own directory —
exactly what a real config would naturally write — silently resolved relative to
whatever the *process's* cwd happened to be instead, raising `FileNotFoundError` the
moment this config was loaded from anywhere else. Fixed by resolving `guidebooks[].path`
the same way `workers[].config` already is.

**Verified three ways — the third is a real, live, multi-turn run against real
providers and a real Claude model, not `TestClient` or a stub.** `tests/test_ops_triage_
example.py` builds the real, committed providers + consumer apps (not synthetic
fixtures) and, with `httpx.Client` swapped for one dispatching into the providers' own
`TestClient` instead of a real socket, confirms `ops-triage`'s three A2A tools resolve
their real schemas, and that a `remember` call through `memory_write` in one run is
correctly recalled through `memory_recall` in a second, completely independent run.
`find_root_cause` itself (`tests/test_find_root_cause.py`, 7 tests) is pure, LLM-free
logic covering all four labels plus depth-limiting and tie-breaking — this project's
own designed interpretation of the informal correlation description above (leaves of
the active-entity-induced subgraph, ranked by fan-in), not a literal port, since the
English spec underdetermines exact tie-breaking/labeling rules on its own.

Then run for real: two real `serve` processes (`--agents-dir examples/ops-triage/
providers --port 8100`, then `--agents-dir examples/ops-triage/consumer --port 8103`,
started in that order per the ordering constraint above), a real embedding model
(`nomic-embed-text-v2-moe` — the exact model name needed adjusting to whatever was
actually pulled, confirming again not to hardcode a specific embedding model name and
assume it's available), a real triage prompt against `claude-sonnet-4-6`. In one
session the model: matched the guidebook's first `### Case:` via `read_ops_triage_
guidebook`, called `memory_recall` proactively before concluding anything, called all
six stub tools plus `find_root_cause_tool`, loaded the `audit_trail` skill via
`load_skill` mid-task specifically to follow its own recording format, wrote two facts
via `memory_write`, and — the most notable result — **caught a real limitation of
`find_root_cause_tool`'s own output rather than trusting it blindly**: given
`active_entities = {checkout-service, payments-api}` (deliberately *not* including
`ledger-db`, since nothing paged directly on it), the tool correctly returned
`payments-api`/`deepest_downstream` per its own documented semantics — it can only
rank leaves *within the given active set*, and the true upstream failure wasn't in
that set. The model cross-checked that output against the raw tool evidence (a
crash-looping `ledger-db` pod, a 3-day-old pool-size change), correctly identified
`ledger-db` as the real root cause, and reported the tool's literal label anyway per
the `audit_trail` skill's own rule ("never state a root cause without naming the
evidence, report the correlator's label verbatim") rather than silently overriding it.
A second, fully independent thread then asked about `ledger-db` with no shared
state — and correctly recalled everything, including the correlator discrepancy,
confirming real cross-thread persistence through the real `memory-agent` A2A round
trip, not a rehearsed answer.

**`find_root_cause` — a domain-agnostic correlation algorithm, not a ported
subsystem.** Informed by a real Apple-internal alert-correlation pipeline (Kafka
ingestion → TigerGraph topology → PagerDuty status), examined and confirmed to
already separate cleanly: the actual correlation core there is pure graph analysis
with zero PagerDuty/alert-specific logic in it — BFS a dependency adjacency to depth
N, compute each active node's fan-in among other active nodes, pick the induced
subgraph's leaves (tie-broken by highest fan-in) as root causes, and derive a
`single_alert`/`common_dependency`/`deepest_downstream`/`ambiguous` label from the
fan-in shape for free. Only that core is worth lifting — the real system's entity
resolution (PagerDuty title parsing, alias lists) and its hardcoded three-state
"active" signal are genuinely alert-specific and stay out, per the same Non-goals
reasoning that keeps `ac_auth` and the alert-correlation subsystem itself out of
core. `find_root_cause(active_entities: set[str], adjacency: dict[str, set[str]])`
takes plain data — for the example, a stubbed in-memory adjacency; a real deployment
would source it from `tigergraph_query` or any other topology-shaped tool, not a
framework dependency. Needs no new framework machinery at all — no config schema
addition, no graph-compiler change — which is exactly why it belongs here as a tool
inside an example, not as a new numbered section: the framework's tool registry
(§3) already handles an arbitrary computational tool like this one identically to
`web_fetch`.

`ops-triage` exercises nearly every open component at once: multi-provider fallback
(§4), a wide local tool set mirroring `businessconnect`'s shape (§3), the guidebook +
RAG fallback (§10/§13) — routed through a local retriever, not a remote agent, per the
real deviation noted above — and the A2A client/server pair (§3/§8) end-to-end via
`memory-agent` and `rag-agent`.

## Open questions

- How much of the config schema can be shared/ported verbatim from
  `claude-agent-framework` vs. needs redesign for graph topology (the `extends`
  inheritance model likely ports; the `model:` field and anything graph-shaped does
  not) — still open, revisit once `graph_compiler.py` exists to test it against.
