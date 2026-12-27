# langgraph-agent-framework — Claude Guide

A no-code, config-driven framework for building and running agents. Orientation and
how to run things are in [`README.md`](README.md); status, milestones and decisions are
in [`PROJECT.md`](PROJECT.md); the per-component design (the "§N" code comments cite) is
in [`docs/design.md`](docs/design.md). This file is the rules for acting, so
there's one place to change when they change — the same split this framework's own
design reference (`claude-agent-framework`) and its parent repo use.

## Nested supervisors: test at the real depth

A one-level supervisor test is not a two-level supervisor test. A two-level supervisor test is not a three-level test. Every time `opie`'s streaming was tested, it was also tested through all three levels (`opie` → `network` → `dnswatch`), because a subgraph reports its entire message history to its parent at every level, and that repeats everything unless you deduplicate. The deduplication in `stream_events.py` was found by streaming Opie, not by any unit test. **When you add a worker to a supervisor, test it at the full nesting depth it will run at.** `tests/fixtures/nested_supervisor/` is the existing three-level fixture — use it, don't build a new one.

## Nesting depth is hard-limited (v0.21, §F-3)

`max_nesting` (default 3, None for unlimited) is enforced at compile time. Exceeding it raises `ValueError` naming the chain path. Recommended: 1–2 levels. The live chain `opie → network → dnswatch` is exactly 3 deep. Deeper chains accumulate repeated message history per level, hitting context limits and risking undiscovered duplication bugs. `compile_agent_graph(depth=N)` tracks depth through the recursive compile chain — never change a worker's config without checking what depth it'll reach.

## Depth scope and hierarchy (v0.22, §F-4)

Depth controls whether a supervisor chains to another worker after the first one answers
(`"thorough"`) or stops at the first worker's answer (`"fast"`). It flows through three
levels with clear precedence:

| Level | Source | Controlled by |
|-------|--------|---------------|
| Top-level agent | `AgentConfig.default_depth` | Server config (default: `"thorough"`) |
| Sub-supervisor | `WorkerConfig.default_depth` | Worker YAML config (e.g., `network: fast`) |
| Per-request | `configurable.depth` | UI toggle (overrides everything) |

The UI's depth toggle passes `configurable.depth` through `_invoke_config()`, which flows
via LangChain's contextvar to every level of the nesting chain. A sub-supervisor (e.g.,
`network` inside `opie`) reads `configurable.depth` first, falls back to its own
`default_depth`, and writes the resolved depth into `scratch` so `_route_from_worker` can
read it after each worker completes.

**Key implication:** the network sub-supervisor's `default_depth: fast` is hardcoded in
its worker config and invisible to the UI. Even if the user picks "thorough" in the UI,
only the top-level `opie` supervisor's internal routing changes (it may route to libby or
another top-level worker after network returns). The network's internal routing to catalog,
gatus, dnswatch etc. still follows its own `default_depth: fast` unless a per-request
override is set.

The `default_depth` field only applies to `graph: supervisor` agents. Non-supervisor
graphs reject `default_depth` at config validation time (v0.19, §F-1).

## Tool result protocol (v0.23, §F-4)

All tools should return a `ToolResult` dataclass that declares success/failure and
provides structured error information:

```python
ToolResult(
    success=True,
    data={"key": "value"},           # present when success=True
    error=None,
    error_type=None,                  # one of: auth, not_found, connectivity, timeout, internal
    retryable=False,
)
# or
ToolResult(
    success=False,
    data=None,
    error="403 Forbidden",
    error_type="auth",
    retryable=False,
)
```

The framework provides `@_bind_result` decorator that wraps a tool to ensure it returns
a `ToolResult`. **Decorator order: `@_bind_result` goes AFTER `@tool`** (outermost):

```python
@_bind_result           ← wraps the StructuredTool
@tool                   ← creates the StructuredTool
async def my_tool(...): # the function
```

This is the opposite of `@_bind_secrets` (which goes BEFORE `@tool`). The reason:
`@tool` creates a `StructuredTool` whose return value we want to wrap.

The decorator converts:
- Success values → `ToolResult(success=True, data=<value>)`
- None returns → `ToolResult(success=False, error="Tool returned no result")`
- Existing ToolResult → passed through unchanged

**Convention:** strings are treated as success data (tools return text/JSON results).
Tools that want to return errors should explicitly return `ToolResult(success=False, ...)`.

The `error_type` field lets agents distinguish between:
- **auth** — 401/403, credential issues
- **not_found** — requested resource doesn't exist
- **connectivity** — network/service unreachable
- **timeout** — request timed out
- **internal** — unexpected error inside the tool

The `retryable` field tells agents whether calling the tool again might succeed
(typically True for connectivity/timeout errors).

**Agent consumption of ToolResult (§F-4):** When an agent receives a tool result
(whether as `ToolMessage.content` string or directly as a `ToolResult` object):

1. **`success=True`** — process the data normally, no special handling needed
2. **`success=False` with `retryable=True`** — retry the same tool call (same arguments)
   once before giving up; common for connectivity/timeout errors
3. **`success=False` with `retryable=False` and `error_type="auth"`** — report to user
   immediately; no retry will fix authentication failures
4. **`success=False` with `retryable=False` and `error_type="not_found"`** — try an
   alternative approach or report the missing resource to the user
5. **`success=False` with `retryable=False` and `error_type="internal"`** — do not
   retry (will fail again); report the error to the user

The `tool_result_to_content()` converter produces a human-readable string from
`ToolResult` for `ToolMessage.content`: `"Failed [auth]: 403 Forbidden"` or
`"Failed [connectivity]: timeout (retryable)"`.

Migration is gradual — existing tools keep their current behavior until explicitly
migrated. See `tool_result_from_string()` for converting legacy error strings.
Call `validate_tool_results(tools)` at compile time to detect unmigrated tools.

## A supervisor's routing is tool-calling based — no prompt limits on worker names (v0.19+)

The supervisor's routing uses tool-calling: each worker has a `route_to_<worker>` tool returning `Command(goto=...)`. The valid worker names live in the tool schema, not just the prompt. The model must invoke the correct tool to route — there's nothing to "misread" from prose. This resolves the abbreviation issue (`'dns'` for `'dnswatch'`) structurally: the model can't guess a name it didn't see in the schema. A retry is still applied for invalid names (abbreviation, typo). **When you add a worker, test it against every model the agent will use.** The `evals/supervisor_routing.py` script is the measurement tool — it accepts `--model`
to override the supervisor's model, enabling cross-model comparison. The framework-level
`scripts/eval/supervisor_routing_eval.py` (v0.20, F-2) is a self-contained harness that
creates a minimal supervisor with synthetic workers, mocks the workers' internal logic,
and isolates the supervisor's routing model for direct comparison. The shared question set
in `evals/questions.json` provides a common baseline.

**Measured (2026-12-24, rerun):** Qwen3.6-35B-A3B on heldout set (8 questions × 3 runs): 21/24 routing correct, 0% FINISH (first run was 24/24; variance on TLS/mTLS, sessions, check-services). Qwen3.8-27B-oQ4e-mtp: 22/24 correct, 0% FINISH (first run was 21/24, 4% FINISH on "check services"). Hard questions: TLS/mTLS, active sessions listing (both models miss these).

## Structured output is no longer used for supervisor routing (v0.19+)

`_flatten_for_supervisor()` was removed — the tool-calling pattern doesn't have the "any prior AIMessage breaks output" issue that structured output had. If a new supervisor-like node uses `.with_structured_output()`, it would need the workaround. Supervisor routing uses `.bind_tools()` instead.

## `ReliabilityTracker` read/write asymmetry is intentional

The tracker is fed by fallback's error-observation point and read by the router. Don't "complete" it by making the router also record success/failure — that's not the design. One agent's fallback observing a real failure informs a different agent's router decision, if they share one tracker.

## `checkpointer` is always on in `serve` — always pass `thread_id`

`_invoke_config()` returned `None` when a request omitted `thread_id`. The instant a graph has any checkpointer, LangGraph requires `configurable.thread_id` on every `.invoke()` call — `config=None` raises `ValueError`. The fix is to always supply a `thread_id`, minting a fresh `uuid.uuid4()` when the caller doesn't care about continuing a conversation. **Every caller that attaches a checkpointer must always pass `thread_id` or an explicit empty dict for `configurable`.**

## Never guess a dependency version — resolve it, then pin it

`PROJECT.md`'s "Engineering conventions" call for exact pins on `langgraph` and
`langchain-core`. The first attempt at those pins (written from general knowledge, not
checked) guessed `langgraph==0.2.60` / `langchain-core==0.3.28` — both are now at major
version `1.x`, and the guessed pins failed dependency resolution outright rather than
just being stale. It happened again with `mcp`: `langchain-mcp-adapters` needs
`mcp==1.30.0` (`FastMCP` still under `mcp.server.fastmcp`), while a standalone install
of `mcp` resolves `2.2.0`, where `FastMCP` was renamed to `MCPServer`. Two unrelated
packages, same lesson: resolve every dependency **in this project's actual
environment**, never standalone and never from memory. The procedure that works: add
the dependency **unpinned**, run `uv sync`, read back what it resolved, *then* pin
that exact version. Never write a version number into `pyproject.toml` you haven't
seen `uv` actually resolve here.

## An unbuilt feature raises, it never silently no-ops

Every not-yet-implemented path in this codebase raises `NotImplementedError` naming the
milestone that will add it: non-`single` graph types, `type: a2a` tool bindings, a
configured `fallback_model` (until fallback chaining existed). This was a deliberate
fix, not the original design — `fallback_model` initially validated fine and was then
silently never read by anything, which is worse than an error because it looks wired
up. If you add a config field with no execution path yet, either wire a loud check
where it's resolved, or don't add the field until you're building the thing that reads
it.

## Agent directory names are not guaranteed valid Python identifiers

`research-lookup` has a hyphen. Tool loading in `framework/cli.py` uses
`importlib.util.spec_from_file_location` against a colocated `<agent-dir>/tools.py` for
exactly this reason — `importlib.import_module` on a dotted path silently can't reach a
directory like that. Don't reintroduce dotted-import assumptions into anything that
walks `examples/agents/*` by name.

## Bind tools before `.with_fallbacks()` wraps, never after — and this generalizes beyond tools

`RunnableWithFallbacks.bind_tools` proxies to the wrapped runnable via a
`typing.get_type_hints` introspection that raises a bare `NameError` (`BaseTool`
unresolved) under this stack's langchain-core/Python combination — confirmed by hand.
`resolve_agent_model()` in `framework/model_provider.py` binds tools to the primary and
fallback models individually first, *then* calls `.with_fallbacks()` on the
already-bound runnables. If you're touching that function, preserve that order — it's
not stylistic, the reverse order crashes.

**`.with_structured_output()` hits the same rule, but fails silently instead of
crashing** — confirmed by hand in the supervisor topology (§2): calling it on a
`RunnableWithFallbacks` doesn't raise, it just returns `primary.with_structured_
output(...)` and drops the fallback runnable entirely. Worse than the tools case
precisely because nothing tells you. `wrap_with_tracked_fallback()` in
`model_provider.py` exists specifically so any new per-model transform (bind tools,
bind structured output, whatever comes next) can reuse the same bind-first-then-wrap
shape without re-discovering this. Assume any `BaseChatModel` method proxied through
`RunnableWithFallbacks.__getattr__` is untrustworthy until checked by hand — some
crash loudly, some silently drop half the runnable, and there's no way to tell which
without testing the specific method.

## A model can be reliable at one task shape and unreliable at another — reliability isn't one number

`qwen3.8` is a fine tool-caller (§3's MCP tests) and a fine chat model, but the first
live run of the supervisor topology (§2) had it return a full sentence, then the
literal computed answer, in a structured `next` field meant to hold one of a fixed set
of worker names — both syntactically valid JSON, both semantically wrong. Fixed by
adding an explicit system prompt naming every valid `next` value. The
`ReliabilityTracker` (§14) tracks per-*candidate* outcomes, not per-model-and-task-
shape — if a model is reliable at tool-calling but unreliable at multi-choice routing,
that's two different reliability profiles the tracker currently can't distinguish. Not
fixed, just worth knowing before assuming one observed failure (or success) generalizes
to a different task shape for the same model.

## Any prior `AIMessage` in history breaks a local model's structured output — confirmed fully isolated from any graph

The system-prompt fix above wasn't the whole story — it only fixed the supervisor's
*first* call. The *second* call (after a worker had responded) kept failing with a
bare word or an empty completion instead of JSON. Isolated completely outside
LangGraph — a plain `[system, human, one AIMessage]` list sent to `qwen3.8.with_
structured_output()` — reproduced it 6/6, proving it has nothing to do with graphs,
retries, or this codebase's control flow: it's specifically **any** prior assistant-
role turn in the message history, not just consecutive ones. `.with_retry()` does
nothing for this — the same broken input produces the same broken output every
attempt, and retrying a deterministic failure changes nothing (confirmed by hand
before reaching for the real fix). The fix: `graph_compiler.py`'s
`_flatten_for_supervisor()` recasts every `AIMessage` as a `HumanMessage`-shaped
"Progress so far: ..." note before it reaches the supervisor's own structured-output
call — presentation-only, never touching what's actually stored in shared state. If
you add a second `.with_structured_output()` call anywhere in this codebase, check by
hand whether it has the same problem with real prior assistant turns in its input —
don't assume a single-turn test generalizes to multi-turn use for a local model.

## Provider credential validation splits into two camps — know which one before writing a test

`ChatAnthropic`, `ChatOllama`, `ChatBedrock`, and `ChatBedrockConverse` are **lazy** —
they construct fine with zero credentials and only fail at the actual API call.
`ChatOpenAI`, `ChatGoogleGenerativeAI`, and `ChatVertexAI` are **eager** — they raise
immediately at construction (`pydantic.ValidationError` or `GoogleAuthError`) without a
credential-shaped kwarg (`api_key=...` for the first two, `project=`/`location=` for
Vertex). Every provider test in `tests/test_model_provider.py` follows this split —
lazy providers need no kwargs, eager ones need a dummy credential just to build the
object. Adding an eighth provider means checking which camp it's in by hand, not
assuming.

## Every tool `langchain-mcp-adapters` returns is async-only

`StructuredTool.invoke()` on one raises `NotImplementedError: StructuredTool does not
support sync invocation` — confirmed by hand. `tool_registry.py`'s `_bridge_to_sync`
wraps each one in a rebuilt `StructuredTool` whose sync `func` does
`asyncio.run(async_tool.ainvoke(...))`. This is safe only because nothing in this
framework's call stack has an event loop already running — don't call `_bridge_to_sync`
output from inside an `async def`, and don't assume this pattern generalizes to a
future async entry point without rethinking it.

## `streamable-http` (server) and `streamable_http` (client) are different strings

`FastMCP.run(transport=...)` (server side) spells it with a hyphen. The
`langchain-mcp-adapters` connection dict (client side, `_build_connection()` in
`tool_registry.py`) spells it with an underscore. Neither side will tell you clearly if
you use the wrong one for that side — it just fails to connect. Confirmed by hand, not
obvious from either library's docs alone.

## This sandbox blocks raw sockets — both binding and connecting — but not real HTTP clients

A bare `socket.bind(('127.0.0.1', PORT))` raises `PermissionError: Operation not
permitted` here, confirmed by hand — no local HTTP/MCP test server can be spun up and
tested against from within this session, regardless of implementation correctness.
**The same is true of `socket.create_connection` (raw, low-level outgoing connect)** —
confirmed by hand a second time, on our own test code this time: it raised the exact
same `PermissionError` against a port that was genuinely reachable, proven seconds
apart by a real MCP round trip succeeding through `httpx` (what our actual client
code uses) against that identical port. **Higher-level HTTP clients (`httpx`, `urllib.
request`) go through whatever this sandbox's proxying actually is and work fine; raw
`socket` calls — bind or connect — don't.** This is the same class of restriction as
the `ollama` CLI's blocked raw dial (`dial tcp ... operation not permitted`) found
earlier — that one blocked a specific binary's egress; this blocks the `socket` module
directly, for both directions. If you need a reachability check in a test, use
`urllib.request`/`httpx`, never `socket.create_connection` — `tests/test_tool_
registry.py`'s `_http_mcp_server_reachable()` learned this the hard way. If a task
needs a real listening server to test against, it has to be started outside this
sandbox (the user's own terminal) — same pattern as `ollama pull`.

## Omitting a state key on `.invoke()` preserves it; passing it resets it

Confirmed by hand: with a checkpointer attached, `graph.invoke({"messages": [...]})`
(no `scratch` key at all) keeps `scratch`'s prior checkpointed value; `graph.invoke(
{"messages": [...], "scratch": {}})` wipes it back to empty every single call. The CLI
used to pass `"scratch": {}` unconditionally — harmless before persistence existed
(nothing to wipe), a live bug the moment it did. Fixed by dropping the key from the
invoke call entirely, not by special-casing it only for checkpointed runs. If you add a
second state field, default to *not* including it in the invoke payload unless you
specifically mean to overwrite it this turn.

## `SqliteSaver.from_conn_string()` is a context manager, not a plain constructor

It's typed `Iterator[SqliteSaver]` and has to be used as `with SqliteSaver.
from_conn_string(path) as saver:`. `framework/cli.py`'s `_checkpointer_context()`
wraps this (and the no-persistence `None` case) behind one context manager so
`main()` doesn't need two code paths. Confirmed by hand that a second, separate
`with` block against the same db file and `thread_id` — simulating a second CLI
process — sees the first block's messages, not just its own.

## Tests never hit a real provider API or the real network

Model calls are faked with `langchain_core.language_models.fake_chat_models.
GenericFakeChatModel` — note its `bind_tools` raises `NotImplementedError` (inherited
from `BaseChatModel`'s default), so any test exercising a tool-calling loop needs a
trivial subclass overriding `bind_tools` to a no-op. HTTP calls (e.g. `web_fetch`) are
faked by monkeypatching the client call (`httpx.get`), not by mocking the tool itself —
the point is proving the real tool logic against a fake transport, not skipping the
logic. `compile_agent_graph()` and `run_agent()` both accept an optional `model=`
override for exactly this; use it instead of inventing a new seam. Real subprocesses
(the MCP stdio tests) are the one exception to "no real X" — a local subprocess is
neither a provider API nor the network, and testing against the real fixture server
catches things a mock can't (e.g. the async-only-tool finding above).

## `examples/` is not shipped — its dependencies aren't core dependencies either

`framework/` is the importable package (`pyproject.toml`'s `[tool.hatch.build.targets.
wheel]`); `examples/` is excluded. A dependency used only by example code (`httpx`, for
`web_fetch`) belongs in the `examples` extra, not the top-level `dependencies` list —
even though it may already be present transitively via another package, which is
fragile to rely on. Declare it explicitly where it's actually used.

## Keep the docs in sync with what's actually built

`PROJECT.md` is the status record (milestones, decisions, what is and isn't built) and
`docs/design.md` holds the per-component design. Sketches in the design doc are targets, not
documentation of finished work. When an implementation detail changes while building something
it sketched (the `research-lookup` example's `fallback_model` field had to be dropped;
`web_search` became `web_fetch`), update the doc in the same pass — and when a component's
status changes, update `PROJECT.md`'s component table too. Stale status has already cost
something once: `strategy: custom` model routing was listed as not built long after it was
implemented.

## A tool's `list[dict]` return value only survives as `ToolMessage` content blocks if each dict has a recognized `type`

`langgraph.prebuilt.tool_node.msg_content_output` — confirmed by hand — only passes a
`list[dict]` through to `ToolMessage.content` as-is when every dict's `type` is one of
a fixed set (`text`, `image_url`, `image`, `json`, `search_result`,
`custom_tool_call_output`, `document`, `file`). Anything else, it JSON-stringifies the
whole list instead, silently turning `content[0]["text"]` into a `TypeError` (string
indices must be integers). `framework/knowledge_base.py`'s retriever tool learned this
the hard way — its dicts need `"type": "text"` even though nothing else in the tool's
own code reads that key. MCP tools already return real content blocks (that's why their
tests could always do `content[0]["text"]`); any new tool built from scratch has to
opt into the same shape deliberately.

## Embedding providers are not the same provider set as chat providers

`init_embeddings` (langchain's embeddings analogue of `init_chat_model`) supports
`openai`, `ollama`, `bedrock`, `cohere`, `google_vertexai`, `azure_ai`,
`azure_openai`, `mistralai`, `huggingface` — confirmed by hand against
`langchain.embeddings.base.init_embeddings`'s docstring. `bedrock_converse` and
`google_genai` (both real chat `Provider` values) aren't embedding providers at all.
This is why `EmbeddingConfig.provider` in `config_schema.py` is a plain `str`, not the
chat `Provider` literal — reusing `Provider` would let a config validate cleanly and
then fail at the actual embedding call instead of at load time.

## `DeterministicFakeEmbedding` is the embeddings analogue of `GenericFakeChatModel` — use it, don't hand-roll a fake

`langchain_core.embeddings.DeterministicFakeEmbedding(size=N)` hashes each unique
string to the same vector every call — confirmed by hand: `embed_query(x) ==
embed_documents([x])[0]`. That's enough to unit-test real retrieval logic (a query
identical to a corpus entry gets cosine similarity 1.0 with itself, so top-1 retrieval
is a real, checkable assertion) without a real embedding provider call or a
hand-rolled fake. `tests/test_knowledge_base.py` uses it directly for pure retrieval
tests, and monkeypatches `framework.knowledge_base.init_embeddings` to return one for
tests that need to exercise real disk persistence (`InMemoryVectorStore.dump`/`.load`)
without a real provider call — same "fake the model/embedding call, test the real logic
around it" split this codebase already uses for chat models.

## `knowledge_bases:` tools bypass the `ToolRegistry` entirely — they're always on, never opt-in by name

Unlike `config.tools` (which `ToolRegistry.resolve()` matches by name string or
`ToolBinding`), every entry in `config.knowledge_bases` is unconditionally appended to
a node's tool list in `graph_compiler.py`'s `_compile_single_graph` — there's no way to
declare a knowledge base without exposing it, and no `tools:` entry names it. This was
a deliberate choice, not an oversight: a knowledge base only exists to be retrieved
from by the agent that owns it, so requiring it to also be listed under `tools:` would
just be a second place to keep in sync with the first. If a future change needs
knowledge bases to be optionally excluded per node, that's a real design decision to
make explicitly, not a bug to quietly fix by moving them into `ToolRegistry`.

## A live-only test's reachability check can read a sandbox proxy's "nothing listening" as "reachable"

`tests/test_tool_registry.py::test_mcp_binding_over_real_http_transport`'s skip
condition treats any `urllib.error.HTTPError` as "reached the server, it just didn't
like a bare GET" (see the comment on `_http_mcp_server_reachable`). Confirmed by hand
2026-09-20: once the external server from an earlier session was no longer running, a
GET to the same port returned a real `HTTPError` (502) anyway — but its body was this
sandbox's own proxy reporting `"could not connect to 127.0.0.1:8791 (ConnectionRefused)"`,
not the target server responding. The test stopped skipping and failed for real,
because "port refused" and "port answered with an HTTP error" both surface as the same
exception type through this sandbox's proxy. Not yet fixed — the check would need to
inspect the error body for the proxy's own `"proxy_error"` shape and treat *that*
specifically as unreachable, distinct from a real HTTP error from the target.

## `StructuredTool.from_function` works fine with a zero-argument function — confirmed by hand, don't assume it needs a dummy arg

`framework/guidebook.py`'s reader tool takes no arguments — it just returns the whole
guidebook file plus instructions. `StructuredTool.from_function(func=lambda: ..., ...)`
built one cleanly (`.args == {}`), and `tool.invoke({})` calls it correctly. No need to
invent a placeholder parameter "because tools need args" — they don't, if the tool
genuinely doesn't need any input to do its job.

## A guidebook self-indexes; a plain knowledge base doesn't — that's the one real difference between them, not a smaller version of the same thing

`framework/guidebook.py`'s `_ensure_indexed()` reads `config.path`, splits it into
sections, and calls `.add_texts()` automatically — `knowledge_base.py` never does this
on its own, callers must call `ingest_texts()` themselves. This isn't an inconsistency:
a knowledge base's content can come from anywhere (a caller decides what to ingest and
when), but a guidebook's content is *already fully declared in config* — there's
nothing else it could index but the one file `path` already names, so requiring a
separate manual ingest step for guidebooks specifically would just be busywork with no
real choice behind it. If a future config field lets a knowledge base *also* declare a
single source file directly, self-indexing would become the right default there too —
but don't backport self-indexing into the general `knowledge_bases:` case just for
symmetry; it doesn't have a `path` to index from today.

## `InMemoryVectorStore.store` is a real public attribute — safe to use for an idempotent-reindex check, but only for this one backend

Confirmed by hand: `InMemoryVectorStore(embedding).store` is a plain `{}` (not
underscore-prefixed, not a private implementation detail) that's empty only on a
freshly constructed store, not one `knowledge_base.build_vector_store()` just loaded
from an existing `persist_path`. `guidebook.py`'s `_ensure_indexed()` uses `if
store.store: return` to index a guidebook exactly once per `persist_path`, confirmed by
a real test (`test_ensure_indexed_is_idempotent_across_recompiles`) that a second
`build_guidebook_tools()` call against the same `persist_path` doesn't double the
sections. This check is `in_memory`-specific — nothing here generalizes to a future
backend automatically; whoever wires up a second one needs its own "is this freshly
built or already populated" signal, not an assumption that every `VectorStore` exposes
something equivalent to `.store`.

## A `SKILL.md`'s file location, not its frontmatter shape, decides which corpus tier it belongs to

`examples/agents/research-lookup/skills/citation_style.md` and
`skills/execution_planning/SKILL.md` both start with the exact same `---\nname: ...\n
description: ...\n---` frontmatter — frontmatter shape alone doesn't distinguish the
lazy tier from an inlined one. What does: the lazy tier's `SkillRegistry` only scans
`<skills_dir>/<name>/SKILL.md` (a subdirectory named after the skill, file literally
named `SKILL.md`); `citation_style.md` lives directly under `research-lookup/skills/`
with its own filename, which is the *inlined* agent-local tier's shape (§10) — a
different, not-yet-built mechanism. Don't "fix" `SkillRegistry` to also pick up flat
`*.md` files because a file happens to look right; check the path shape.

## `StructuredTool.invoke`'s canonical input key is the tool's own kwarg name — `{"name": ...}` for `load_skill(name: str)`, not a generic `{"query": ...}`

`framework/skill_registry.py`'s `load_skill` tool takes `name: str`, so
`tool.invoke({"name": "citation_style"})` is correct; a retriever tool built by
`knowledge_base.py` takes `query: str`, so *its* correct invoke key is `{"query": ...}`.
There's no framework-wide convention here — each tool's own function signature is the
contract, confirmed by hand for both shapes in this codebase's own tests. Don't copy an
invoke call from one tool's test into another's without checking the actual parameter
name.

## Verifying a live tool call by output shape alone is not enough — inspect the real message trace

`examples/agents/skills-demo`'s answer followed `execution_planning`'s exact prescribed
structure (numbered steps, a `Summary:` line) on the first live run — tempting to call
that proof enough. Confirmed by hand with a second script that printed every message in
`result["messages"]`: the real `AIMessage.tool_calls` entry for `load_skill` with
`args={"name": "execution_planning"}`, and the real `ToolMessage` carrying the skill's
body, are both actually there — a real local model *can* produce output that happens to
look instruction-shaped without having called the tool at all (same class of risk as
"don't present an unverified tool or subagent claim as confirmed," generalized to this
framework's own tool-calling). Output shape is corroborating evidence, not the proof
itself, for a live tool-use claim.

## A tool's own `description` field is not enough to make a local model use it proactively — confirmed by hand, twice

`framework/memory.py`'s `recall` tool has a clear description ("Recall facts previously
saved to long-term memory"). Asked a question in a brand-new conversation that depended
on a fact remembered in a *different* one, `qwen3.8` still just answered "I don't have
memory of past conversations" and never tried calling it. An explicit `SystemMessage`
telling the model it has memory tools and when to use them fixed this completely, live,
across two different facts. Same class of finding as the supervisor needing an explicit
system prompt naming valid workers (§2) and skills needing a listing message, not just
a bound tool — a real local model's tool descriptions are not a substitute for the
system prompt actually telling it the tool exists and when it matters. Don't assume a
new always-on tool will get used just because it's bound and well-described; check by
hand with a real model before considering the wiring done.

## LangGraph's `InMemoryStore` has no disk persistence at all — a different limitation from `InMemoryVectorStore`, don't conflate them

Checked its real method list by hand: no `dump`/`load`, unlike `knowledge_base.py`'s
`InMemoryVectorStore` (which has both). `framework/memory.py`'s long-term memory only
survives across separate `compile_agent_graph()`/`invoke()` calls that share the *same
Python object* — confirmed live, twice, with two `compile_agent_graph()` calls in one
process sharing one `Store` instance. `cli.py`'s `run` builds a fresh `InMemoryStore()`
on every invocation, so `memory: true` does nothing useful across two separate CLI
calls, only within one process (a single CLI `run`, or a long-running embedded use).
Don't reach for `InMemoryStore` expecting the same cross-process persistence
`SqliteSaver` gives the checkpointer — that needs `PostgresStore`, deliberately out of
v0 scope, the same call already made for the checkpointer's own SQLite-not-Postgres
scoping (§5).

## `BaseStore.search(query=...)` silently ignores `query` unless the store has an `index=` config — same silent-no-op shape as other gotchas in this file, confirmed by hand

`InMemoryStore()` with no `index=` and `.search(namespace, query="anything")` returns
every item in the namespace, unranked — verified with a query text that shares zero
words with either stored fact, both came back anyway. This isn't a bug in `memory.py`;
it's `BaseStore`'s own documented behavior, just easy to miss because nothing raises or
warns. `recall`'s docstring/comment says so explicitly rather than silently returning
what looks like "search results" that are actually just "everything." If a future
change wants real ranking, it needs an `IndexConfig` (`dims`, `embed`, `fields`) built
from the same `EmbeddingConfig`/`init_embeddings` machinery `knowledge_base.py` already
has — not done, since `memory:` has no embedding config field today.

## Monkeypatching `Runnable.invoke` to spy on a chat model call is a trap — patch `BaseChatModel.invoke` instead

Confirmed by hand while verifying the inlined skill tier live: patching `Runnable.
invoke` at the class level and calling `graph.invoke()` printed *nothing*, even though
the system message genuinely was reaching the model — false evidence of a bug that
didn't exist. `BaseChatModel` overrides `invoke` itself (it doesn't just inherit
`Runnable`'s generic implementation), so a patch on the higher base class never
intercepts a chat model's calls at all, silently. Patching `BaseChatModel.invoke`
directly caught it correctly on both `ChatAnthropic` and `ChatOllama`. Same lesson as
"don't present an unverified tool or subagent claim as confirmed" — a debugging probe
that returns nothing can mean "confirmed absent" or "wrong interception point," and
the two look identical until you check by hand which one it is.

## The inlined skill tier's third location (`tools/<tool>/skills/`) is deliberately not built — this framework has nothing to hang it off of

§10 names three inlined-tier locations; `framework/inlined_skills.py` only wires up
two (agent-local, repo-root common). The third assumes tools are first-class, shared,
named directory entities (`tools/<name>/`) — but in this framework a native tool is
either a colocated `<agent_dir>/tools.py` function (no identity shared across agents)
or an external MCP/A2A binding (no local files at all). There's nothing to point a
`tools/<name>/skills/` path at. Don't invent a `tools/` directory convention just to
give this tier somewhere to live — that's manufacturing structure the rest of the
framework doesn't use, not filling a real gap. Revisit only if an actual per-tool
skill need shows up.

## `example.com` returns a sandbox-proxy 403 in this dev environment — use an `apple.com` URL instead when live-testing `research-lookup` from a session like this one

Confirmed by hand: `research-lookup "what's on example.com?"` (the exact command
README.md documents) raised `httpx.ProxyError: 403 Forbidden` here — not a framework
bug, the same documented sandbox-proxy allowlist behavior affecting any Claude-Code
session with this kind of domain gate. `"what's on apple.com's homepage?"` works
(`*.apple.com` is allowed by default in that kind of sandbox). Don't "fix" this by
touching an allowlist — it's an environment property of *this dev session*, not
something to carry into README's example, which is correct guidance for an end user
with normal internet access.

## LangGraph's `ToolNode` runs sync tool calls in a worker thread, not the event loop — confirmed by hand, this is what makes the MCP sync bridge safe under `.astream()`

`tool_registry.py`'s MCP sync bridge calls `asyncio.run()` inside a sync function —
which raises `RuntimeError: asyncio.run() cannot be called from a running event loop`
if called from a coroutine's own thread. `framework/server.py` drives graphs via
`.astream()`/`.ainvoke()` inside FastAPI's already-running event loop, so this looked
like a real conflict worth checking before assuming either way. Forced a real MCP tool
call (canned `AIMessage.tool_calls`, a real MCP subprocess) through `.astream()`: no
crash, correct result, confirmed via the `CallToolRequest` log line that the tool
genuinely ran. `ToolNode._execute_tool_sync` dispatches through a real
`concurrent.futures.ThreadPoolExecutor` — the worker thread has no event loop of its
own, so `asyncio.run()` there is exactly as safe as it is in a normal sync script. No
special-casing needed for MCP tools under the server's async request handling.

## This sandbox denies binding a listening TCP socket — `uvicorn.run()` hits this too, not just test fixture servers

`langgraph-agent serve` raised `[Errno 1] error while attempting to bind on address
('127.0.0.1', 8123): operation not permitted` here — the identical restriction already
documented for `tests/fixtures/mcp_http_echo_server.py`, now hit by the CLI's own
`serve` command rather than a test-only server. `framework/server.py`'s own test suite
(`tests/test_server.py`) works around this correctly already — it uses
`fastapi.testclient.TestClient`, which drives the real `FastAPI` app through Starlette's
in-process ASGI transport (real routing, real `Depends`-based auth, real SSE wire
format) without ever binding a real OS socket. Same "user starts it, I verify against
it" pattern as the MCP HTTP live test — and once the user did, live verification found
a real bug `TestClient` alone had missed (below).

## A checkpointer being attached at all changes `.invoke()`'s config requirements — `config=None` stops being valid

Confirmed live, the hard way: `framework/server.py` always attaches a checkpointer to
every served agent (§8's whole design — one shared checkpointer across requests), but
`_invoke_config()` returned `None` whenever a request omitted `thread_id`. The instant a
graph has *any* checkpointer, LangGraph requires `configurable.thread_id` (or
`checkpoint_ns`/`checkpoint_id`) on every `.invoke()`/`.astream()` call —
`config=None` raises `ValueError: Checkpointer requires one or more of the following
'configurable' keys: thread_id, checkpoint_ns, checkpoint_id`, a 500 on every single
no-`thread_id` request. `cli.py`'s `run` never hit this because it only attaches a
checkpointer when `--checkpoint-db`+`--thread-id` are given *together* (paired
validation) — a checkpointer without a thread_id was never a reachable state there.
`serve` broke that invariant on purpose (checkpointer always on, `thread_id` always
optional), and the fix is symmetric: `_invoke_config` now always supplies one, minting a
fresh `uuid.uuid4()` when the caller doesn't care about continuing a conversation. If a
future feature attaches a checkpointer unconditionally, check whether `thread_id` stays
optional too — the two have to move together, or exactly this bug repeats.

## A test suite that doesn't mirror a real caller's actual defaults can pass 100% while the real path is broken — confirmed here, not hypothetical

Every `test_server.py` test built its app via a `checkpointer=None` default (matching
`build_app()`'s own signature default, but *not* matching `cli.py`'s real `serve`, which
always passes `checkpointer or InMemorySaver()`). So the checkpointer-requires-thread_id
bug above was invisible to the entire test suite — 111 passing tests, real bug in
production. Fixed the test helper's default to match production (`InMemorySaver()`, not
`None`), not just added one regression test — a default that quietly diverges from the
one real caller's actual behavior is the kind of gap that swallows a whole class of bugs
silently, not just this one instance of it.

## `interrupt()` works correctly inside a tool function running in `ToolNode`'s worker thread — same finding as the MCP sync bridge, confirmed again for a different mechanism

`framework/approval.py`'s gated tool calls `interrupt()` from inside the tool's own
function body, which itself runs inside `ToolNode`'s real `ThreadPoolExecutor` worker
thread (same dispatch already confirmed for the MCP sync bridge's `asyncio.run()`).
Confirmed by hand: it works, no crash, correct pause and resume — `interrupt()`/resume
is checkpoint- and `thread_id`-based, not event-loop based, so it doesn't care which
thread it's called from. Don't assume this needs special-casing for the server's async
request handling; it doesn't, for the same underlying reason the MCP case didn't.

## `Command(resume=...)` as an invoke-time input is not the `Command(goto=...)` Decision 2 excludes — don't conflate the two

Decision 2 keeps `Command`-based `goto` routing out of the declarative path because a
*node* returning it embeds a routing decision in code no YAML could express. Resuming a
paused run via `graph.invoke(Command(resume=...), config=...)` is different in kind:
it's the *invoker* telling an already-started run how to continue, the same category as
the initial `{"messages": [...]}` input, not a node's own control-flow choice. Both
`cli.py`'s `run --resume` and `server.py`'s `/chat` (`resume` in the request body) use
`Command(resume=...)` this way — this is fine, expected, and not a violation of Decision
2, even though both use the literal `Command` class Decision 2 also mentions.

## When wrapping a tool generically (approval gates, or anything similar), call `tool.invoke(kwargs)`, not `tool.func(**kwargs)`

`framework/approval.py`'s gate calls the *original* tool via `.invoke()`, not by
reaching into `.func` directly. Every tool this framework builds itself happens to be a
`StructuredTool.from_function` (which does have `.func`), but a caller's own tool could
be any `BaseTool` subclass without one — `.invoke()` is the universal, public way to
call any resolved tool, and costs nothing extra here. Don't copy the `.func`-reaching
pattern into a new generic tool-wrapper without checking whether the tool it's wrapping
is guaranteed to have one.

## A wrongly-named `requires_approval` entry must raise, not silently no-op — this is the one place where the `skill_registry`-style leniency is the wrong call

Every other "declared but unresolved name" case in this codebase (`skill_registry`'s
unresolved skill names, `inlined_skills`') is deliberately lenient — a missing skill
degrades gracefully. `apply_approval_gates()` in `framework/approval.py` raises instead:
a misspelled or renamed tool in `requires_approval` would otherwise silently run
*without* the gate its own config claims exists, which is a materially worse failure
than a loud error at compile time — the difference between "missing a nice-to-have" and
"a safety gate someone believes exists doesn't." Don't reflexively copy the lenient
precedent into a new "declared name, maybe unresolved" case without checking whether
silently degrading is actually safe for that specific case.

## `StructuredTool.from_function` with a bare `**kwargs` function silently drops every argument — confirmed by hand, cost a real debugging session

`framework/tool_registry.py`'s A2A client tool originally had `def call(**kwargs)` with
no explicit `args_schema`. Confirmed by hand: LangChain infers a schema from that
signature with exactly one field, literally named `"kwargs"` — not "accept any
top-level key." A real call like `{"query": "hello"}` matched no field in that inferred
schema and silently resolved to calling `call()` with an empty dict — no error, no
warning, just wrong data reaching the function. A permissive `pydantic.BaseModel` with
`model_config = ConfigDict(extra="allow")` and *zero declared fields* has the identical
problem — `_parse_input()` internally computes the right dict, but the layer that
decides what to actually forward to `func` only forwards *declared* fields, checked by
reading `BaseTool._parse_input`'s real source, not guessed. The fix: build a schema
with the *real*, concrete field names via `pydantic.create_model(...)` — confirmed by
hand a schema with an actual declared field forwards correctly. If a future tool wraps
another callable generically without knowing its argument names ahead of time, this is
the trap to check for first, not assume `**kwargs` "just works" the way it does in
plain Python.

## An A2A tool's schema-fetch happens at *compile* time, not call time — the remote agent's server has to already be listening before the caller resolves it

`_resolve_a2a_binding` does a real HTTP `GET .../schema` when a config's tools get
resolved (mirroring MCP's `client.get_tools()` timing) — not lazily, on first call.
This is a real, load-bearing ordering constraint, not just a design note: two agents in
the *same* `--agents-dir`, one calling the other via `type: a2a`, can never work, because
`build_app()` compiles every agent in one loop *before* `uvicorn.run()` even starts
listening — the dependent agent's schema fetch has nothing to connect to yet. This is
why `examples/agents/memory-demo` (the provider) and `examples/a2a-consumer/a2a-demo`
(the consumer) live in *separate* directories, served by two separate `serve`
processes, the provider started first. True lazy resolution isn't a real fix either —
`bind_tools()` needs a schema before the model can even be asked to consider calling
the tool, so the schema fundamentally has to exist before any conversation happens.

## `compile_agent_graph`'s tool resolution has a `precomputed_tools` seam specifically to avoid resolving the same config's tools twice

`framework/server.py` needs a served agent's own resolved tools *outside* the compiled
graph too (to expose `a2a_skills` as directly-callable endpoints) — without a seam,
that means calling `resolve_agent_tools()` once for that purpose and `compile_agent_
graph()` would call it *again* internally, spinning up every MCP subprocess, indexing
every knowledge base, etc. twice per agent. `compile_agent_graph(..., precomputed_
tools=(tools, extra_system_messages))` lets a caller that already resolved a config's
tools hand them straight to compilation instead. If you're calling both
`resolve_agent_tools()` and `compile_agent_graph()` for the same config, always use
this seam — don't let the "just call both, it's simpler" instinct win, it's not simpler
once you count the duplicated MCP servers.

## Docker Compose's `network_mode: "service:X"` shares a container's network namespace — the real fix for `127.0.0.1` not crossing container boundaries

Sketched (not run — no Docker in this environment) in `docker-compose.yml`: `a2a-demo`'s
config hardcodes `url: http://127.0.0.1:8000/...`, which only reaches `memory-provider`'s
container if `a2a-consumer` has no network namespace of its own — `network_mode:
"service:memory-provider"` is the real Compose feature for this (the same mechanism
sidecar containers use), not something invented for this case. Without it, `127.0.0.1`
inside `a2a-consumer`'s own container means itself, not the other service — reaching
another service normally needs its *service name* as the hostname instead, which would
require the example's own config to be environment-aware. Sharing the network namespace
avoids that, at the cost of both containers now sharing one port space (documented in
the compose file: both ports are published on `memory-provider`, since `a2a-consumer`
has no network stack of its own to publish from).

## `guidebooks[].path` needed the same relative-path resolution `workers[].config` already gets — found live, by a real example, not by inspection

`config_schema.py`'s `_load_merged_raw` resolves `extends` and `workers[].config`
relative to the *loading file's* directory, but `guidebooks[].path` was never added to
that same treatment when `framework/guidebook.py` was built — every test up to that
point used an absolute (`tmp_path`-based) path, so a path relative to the config file's
own directory (`guidebooks/ops-triage.md`, exactly what a real config would naturally
write) silently resolved relative to whatever the *process's* cwd happened to be
instead, raising `FileNotFoundError` the instant the config was loaded from anywhere
else. If you add a new config field that names a file path, check whether it needs
this same directory-relative resolution before shipping it — "no test caught it" often
just means every test so far used an absolute path by construction, not that the
feature is actually path-independent.

## A guidebook's self-indexing forces a real embedding call immediately at graph-compile time — `knowledge_base.py`'s own construction doesn't

`framework/knowledge_base.py`'s `build_vector_store` only *constructs* an embeddings
client lazily — no real embedding API call happens until something actually calls
`.add_texts()`/`.embed_query()`, so an agent with `knowledge_bases:` compiles fine even
with no real embedding model reachable. `framework/guidebook.py`'s `_ensure_indexed`
is different: if the store comes back empty, it calls `store.add_texts(sections)`
*immediately*, during compilation — a real embedding call, not deferred. Confirmed by
hand building `examples/ops-triage`'s real config: it compiled fine with no pulled
embedding model right up until it had a `guidebooks:` entry, then failed at compile
time with a real Ollama error. Any test exercising a real (not `models=`-overridden)
compile of a `guidebooks:`-using config needs `framework.knowledge_base.init_embeddings`
faked the same way `test_knowledge_base.py`/`test_guidebook.py` already do — a
`knowledge_bases:`-only config doesn't need this until something actually retrieves.

## `find_root_cause`'s answer is only as good as the `active_entities` set it's given — confirmed live, not a hypothetical edge case

Live triage session: `active_entities = {checkout-service, payments-api}` (deliberately
not including `ledger-db`, since nothing paged directly on it) correctly returned
`payments-api`/`deepest_downstream` — exactly per the algorithm's own documented
semantics (it ranks leaves *within the given active set* only). But the *actual* root
cause, `ledger-db`, wasn't in that set at all, so the tool structurally couldn't name
it. This isn't a bug — `find_root_cause_tool`'s docstring already says it takes
`active_entities` as an input, not something it infers — but it's worth knowing before
trusting the tool's output uncritically: if the true failure point never generated an
alert of its own, the correlator will report the deepest node that *did* alert, not the
thing actually broken. The live model handled this correctly on its own (cross-checked
the correlator's output against raw tool evidence, reported the label verbatim per the
`audit_trail` skill's own rule rather than silently overriding it) — but a caller
building on this tool should know its output is scoped to what it was told is active,
not ground truth.

## Don't hardcode a specific embedding model name and assume a user has it pulled — ask, then adapt to whatever they actually got

`examples/ops-triage`'s configs originally named `nomic-embed-text`. Live-testing with
the user: they pulled `nomic-embed-text-v2-moe` instead (a different, real, valid
embedding model, just not the one asked for) — the configs needed updating to match
what was *actually* available, not the other way around. Same lesson as never assuming
a specific `ollama pull`ed chat model is present (already documented for `qwen3.8`
elsewhere in this file) — for a real live check, verify what the user actually has
before hardcoding a name into a committed example, and be ready to adjust the config
rather than asking them to pull a second model just to match a name picked in advance.

## A multi-layer allow/deny filter that composes each layer independently drops "explicit allow wins" for any layer that isn't the last one to run

§16's curated tool access has three layers (global policy, binding-level, agent-level),
and the first implementation applied each layer's own allow list only against that
same layer's own deny list — `_resolve_mcp_binding` checked `binding.allowed_tools`
against the global+binding deny set it computed, and a *separate*, later stage in
`resolve_agent_tools()` checked `config.allowed_tools` against `config.disallowed_tools`.
Unit tests passed (they exercised binding-allow-overrides-binding-deny and
agent-allow-overrides-agent-deny, each in isolation) but a **live** run — a real MCP
server, a real local model (`qwen3.8`/Ollama), a global policy denying a tool, plus
`allowed_tools:` on the agent naming that same tool — showed the model still had no
access to it. Root cause: by the time `resolve_agent_tools()`'s agent-level stage ran,
`_resolve_mcp_binding` had already dropped the tool entirely (global deny, no matching
*binding*-level allow) — there was nothing left in the list for the agent-level allow
to add back. "Explicit allow wins over deny" has to be evaluated against the union of
every deny source at once, not layer-by-layer, whenever an earlier layer can remove a
tool an outer layer never gets a chance to see again. Fixed by threading the agent's
own `allowed_tools` down into `_resolve_mcp_binding` itself (an `extra_allowed`
parameter), so the global+binding deny check also checks the agent-level allow before
excluding anything. The general lesson: layered filters that each independently decide
"drop or keep" are only correct if every layer that can drop a name also has visibility
into every allow list meant to override it — a later layer filtering an already-shrunk
list cannot un-drop something an earlier layer removed. Caught by a live, end-to-end
test that exercised all three layers *together*; the isolated unit tests, each
correct on their own, didn't have the shape needed to expose it.

## A LangGraph node's second parameter must be type-hinted `RunnableConfig`, not a plain `dict`, or `config` is never delivered

§15's `authorize` node reads `identity`/`workspace` from `config["configurable"]`, and
an isolated hand-check (a standalone `StateGraph` with one node accepting `(state,
config)`) confirmed by hand that this works — `configurable` really does arrive at any
node function with a second parameter. But the first real test wiring the actual
`authorize_node` into a real compiled graph failed immediately: `TypeError:
authorize_node() missing 1 required positional argument: 'config'`. The isolated
check's node happened to type-hint its second parameter `config: RunnableConfig`
without it mattering to the point being tested at the time; the real function used
`config: dict` instead, and that's the actual difference — LangGraph's `RunnableCallable`
inspects the parameter's *annotation*, not just its position or name, to decide whether
to inject `config` at all. A bare `dict` (or no annotation) isn't recognized as the
special config parameter, so LangGraph calls the node with only `state`, and the
second required positional argument is simply never supplied. Fixed by importing
`RunnableConfig` from `langchain_core.runnables` and annotating with the real type.
General lesson: when confirming a LangGraph node-calling convention by hand before
relying on it, match every detail of the real usage — including type hints — not just
the shape that happens to matter to whatever you're checking in the moment.

## `langsmith.utils.get_env_var` is `@lru_cache`'d — changing its env vars mid-process doesn't take effect until the cache is cleared

Confirmed by hand while building §9's LangSmith-tracing detection
(`framework.observability.langsmith_tracing_enabled`, a thin wrapper over the real
`langsmith.utils.tracing_is_enabled()`): setting `os.environ["LANGSMITH_TRACING"] =
"true"` and immediately calling `tracing_is_enabled()` again still returned the
*previous* (`False`) result. The function underneath, `get_env_var`, is decorated
`@functools.lru_cache(maxsize=100)` keyed on its own arguments (name/default/
namespaces) — not on the environment's actual current state — so a real env-var change
is invisible until `get_env_var.cache_clear()` runs. Every test in
`tests/test_observability.py` that touches `LANGSMITH_*`/`LANGCHAIN_*` env vars clears
this cache both before and after, so a cached value from one test can't leak into
another regardless of run order. Not an issue in a real deployed process — env vars are
normally set once at startup, before any tracing check ever runs — but a real trap for
any test suite that flips these vars mid-run without knowing this cache exists.

## `ToolNode`'s default `handle_tool_errors` re-raises in this installed langgraph version — confirmed by hand, not assumed from general LangGraph docs

Building §9's observability tests, a tool deliberately raising inside a real compiled
graph was expected to have its exception swallowed into a `ToolMessage` (a commonly-
described `ToolNode` behavior). Confirmed by hand this repo's pinned `langgraph==
1.2.11` does not do that by default: `_default_handle_tool_errors` calls `raise e`, so
the exception propagates all the way out of `graph.invoke()` itself — the test had to
be rewritten around `pytest.raises(...)` instead of asserting on a returned
`ToolMessage`. `on_tool_error` still fires correctly before that propagation continues,
so a callback-based observability handler still records the real error onto its span
regardless of whether the exception is ultimately caught. Worth reconfirming against
the actual installed version rather than assuming a specific error-handling default
from memory or generic docs — this is exactly the kind of detail that varies by
version and is easy to get backwards.

## `tool.ainvoke(body, config=None)` doesn't start a clean config — it inherits whatever ambient LangChain context happens to be active

Building §15's A2A identity propagation (`server.py`'s `/skills/{skill}` endpoint),
the original code passed `config=None` whenever no identity/workspace headers were
sent, on the reasoning that "no data to add" should mean "no config." Caught live: a
real local model (`qwen3.8`) calling a real `type: a2a` tool with no identity supplied
raised `PydanticSerializationError: Unable to serialize unknown type: <class
'function'>` — the endpoint's own `config=None` had inherited the *calling* agent's
own live Pregel runtime object (a dict genuinely containing live function/method
references, the same `__pregel_call`/`__pregel_send`/etc. keys already documented
elsewhere in this file) from LangChain's contextvar-based config propagation
(`langchain_core.runnables.config.var_child_runnable_config`) — because the live-check
harness ran both the calling agent and the "remote" endpoint in the same process/
thread (no second real `serve` process — this sandbox still denies binding a real
listening socket). Confirmed by hand with a minimal repro, isolated from any graph:
set an ambient config via that same contextvar, then call `tool.ainvoke(x, config=
None)` — it inherits the ambient dict verbatim; `tool.ainvoke(x, config={"configurable":
{}})` does not. Fixed by never passing `config=None`, always an explicit dict even when
empty. General lesson: `config=None` is not "no config" to a LangChain `Runnable` — it
means "whatever's ambient," and any endpoint that could ever be reached from inside
another already-running LangChain call (which a same-process A2A-style dispatch is a
completely ordinary way to end up doing) needs an explicit, real config to guarantee
isolation, not a `None` that's silently correct only by accident of caller context.

## `PostgresSaver.setup()`/`PostgresStore.setup()` must be called explicitly — the opposite of `SqliteSaver`, confirmed by reading both docstrings side by side

Building v0.7's Postgres-backed checkpointer/`Store`, it would have been easy to
assume both backends behave like `SqliteSaver` — no explicit setup call needed,
tables created automatically on first use, since that's exactly what `SqliteSaver.
setup()`'s own docstring says ("should not be called directly by the user ... called
automatically when needed"). Checked the Postgres equivalents directly rather than
assuming they matched: `PostgresSaver.setup()`/`PostgresStore.setup()`'s docstrings
both say the literal opposite — "MUST be called directly by the user the first time
[checkpointer/store] is used." Both are idempotent (each checks its own migrations
table before doing anything), so calling `.setup()` unconditionally on every process
start is correct, not just tolerated — `framework/cli.py`'s `_checkpointer_context`/
`_store_context` do exactly that on their Postgres branches only (SQLite/in-memory
never call it, matching each backend's own real requirement). General lesson: two
backends implementing the "same" interface (`BaseCheckpointSaver`, LangGraph's
`Store` base) can still have genuinely opposite setup requirements — read the
specific backend's own docstring, don't assume behavior transfers from a sibling
implementation just because the public interface looks the same.

## This sandbox has `libpq`'s client tools but not a real Postgres server binary — confirmed by hand, not assumed

Verified while trying to live-test v0.7's Postgres checkpointer/`Store`: `psql`/
`initdb`/`pg_ctl` are all present (`/opt/homebrew/bin/*`, symlinked from the `libpq`
Homebrew formula), but running `initdb` for real fails with `program "postgres" is
needed by initdb but was not found` — `libpq` bundles only client-side tools
(`pg_dump`, `pg_restore`, `psql`, etc.), never the actual `postgres`/`postmaster`
server daemon. No Homebrew `postgresql@*` formula is installed at all. This is the
same class of environment constraint already documented here for Docker (not
installed) and real listening sockets (`bind()` denied) — a real, confirmed limit on
how live a Postgres-backed feature can be verified in *this* sandbox, not a reason to
skip trying before concluding it. The honest ceiling reached instead, same pattern as
OIDC's "can't get a validly-signed token without a real IdP login": real unit tests
against the actual backend classes with only `from_conn_string` itself swapped (same
"swap only the real-network step" pattern as this repo's other tests), plus a fully
real, unmocked connection attempt against a genuinely unreachable host — confirmed by
hand to fail with a clean `psycopg.OperationalError`, proving the code reaches real
connection logic and fails correctly, not that it's broken before it even tries.

## `TestClient`'s default re-raises a server-side exception into the test process — it does not return the real HTTP 500 a genuine client would see

Writing a regression test for §15's `authorize` node raising when a gated tool is
called with no identity supplied, the first version asserted `response.status_code ==
500` after a plain `TestClient(app).post(...)` — the request never returned a
response at all; the `ValueError` propagated straight out of `client.post()` into the
test itself, failing the test with an unhandled exception instead of a status-code
assertion. `TestClient`'s default (`raise_server_exceptions=True`) is a debugging
affordance — it surfaces the real traceback in-process rather than swallowing it into
a generic 500, which is convenient when you're debugging but wrong when the test's
actual point is confirming what a real deployed client would receive. Fixed by
constructing that one `TestClient` with `raise_server_exceptions=False`. General
lesson: when a test's assertion is specifically about HTTP-level behavior (status
code, response body) rather than "does this raise," construct the client to match —
`TestClient`'s default optimizes for the latter, not the former.

## A feature can be fully built, fully tested, and never actually run outside a test — check the real entry points, not just the function signature

Migrating `ReliabilityTracker` onto `Store` (§14, v0.7), the plan was "add a `store=`
parameter, done." Checking where the real CLI/`serve` paths actually construct a
`ReliabilityTracker` to pass it turned up nothing at all — `compile_agent_graph`
already accepted and threaded `reliability_tracker` correctly (confirmed: it flows all
the way to `model_router.py`'s `is_open()` call), but grepping `cli.py`/`server.py`
found zero construction sites. Every test exercising it did so via direct
`reliability_tracker=` injection — a real, working, thoroughly-tested feature that had
literally never executed once in the actual CLI or server process. The signature
being correct and the tests passing said nothing about this; only grepping the real
entry points for an actual constructor call did. General lesson: "is this wired up"
is a different question from "is this built and tested" — a parameter accepted
everywhere it needs to be doesn't mean anything upstream ever supplies a real value,
and the only way to know is to trace the real call sites, not read the function
signature and assume.

## `ReliabilityTracker`'s read/write asymmetry (fallback writes, router only reads) is intentional, not a bug — confirmed against the module's own stated design before "fixing" it

Wiring `ReliabilityTracker` into `server.py` for real, the natural next question was
"does `model_router.py` ever call `record_success`/`record_failure` on the tracker it
reads via `is_open()`?" — it doesn't; only the static fallback path
(`wrap_with_tracked_fallback`, used by `model:`+`fallback_model:`) ever records
anything. Before treating this as a bug, checked `framework/reliability.py`'s own
module docstring: "fed by fallback's error-observation point, read by the router" —
stated as the design from the start, not an oversight. It's a deliberate cross-agent
signal: one agent's static fallback observing a real failure informs a *different*
agent's `model_router` decision, if they share one tracker — confirmed for real, live,
against real local models: a `flaky-agent` with a genuinely nonexistent `ollama` model
as primary recorded a real failure via its fallback; a separately-compiled
`router-agent`, with its own independent tracker instance sharing only the same real
`Store`, correctly skipped that exact `(provider, model)` pair despite a tag match
that would otherwise have picked it. General lesson: an apparent read/write asymmetry
in a shared-state mechanism might be the actual design, not a gap — check the
component's own stated intent before "completing" it into something it was never
meant to be.

## `PGVector` self-manages its own setup at construction — the opposite of `PostgresSaver`/`PostgresStore`'s explicit-`.setup()` requirement, confirmed by hand rather than assumed from the sibling integrations

Building v0.8's `pgvector` `knowledge_base.py` backend, the natural assumption after
v0.7's `PostgresSaver`/`PostgresStore` work was "another Postgres integration, so it
probably also needs an explicit `.setup()` call before first use." Checked instead of
assuming: `langchain_postgres.PGVector.__post_init__` calls `create_vector_extension()`/
`create_tables_if_not_exists()`/`create_collection()` automatically, every time
construction happens (all three idempotent `CREATE ... IF NOT EXISTS`-shaped
operations) — there is no separate setup method at all, the literal opposite of what
v0.7 found for the checkpointer/`Store`. General lesson, now with three data points
(`SqliteSaver` self-manages, `PostgresSaver`/`PostgresStore` require explicit setup,
`PGVector` self-manages again): **integrations sharing a backend (here, "talks to
Postgres") are not guaranteed to share a setup convention — the pattern doesn't even
hold consistently within "the Postgres-backed things in this one repo."** Check each
one by reading its own source/docstring, never infer from a sibling that happens to
share a database engine.

## `langchain_postgres.PGVector` needs `postgresql+psycopg://`, not the bare `postgresql://` this project's other Postgres integrations accept — a real SQLAlchemy driver-resolution mismatch, not a typo

Testing the new `pgvector` backend with the exact same `postgresql://...` connection
string shape `--checkpoint-db`/`--store-db` (§5/§13, v0.7) already accept produced
`ModuleNotFoundError: No module named 'psycopg2'` — not a connection failure, a
missing-package error, from code that never got far enough to attempt a real
connection. Root cause: `PGVector` builds a plain SQLAlchemy engine via
`create_engine(url=connection)`, and SQLAlchemy's own bare `postgresql://` scheme
defaults to the `psycopg2` DBAPI — a package this project has never depended on. The
checkpointer/`Store` backends never hit this because they use `psycopg` (v3) directly,
with no SQLAlchemy layer in between at all. Confirmed by hand that
`postgresql+psycopg://` (SQLAlchemy's explicit dialect string for psycopg v3) gets
past driver resolution and reaches real connection code, failing with a genuine
`psycopg.OperationalError` against an unreachable host — the same honest failure
shape every other Postgres-backed piece of this project already produces. Fixed by
normalizing the bare scheme internally (`_normalize_pgvector_connection_string`)
rather than making every `connection_string:` author learn a SQLAlchemy-specific
detail just to reuse the same URI they already write elsewhere in this same config.
General lesson: when one library in a stack adds a new abstraction layer (here,
SQLAlchemy, introduced only by this one integration) over a connection mechanism
other parts of the same codebase already use directly, don't assume the *same
connection string* works identically through both — the new layer can have its own
resolution rules the direct path never exercised.

## `pypi.apple.com` is not a pure pass-through mirror of public PyPI — some of this project's exact pins don't exist on public PyPI at all

Sanity-checking the built wheel installs cleanly, `python3 -m pip install
--index-url https://pypi.apple.com/simple dist/langgraph_agent_framework-*.whl`
initially failed to resolve `langchain-google-vertexai==3.2.4` — looked at first like
a real gap in what `pypi.apple.com` serves. It wasn't: the system `pip` in use was
version 21.2.4 (Xcode's bundled Python 3.9, ~2021-era), and upgrading it to 26.0.1
resolved that pin immediately, against the identical index, with no other change —
confirming this was a legacy-client incompatibility, not a missing package. But a
*separate* check, run with no `--index-url` at all (straight to real, public PyPI),
turned up something that held up: public PyPI's own version history for
`langchain-core` tops out around `0.4.0.dev0` — nothing resembling `1.6.3`, the exact
pin this project has resolved successfully against `pypi.apple.com` for its entire
duration. So `pypi.apple.com` genuinely does serve at least one package (very likely
more of the fast-moving LangChain/LangGraph ecosystem this framework depends on)
under a version number the real open-source project has never released — an
Apple-internal build/fork sharing the public name, not a cache of it. Confirmed by
direct evidence (a live query against real `pypi.org`), not inferred. Practical
consequence: **this project's exact pins are not resolvable outside an Apple
network at all** — building it there needs re-resolving dependencies against public
PyPI from scratch (real version differences, potentially real API differences, not
just an index-URL swap), a genuinely separate piece of work this repo hasn't done.
Don't write "swap the index URL to build outside Apple's network" into a comment or
doc again without confirming the exact pins actually exist on the target index first
— the assumption that an internal PyPI proxy is always a strict superset/mirror of
the public one is exactly the kind of thing to check, not assume, same as every
other "confirmed by hand" entry in this file.

## A container runtime's own DNS relay can be dead while outbound DNS itself works fine — and the fix has to live in the entrypoint, not the Dockerfile

Deploying this framework's own image (plus Libby's/Opie's, `platform-agent-infra`)
under `vessel`, every hostname resolution *inside a running container* failed with
`[Errno -3] Temporary failure in name resolution` — including `apple.com`, a
hostname that definitely resolves, ruling out "the target doesn't exist" as the
explanation. Confirmed by hand: `/etc/resolv.conf` inside the container pointed at
vessel's own DNS relay address for that network (`192.168.64.5` here), and nothing
was listening there — but pointing `/etc/resolv.conf` at a real public resolver
(`1.1.1.1`) directly, from inside the same container, resolved real hostnames
correctly (both A and AAAA records) in milliseconds. So outbound UDP/53 itself was
never blocked; only the runtime's own relay was dead. The fix could not go in the
`Dockerfile` as a `RUN echo 'nameserver 1.1.1.1' > /etc/resolv.conf` — container
runtimes bind-mount that file fresh at container *start*, so a build-time edit gets
silently overwritten the instant a real container actually runs, which would have
looked like the fix "not working" for a completely different reason than the actual
bug. `docker-entrypoint.sh` (repo root) patches `/etc/resolv.conf` and then
`exec "$@"`s the real command — every downstream image's own `ENTRYPOINT` needs to
invoke this script first, not `langgraph-agent` directly, or that specific
container silently reinherits the broken relay even with a fixed base image
underneath it. General lesson: when a container's network calls fail, check whether
the *relay/proxy the runtime injects* is reachable before concluding the network
itself is unreachable — those are different failures with different fixes, and the
wrong diagnosis (assuming it's a build-time or registry problem) can burn a long
session before the actual layer (a bind-mounted runtime file) comes into view.

## `host.docker.internal` being documented as real doesn't mean it resolves on every install — confirmed false here, the hard way

A container's own vendor docs (`vessel-desktop-doc`'s `networking.md`) stated
`host.docker.internal` forwards to the host's loopback interface, in both native and
compat mode — reasonable to treat as settled. Live-testing Libby's real `/chat`
endpoint against a host-native Ollama surfaced `httpx.ConnectError: [Errno -3]
Temporary failure in name resolution` trying to reach that exact hostname. Root
cause: `host.docker.internal` is not a separate mechanism from ordinary DNS — it's
just a special record the same broken relay above is supposed to answer, so on an
install where that relay never starts, the record never resolves either, regardless
of what the docs say about the *feature* existing. The general DNS fix (a real
public resolver in `/etc/resolv.conf`) does not fix this specific case — a public
resolver has never heard of `host.docker.internal`, only the vendor's own relay
would ever know it. The real, working fix for reaching a host-native service from
inside a container on an install like this: dial the bridge network's gateway IP
directly (confirmed reachable — a real connection-level response, not a timeout),
bypassing DNS entirely. General lesson: a hostname being *documented* to resolve in
a given environment is not the same claim as it *resolving on this particular
install* — verify the specific claim live before relying on it, the same "confirmed
by hand, not assumed" standard this file already holds every other environment
claim to.

## A local model's structured-output reliability fix for one model doesn't transfer to a different model, even for the exact same task and the exact same fix

The supervisor's `next`-field system prompt (naming every valid worker exactly, see
the earlier `qwen3.8` entry in this file) was built and confirmed against `qwen3.8`.
Swapping the backing model to a different one (`Qwen3.5-9B-MLX-4bit`, via oMLX) hit
the *same class* of failure again with that exact fix already in place: it returned
`'dns'` instead of the required `'dnswatch'` — a plausible abbreviation, not a
hallucinated field, and a different failure shape than what motivated the original
fix (a full sentence or a computed answer in the field). Confirmed the existing
safeguard was insufficient, not absent, before changing anything. Fixed by
strengthening the same prompt: quoting every valid value and explicitly instructing
"copy one of them verbatim — do not abbreviate, shorten, or paraphrase" — confirmed
live afterward that the exact same previously-failing request now routes and
resolves correctly. **A second, different failure shape on the same model was left
deliberately unfixed**: final-answer synthesis (no fixed vocabulary involved) was
malformed in roughly a third of live repeated identical requests — once a literal
unfilled template placeholder (`"[list of available files here]"`), once leaked
internal reasoning text in the answer field itself. Decided not to chase this with
further prompt engineering, since there's no small fixed set of correct values to
enumerate and enforce the way `next` has — documented as an accepted reliability
ceiling for this model on this task shape instead (`platform-agent-infra/PROJECT.md`
§6). General lesson, extending this file's existing "reliability isn't one number"
entry: it isn't one number *per model* either — a fix proven against one model, for
one task shape, is a hypothesis to reconfirm, not a guarantee, the moment either the
model or the task shape changes.

## `OpenAIEmbeddings` tries to pre-count/truncate via `tiktoken` keyed on the model name — breaks immediately against any server serving a model `tiktoken` has never heard of

Pointing `langchain_openai.OpenAIEmbeddings` at oMLX's `/v1/embeddings` (a real,
working OpenAI-compatible endpoint, confirmed via raw `curl` first) with
`model="all-MiniLM-L6-v2-4bit"` raised before the request ever left the process —
`tiktoken` has no encoding for that name, since it's a real HuggingFace/MLX model id,
not an OpenAI one. `check_embedding_ctx_length=False` (a real field — confirmed via
`OpenAIEmbeddings.model_fields`, not `inspect.signature(__init__)`, which
under-reports fields on a pydantic-generated `__init__`) skips this pre-count
entirely and goes straight to the real HTTP call, which worked immediately once this
was set — same result as the raw `curl` bytewise. General lesson, same shape as this
file's other "any OpenAI-compatible server" entries: the *endpoint* being
OpenAI-compatible doesn't mean every client-side convenience feature built on
`tiktoken`'s specific knowledge of *OpenAI's own* model names transfers cleanly —
check for a way to disable that feature rather than assuming the model name needs to
be an exact tiktoken-known string.

## `sse_starlette.EventSourceResponse` separates SSE blocks with `\r\n`, not a bare `\n` — a naive `"\n\n"` search on the client silently finds nothing, ever

Building §17's static chat UI, the browser-side SSE parser searched
`buffer.indexOf("\n\n")` to find block boundaries — reasonable-looking, since every
terminal dump of the raw stream (`curl -N` against both oMLX directly and this
framework's own `/stream` endpoint) *visually* looked like plain blank lines between
events. It wasn't: confirmed by reading `sse_starlette/sse.py` directly rather than
trusting the terminal rendering, `EventSourceResponse.DEFAULT_SEPARATOR = "\r\n"`, so
real blocks are joined by `"\r\n\r\n"` — a string that never contains the literal
substring `"\n\n"` (its four characters are `\r`, `\n`, `\r`, `\n`; the only adjacent
pairs are `\r\n` and `\n\r`, never `\n\n`). Most terminals render a trailing `\r`
invisibly, so `curl`'s output looked identical either way — the bug was invisible at
the exact point it would have been easiest to catch by eye. The failure mode this
produced was worse than a crash: the buffer just grew silently, no block boundary
ever matched, so zero `token`/`done` events ever fired — no console error, no server
error (the request completed normally, 200 OK, real bytes transferred), the "Send"
button correctly re-enabled once the connection closed (the outer read loop's `done:
true` still fires independent of whether any inner block was ever parsed), and the
assistant's message bubble just stayed empty forever. Confirmed by hand this was
client-side, not server- or model-side: Chrome DevTools' own dedicated **EventStream**
tab (a separate parser DevTools runs against the raw network traffic, independent of
the page's own JS) showed the real `token`/`done` events arriving correctly on the
wire, at the same time the page's own rendering showed nothing — proof the bytes were
fine and the bug was specifically in how the page consumed them. Fixed by normalizing
`buffer += decoder.decode(value, { stream: true }).replace(/\r\n/g, "\n")` immediately
after each chunk, before any block-splitting logic runs. General lesson: when hand-
parsing a wire protocol that allows multiple valid line-ending conventions (SSE's spec
allows `\r\n`, `\r`, or `\n`), verify the *actual bytes* a specific server
implementation sends — a terminal's own rendering of "looks like a blank line" is not
evidence of which byte sequence produced it, and a silently-wrong separator produces
no error at any layer, just a client that receives everything and displays nothing.

## A multimodal image block survives structurally in a `ToolMessage` but never reaches the model once serialized into the OpenAI-compatible wire format — confirmed on a real vision model, not assumed from the API docs

Investigating whether a native tool could return a sampled image for a vision-capable
local model to describe (a real design question for a consuming project's own
ingestion pipeline), two genuinely separate things needed checking by hand rather than
assuming either way: does `ChatOpenAI` accept real multimodal message content at all,
and does a *tool's own return value* survive as one. Confirmed the first works
cleanly: a plain `HumanMessage` with a `{"type": "image_url", ...}` content block,
sent to a real local VLM (`Qwen3.5-9B-MLX-4bit` via oMLX, this framework's `provider:
openai`), correctly answered "red" for a real, generated solid-red test image — a
verifiable ground truth, not a lucky guess. The second is where it breaks: a real
tool returning `[{"type": "image_url", ...}]`, wrapped in a real `ToolMessage`,
*does* preserve that content block correctly on the Python side (matches this
project's own documented allowed-`type` list for `ToolNode`'s content pass-through) —
but the model's *next* call, given that exact message history, doesn't see an image
at all. Confirmed by inspecting the model's own reasoning text directly rather than
just the final answer's shape (same "don't trust output shape alone" discipline this
file already documents elsewhere): it explicitly described the tool's response as
empty. This mirrors a real, documented limitation of the actual OpenAI Chat
Completions API — tool/function-role message content is specified as text/JSON, not
multimodal — which an OpenAI-*compatible* server can reasonably inherit without
advertising it anywhere. General lesson: "the object survives correctly in the
Python message class" and "the model actually receives it" are two different claims
for any content type that isn't plain text, and the gap between them is exactly the
serialization step from a LangChain message object to that specific API's real wire
format — check both ends by hand, especially for a `ToolMessage` specifically, not
just whichever message role happened to be convenient to test first.

## A supervisor's FINISH step that writes the answer into the instruction field returns instructions — found only by tracing steps, and the exact prompt wording mattered

`SupervisorDecision.task` is the instruction for a worker when routing, and the final answer when `next` is FINISH,
and `supervisor_node` returns it verbatim as the last message. Against a local 9B model, repeated runs of "What
files do you have access to right now?" gave final answers like "List all files currently accessible to the user,
including their names, paths, and sizes", "Provide the final answer listing the accessible files", and "Explain that
the content of 'notes.txt' cannot be read..." — instructions, the kind the supervisor writes *to a worker*. In one run
the worker had already returned a correct listing; the FINISH step overwrote it. In others the supervisor finished at
step one without asking any worker, and invented an answer ("a variety of files including documents, spreadsheets,
presentations, and code repositories") or gave a false one ("I currently do not have access to any files"). The
first measurement only counted exact echoes of the question and saw almost nothing; the failure was a family, and it
only showed up by reading every step of the run (`graph.stream(..., stream_mode="updates", subgraphs=True)`, noting
for each supervisor step the `next` and `task`). Across 44 runs of three prompts, 11 had a finish defect (an
instruction as the answer, or finishing with no worker consulted) and 23 were strictly correct.

Fixed by stating in the supervisor's prompt what FINISH's `task` must be (the reply the user will read, in the
supervisor's own voice, never an instruction or a repeat of the question) and that it must not finish before a worker
has answered unless none is needed. Verified against the real code: 0 of 44 defect runs, 36 of 44 strictly correct
(p = 0.0005 and 0.006 against the baseline). Two cautions worth keeping. First, a fix tested as a scratch patch is not
the same as the integrated edit: rewording the same rules more cleanly, instead of using the text that was measured,
gave 3 of 44 defects and 29 of 44 correct, so the prompt must be byte-for-byte what was validated, and the regression
test pins its key phrases. Second, this is a prompt mitigation: the answer still travels in `task`, so a model that
ignores the rule reproduces the problem; a dedicated final-answer step would fix it structurally. In the same runs a
worker's bad tool argument (an invented path, `/`) raised and, because `ToolNode` re-raises by default, ended the whole
conversation — a separate defect, recorded in `PROJECT.md`.

## A model's bad tool argument should be a tool result, not a crash — but only for an exception type you name

`ToolNode` re-raises a tool's exception by default (an earlier entry in this file confirms it), so when a worker passed
a path it had invented (`'Artists'`, `/`, a file that was only in a stale index) the tool raised `ValueError` and the
whole conversation died; in `serve` that is an HTTP 500. It was sporadic enough to miss: 1 crash in the first handful of
runs, 0 in many, 4 in 44 in one batch, and it got more likely once a better supervisor prompt made the model consult
workers (and so call tools) more often. Catching every exception (`handle_tool_errors=True`) would fix the crash and be
wrong, because a real bug in a tool would then be shown to the model as if its arguments had been bad, and it would
retry in a loop. Instead `framework/tool_errors.py` adds `ToolInputError` (a `ValueError` subclass, so existing
`except ValueError` still works), and both `ToolNode`s are built with `handle_tool_errors=tool_input_error_message`.
LangGraph reads the exception type from that handler's first-parameter annotation and catches only that type, which is
what makes this safe; plain exceptions still propagate (a test pins both). On a prompt that invites a bad path ("Show me
what's inside the Artists folder."), 6 of 6 runs crashed before and 0 of 6 after, and every answer said the folder did
not exist and named the real ones. The message is the whole mechanism, so make it say what is valid: Libby's tools
list the entries of the nearest folder that does exist, cap the list, skip hidden files, and only ever list inside the
media root, so a traversal attempt like `../sibling` reveals nothing above it.

## A supervisor chooses workers on their names alone unless you give them descriptions — and the description costs a little elsewhere

Found with a real agent (Qwen3.5-9B via oMLX) whose workers were `libby-files` and `libby-media`. A question about
what tenant documents say went to `libby-files` in 12 of 12 runs (0 of 12 correct); that worker cannot read documents,
said so, and the user got a refusal after 60 s. The supervisor prompt named the workers and nothing else, so a name
was the only evidence it had. Renaming the search worker `libby-search` helped a little (first routing correct 18 of
27, from 10 of 27). `WorkerConfig.description` is appended to the supervisor prompt (and only when set, so an agent
without descriptions gets the validated prompt byte-for-byte).

Measured on first routing decisions: 44 of 45 correct on the questions the wording was tuned on, and **22 of 24 on
eight new ones, against 14 of 24 without descriptions**. Two cautions. (1) The first wording raised the step-one
`FINISH` defect from 0 of 48 to 4 of 48 (the supervisor answers from its own knowledge and invents a folder list); a
closing sentence in the appended block, "A question about what these workers cover needs one of them to answer it.",
brought it to 2 of 128 against 0 of 128, which this sample cannot tell apart from no change. Re-measure that count
after any wording change, not only the routing accuracy. (2) A description that says what a worker cannot do
("cannot read inside documents") did more for routing than one that said only what it can.

How it was measured: `graph.stream(..., stream_mode="updates")` and read `scratch.next` from the first `supervisor`
update, so a routing trial costs one model call instead of a full run.

## Streaming model tokens to a page shows a supervisor's JSON — and never shows its answer

The chat UI used `stream_mode="messages"`, which forwards every model token from every node. A supervisor's model
produces structured output, so the page filled with `{"next": "libby-media", "task": "..."}` and then
`{"next": "FINISH", "task": "<the answer>"}` as text. The second block is the worse one: on FINISH the answer exists
*only* inside that decision's `task`, so there is no clean text to show and filtering supervisor tokens would have
removed the answer with the noise. The fix is not in the page. `/stream` has an `events` mode that reads
`stream_mode="updates"` with `subgraphs=True` and translates (`framework/stream_events.py`): a supervisor update with
`scratch.next` set is a `route`, with `FINISH` it is the `answer`; `AIMessage.tool_calls` are `tool_start`, a
`ToolMessage` is `tool_end` (`ok` from its `status`), and a worker's closing text is a `worker_note`. Two details that
would have shipped wrong: a worker subgraph reports its messages to the parent *again* under its own name, so the
translator remembers which workers it saw and skips the repeat; and a step with no `messages` key (an `authorize`
node, an `__interrupt__`) must be skipped or handled, not indexed.

Tested three ways because each catches something the others cannot: unit tests on hand-built messages; a real compiled
supervisor streamed through the translator (and mutation-checked: removing the repeat-skip or the FINISH rule fails
tests); and a real agent with real tools, whose events showed a worker retrying `list_directory` six times
against a path its tool kept rejecting (the cause was a symlinked test root, not the model), a loop the old page would
have hidden entirely. The page's script was run under Node against a
recorded event stream with a hand-written DOM stub, which checks what is drawn and in what order but not how it looks:
nobody has yet opened this page in a browser.

## A subgraph reports its whole history to its parent at every level — so streaming a nested agent repeats everything unless you deduplicate

The first events translator was written and tested against a one-level supervisor, and it looked right. Run against a
real three-level agent (`opie` ��� `network` → `dnswatch`) it showed the same worker note five times and every tool call
twice, attributed to `network` rather than `dnswatch`. Printing the raw `updates` stream with `subgraphs=True` showed why:
when a subgraph finishes it emits one update to its parent, under its own node name, containing the **entire** message
history so far, and its parent does the same to *its* parent, so each message arrives once per level. An interrupt is
likewise reported by every level it passes through (three times for three levels). Fixes in `framework/stream_events.py`:
remember emitted message ids and never emit one twice; skip an update whose node is a subgraph already seen, at any depth;
attribute to the innermost namespace entry; emit an interrupt once; and treat a nested supervisor's hand-off as a `route`
and its finish as that worker's report, since only the top-level supervisor's finish is the answer. The regression test
uses the existing three-level fixture and the interrupt-and-resume path with a new translator per call, as the server does.
General lesson: a stream tested only at one level of nesting has not been tested; the real consumer here was the second
agent in the dropdown, which nobody had tried.

## Worker tool calls in a subgraph are emitted with the correct namespace

The structured events translator was tested on one-level and three-level supervisors, and the translator correctly
emits `tool_start` and `tool_end` for worker tool calls (found by running a real compiled supervisor whose worker
made a tool call and verifying the events were in the translated stream). The events are attributed to the innermost
worker namespace, not the supervisor. This matters because a proxy that consumes the structured events stream must
not break on subgraph events — a router agent must forward them as-is, not try to re-translate them.

Also found by the same run, unrelated to streaming: that agent's DNS tool failed inside its container
(`[Errno -3]`), which no host-side test could show. A smoke test that checks a tool's *result*, not that something
replied, is what exposed it (`platform-agent-infra/scripts/smoke.py`).

## A resolver that worked on one network can be blocked on another — and the container's default gateway answered on both

The DNS entry above concluded "outbound UDP/53 itself was never blocked" from one test on one network, and the entrypoint hardcoded
`nameserver 1.1.1.1`. It worked for a day, then every hostname lookup inside the containers failed again (`[Errno -3]`) with
`/etc/resolv.conf` correctly saying `nameserver 1.1.1.1`, which looked like the entrypoint not running. It was running. Probing from
inside the container (`platform-agent-infra/scripts/dns-probe.py`, one real DNS query per server) showed on that network: UDP/53 to
1.1.1.1 and 8.8.8.8 **time out**, TCP to the same addresses **connects**, and the host's own resolvers and the vessel bridge gateway
(`192.168.64.1`) **answer in 10 to 70 ms**. So this was neither vessel nor the entrypoint: the network allows only its own DNS, and a
conclusion drawn on another network did not travel. What was `[Errno -3]` for a hostname the host resolves fine was a reachability
question for a specific server, answerable only by asking that server from where the container is.

The entrypoint now writes the default gateway first (it forwards to whatever the host uses, so it follows the host between
networks), `1.1.1.1` as a fallback, and `options timeout:2 attempts:2` so a dead first server costs seconds, not ten; `DNS_SERVERS`
overrides. Caveat kept honest: that the gateway answers DNS is one observation on one machine, not a documented
property of vessel. The regression that let this hide for a day: Opie's own tests run on the host and cannot see a container's
resolver; only a check of the DNS tool's *result* from the deployed container (`smoke.py`) caught it.

That first gateway fix then failed in the deployed container, and for a reason its tests were built to be blind to. It found the
gateway by running `ip route`; the republished base image has **no `ip` command** (`command -v ip` prints nothing), so the gateway
was silently skipped and the file held only `nameserver 1.1.1.1`, which is blocked on that network: the same failure as before. The
tests passed because they put a stub `ip` on the PATH. What gave it away was the failure time: the lookup now gave up after
about 4 s instead of 10 s, which is `timeout:2 attempts:2` applied to a single server where two had been written. Confirmed by
reading the container's `/etc/resolv.conf` (one `nameserver` line plus the options) and `command -v ip`. The entrypoint now reads
the gateway from `/proc/net/route` with shell builtins, and its tests run with an **empty PATH** on the kernel's real file format,
so "it only uses what the image has" is a property of the test, not a hope. General lesson: a test that stubs a tool proves the
script works when the tool exists; for a script that runs in a minimal image, test it with the tools gone.

## Pushing

Each of the five sibling repos has an `origin` on Forgejo (`git.wondernet.work/agent-platform/<repo>`); `git status -sb` shows how far `main` is ahead, and nothing pushes automatically. Commits push directly to `main` — no review, but CI runs on every push (the monolithic `build.yml` in `platform-agent-infra` tests ~392 unit tests then builds all three images). **All five repos are private.** This repo is the one planned to go public eventually, **but not this repository or its history**: the git history contains Apple-internal hostnames (`pypi.apple.com`, `docker.apple.com`) and a personal folder name used in a test fixture. The public version is a fresh-history export with the internal references removed (`../platform-agent-infra/PROJECT.md`, "Plan: a public release of the framework"); never change this repo's visibility.

## Entrypoint DNS fix (v0.28, 2026-12-27)

`docker-entrypoint.sh` must only touch `/etc/resolv.conf` when `FIX_DNS` is explicitly set. The buggy version had the write block `{echo "nameserver $server"; ...} > "$resolv"` inside the `if [ -z "$servers" ]` conditional (which checks if DNS_SERVERS is empty), but outside the outer `if [ -n "${FIX_DNS:-}" ]`. When `FIX_DNS` was unset and `DNS_SERVERS` was empty, the for loop wrote nothing but `echo "options timeout:2 attempts:2"` still ran, overwriting Docker's injected resolv.conf with only `options timeout:2 attempts:2` and zero nameservers. Every container start destroyed DNS.

The fix moves the write block outside the inner `if [ -z "$servers" ]` but keeps it inside the outer `if [ -n "${FIX_DNS:-}" ]`. The correct nesting:

```sh
if [ -n "${FIX_DNS:-}" ]; then          # outer gate
  servers="${DNS_SERVERS:-}"
  if [ -z "$servers" ]; then             # inner gate — gateway detection
    # ... read /proc/net/route ...
    servers="${gateway:+$gateway }1.1.1.1"
  fi
  {                                       # write — inside outer, outside inner
    for server in $servers; do echo "nameserver $server"; done
    echo "options timeout:2 attempts:2"
  } > "$resolv"
fi
```

When `FIX_DNS` is unset (the normal case in deploy.sh), the entire block is skipped and Docker's injected DNS is preserved. When `FIX_DNS=1` is set, DNS_SERVERS overrides are used if provided, otherwise the gateway is auto-detected and written.

## Route event `agent` field (v0.29, 2026-12-28)

`EventTranslator` now includes `"agent"` in route events when constructed with an agent name. The translator extracts it from `namespace[0]` if not provided, so proxies don't need manual tagging. Route events are: `{"worker": chosen, "task": text, "agent": self.agent}` (agent omitted when empty for backward compatibility). The server passes `EventTranslator(agent=name)` in `server.py`. This is the correct layer for the abstraction — the translator owns the event format, proxies just relay.

