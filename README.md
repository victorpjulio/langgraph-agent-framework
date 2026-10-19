# langgraph-agent-framework

A no-code, config-driven framework for building and running agents — LangGraph for
orchestration, LangChain for the model-provider layer, so the same agent config can
target Claude, GPT, Gemini, Bedrock, or a local model by editing YAML, not code.

Each agent is a directory: `config.yaml`, an optional colocated `tools.py` exposing a
`TOOLS` list of native LangChain tools, and an optional `skills/` directory. This
framework ships no agents of its own — bring your own under an `agents/` (or
`examples/agents/`) directory. Status, milestones and decisions live in
[`PROJECT.md`](PROJECT.md); the architecture and per-component design are in
[`docs/design.md`](docs/design.md); this file covers configuring and running what's built.

**Not a hosted product.** The built artifact is a plain Python package —
`pyproject.toml`'s `packages = ["framework"]` — usable standalone (the `langgraph-agent`
console script, including its `serve` subcommand — a real HTTP server, just not a
separately-packaged one) or embedded (`import framework` in your own process). No
Docker image, no managed hosting; `examples/`, `skills/`, `templates/`, `docs/` are
dev/demo scaffolding excluded from the wheel, not part of what ships.

## Install & use

One built artifact, three ways to run it:

```mermaid
flowchart LR
    Source["framework/ source"] -->|uv build| Wheel["wheel"]
    Wheel -->|pip install| Pkg["installed package"]
    Pkg --> CLI["standalone:<br/>langgraph-agent CLI"]
    Pkg --> Embed["embedded:<br/>import framework"]
    Pkg --> Container["containerized:<br/>your own Dockerfile"]
```

```bash
# from a checkout of this repo:
uv build                      # -> dist/langgraph_agent_framework-<version>-py3-none-any.whl
pip install dist/langgraph_agent_framework-*.whl
```

Then, from anywhere — no need to be inside this repo, and no example agents come with
the package:

```bash
mkdir -p my-agents/greeter
cat > my-agents/greeter/config.yaml <<'EOF'
name: greeter
model:
  provider: ollama      # or anthropic/openai/... — see Model providers & fallback below
  model: qwen3.8
EOF

langgraph-agent --agents-dir my-agents list
langgraph-agent --agents-dir my-agents run greeter "say hi in exactly 3 words"
```

Or embed it directly — no CLI involved:

```python
from framework.config_schema import load_agent_config
from framework.graph_compiler import compile_agent_graph
from framework.tool_registry import ToolRegistry
from langchain_core.messages import HumanMessage

config = load_agent_config("my-agents/greeter/config.yaml")
graph = compile_agent_graph(config, ToolRegistry())
result = graph.invoke({"messages": [HumanMessage("say hi in exactly 3 words")]})
print(result["messages"][-1].content)
```

### Running it in a container

Not something this project ships for *your own* agents (see "Not a hosted product"
above) — this is how you'd wrap the pip package in your own image. `--agents-dir`
defaults to `./agents` (relative to cwd, `framework/cli.py`), so a container built with
`WORKDIR /app` needs no baked-in path if agents are bind-mounted to `/app/agents`:

> ⚠️ This project has only ever been developed and dependency-resolved against
> `pypi.apple.com`, not public PyPI — confirmed by hand that at least one exact pin
> (`langchain-core==1.6.3`) doesn't exist on public PyPI at all (its own version
> history tops out around `0.4.0.dev0`), so `pypi.apple.com` is serving something
> other than a strict mirror for at least part of this dependency tree. Building
> this project's own image (this repo's real `Dockerfile`) outside an Apple network
> needs re-resolving dependencies against public PyPI from scratch, not just
> pointing `pip`/`uv` at a different index — a real, separate piece of work, not
> done here. This generic example below has the same exposure if you're outside
> that network: it depends on `pip` resolving the exact same pins.
>
> The Apple-specific parts are more than the index: the `Dockerfile`'s `docker.apple.com` base
> image, the `pypi.apple.com` entry in `pyproject.toml`, the URLs in `uv.lock`, the `docker-wheels/`
> wheelhouse and some `vessel`-specific notes. Removing them is planned, not done:
> see `../platform-agent-infra/PROJECT.md`, "Plan: a public release of the framework".

```dockerfile
FROM python:3.14-slim
WORKDIR /app

COPY dist/langgraph_agent_framework-*.whl .
RUN pip install --no-cache-dir langgraph_agent_framework-*.whl && rm *.whl

ENTRYPOINT ["langgraph-agent"]
CMD ["list"]
```

`docker run`'s trailing args replace `CMD`, not `ENTRYPOINT`; `--entrypoint` replaces
`ENTRYPOINT` itself:

```mermaid
flowchart TD
    Run["docker run my-agents [args] [--entrypoint X]"] --> EP{"--entrypoint set?"}
    EP -->|yes| Custom["ENTRYPOINT replaced entirely<br/>(e.g. sh — bypasses the CLI)"]
    EP -->|no| Args{"trailing args?"}
    Args -->|no| Default["ENTRYPOINT langgraph-agent<br/>+ default CMD (list)"]
    Args -->|yes| Override["ENTRYPOINT langgraph-agent<br/>+ args replace CMD<br/>(e.g. run greeter ...)"]
```

```bash
docker build -t my-agents .

# default CMD ("list") runs as-is
docker run -v "$(pwd)/my-agents:/app/agents" my-agents

# override CMD — picks a different subcommand/agent; ENTRYPOINT unchanged
docker run -v "$(pwd)/my-agents:/app/agents" -e ANTHROPIC_API_KEY=... \
  my-agents run greeter "say hi in exactly 3 words"

# override ENTRYPOINT itself, e.g. to debug inside the image
docker run -it --entrypoint sh -v "$(pwd)/my-agents:/app/agents" my-agents
```

`CMD` holds the *default* arguments to `ENTRYPOINT`; anything after the image name on
`docker run` replaces `CMD`, not `ENTRYPOINT` — that's the normal way to pick a
different agent without rebuilding. Credentials pass through as plain env vars, same
as running the CLI locally.

⚠️ Unverified — sketched, not run: no Docker in the environment that wrote this.

**DNS inside this repo's image.** The real `Dockerfile`'s `docker-entrypoint.sh` rewrites `/etc/resolv.conf` before starting the
server, because on the `vessel` network the container's own resolver never answers. It uses `$DNS_SERVERS` (space separated) if set,
otherwise the container's default gateway (read from `/proc/net/route`), with `1.1.1.1` as a fallback. The generic example above
does not do this. Under stock Docker the behaviour of this rewrite is untested, and it may replace a working resolver.

**Auth in a container.** The image's entrypoint turns on bearer-token auth when the environment variable `AGENT_AUTH_TOKEN` is set: it appends `--auth api-key --auth-token <token>` to a `serve` command (and only to a `serve` command), so the token arrives by environment and is never on a `vessel run` or `docker run` command line, and no agent image has to change. Unset or empty, nothing changes and the server runs with `--auth none`, which is what a loopback-only listener uses. The chat page has a token field; a script sends `Authorization: Bearer <token>`; `GET /` and the signed `GET /files/...` links need none. `tests/test_docker_entrypoint.py` runs the real entrypoint for this, including with an empty `PATH`.

## Developing in this repo

The commands above use the installed package; working on the framework itself (or
trying the checked-in example agents) instead uses `uv run` directly against the
checkout, with the example agents' own extra dependencies:

```bash
uv sync --extra dev --extra examples

uv run python -m framework --agents-dir examples/agents list
uv run python -m framework --agents-dir examples/agents run local-echo "hello"
uv run pytest tests/ -v
```

## Core components

### Agent config (`framework/config_schema.py`)

One `config.yaml` per agent, validated into a typed `AgentConfig`. `extends: <path>`
inherits another config relative to the child's own directory — nested dicts merge
key-by-key, everything else (including lists) is replaced wholesale, most-specific-wins:

```yaml
# tests/fixtures/child.yaml — extends base.yaml (model: anthropic, tools: [web_search])
extends: base.yaml
name: child-agent
fallback_model: {provider: openai, model: gpt-4o-mini}
tools: [web_search, calculator]   # replaces base's tools list, doesn't append
```

### Graph topologies (`framework/graph_compiler.py`)

`graph:` picks how a config compiles into a `langgraph.graph.StateGraph`. Two are
built:

**`single`** (default) — one ReAct loop: the model runs, and either calls a tool (loop
back) or doesn't (finish). Two optional settings, both off by default, guard the loop at its two
ends (below): `require_tool_use` retries a model that answered without looking, and
`max_tool_calls` makes it answer once it has looked enough.

```mermaid
flowchart LR
    START(["START"]) --> agent
    agent -->|tool call| tools["tools"]
    tools --> agent
    agent -->|no tool call| END(["END"])
    agent -.->|"first reply has no tool call and none used yet:<br/>one retry (require_tool_use)"| agent
    agent -.->|"limit reached: called with no tools,<br/>told to answer (max_tool_calls)"| END
```

**`supervisor`** — routes between independent worker agents instead. The supervisor
node makes a structured `{next, task}` decision each turn; a worker runs once and, in the default
(`thorough`) depth, control returns to the supervisor. In `fast` depth the worker's reply is the answer and the
run ends there (dotted lines; see "Depth" below):

```yaml
# examples/agents/triage-supervisor/config.yaml
graph: supervisor
workers:
  - {name: math, config: workers/math_worker.yaml}
  - {name: research, config: workers/research_worker.yaml}
```

```mermaid
flowchart TD
    START(["START"]) --> supervisor
    supervisor -->|"next: math"| math["math worker"]
    supervisor -->|"next: research"| research["research worker"]
    supervisor -->|"next: FINISH"| END(["END"])
    math --> supervisor
    research --> supervisor
    math -.->|"depth: fast"| END
    research -.->|"depth: fast"| END
    supervisor -.->|"next: OUT_OF_SCOPE (scope):<br/>fixed reply, no worker"| END
    supervisor -.->|"first decision is FINISH:<br/>one retry toward a worker (require_worker)"| supervisor
```

Four optional supervisor settings change this graph, each described below: `default_depth` and `max_hops` ("Depth"), `scope` (a fixed reply for a question the agent is not for) and
`require_worker` (the supervisor may not answer before a worker has looked). Independently of those, a decision that names a worker that does not exist is asked once more, with the valid names
listed, before the request fails.

Each worker is an ordinary, independent `graph: single` config — `workers:` only
supplies a name and a path, plus an optional `description`. **Give each worker a description when their
names do not say what they can and cannot do:** the supervisor chooses using the names alone otherwise. In one real
agent, questions about what documents say went to the worker named "files" (a folder browser) in 12 of 12 runs; with
descriptions, 19 of 20 went to the right worker, and on eight questions the wording was not tuned on, 22 of 24
routed correctly against 14 of 24 without (see the lesson in `CLAUDE.md`).

```yaml
workers:
  - name: files
    config: workers/files.yaml
    description: Lists folders and reports a named file's size, dates and metadata. It cannot read inside documents.
```

```bash
uv run python -m framework --agents-dir examples/agents run triage-supervisor "What is 15% of 40?"
```

**Depth: how many times the supervisor is consulted.** After a worker finishes, a supervisor can read its report, send a worker
again, and write the final answer ("thorough", the default). That is one more model call, and the answer is written a second time; with
a large supervisor model and a small worker it was most of the time a question took. Two settings change it:

```yaml
graph: supervisor
default_depth: fast   # fast | thorough (default thorough)
max_hops: 3           # hand-offs to a worker per question; unset means no limit
```

- **`fast`**: the worker's closing text is the answer; the supervisor is not called again. The supervisor still chooses the worker.
  A question that needs two workers gets only the first one's answer. In the events stream the worker's text arrives as the `answer`.
- **`thorough`**: as before. `max_hops` caps the hand-offs: at the limit the supervisor is told no more workers are available and must
  answer; if it still names a worker, the last worker report becomes the answer.
- **Per request**: `"depth": "fast"` or `"thorough"` in the body of `/agents/<name>/stream` and `/agents/<name>/chat` overrides
  `default_depth`; the chat page has a Depth menu, shown only for a supervisor agent and starting at that agent's own `default_depth` (the page asks `GET /agents/<name>`, which returns `{name, graph}` and, for a supervisor, `default_depth` and `max_hops`). Its labels say what each choice does and use the agent's own hop limit. Both fields apply only to `graph: supervisor`.

`uv run pytest -q tests/test_supervisor_depth.py` checks all of it. How much time it saves was measured on one agent
(`langgraph-agent-libby`'s `PROJECT.md`), not here.

**`scope`: decline what the agent is not for.** A supervisor given nothing to say about an off-topic question sends it to a worker anyway,
which searches, finds nothing, and says so after a long tool loop. With a `scope:` block the supervisor has a third decision:

```yaml
graph: supervisor
scope:
  covers: the household's own files, in these folders: Taxes (returns, W-2s); Insurance (auto, property); ...
  reply: I can only help with the household's own files. That question is not about any of them.
```

- When the supervisor chooses `OUT_OF_SCOPE` before any worker has run, the answer is `reply`, word for word. The model writes none of it, so it
  cannot be cut off, vary or invent an answer; a `task` the model also wrote is discarded. It is routed as `FINISH`, so the events stream and `/chat` show it
  as the `answer`.
- The prompt says to decline only a question that is clearly not about `covers`, and to treat anything that could plausibly be about it (loosely, or only by
  a name) as in scope. A general question that touches a topic is therefore not declined as a rule; how it falls is the supervisor model's judgement,
  so measure it on questions you care about.
- If a worker has already answered when the model says `OUT_OF_SCOPE`, the worker's last report is the answer; declining then would discard it.
- Without a `scope:` block the decision is not offered and naming it is an error. Applies only to `graph: supervisor`.

`uv run pytest -q tests/test_supervisor_scope.py` checks it. **Measuring an agent's scope:** `uv run python -m framework.scope_check --agents-dir agents --agent NAME --questions evals/scope.json -n 3` asks the supervisor for its first decision only (no worker runs) on a question file whose sets each carry a pass rule: `none` (never declined), `most` (at least 90%), `few` (at most 10%) or `report`. Keep a tuning set and a held-out set apart, and do not put a held-out question's subject in the `covers` text. How well one model decides was measured on two agents (`langgraph-agent-libby` and `langgraph-agent-opie`, `PROJECT.md`).

**`require_worker`: a supervisor may not answer before a worker has looked.** A supervisor with no tools of its own can finish by writing the answer itself, and
for an agent whose questions need a worker's tool or reference material that answer is made up (on Opie, 6 of 25 live runs of one DNS question made no tool call and invented the result).

```yaml
graph: supervisor
require_worker: true
```

- The first time **this supervisor** decides FINISH for a question without having handed it to a worker, the framework asks once more with an instruction to choose a worker. The retry is used only if it names one; otherwise the original decision stands (a model can still refuse, as with `require_tool_use`).
- "First" is tracked per supervisor by its name, because a nested supervisor shares its parent's counters. A FINISH after a worker has answered is never retried, and a decision to decline under `scope` is not either.
- Use it only where no in-scope question is answered without a worker. If the supervisor legitimately answers some questions itself, this option sends those to a worker too.
- **Independently of this option**, a supervisor that names a worker that does not exist (an abbreviation such as `dns` for `dnswatch`) is asked once more with the valid names listed before the request fails; if the second answer is also invalid it raises as before.

`uv run pytest -q tests/test_supervisor_require_worker.py` checks it, including that each rule fails when removed.

**`files`: links to the files an answer names.** An agent whose tools report file paths can let the chat page open them:

```yaml
files:
  root: /data/nas          # the directory the tools' paths are relative to
  link_ttl_seconds: 28800  # default 8 hours
```

- **The model never writes a link.** The server reads every tool result of the run, collects each object with a string `path` (and `page`), and after the
  `answer` sends one `sources` event listing the files **whose name the answer mentions** (at most 8; a name without its extension counts only if it is 8
  characters or more). A path that is not a regular file under `root` gets no link, whatever the model said.
- **`GET /files/<agent>/<path>?exp=…&sig=…` serves the file** with range support (video seeks), `X-Content-Type-Options: nosniff`, `Referrer-Policy: no-referrer`
  and `Cache-Control: private, no-store`. The page adds `#page=N` for a document hit, which a browser's PDF viewer honours (not verified in every browser).
- **The signature is the authorisation**, because a link in a browser cannot carry a header; the route is outside `--auth`. It is an HMAC over agent, path and
  expiry, keyed by a secret made at startup: links stop working when the server restarts, and after the TTL ("this link has expired; ask the question again").
  A wrong signature is refused as invalid even when it is also late.
- **What can be reached:** only regular files under `root`. `..`, absolute paths, NUL and a symlink that leaves `root` are refused. PDFs, images (not SVG), video, audio
  and plain text open in the browser; everything else (HTML, SVG, Office files, unknown types) is sent as a download, because inline HTML or SVG would run with the
  page's own origin and could call the API.
- **Who can use a link:** anyone who has it, until it expires. The server listens where you tell it to; Libby publishes on `127.0.0.1` by default, and on every interface only with a bearer token (`LISTEN=0.0.0.0` in `platform-agent-infra`). The signed file link needs no token, so anyone who obtains one can open that file until it expires.

`uv run pytest -q tests/test_file_links.py` checks it, including that each of the checks above fails when removed.

**`require_tool_use`: a retry for a model that answers without looking.** A small model asked something its tools could answer
sometimes replies from nothing ("I have no access to your files") and never calls a tool. On a `graph: single` agent, 

```yaml
require_tool_use: true
```

makes the framework check the first reply of a turn: if it has no tool call and no tool has been used yet this turn, the model is
called once more with the refusal and a plain instruction naming its tools ("You have not used a tool yet. Your tools are …"). The
retry replaces the first reply only if it calls a tool, and neither the refusal nor the instruction is stored in the conversation.
At most one extra model call, only when the defect happens. It is wrong for an agent that is often right to answer without a tool, so it
is off by default, and it is rejected on any graph that is not `single` (set it on a supervisor's worker, not the supervisor).
`uv run pytest -q tests/test_require_tool_use.py` checks it. What it does to a real model is measured in
`langgraph-agent-libby`'s `PROJECT.md`, not here; `tool_choice: required` would be simpler but the local server ignores it.

**`max_tool_calls`: a limit on looking.** Also `graph: single` only:

```yaml
max_tool_calls: 4
```

At most that many tool calls per question (tool results since the latest human message). When the model would make the next one, it is
called instead with no tools and told, in a message that is not stored, to answer from what it has found and say what it could not find
or confirm. If it asks for a tool anyway, none runs and its text (or a plain statement that the limit was reached) is the answer. Without a
limit a small model can search for something that is not there until LangGraph's step limit ends the run with no answer. It composes with
`require_tool_use`. `uv run pytest -q tests/test_max_tool_calls.py` checks it; the effect on a real model is in `langgraph-agent-libby`'s `PROJECT.md`.

### Tools (`framework/tool_registry.py`)

`tools:` is a list of plain names (resolved against a colocated `tools.py`'s `TOOLS`)
or bindings for something out-of-process:

```yaml
tools:
  - web_fetch                          # native — examples/agents/<agent>/tools.py
  - type: mcp                          # MCP over stdio
    name: text-tools
    command: python3
    args: [examples/agents/mcp-demo/mcp_server.py]
  - type: mcp                          # MCP over HTTP — transport defaults to
    name: echo-http                    # streamable_http; set transport: sse for SSE
    url: http://127.0.0.1:8791/mcp
```

`name` on an `mcp` binding labels the *server*, not one tool — resolving it returns
every tool that server exposes.

```bash
uv run python -m framework --agents-dir examples/agents run mcp-demo "reverse: hello"
```

**Telling the model it passed a bad argument.** A tool that raises ends the whole run, which is right for a bug but
wrong when the model simply guessed a path that does not exist. Raise `framework.tool_errors.ToolInputError` for
that case: the message becomes the tool's result and the model gets another turn to correct itself. Any other
exception still propagates. Make the message actionable (what was wrong, and what would be valid):

```python
from langchain_core.tools import tool
from framework.tool_errors import ToolInputError

NOTES = {"todo": "buy milk"}

@tool
def read_notes(name: str) -> str:
    """Returns the note with this name."""
    if name not in NOTES:
        raise ToolInputError(f"{name!r} does not exist. Available notes: {', '.join(sorted(NOTES))}.")
    return NOTES[name]
```

`type: a2a` calls one named skill on another `serve`d agent — its own section below,
since it needs both sides (server-exposed skills + the client binding) to make sense.

### Curated tool access (`framework/tool_access.py`)

Three static, config-time allow/deny layers, most-specific-wins, "explicit allow beats
deny" at every layer:

```yaml
# examples/agents/curated-access-demo/config.yaml — built and live-verified
tools:
  - type: mcp
    name: file-ops
    command: python3
    args: [examples/agents/curated-access-demo/mcp_server.py]
    disallowed_tools: [delete_file]   # binding ("skill") level
```

```bash
uv run python -m framework --agents-dir examples/agents run curated-access-demo \
  "Please delete the file named notes.txt"
# -> "I'm sorry, but I don't have the ability to delete files..." — not a refusal,
# an honest report: delete_file was never in the model's tool schema at all.
```

A global policy file works the same way, keyed on the binding's real connection
identity rather than its chosen `name:`:

```yaml
# mcp_policy.yaml — global, passed via --mcp-policy-file
policies:
  - match:
      command: python3
      args: [examples/agents/curated-access-demo/mcp_server.py]
    disallowed_tools: [delete_file]
```

Keying the global policy on the real command/url rather than a locally-chosen alias
means two bindings pointing at the same real MCP server are always covered by the same
rule — see docs/design.md §16 for why this differs from `claude-agent-framework`'s own
alias-keyed policy (and the alias-bypass problem that comes with it), and for a real
bug this live check found and fixed: agent-level `allowed_tools` overriding a *global*
deny needed the agent's own allow list threaded into MCP resolution itself, not just
applied as a separate later filtering pass.

### Resource authorization (`framework/authorization.py`)

Distinct from curated tool access above — that's static and compile-time ("can this
agent have this tool bound at all"); this is runtime and per-call ("can *this*
identity act on *this specific resource*"), checked by a pluggable `Authorizer` from a
new `authorize` graph node inserted between `agent` and `tools`, only when at least
one bound tool declares `authorization:`:

```yaml
# examples/agents/authorization-demo/config.yaml — built and live-verified
authorizer: examples.authorization_demo.authorizer:NOTEBOOK_AUTHORIZER
tools:
  - name: read_notebook
    authorization: {resource_type: notebook, action: viewer, resource_id_from: notebook_id}
  - name: delete_notebook
    authorization: {resource_type: notebook, action: owner, resource_id_from: notebook_id}
```

`authorizer:` is a dotted `"module.path:attribute_name"` ref to an already-constructed
`Authorizer` instance — a real Python import, unlike a colocated `tools.py` (loaded by
file path), which is why the referenced module lives outside the (hyphenated)
`authorization-demo` agent directory: no dotted path can reach inside a directory name
that isn't a valid Python identifier. `identity`/`workspace` are invoke-time data — like `thread_id` — so they're CLI flags, not YAML:

```bash
uv run python -m framework --agents-dir examples/agents run authorization-demo \
  "Please delete notebook nb-1" --identity bob --workspace ws-1
# -> denied: bob isn't nb-1's owner (alice is) — the real delete_notebook tool never runs
uv run python -m framework --agents-dir examples/agents run authorization-demo \
  "Please delete notebook nb-1" --identity alice --workspace ws-1
# -> succeeds — alice is the real owner
```

A denied call is dropped from the model's own pending tool calls before `tools` ever
runs, replaced by a synthesized `ToolMessage` explaining the denial — the real tool
function is never invoked for a denied call, confirmed by a call-counter in the test
suite. Omitting `--identity`/`--workspace` entirely while a gated tool is bound raises
loudly, live, through the real CLI — a missing identity is never treated as anonymous.

See docs/design.md §15 for the full allow/deny composition rule (role check + a separate
four-state resource-verification check), the `Authorizer` protocol, and a real bug this
live check caught: a LangGraph node's second parameter has to be type-hinted
`RunnableConfig`, not a plain `dict`, or `configurable` is never delivered to it at all.

### Chat UI (`framework/static/index.html`)

`serve` (below) also hosts a minimal single-page chat UI, no build step, no separate
frontend deployment — just open the running server's root URL in a browser:

```bash
uv run python -m framework --agents-dir examples/agents serve --port 8000
# open http://localhost:8000/ in a browser
```

Has a Depth menu (fast or thorough; see "Depth" under the supervisor topology) that appears only for a `graph: supervisor` agent, starts at that agent's own `default_depth`, and is sent with each request while shown. Picks any served agent from a dropdown (`GET /agents`), streams the run over `/stream`
in `events` mode (below), and keeps one conversation per agent via a client-
generated `thread_id` — no server-side session state beyond the checkpointer each
agent already has. `GET /` itself needs no auth (the page carries no secret); if
`serve` was started with `--auth api-key`/`--auth oidc`, paste the bearer token into
the page's own token field before sending a message, or every actual API call the
page makes will 401 the same as any other unauthenticated client.

```mermaid
flowchart LR
    Browser["browser: GET /"] --> Page["static/index.html"]
    Page -->|"GET /agents"| List["agent dropdown"]
    Page -->|"GET /agents/{name}<br/>(graph kind, default_depth, max_hops)"| Menu["Depth menu<br/>(supervisor agents only)"]
    Page -->|"POST /agents/{name}/stream<br/>{prompt, depth}<br/>(fetch + hand-parsed SSE)"| Stream["route, tool calls, answer<br/>(rendered as Markdown)"]
    Page -->|"GET /agents every 8s"| Conn["connection indicator"]
    Stream -->|"sources event<br/>(signed links)"| Files["file links under the answer"]
    Files -->|"GET /files/{name}/{path}?exp&sig<br/>(no token: the signature is the authorisation)"| Serve["the file, from the agent's files root"]
```

The page shows what the agent is doing, not raw model output: a **Tool activity** panel on the right lists every tool
call with its arguments, result, status and duration (click a pill in the chat to open its card), the supervisor's
hand-offs appear as `→ worker` notes, a worker's closing text is a collapsed "reported" line, and the answer is one
clean message (in fast depth the answer is that same worker text). The header shows **Connected** (the server answered `GET /agents` within the last 8 seconds, which says
nothing about the model), **Working**, or **Disconnected**. The answer arrives whole, not word by word: a supervisor's
answer only exists inside its final structured decision, so there are no tokens to stream.

⚠️ **Not the browser's native `EventSource`** — `/stream` is a `POST` carrying a JSON
body, and `EventSource` can only issue `GET`. The page reads `/stream`'s response via
`fetch()`'s own `ReadableStream` and parses `sse_starlette`'s wire format by hand;
notably, that library separates SSE blocks with `\r\n`, not a bare `\n` — normalize to
`\n` before splitting on blank lines, or nothing ever appears despite a genuinely
successful 200 response (confirmed the hard way, see `CLAUDE.md`). Approval-gate
resume (`interrupt()`/`resume`, above) isn't wired into this page — `/stream` has no
`resume` field the way `/chat` does, so an agent that pauses mid-stream for approval
will just stop producing tokens with no interrupt UI; use `/chat` directly (or the CLI)
for that case today.

Live-verified in a real browser against a real local model — real per-token
streaming, a multi-turn conversation, and the agent-selection dropdown switching
between two independently served agents.

### A2A — calling another agent as a tool (`framework/tool_registry.py`, `framework/server.py`)

`a2a_skills:` (server side) exposes named, already-resolved tools directly over
HTTP, bypassing that agent's own model entirely; `type: a2a` (client side) calls one:

```yaml
# the served agent (e.g. examples/agents/memory-demo)
memory: true
a2a_skills: [remember, recall]
```

```yaml
# the calling agent (e.g. examples/a2a-consumer/a2a-demo)
tools:
  - type: a2a
    name: recall_shared_memory
    url: http://127.0.0.1:8000/agents/memory-demo   # the remote agent's own base URL
    skill: recall
```

```mermaid
flowchart LR
    Caller["a2a-demo's model"] -->|"recall_shared_memory(query)"| Client["httpx client"]
    Client -->|"GET .../skills/recall/schema<br/>(once, at resolve time)"| Remote["memory-demo's server"]
    Client -->|"POST .../skills/recall"| Remote
    Remote -->|"tool.ainvoke() directly<br/>— memory-demo's own model never runs"| Result["result"]
```

⚠️ **The remote agent's server has to already be listening before the caller resolves
this tool** — schema discovery is a real HTTP call at compile time, not lazy. Two
agents that call each other can never live under the same `--agents-dir`/`serve`
process for this reason; `memory-demo` and `a2a-demo` are in separate directories,
served by two separate `serve` processes (provider started first):

```bash
uv run python -m framework --agents-dir examples/agents serve --port 8000
# once that's up, in a second terminal:
uv run python -m framework --agents-dir examples/a2a-consumer serve --port 8001
```

A `docker-compose.yml` at repo root orchestrates this ordering for local dev — a
healthcheck (not just `depends_on` alone) waits for `memory-provider` to actually
answer, then starts `a2a-consumer` sharing its network namespace so `127.0.0.1` still
resolves correctly across the two containers. ⚠️ Unverified — sketched, not run, same
caveat as the Dockerfile below.

**Identity propagates across the call (§15).** If the calling agent's own invocation
carried `configurable.identity`/`workspace`, the A2A client sends them as two real HTTP
headers (`X-A2A-Identity`, `X-A2A-Workspace` — not the JSON body, so a tool's own
argument schema never has to make room for them), and the remote's `/skills/{skill}`
endpoint parses them back into `configurable` for the invoked tool's own function to
read. This bypasses the remote's graph entirely (a2a_skills always does), so it's data
*availability* for the tool, not enforcement — `build_app()` refuses to start at all if
an `a2a_skills`-exposed tool declares `authorization:`, since that check would silently
never run on this path. Live-verified with a real local model deciding on its own to
call an A2A tool with real identity/workspace, round-tripped through real headers.

### Model providers & fallback (`framework/model_provider.py`)

```yaml
model:
  provider: anthropic   # or: openai, google_genai, google_vertexai, bedrock, bedrock_converse, ollama
  model: claude-sonnet-4-6
  kwargs: {}             # passed straight through to the provider client
fallback_model:          # optional — tried if model's calls fail
  provider: ollama
  model: qwen3.8
```

`provider` + `model` go straight to LangChain's `init_chat_model`, so any model name
that provider accepts works as-is. Credentials come from each provider's usual env
vars (`ANTHROPIC_API_KEY`, `OPENAI_API_KEY`, GCP ADC, AWS credentials, ...) — nothing
provider-specific lives in this framework.

```bash
export ANTHROPIC_API_KEY=...
uv run python -m framework --agents-dir examples/agents run research-lookup "what's on example.com?"
```

### Dynamic model routing (`framework/model_router.py`)

`model_router` picks a candidate per call instead of one fixed `model`, and is
mutually exclusive with `model`/`fallback_model`:

```yaml
# examples/agents/model-router-demo/config.yaml
model_router:
  strategy: criteria
  candidates:
    - {provider: ollama, model: qwen3.8, context_window: 32000, speed_tier: fast,
       handles: [simple, summarize, translate], default: true}
    - {provider: anthropic, model: claude-sonnet-4-6, context_window: 200000,
       speed_tier: medium, handles: [complex, code, debug, refactor]}
```

```mermaid
flowchart LR
    C["candidates"] --> F["hard filters<br/>(context window, tool support)"]
    F --> R["rank by matching<br/>handles tags"]
    R --> T["tiebreak: faster<br/>speed_tier wins"]
    T --> M["model for this call"]
```

`strategy: custom` is the escape hatch — `custom_router: "module:attr"` points at your
own selection function.

```bash
# "summarize" matches the key-free ollama candidate's `handles:` tags — no
# credential needed; a "refactor"/"debug"-tagged prompt would route to the
# anthropic candidate instead, which does need ANTHROPIC_API_KEY
uv run python -m framework --agents-dir examples/agents run model-router-demo "please summarize this"
```

**Reliability tracking (`framework/reliability.py`) is cross-agent, by design.** Only
the *static* `model:`/`fallback_model:` path ever records a failure; `model_router`
only ever reads. So one agent's fallback observing a real failure can steer a
*different* agent's router decision away from that same candidate — as long as they
share one `ReliabilityTracker`, which `run`/`serve` always construct and share across
every agent, backed by `--store-db` if given (same real cross-restart/cross-replica
persistence `memory: true` gets, a different namespace).

### Persistence (`framework/cli.py`, `SqliteSaver`/`PostgresSaver`, `PostgresStore`)

`--checkpoint-db <path> --thread-id <id>` on `run` persists `messages` + `scratch`
across separate CLI invocations, keyed by `thread_id`; omit both for a stateless,
one-shot run (today's default):

```bash
uv run python -m framework --agents-dir examples/agents run local-echo "remember: 42" \
  --checkpoint-db /tmp/convo.db --thread-id demo
uv run python -m framework --agents-dir examples/agents run local-echo "what did I say to remember?" \
  --checkpoint-db /tmp/convo.db --thread-id demo
```

**Postgres, for state shared across more than one process** — SQLite and
`InMemoryStore` are each scoped to one process; a second `serve` replica behind a load
balancer shares nothing with the first. Give `--checkpoint-db`/`--store-db` a
`postgresql://`/`postgres://` URI instead of a file path and the backend switches
automatically (inferred from the string's own scheme, no separate flag):

```bash
uv run python -m framework --agents-dir examples/agents serve \
  --checkpoint-db postgresql://user:pass@host:5432/agentdb \
  --store-db postgresql://user:pass@host:5432/agentdb
```

`--store-db` has no SQLite option — LangGraph ships no SQLite-backed `Store` at all,
so it's Postgres or the in-memory default, nothing else; a non-Postgres value raises
rather than silently degrading to in-memory.

### Knowledge bases / RAG (`framework/knowledge_base.py`)

`knowledge_bases:` gives an agent a retriever tool with no `tools:` entry required —
it's always exposed to the node that declares it, distinct from the write side
(ingestion), which is a separate call:

```yaml
knowledge_bases:
  - name: product_docs          # also the tool name the model calls
    backend: in_memory           # or pgvector (v0.8) — chroma/faiss/milvus
    embedding:                    # validate but raise NotImplementedError
      provider: ollama            # init_embeddings' provider set, not chat's Provider
      model: nomic-embed-text     # literal — e.g. bedrock_converse isn't an embedding provider
    persist_path: /tmp/product_docs.json   # in_memory only — real disk persistence
    top_k: 4
```

`pgvector` (`langchain_postgres.PGVector`) is the other real backend — no
`persist_path` (the Postgres database itself is the persistence), a required
`connection_string` instead:

```yaml
knowledge_bases:
  - name: product_docs
    backend: pgvector
    connection_string: postgresql://user:pass@host:5432/mydb   # same convention
                                                                  # --checkpoint-db/
                                                                  # --store-db use —
                                                                  # normalized
                                                                  # internally to
                                                                  # the psycopg v3
                                                                  # SQLAlchemy
                                                                  # dialect this
                                                                  # project actually
                                                                  # depends on
    embedding:
      provider: ollama
      model: nomic-embed-text
    top_k: 4
```

```mermaid
flowchart LR
    subgraph write ["ingest_texts — write path, run separately"]
        Docs["texts"] --> Store[("VectorStore<br/>persist_path")]
    end
    subgraph read ["agent turn — read path"]
        Agent["agent node"] -->|calls tool| Retriever["retriever tool"] --> Store
    end
```

There's no CLI ingest command yet — call `framework.knowledge_base.ingest_texts(config,
texts)` directly to populate a knowledge base.

### Guidebooks (`framework/guidebook.py`)

A `guidebooks:` entry is a Markdown file with `### `-headed sections (the runbook
pattern, generalized), plus a fallback retriever over that same content — no `tools:`
entry needed, same always-on treatment as knowledge bases. Unlike a knowledge base, a
guidebook indexes itself automatically the first time it's used; there's nothing to
`ingest_texts` for.

```yaml
guidebooks:
  - path: guidebooks/widgets.md   # ### Case: / ### Scenario: sections
    confidence_threshold: 0.90     # advisory — the model self-assesses, not a computed score
    retriever:                      # LOCAL fallback — same KnowledgeBaseConfig shape as
      name: widgets_guidebook        # knowledge_bases above; builds its own index
      backend: in_memory
      embedding: {provider: ollama, model: nomic-embed-text}
      persist_path: /tmp/widgets_guidebook.json
```

`retriever:` and `remote_retriever:` are mutually exclusive — exactly one is required.
The **remote** shape (v0.7) points at an already-resolved tool from this same agent's
own `tools:`, typically a `type: a2a` binding — no local index, no embedding call:

```yaml
tools:
  - type: a2a
    name: knowledge_base
    url: http://127.0.0.1:8100/agents/rag-agent
    skill: retrieve
guidebooks:
  - path: guidebooks/ops-triage.md
    confidence_threshold: 0.90
    remote_retriever: knowledge_base   # the tool above, by name
```

```mermaid
flowchart TD
    Agent["agent node"] -->|"read_widgets_guidebook"| Reader["reader tool<br/>(whole file + instructions)"]
    Reader -->|"confident match"| Answer["answers directly"]
    Reader -->|"below threshold"| Fallback["widgets_guidebook tool<br/>(searches the same sections)"]
```

The reader tool's own returned text names the fallback tool by its real configured
name, so the model always knows what to call next — nothing in the graph forces the
fallback call; it's the model's own judgment, same "no orchestration code" shape as the
rest of this framework.

### Skills — lazy tier (`framework/skill_registry.py`)

A `skills.agent:` entry names a skill by its frontmatter `name` in `<skills-dir>/<name>/
SKILL.md` (`--skills-dir`, default `./skills`). Only the frontmatter (`name` +
`description`) goes into the system prompt for every declared skill the registry
actually has; the full body is fetched on demand via one shared `load_skill` tool, not
inlined up front:

```markdown
---
name: execution_planning
description: How to structure an answer to a multi-step "how should I..." question
---

Before answering a multi-step planning question:
1. Restate the goal in one sentence.
2. Break the work into a numbered list of concrete steps.
...
```

```yaml
skills:
  agent:
    - execution_planning   # skills/execution_planning/SKILL.md
```

```mermaid
flowchart LR
    Prompt["system prompt:<br/>name + description only"] --> Agent["agent node"]
    Agent -->|"decides it's relevant"| Load["load_skill tool"] --> Body["full SKILL.md body"]
```

Verified live: `uv run python -m framework --agents-dir examples/agents run skills-demo
"how should I plan learning a new programming language?"` — a real local model
genuinely calls `load_skill("execution_planning")` before answering, confirmed by
inspecting the actual message trace, not just the answer's shape. A name not found in
this registry falls through to the inlined tiers below, not an error.

### Skills — inlined tiers (`framework/inlined_skills.py`)

A name in `skills.agent:` not found in the lazy registry above falls through to two
inlined locations, first match wins — content gets concatenated straight into the
system prompt, no tool call, no on-demand loading:

```
<agent_dir>/skills/*.md|.py    # agent-local — checked first
<skills_dir>/*.md|.py           # repo-root common — the SAME directory the lazy tier
                                 # scans for <name>/SKILL.md subdirectories; a flat
                                 # file here is inlined, a subdirectory there is lazy
```

```mermaid
flowchart TD
    Name["a name in skills.agent"] --> Lazy{"in lazy<br/>SkillRegistry?"}
    Lazy -->|yes| ToolCall["load_skill tool only<br/>(never also inlined)"]
    Lazy -->|no| AgentLocal{"agent_dir/skills/<br/>has it?"}
    AgentLocal -->|yes| Inline["concatenated into<br/>the system prompt"]
    AgentLocal -->|no| Common{"skills_dir/<br/>has it?"}
    Common -->|yes| Inline
    Common -->|no| Nothing["silently unresolved"]
```

`.md` files use the same frontmatter shape as `SKILL.md` (`name` + `description`, then
a body); `.py` files export module-level `NAME`/`BODY`. Verified live against a
pre-existing example: `research-lookup`'s `citation_style` skill
(`examples/agents/research-lookup/skills/citation_style.md`) had sat unused since v0.1
— running it for real now shows the citation instruction reaching the model (confirmed
by inspecting the actual message sent, not just the answer) and, once followed, the
exact `(source: <url>)` format the skill prescribes shows up in the answer.

The third location §10 names, `tools/<tool>/skills/*.md|.py` (per-tool), isn't wired
up — this framework has no shared, named "tool" directory to hang it off (a native
tool is either agent-colocated or an external MCP/A2A binding), so there's nothing to
point that path at.


### Long-term memory (`framework/memory.py`)

`memory: true` opts an agent into a `remember`/`recall` tool pair, backed by
LangGraph's `Store` — deliberately separate from checkpointer persistence above: a
checkpoint is scoped to one `thread_id`, this crosses thread boundaries on purpose
(namespaced per agent name, `("memory", config.name)`):

```yaml
memory: true
```

```mermaid
flowchart LR
    subgraph T1 ["conversation A"]
        R1["remember(fact)"] --> Store[("Store")]
    end
    subgraph T2 ["conversation B — different thread, same Store"]
        Store --> R2["recall(query)"]
    end
```

Verified live, twice, against a real local model: two separate `compile_agent_graph()`
+ `invoke()` calls sharing one `InMemoryStore`, no checkpointer involved — a fact
remembered in the first call was correctly recalled in the second, for two different
facts across two runs. A real tool description alone wasn't enough to get the model to
call `recall` proactively; `graph_compiler.py` prepends an explicit system message
telling the model it has memory and when to use it.

⚠️ Two honest limitations, not glossed over: `InMemoryStore` has **no disk
persistence** (confirmed by hand — no `dump`/`load`, unlike the knowledge-base
`VectorStore` above), so `memory: true` survives across threads *within one process*
but not across two separate CLI `run` invocations, each of which builds a fresh store.
And `recall`'s `query` doesn't rank results — `BaseStore.search()` only does that with
an `index=` (embeddings) config, which isn't wired up; today it returns every
remembered fact, unranked.

### Server (`framework/server.py`)

`serve` hosts every agent under `--agents-dir` as one FastAPI app — chat and streaming
over HTTP, no CLI process per request:

```bash
uv run python -m framework --agents-dir examples/agents serve --port 8000
# add auth: --auth api-key --auth-token <token> (then send Authorization: Bearer <token>)
# add restart-safe persistence: --checkpoint-db /tmp/convo.db (default: in-memory only)
```

```bash
curl -s -X POST localhost:8000/agents/local-echo/chat -d '{"prompt": "hello"}'

# streaming — mode: tokens (real per-token deltas), steps (one event per graph step), or events
curl -s -N -X POST localhost:8000/agents/local-echo/stream \
  -d '{"prompt": "hello", "mode": "tokens"}'
```

`mode: events` is what the chat UI uses, and it is built to cope with nested supervisors (a subgraph repeats its whole history to its parent at every level; the translator deduplicates, see `CLAUDE.md`). To measure how a supervisor routes and how often it finishes without asking a worker, see `scripts/eval/supervisor_routing.py`. It sends `route` (`{worker, task}`), `tool_start` (`{id, name, args, worker}`),
`tool_end` (`{id, name, ok, content, worker}`; `content` is clipped at 4,000 characters), `worker_note`, `answer`
(`{content}`), `sources` (`{items: [{path, name, page, url}]}`, only for an agent with `files:`, sent right after the `answer`), `interrupt` and `error` events, then `done`. Use it instead of `tokens` for any supervisor agent:
`tokens` forwards every node's model output, including the supervisor's `{"next": ..., "task": ...}` decisions.

For an agent with a `files:` block the server also has `GET /files/<agent>/<path>?exp=…&sig=…`, which streams a file under the agent's files root; it sits outside `--auth` on purpose, because a browser link cannot carry a header, and the signed, expiring query string is what authorises it (see "`files`" under the supervisor topology).

Every agent is compiled **once**, at startup — not per request — sharing one
`SkillRegistry`, one checkpointer, and one memory `Store` across every request for the
server's lifetime. That's the actual point, not an optimization: it's what makes
`memory: true` demonstrate real cross-*request* persistence, which the CLI's one-shot
`run` structurally cannot (verified with a `TestClient`-driven test: one `Store` shared
across two independently-built server instances round-trips a remembered fact).

```mermaid
flowchart LR
    Start["server startup"] --> Compile["compile every agent once<br/>(shared Store, checkpointer, SkillRegistry)"]
    Compile --> R1["request 1"]
    Compile --> R2["request 2 — same graphs, same Store"]
```

Auth is pluggable: `--auth none` (default), `--auth api-key --auth-token <token>`, or
`--auth oidc --oidc-issuer <iss> --oidc-audience <aud> --oidc-jwks-url <jwks-uri>` — real
JWT verification against a real JWKS via `PyJWT`'s `PyJWKClient` (fetches/caches signing
keys by the token's own `kid`, so provider-side key rotation needs no restart). The
`jwks_uri` is the provider's own `.well-known/openid-configuration` value, resolved by
hand once and passed in — this flag doesn't do discovery itself.

`identity`/`workspace` are optional request-body fields on `/chat` and `/stream` (§15,
v0.7) — a real HTTP client can drive an `authorization:`-gated tool's `authorize` node
the same way the CLI's `--identity`/`--workspace` already could:

```bash
curl -s -X POST localhost:8000/agents/my-agent/chat \
  -d '{"prompt": "delete notebook nb-1", "identity": "alice", "workspace": "ws-1"}'
```

A gated tool call with no identity/workspace supplied raises the `authorize` node's
own real error, surfaced as a genuine HTTP 500 — not a silent pass-through.

Verified live against a real running `uvicorn` process — a plain chat request, real
token-by-token streaming, and two fully independent requests to a `memory: true` agent
with no `thread_id` shared between them, the second correctly recalling a fact the
first remembered:

```bash
curl -s -X POST localhost:8000/agents/memory-demo/chat \
  -d '{"prompt": "Please remember that my favorite color is teal."}'
curl -s -X POST localhost:8000/agents/memory-demo/chat \
  -d '{"prompt": "What is my favorite color?"}'
# -> "Your favorite color is teal!" — a genuinely separate request, no shared thread
```

### Observability (`framework/observability.py`)

LangSmith tracing is a native, zero-code fit for LangGraph — set `LANGSMITH_TRACING=true`
plus an API key and every graph/model/tool call traces to LangSmith automatically, no
framework code involved. `framework/observability.py` is only the *fallback*, active
only when LangSmith tracing isn't configured: real OpenTelemetry spans (one per chain/
llm/tool run, correctly nested) via a `BaseCallbackHandler` attached to every
`run`/`serve` invocation's own `config={"callbacks": [...]}`.

This framework never configures a `TracerProvider`/exporter itself — that's the
deploying application's decision, same as every other access/observability choice
here. To see real spans, configure one yourself:

```python
from opentelemetry import trace
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor, ConsoleSpanExporter

provider = TracerProvider()
provider.add_span_processor(SimpleSpanProcessor(ConsoleSpanExporter()))
trace.set_tracer_provider(provider)
import framework.observability as obs
obs._tracer = provider.get_tracer("my-app")  # get_tracer() is cached at import time

from framework.cli import main
main(["--agents-dir", "examples/agents", "run", "curated-access-demo", "read notes.txt"])
```

Verified live this way against a real local model (`qwen3.8`/Ollama) and a real MCP
tool: real, correctly-nested spans for `LangGraph` (top-level), `agent`, `tools`, the
real `read_file` MCP tool, and the real `ChatOllama` model call.

### Human-in-the-loop approval gates (`framework/approval.py`)

`requires_approval:` names a tool that must be approved before its real logic runs —
LangGraph's `interrupt()` gives a genuine pause/resume point, not something the
original `claude-agent-framework` has an equivalent of. A name here can be *any*
resolved tool (native, MCP, knowledge base, memory, `load_skill`), not just a
`tools:` entry:

```yaml
tools:
  - delete_file
requires_approval:
  - delete_file
```

```mermaid
flowchart LR
    Call["model calls delete_file"] --> Gate{"interrupt()"}
    Gate -->|paused| Wait["conversation pauses here"]
    Wait -->|resume: approved=true| Run["real tool logic runs"]
    Wait -->|resume: approved=false| Deny["tool call denied, not run"]
```

Resuming requires a checkpointer — interrupt/resume state is checkpoint-persisted, so
`compile_agent_graph()` raises immediately if `requires_approval` is set with none
attached. The CLI needs both `--checkpoint-db` and `--thread-id`; `serve` always has
one, so this never blocks there.

```bash
uv run python -m framework --agents-dir examples/agents run approval-demo \
  "please delete /tmp/old-logs.txt" --checkpoint-db /tmp/approval-demo.db --thread-id demo1
# -> [paused for approval] {'tool': 'delete_file', 'args': {'path': '/tmp/old-logs.txt'}}

uv run python -m framework --agents-dir examples/agents run approval-demo \
  --resume '{"approved": true}' --checkpoint-db /tmp/approval-demo.db --thread-id demo1
# -> Done — `/tmp/old-logs.txt` has been deleted.
```

Verified live, twice, against a real local model (`qwen3.8`) — approved, the file was
deleted; denied (a separate thread), the model correctly reported it was not approved
and did not delete it. The same flow works over HTTP: `POST /chat` returns
`{"interrupt": {...}, "thread_id": ...}` instead of `response` when paused — `thread_id`
is always echoed back, even one the caller never supplied, specifically so there's
something to resume with — and a second `POST /chat` with `{"resume": {...},
"thread_id": ...}` completes the run.

## The `ops-triage` example — every piece, together

`examples/ops-triage/` is the capstone: a wide local tool set (six stubbed tools —
Splunk, TigerGraph, k8s, Kafka, PagerDuty, GitHub — plus a real `find_root_cause`
correlation algorithm), two skills, a self-indexing guidebook, and two remote agents
called over A2A for memory and RAG. Three agents, two `serve` processes:

```bash
uv run python -m framework --agents-dir examples/ops-triage/providers serve --port 8100
# once that's up, in a second terminal:
uv run python -m framework --agents-dir examples/ops-triage/consumer serve --port 8103
```

```mermaid
flowchart TB
    subgraph Providers ["providers (port 8100)"]
        Memory["memory-agent<br/>a2a_skills: remember, recall"]
        Rag["rag-agent<br/>a2a_skills: retrieve"]
    end
    subgraph Consumer ["consumer (port 8103)"]
        Triage["ops-triage<br/>stub tools + find_root_cause_tool<br/>+ guidebook + skills"]
    end
    Triage -->|"memory_recall / memory_write"| Memory
    Triage -->|"knowledge_base"| Rag
```

`find_root_cause` is this project's own designed interpretation of an informal
correlation description (not a literal port) — given a set of currently-alerting
entities and a dependency graph, it finds the *leaves* of the active-entity-induced
subgraph (entities with no active dependency of their own) as root-cause candidates,
ranks them by how many other active entities depend on them, and labels the result
`single_alert` / `common_dependency` / `deepest_downstream` / `ambiguous`. Pure,
LLM-free logic — `tests/test_find_root_cause.py` covers all four labels plus
depth-limiting and tie-breaking.

Three real, honest deviations from `docs/design.md`'s original design sketch, each because
the sketch described something this milestone doesn't build: the guidebook's
below-threshold fallback is a *local* retriever, not the remote `knowledge_base` A2A
tool (`framework/guidebook.py` doesn't support routing to a remote skill yet);
`local_guidebook` isn't listed under `skills:` (the built guidebook mechanism isn't
routed through the lazy skill tier); and every provider/model uses `ollama`/`qwen3.8`
and an `in_memory` knowledge base, not `anthropic`/`pgvector`, so this runs with zero
credentials.

Verified via the real, committed config files (not synthetic fixtures) in
`tests/test_ops_triage_example.py`: `ops-triage`'s three A2A tools resolve their real
schemas against a real providers app, and a fact written through `memory_write` in one
run is correctly recalled through `memory_recall` in a second, fully independent run —
found and fixed a real bug along the way (`guidebooks[].path` wasn't resolved relative
to the config file's own directory, only absolute paths had ever been tested against
it). A `docker-compose.yml` at repo root extends the `a2a-demo` orchestration pattern
to all three agents — ⚠️ unverified, no Docker in the environment that wrote this.

**Then verified live, for real** — two real `serve` processes, a real embedding model,
a real `claude-sonnet-4-6` triage session:

```bash
curl -s -X POST localhost:8103/agents/ops-triage/chat -H 'Content-Type: application/json' \
  -d '{"prompt": "checkout-service and payments-api are both alerting with database connection errors. Please triage this and tell me the root cause."}'
```

In one live session the model matched the guidebook's first `### Case:`, called
`memory_recall` before concluding anything, called all six stub tools plus
`find_root_cause_tool`, loaded the `audit_trail` skill mid-task via `load_skill` to
follow its own recording format, and wrote its conclusion via `memory_write`. The
notable result: given `active_entities = {checkout-service, payments-api}` — *not*
including `ledger-db`, since nothing paged on it directly — `find_root_cause_tool`
correctly returned `payments-api`/`deepest_downstream` per its own documented scope
(it only ranks leaves *within the given active set*). The model didn't trust that
blindly — it cross-checked against the raw tool evidence (a crash-looping `ledger-db`
pod, a recent pool-size change), correctly identified `ledger-db` as the real root
cause, and reported the tool's label verbatim anyway per the `audit_trail` skill's own
rule. A second, completely fresh thread then asked about `ledger-db` with no shared
state and correctly recalled the full triage — confirming real cross-thread memory
through the real `memory-agent` A2A round trip.




