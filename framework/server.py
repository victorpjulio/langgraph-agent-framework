"""HTTP server (§7/§8): one FastAPI app exposing every agent under
`agents_dir` as chat + streaming endpoints. `serve <agent> --port N`
(standalone, one-agent — v0.8) is this same app pointed at a directory
containing one agent — confirmed no separate code path was needed:
`build_app`'s `only=` param just narrows which agents get compiled/mounted,
same `/agents/{name}/...` URL shape either way.

Every agent is compiled **once**, at app-build time, not per-request — the
same "resolve once, not per turn" pattern `tool_registry`/`skill_registry`/
`knowledge_base` already use. This matters beyond performance: it's what
makes `memory: true` actually demonstrate cross-*request* persistence for
real (one shared `Store` instance across every request to that agent, for
the server's whole lifetime) — the scenario `framework/memory.py`'s own
docs already named as the real use case, since the CLI's one-shot process
can't show it.

Streaming exposes LangGraph's own two `stream_mode` values, confirmed by
hand what each actually yields before wiring this:
- `messages` (`mode=tokens`) — `(AIMessageChunk, metadata)` tuples, real
  per-token deltas.
- `updates` (`mode=steps`) — `{node_name: {"messages": [...]}}` dicts, one
  per completed graph step.

⚠️ Confirmed by hand, a real concern resolved rather than assumed: an MCP
tool's sync bridge (`tool_registry.py`'s `_bridge_to_sync`, `asyncio.run()`
inside a sync function) does **not** conflict with driving the graph via
`.astream()` inside FastAPI's already-running event loop. LangGraph's
`ToolNode` executes each sync tool call in a worker thread (a real
`ThreadPoolExecutor`, not the event loop thread), so `asyncio.run()` inside
that thread has no running loop to conflict with — verified with a forced
tool call (canned `AIMessage.tool_calls`) through a real MCP subprocess,
driven by `.astream()`, no crash, correct result.

Auth is a pluggable strategy — `AuthStrategy.verify(authorization_header)`
raises `HTTPException(401)` on failure. Three are built (v0.6 adds the
third): `NoAuth` (default), `ApiKeyAuth` (bearer token, `--auth-token`), and
`OidcAuth` — real JWT verification against a real JWKS, via `PyJWT`'s
`PyJWKClient` (fetches and caches signing keys by `kid`, keyed off the
token's own header, so this class never hand-manages key rotation).
"""

from __future__ import annotations

import httpx
import json
import os
import uuid
from pathlib import Path
from typing import Literal, Protocol

from fastapi import Depends, FastAPI, Header, HTTPException
from fastapi.responses import FileResponse
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph.state import CompiledStateGraph
from langgraph.store.base import BaseStore
from langgraph.types import Command
from langchain_core.messages import AIMessageChunk, HumanMessage
from langchain_core.runnables import RunnableConfig
from langchain_core.tools import BaseTool
from pydantic import BaseModel, model_validator
from sse_starlette.sse import EventSourceResponse

from framework.agent_loader import build_tool_registry, load_and_compile_agent
from framework.agent_card import compile_agent_card, compile_agent_card_summary
from framework.authorization import Identity
from framework.cli import discover_agents
from framework.config_schema import load_agent_config
from framework.file_links import FileLinker, content_type
from framework.graph_compiler import resolve_agent_tools
from framework.observability import build_observability_callbacks
from framework.reliability import ReliabilityTracker
from framework.stream_events import EventTranslator, sse
from framework.skill_registry import SkillRegistry
from framework.tool_access import McpPolicy
from framework.tool_registry import A2A_IDENTITY_HEADER, A2A_WORKSPACE_HEADER


class AuthStrategy(Protocol):
    def verify(self, authorization: str | None) -> None: ...


class NoAuth:
    def verify(self, authorization: str | None) -> None:
        pass


class ApiKeyAuth:
    def __init__(self, token: str) -> None:
        self._expected = f"Bearer {token}"

    def verify(self, authorization: str | None) -> None:
        if authorization != self._expected:
            raise HTTPException(status_code=401, detail="invalid or missing bearer token")

    def decode(self, authorization: str | None, identity_header: str | None = None) -> Identity | None:
        """Decode a valid API-key request, returning an `Identity`.
        The bearer token is verified; the optional `X-User-Id` header
        (or any header) provides per-user identity for memory scoping.
        Returns `None` if the token is invalid — same validation as `verify()`,
        but doesn't raise."""
        if authorization != self._expected:
            return None
        user_id = identity_header
        if user_id:
            return Identity(subject=user_id)
        return None


class OidcAuth:
    """§8 (v0.6): real JWT verification against a real JWKS, not a shared
    secret. `jwks_url` is the provider's JWKS endpoint directly (its own
    `.well-known/openid-configuration`'s `jwks_uri`) — this class doesn't do
    discovery itself; a config author resolves that URL once, by hand, the
    same way they'd resolve any other provider endpoint, and passes it in.
    `PyJWKClient` fetches and caches the JWKS itself, keyed by the token's
    own `kid` header, so key rotation on the provider's side needs no code
    change here — a new `kid` just triggers a re-fetch.

    Every failure mode (missing header, wrong scheme, unknown `kid`, bad
    signature, wrong audience/issuer, expired token) is a real `PyJWTError`
    subclass from `jwt.decode`/`get_signing_key_from_jwt` — none of them are
    hand-checked here, so a provider-side behavior this class doesn't
    special-case still fails safely (401), not silently.

    `import jwt` is deliberately local to this class's own methods, not at
    module level — confirmed by hand: `pyjwt[crypto]`'s own import chain
    reaches into `cryptography`'s compiled OpenSSL backend
    (`default_backend()`, to register which algorithms are available), and
    that crashes with a real `Illegal instruction` (SIGILL) under at least
    one real virtualized-ARM64 deployment target. `NoAuth`/`ApiKeyAuth` never need `jwt` at all, and neither
    does anything else `framework/server.py` builds unless someone actually
    requests `--auth oidc` — a module-level import made every `serve`
    invocation pay that cost and that crash risk regardless, even ones using
    the default `--auth none`."""

    def __init__(self, issuer: str, audience: str, jwks_url: str) -> None:
        import jwt

        self._issuer = issuer
        self._audience = audience
        self._jwks_client = jwt.PyJWKClient(jwks_url)

    def verify(self, authorization: str | None) -> None:
        import jwt

        if not authorization or not authorization.startswith("Bearer "):
            raise HTTPException(status_code=401, detail="missing bearer token")
        token = authorization.removeprefix("Bearer ")
        try:
            signing_key = self._jwks_client.get_signing_key_from_jwt(token)
            jwt.decode(
                token,
                signing_key.key,
                algorithms=["RS256", "ES256"],
                audience=self._audience,
                issuer=self._issuer,
            )
        except jwt.PyJWTError as exc:
            raise HTTPException(status_code=401, detail=f"invalid token: {exc}") from None

    def decode(self, authorization: str | None) -> Identity | None:
        """Decode a valid JWT, returning an `Identity` with `sub` and claims.
        Returns `None` if the header is missing, malformed, or the token fails
        verification — same validation as `verify()`, but doesn't raise.
        Intended for the route handler, which needs the decoded identity after
        auth has already passed."""
        import jwt

        if not authorization or not authorization.startswith("Bearer "):
            return None
        token = authorization.removeprefix("Bearer ")
        try:
            signing_key = self._jwks_client.get_signing_key_from_jwt(token)
            jwt.decode(
                token,
                signing_key.key,
                algorithms=["RS256", "ES256"],
                audience=self._audience,
                issuer=self._issuer,
            )
        except jwt.PyJWTError:
            return None
        from jwt import decode as jwt_decode

        payload = jwt_decode(
            token,
            signing_key.key,
            algorithms=["RS256", "ES256"],
            audience=self._audience,
            issuer=self._issuer,
        )
        return Identity(
            subject=payload.get("sub", ""),
            claims={k: v for k, v in payload.items() if k not in ("sub", "exp", "iat", "nbf", "jti")},
        )


class ChatRequest(BaseModel):
    prompt: str | None = None
    thread_id: str | None = None
    resume: dict | None = None
    identity: str | None = None
    workspace: str | None = None
    user_id: str | None = None  # §15 (v0.14): per-user identity for ApiKeyAuth memory scoping
    depth: Literal["fast", "thorough"] | None = None  # a supervisor agent's per-question override of its default_depth

    @model_validator(mode="after")
    def _check_prompt_xor_resume(self) -> "ChatRequest":
        # §6: mirrors cli.py's own prompt/--resume mutual-exclusivity
        # validation — a request continuing a paused approval gate sends
        # resume instead of a fresh prompt, and needs the same thread_id
        # the interrupt happened on (there's nothing else to resume).
        if bool(self.prompt) == bool(self.resume):
            raise ValueError("exactly one of prompt or resume must be given")
        if self.resume is not None and not self.thread_id:
            raise ValueError("resume requires thread_id (there's nothing else to resume)")
        return self


_STATIC_DIR = Path(__file__).resolve().parent / "static"


class ChatResponse(BaseModel):
    response: str | None = None
    interrupt: dict | None = None
    thread_id: str


class HealthResponse(BaseModel):
    ok: bool
    answer: str | None = None
    error: str | None = None


class StreamRequest(BaseModel):
    prompt: str | None = None
    thread_id: str | None = None
    resume: dict | None = None  # §6 (v0.14): resume a paused approval gate over /stream
    mode: Literal["tokens", "steps", "events"] = "tokens"
    identity: str | None = None
    workspace: str | None = None
    user_id: str | None = None  # §15 (v0.14): per-user identity for ApiKeyAuth memory scoping
    depth: Literal["fast", "thorough"] | None = None  # a supervisor agent's per-question override of its default_depth

    @model_validator(mode="after")
    def _check_prompt_xor_resume(self) -> "StreamRequest":
        if bool(self.prompt) == bool(self.resume):
            raise ValueError("exactly one of prompt or resume must be given")
        if self.resume is not None and not self.thread_id:
            raise ValueError("resume requires thread_id (there's nothing else to resume)")
        return self


def _resolve_thread_id(thread_id: str | None) -> str:
    """A caller who doesn't care about continuing a conversation still
    needs *some* thread_id to satisfy the always-attached checkpointer
    (confirmed by hand — see the real bug this fixed, recorded in
    CLAUDE.md) — a fresh random one per request. `ChatResponse.thread_id`
    always echoes back whichever one was actually used, caller-supplied or
    not: §6's approval gate needs it for the resume request, and a caller
    that never supplied one has no other way to learn what it was."""
    return thread_id or str(uuid.uuid4())


def _invoke_config(
    thread_id: str, *, identity: Identity | None = None, user_id: str | None = None, workspace: str | None = None, depth: str | None = None
) -> dict:
    # §15 (v0.7): identity/workspace are request fields now, not CLI-only —
    # same plain-subject-string shape cli.py's run_agent already uses (no
    # claims at this layer), so an authorization-gated tool's authorize
    # node works identically whether the caller was the CLI or a real HTTP
    # client. Built the same way run_agent builds its own configurable:
    # only present at all if actually given.
    #
    # user_id (v0.13): extracted from OidcAuth.decode() by the route handler,
    # propagated into configurable so that memory tools can build a per-user
    # namespace at runtime (see memory.py's build_memory_tools). Only set when
    # the auth strategy produced a verified user identity; omitted otherwise
    # (ApiKeyAuth, NoAuth) so the tool falls back to the default agent-level
    # namespace.
    configurable: dict = {"thread_id": thread_id}
    if identity:
        configurable["identity"] = identity
    if user_id:
        configurable["user_id"] = user_id
    if workspace:
        configurable["workspace"] = workspace
    if depth:
        configurable["depth"] = depth  # read by a supervisor's worker edges (graph_compiler.py); other graphs ignore it
    # §9: attaches the OTel/structured-logging fallback only when LangSmith
    # tracing isn't already active — same shape cli.py's run_agent uses,
    # the single choke point both chat and stream go through here.
    config: dict = {"configurable": configurable}
    callbacks = build_observability_callbacks()
    if callbacks:
        config["callbacks"] = callbacks
    return config


def build_app(
    agents_dir: Path,
    *,
    skills_dir: Path,
    auth: AuthStrategy | None = None,
    checkpointer: BaseCheckpointSaver | None = None,
    memory_store: BaseStore | None = None,
    models: dict[str, object] | None = None,
    mcp_policy: McpPolicy | None = None,
    only: str | None = None,
) -> FastAPI:
    """`models` is a test-injection seam, keyed by agent name (mirrors
    `compile_agent_graph`'s own `model=` — the real CLI path never passes
    it, so `serve` always resolves real models). `mcp_policy` (§16) is the
    global curated-access policy, applied to every agent served here.

    `only` (§7/§8, standalone `serve <agent> --port N`): restricts
    compilation/mounting to that one agent instead of every agent under
    `agents_dir` — confirmed by hand this needed no new routes or URL shape
    at all, just fewer agents in the loop below. `/agents/{name}/...` stays
    the address for the one agent served, same as multi-agent hosting, so an
    A2A config pointed at a standalone-served agent looks identical to one
    pointed at a multi-agent-hosted one; `binding.url` is already an opaque
    per-agent base in either case (`tool_registry.py`'s own docs). Raises
    loudly if `only` names an agent `discover_agents` doesn't find — the
    same "misconfigured -> fail at startup, not per-request" posture
    `a2a_skills` validation below already uses, rather than silently serving
    zero agents and letting every request 404."""
    auth = auth or NoAuth()
    skill_registry = SkillRegistry(skills_dir)
    models = models or {}
    agent_names = discover_agents(agents_dir)
    if only is not None:
        if only not in agent_names:
            raise FileNotFoundError(f"no agent named {only!r} under {agents_dir}")
        agent_names = [only]
    # §14 (v0.7): one shared tracker across every served agent, backed by the
    # same Store `memory: true` already uses (a different namespace) — real
    # cross-restart/cross-replica circuit-breaker state if --store-db points
    # at Postgres, in-memory-per-process otherwise, same posture memory_store
    # itself already has. Only agents with model_router: configured ever
    # actually read it; constructing one unconditionally is cheap (no I/O
    # until record_success/failure/is_open are called) and matches how
    # checkpointer/memory_store are already shared uniformly.
    reliability_tracker = ReliabilityTracker(store=memory_store)

    graphs: dict[str, CompiledStateGraph] = {}
    # Agent cards (v0.11): compiled at startup from config.yaml + tool registry,
    # served via GET /agents/{name}/card. Used by external routers (or OpenCode)
    # to discover agent capabilities and route prompts to the right agent.
    cards: dict[str, dict] = {}
    card_summaries: list[dict] = []
    # Agents with a `files:` block get a linker (framework/file_links.py): the chat page shows signed links to the files an answer names.
    linkers: dict[str, FileLinker] = {}
    # What the chat page needs to know about each agent without loading its config itself: its graph kind, and for a supervisor the depth it
    # defaults to and its hop limit (GET /agents/{name}).
    agent_info: dict[str, dict] = {}
    # §3/§8: a2a_skills[name] maps this agent's own exposed skill names to
    # the already-resolved tool objects behind them — built once here,
    # alongside compilation, via resolve_agent_tools() directly rather than
    # a second call inside compile_agent_graph (which would resolve every
    # MCP server/knowledge base/etc. this config names twice). A skill is
    # called directly (tool.ainvoke()), bypassing this agent's own model
    # entirely — a plain passthrough, per §13.
    a2a_skills: dict[str, dict[str, BaseTool]] = {}
    for name in agent_names:
        agent_dir = agents_dir / name
        config = load_agent_config(agent_dir / "config.yaml")
        agent_info[name] = {"name": name, "graph": config.graph}
        if config.files is not None:
            linkers[name] = FileLinker(Path(config.files.root), config.files.link_ttl_seconds)
        if config.graph == "supervisor":
            agent_info[name].update(default_depth=config.default_depth, max_hops=config.max_hops)
        tool_registry = build_tool_registry(agent_dir, mcp_policy=mcp_policy)
        precomputed_tools = resolve_agent_tools(
            config,
            tool_registry,
            checkpointer=checkpointer,
            skill_registry=skill_registry,
            memory_store=memory_store,
            agent_dir=agent_dir,
        )
        tools_by_name = {t.name: t for t in precomputed_tools[0]}
        unknown = set(config.a2a_skills) - set(tools_by_name)
        if unknown:
            raise ValueError(
                f"agent {name!r}: a2a_skills {sorted(unknown)} match no resolved "
                f"tool (resolved: {sorted(tools_by_name)}) — check for a typo"
            )
        # §15: a2a_skills bypasses this agent's own graph entirely (that's
        # the whole point — a plain passthrough), which means the graph's
        # own authorize node never runs for a call reaching a skill this
        # way. Exposing an authorization:-gated tool via a2a_skills would
        # silently skip the only enforcement point that config declared —
        # raise loudly here rather than let that be a quiet gap, same
        # "misconfigured safety-relevant field must not silently degrade"
        # posture as requires_approval's own compile-time validation.
        tool_authorizations = precomputed_tools[2]
        gated_but_exposed = set(config.a2a_skills) & set(tool_authorizations)
        if gated_but_exposed:
            raise ValueError(
                f"agent {name!r}: a2a_skills {sorted(gated_but_exposed)} declare "
                "authorization: (§15), but a2a_skills bypasses the graph's "
                "authorize node entirely — exposing them this way would "
                "silently skip that check. Don't expose an authorization-gated "
                "tool via a2a_skills."
            )
        a2a_skills[name] = {skill: tools_by_name[skill] for skill in config.a2a_skills}
        # §17 (v0.11): compile the agent card — read-only data for discovery
        # and routing. Built once at startup, served on GET /agents/{name}/card.
        cards[name] = compile_agent_card(config, precomputed_tools[0])
        card_summaries.append(compile_agent_card_summary(config))

        graphs[name] = load_and_compile_agent(
            agent_dir / "config.yaml",
            skill_registry=skill_registry,
            memory_store=memory_store,
            reliability_tracker=reliability_tracker,
            checkpointer=checkpointer,
            model=models.get(name),
            precomputed_tools=precomputed_tools,
            mcp_policy=mcp_policy,
        )

        # §3/§17 (v0.10): if graph_skill is set, wrap the agent's own compiled
        # graph as one A2A skill — a router can call it to "ask a question to
        # Libby/Opie" and get the full supervisor-mediated answer back. The tool
        # takes a prompt and returns the answer text (last AI message with no
        # tool calls). This goes alongside the per-tool a2a_skills, not replacing them.
        if config.graph_skill:
            graph_for_skill = graphs[name]

            async def _graph_skill_call(prompt: str, config: RunnableConfig | None = None) -> str:
                result = await graph_for_skill.ainvoke(
                    {"messages": [HumanMessage(prompt)]},
                    config=config or {},
                )
                messages = result.get("messages", [])
                # The answer is the last AI message content (no tool calls).
                for msg in reversed(messages):
                    if hasattr(msg, "content") and isinstance(msg.content, str) and msg.content.strip():
                        return msg.content.strip()
                return "(no answer)"

            from langchain_core.tools import StructuredTool

            a2a_skills[name]["__graph__"] = StructuredTool.from_function(
                func=_graph_skill_call,
                name="__graph__",
                description=f"Ask the {name} agent a question and get its full answer (including tool use, supervisor decisions, etc.).",
            )

    # v0.26: optionally discover Lian (router agent) from its known URL.
    # Only enabled when DISCOVER_LIAN=1 (set on opie/central-UI container).
    # Individual agent UIs (libby, etc.) don't include Lian so users
    # don't accidentally select an agent that can't be served locally.
    if os.environ.get("DISCOVER_LIAN") == "1":
        try:
            with httpx.Client(timeout=3.0) as c:
                r = c.get("http://host.docker.internal:8003/agents/lian", follow_redirects=True)
                print(f"[lian] status={r.status_code} is_success={r.is_success}")
                if r.is_success:
                    data = r.json()
                    print(f"[lian] data={data}")
                    card_summaries.append({
                        "name": data.get("name", "lian"),
                        "description": data.get("description", data.get("graph", "router")),
                        "categories": data.get("categories", []),
                    })
                    print(f"[lian] appended, total={len(card_summaries)}")
        except Exception:
            pass  # Lian may not be running or reachable; not fatal

    def _require_auth(
        authorization: str | None = Header(default=None),
        user_id_header: str | None = Header(default=None, alias="X-User-Id"),
    ) -> Identity | None:
        auth.verify(authorization)
        # OidcAuth.decode() extracts the JWT `sub` and claims after passing
        # the same validation as verify(); ApiKeyAuth.decode() can return an
        # Identity when the caller supplies X-User-Id (per-user memory
        # scoping); NoAuth.decode() returns None. The route handler uses the
        # returned identity to populate configurable.user_id for downstream
        # consumers (memory, etc.).
        if isinstance(auth, OidcAuth):
            return auth.decode(authorization)
        if isinstance(auth, ApiKeyAuth):
            return auth.decode(authorization, identity_header=user_id_header)
        return None

    def _graph_for(name: str) -> CompiledStateGraph:
        if name not in graphs:
            raise HTTPException(status_code=404, detail=f"no agent named {name!r}")
        return graphs[name]

    def _skill_for(name: str, skill: str) -> BaseTool:
        if name not in graphs:
            raise HTTPException(status_code=404, detail=f"no agent named {name!r}")
        try:
            return a2a_skills[name][skill]
        except KeyError:
            raise HTTPException(
                status_code=404, detail=f"agent {name!r} has no skill named {skill!r}"
            ) from None

    app = FastAPI(title="langgraph-agent-framework")
    app.state.file_linkers = linkers  # tests (and anything embedding the app) can sign links without going through a stream

    # §17: deliberately outside _require_auth — the static page carries no
    # secret of its own, only the API calls its own JS makes (/agents,
    # /agents/{name}/stream) need a token, and those already go through the
    # same dependency every other route does. FileResponse rather than
    # reading the file into a string here: lets Starlette handle range
    # requests/caching headers correctly, not something worth hand-rolling.
    @app.get("/", responses={200: {"content": {"text/html": {}}, "description": "The static chat UI page."}})
    def index() -> FileResponse:
        return FileResponse(_STATIC_DIR / "index.html")

    @app.get("/logo-default.jpg", responses={200: {"content": {"image/jpeg": {}}, "description": "The framework logo."}})
    def logo() -> FileResponse:
        return FileResponse(_STATIC_DIR / "logo-default.jpg")

    @app.get("/agents", dependencies=[Depends(_require_auth)])
    def list_agents() -> dict[str, list[dict]]:
        return {"agents": card_summaries}

    @app.get("/agents/{name}/card", dependencies=[Depends(_require_auth)])
    def agent_card(name: str) -> dict:
        _graph_for(name)  # the same 404 as every other per-agent route
        return cards[name]

    @app.get("/agents/{name}", dependencies=[Depends(_require_auth)])
    def agent_details(name: str) -> dict:
        _graph_for(name)  # the same 404 as every other per-agent route
        return agent_info[name]

    # Outside _require_auth on purpose: a link opened in a browser cannot carry a header, so the signed, expiring query string is the authorisation.
    @app.get("/files/{name}/{path:path}")
    def get_file(name: str, path: str, exp: int = 0, sig: str = "") -> FileResponse:
        linker = linkers.get(name)
        if linker is None:
            raise HTTPException(status_code=404, detail="no files are served for this agent")
        verdict = linker.check(name, path, exp, sig)
        if verdict == "bad":
            raise HTTPException(status_code=403, detail="this link is not valid")
        if verdict == "expired":
            raise HTTPException(status_code=403, detail="this link has expired; ask the question again to get a new one")
        target = linker.resolve(path)
        if target is None:
            raise HTTPException(status_code=404, detail="that file is not available")
        media_type, inline = content_type(target)
        return FileResponse(
            target,
            media_type=media_type,
            filename=None if inline else target.name,
            content_disposition_type="inline" if inline else "attachment",
            headers={"X-Content-Type-Options": "nosniff", "Referrer-Policy": "no-referrer", "Cache-Control": "private, no-store"},
        )

    @app.get("/agents/{name}/skills/{skill}/schema", dependencies=[Depends(_require_auth)])
    def skill_schema(name: str, skill: str) -> dict:
        return _skill_for(name, skill).args

    @app.post("/agents/{name}/skills/{skill}", dependencies=[Depends(_require_auth)])
    async def call_skill(
        name: str,
        skill: str,
        body: dict,
        x_a2a_identity: str | None = Header(default=None, alias=A2A_IDENTITY_HEADER),
        x_a2a_workspace: str | None = Header(default=None, alias=A2A_WORKSPACE_HEADER),
    ) -> dict:
        # §15: relays whatever identity/workspace the *calling* agent's own
        # context carried (tool_registry.py's _resolve_a2a_binding sends
        # these same two header names) into this call's own configurable —
        # available to the invoked tool's own function if it reads config
        # directly. This bypasses the graph entirely (a2a_skills always
        # does — see build_app()'s own note on why an authorization:-gated
        # tool can't be exposed this way), so this is data availability,
        # not enforcement.
        #
        # ⚠️ Always pass a real, explicit config — never `None` — even when
        # configurable ends up empty. Confirmed by hand, a real bug this
        # avoids: `.ainvoke(body, config=None)` doesn't start a clean,
        # isolated config; LangChain's own contextvar-based propagation
        # (`var_child_runnable_config`) means `config=None` inherits
        # whatever *ambient* config happens to be active in the current
        # context instead — real data leakage if this endpoint is ever
        # reached from inside another LangChain call already running in the
        # same process (exactly what a two-agent same-process embedding, or
        # this framework's own TestClient-driven tests, can do). An
        # explicit `{"configurable": {}}` has no such leakage.
        configurable: dict = {}
        if x_a2a_identity is not None:
            configurable["identity"] = json.loads(x_a2a_identity)
        if x_a2a_workspace is not None:
            configurable["workspace"] = x_a2a_workspace
        result = await _skill_for(name, skill).ainvoke(body, config={"configurable": configurable})
        return {"result": result}

    @app.post("/agents/{name}/chat")
    async def chat(
        name: str,
        body: ChatRequest,
        identity: Identity | None = Depends(_require_auth),
    ) -> ChatResponse:
        graph = _graph_for(name)
        thread_id = _resolve_thread_id(body.thread_id)
        # §6: resuming a paused approval gate sends Command(resume=...) as
        # the invoke input instead of a fresh HumanMessage — the invoker
        # telling the graph how to continue a run it already started, not
        # a node picking its own next step, so this doesn't reintroduce
        # Command-based routing into the declarative path (Decision 2).
        invoke_input = (
            Command(resume=body.resume) if body.resume is not None else {"messages": [HumanMessage(body.prompt)]}
        )
        user_id = identity.subject if identity else None
        result = await graph.ainvoke(
            invoke_input,
            config=_invoke_config(thread_id, identity=identity, user_id=user_id, workspace=body.workspace, depth=body.depth),
        )
        if "__interrupt__" in result:
            return ChatResponse(interrupt=result["__interrupt__"][0].value, thread_id=thread_id)
        return ChatResponse(response=result["messages"][-1].content, thread_id=thread_id)

    def _sources_events(name: str, found_paths: dict[str, int | None], linker: Any, answer: str) -> list[dict]:
        """One `sources` event, after the answer, when the agent serves files and the answer names some it found. Never raises: a link is a
        convenience and must not turn a good answer into an error."""
        if linker is None:
            return []
        try:
            items = linker.sources(name, found_paths, answer)
        except Exception:
            return []
        return [sse("sources", {"items": items})] if items else []

    @app.post("/agents/{name}/stream")
    async def stream(
        name: str,
        body: StreamRequest,
        identity: Identity | None = Depends(_require_auth),
    ) -> EventSourceResponse:
        graph = _graph_for(name)
        stream_mode = "messages" if body.mode == "tokens" else "updates"
        user_id = identity.subject if identity else None
        # §6: resuming a paused approval gate sends Command(resume=...) as
        # the invoke input instead of a fresh HumanMessage — same shape as
        # /chat. The invoker telling the graph how to continue a run it
        # already started, not a node picking its own next step.
        invoke_input = (
            Command(resume=body.resume) if body.resume is not None else {"messages": [HumanMessage(body.prompt)]}
        )

        async def events_generator():
            translator = EventTranslator(agent=name, linker=linkers.get(name))
            try:
                async for namespace, chunk in graph.astream(
                    invoke_input,
                    config=_invoke_config(
                        _resolve_thread_id(body.thread_id), identity=identity, user_id=user_id, workspace=body.workspace, depth=body.depth
                    ),
                    stream_mode="updates",
                    subgraphs=True,
                ):
                    for event, payload in translator.translate(namespace, chunk):
                        yield sse(event, payload)
                if not translator.answered and not translator.interrupted and translator.last_note:
                    # A fast-depth supervisor run ends on its last worker: that worker's closing text is the answer.
                    yield sse("answer", {"content": translator.last_note})
                    for extra in _sources_events(name, translator.found_paths, linkers.get(name), translator.last_note):
                        yield extra
                elif not translator.answered and not translator.interrupted:
                    yield sse("error", {"message": "The agent finished without producing an answer."})
            except Exception as exc:
                try:
                    result = await graph.ainvoke(
                        invoke_input,
                        config=_invoke_config(
                            _resolve_thread_id(body.thread_id), identity=identity, user_id=user_id, workspace=body.workspace, depth=body.depth
                        ),
                    )
                    last_ai = result["messages"][-1] if result.get("messages") else None
                    if last_ai and hasattr(last_ai, "content") and last_ai.content:
                        yield sse("answer", {"content": last_ai.content})
                    else:
                        yield sse("error", {"message": "The agent returned no answer. Please try again."})
                except Exception:
                    yield sse("error", {"message": "The agent returned an error. Please try again."})
            yield {"event": "done", "data": ""}

        if body.mode == "events":
            return EventSourceResponse(events_generator())

        async def event_generator():
            async for chunk in graph.astream(
                invoke_input,
                config=_invoke_config(
                    _resolve_thread_id(body.thread_id), identity=identity, user_id=user_id, workspace=body.workspace, depth=body.depth
                ),
                stream_mode=stream_mode,
            ):
                if body.mode == "tokens":
                    message_chunk, _metadata = chunk
                    if isinstance(message_chunk, AIMessageChunk) and message_chunk.content:
                        yield {"event": "token", "data": json.dumps({"delta": message_chunk.content})}
                else:
                    for node_name, node_update in chunk.items():
                        last = node_update["messages"][-1]
                        yield {
                            "event": "step",
                            "data": json.dumps({"node": node_name, "content": last.content}),
                        }
            yield {"event": "done", "data": ""}

        return EventSourceResponse(event_generator())

    # §18 (v0.12): lightweight health check — a single prompt that runs through
    # the agent's own model and tool chain. Designed for Gatus / synthetic
    # monitoring: the prompt targets the agent's most-critical capability
    # (Opie → DNS resolution, Libby → file listing, etc.). Unauthenticated,
    # so the monitor doesn't need to carry a token.
    @app.get("/agents/{name}/health")
    async def health(name: str, prompt: str | None = None) -> HealthResponse:
        graph = _graph_for(name)
        # The default prompt for a supervisor is "resolve X" which exercises
        # the structured-output routing path — a model-only response (FINISH)
        # is itself a real health signal, but tool-based prompts (DNS, file
        # listing) are more discriminating: they catch a broken tool chain,
        # a missing env var, or a dead upstream service.
        q = prompt or "Say hello in exactly one word."
        try:
            result = await graph.ainvoke(
                {"messages": [HumanMessage(q)]},
                config=_invoke_config(_resolve_thread_id(None)),
            )
            answer = result.get("messages", [])[-1].content if result.get("messages") else ""
            return HealthResponse(ok=True, answer=answer)
        except Exception as exc:
            return HealthResponse(ok=False, error=f"{type(exc).__name__}: {exc}")

    return app
