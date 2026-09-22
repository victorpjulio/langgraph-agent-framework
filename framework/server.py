"""HTTP server (§7/§8): one FastAPI app exposing every agent under
`agents_dir` as chat + streaming endpoints. `serve <agent> --port N` (CLI,
still open) would just be this same app pointed at a directory containing
one agent — no separate code path needed.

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
raises `HTTPException(401)` on failure. Two are built: `NoAuth` (default)
and `ApiKeyAuth` (bearer token, `--auth-token`). `OIDC`, the third strategy
§8 names, is **not built** — the CLI's `--auth` flag only accepts
`none`/`api-key` (`argparse` `choices=`), so selecting anything else fails
immediately and clearly rather than deep inside request handling.
"""

from __future__ import annotations

import json
import uuid
from pathlib import Path
from typing import Literal, Protocol

from fastapi import Depends, FastAPI, Header, HTTPException
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph.state import CompiledStateGraph
from langgraph.store.base import BaseStore
from langchain_core.messages import AIMessageChunk, HumanMessage
from pydantic import BaseModel
from sse_starlette.sse import EventSourceResponse

from framework.agent_loader import load_and_compile_agent
from framework.cli import discover_agents
from framework.skill_registry import SkillRegistry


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


class ChatRequest(BaseModel):
    prompt: str
    thread_id: str | None = None


class ChatResponse(BaseModel):
    response: str


class StreamRequest(BaseModel):
    prompt: str
    thread_id: str | None = None
    mode: Literal["tokens", "steps"] = "tokens"


def _invoke_config(thread_id: str | None) -> dict:
    """Confirmed by hand, a real bug this fixes: every agent here is always
    compiled with a checkpointer (§8's whole point — one shared checkpointer
    across requests). Once a graph has a checkpointer, LangGraph *requires*
    `configurable.thread_id` on every `.invoke()`/`.astream()` call — passing
    `config=None` (the old behavior here when a caller omitted `thread_id`)
    raises `ValueError: Checkpointer requires one or more of the following
    'configurable' keys: thread_id, ...`, a 500 on every request with no
    `thread_id`. A caller who doesn't care about continuing a conversation
    still needs *some* thread_id to satisfy the checkpointer — a fresh
    random one per request, functionally a one-off, single-turn thread."""
    return {"configurable": {"thread_id": thread_id or str(uuid.uuid4())}}


def build_app(
    agents_dir: Path,
    *,
    skills_dir: Path,
    auth: AuthStrategy | None = None,
    checkpointer: BaseCheckpointSaver | None = None,
    memory_store: BaseStore | None = None,
    models: dict[str, object] | None = None,
) -> FastAPI:
    """`models` is a test-injection seam, keyed by agent name (mirrors
    `compile_agent_graph`'s own `model=` — the real CLI path never passes
    it, so `serve` always resolves real models)."""
    auth = auth or NoAuth()
    skill_registry = SkillRegistry(skills_dir)
    models = models or {}

    graphs: dict[str, CompiledStateGraph] = {}
    for name in discover_agents(agents_dir):
        agent_dir = agents_dir / name
        graphs[name] = load_and_compile_agent(
            agent_dir / "config.yaml",
            skill_registry=skill_registry,
            memory_store=memory_store,
            checkpointer=checkpointer,
            model=models.get(name),
        )

    def _require_auth(authorization: str | None = Header(default=None)) -> None:
        auth.verify(authorization)

    def _graph_for(name: str) -> CompiledStateGraph:
        if name not in graphs:
            raise HTTPException(status_code=404, detail=f"no agent named {name!r}")
        return graphs[name]

    app = FastAPI(title="langgraph-agent-framework")

    @app.get("/agents", dependencies=[Depends(_require_auth)])
    def list_agents() -> dict[str, list[str]]:
        return {"agents": sorted(graphs)}

    @app.post("/agents/{name}/chat", dependencies=[Depends(_require_auth)])
    async def chat(name: str, body: ChatRequest) -> ChatResponse:
        graph = _graph_for(name)
        result = await graph.ainvoke(
            {"messages": [HumanMessage(body.prompt)]}, config=_invoke_config(body.thread_id)
        )
        return ChatResponse(response=result["messages"][-1].content)

    @app.post("/agents/{name}/stream", dependencies=[Depends(_require_auth)])
    async def stream(name: str, body: StreamRequest) -> EventSourceResponse:
        graph = _graph_for(name)
        stream_mode = "messages" if body.mode == "tokens" else "updates"

        async def event_generator():
            async for chunk in graph.astream(
                {"messages": [HumanMessage(body.prompt)]},
                config=_invoke_config(body.thread_id),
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

    return app
