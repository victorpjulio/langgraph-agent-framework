"""Tool registry (§3): resolves config `tools:` entries into bound LangChain tools.

Native `@tool` functions are looked up by name from a registry the caller
populates. MCP servers (`type: mcp`) connect over stdio or HTTP (streamable-http
or SSE) via `langchain-mcp-adapters` and resolve to *every* tool the server
exposes — `name` labels the server binding, not a single tool. `type: a2a`
(§8, v0.5) calls one named skill on another `serve`d agent over a real HTTP
POST — see `_resolve_a2a_binding`.
"""

from __future__ import annotations

import asyncio
import json
from typing import Any

import httpx
from langchain_core.runnables import RunnableConfig
from langchain_core.tools import BaseTool, StructuredTool
from langchain_mcp_adapters.client import MultiServerMCPClient
from pydantic import BaseModel, create_model

from framework.authorization import Identity
from framework.config_schema import ToolBinding, ToolRef
from framework.tool_access import McpPolicy, apply_allow_deny, global_denies_for_binding

# §15 (v0.6): the wire-format headers an A2A call carries the *calling*
# context's identity/workspace over — a real HTTP header, not the JSON
# body, so a tool's own argument schema never has to make room for them.
# server.py's /skills/{skill} endpoint reads these same two names.
A2A_IDENTITY_HEADER = "X-A2A-Identity"
A2A_WORKSPACE_HEADER = "X-A2A-Workspace"

_BINDING_MILESTONE: dict[str, str] = {}



def _bridge_to_sync(async_tool: BaseTool) -> BaseTool:
    """Wraps an async-only tool (every tool langchain-mcp-adapters returns —
    confirmed by hand: `StructuredTool.invoke()` on one raises
    `NotImplementedError: StructuredTool does not support sync invocation`) so
    it's callable from this framework's synchronous graph execution.

    Each sync call does its own `asyncio.run()` — safe here because nothing in
    this framework's call stack has an event loop already running, but it also
    means each invocation opens a fresh MCP session rather than reusing one.
    Confirmed by hand: two calls through the bridge each logged a fresh
    `ListToolsRequest` before their `CallToolRequest`. Correct, not fast — a
    persistent-session optimization is a reasonable later improvement, not a
    v0.2 requirement.
    """

    def sync_fn(**kwargs):
        return asyncio.run(async_tool.ainvoke(kwargs))

    return StructuredTool.from_function(
        func=sync_fn,
        coroutine=async_tool.coroutine,
        name=async_tool.name,
        description=async_tool.description,
        args_schema=async_tool.args_schema,
    )


def _build_connection(binding: ToolBinding) -> dict:
    """Builds the connection dict `MultiServerMCPClient` expects.

    ⚠️ The server-side transport literal (`FastMCP.run(transport=...)`) spells
    HTTP transport `'streamable-http'` (hyphen); the client-side connection
    literal here is `'streamable_http'` (underscore) — confirmed by hand, not
    assumed. Getting this wrong doesn't raise a clear error, it just fails to
    connect, so it's worth flagging loudly rather than only in a comment
    someone has to already know to look for.
    """
    if binding.command is not None:
        return {
            "transport": "stdio",
            "command": binding.command,
            "args": binding.args,
        }
    if binding.url is not None:
        return {"transport": binding.transport or "streamable_http", "url": binding.url}
    raise ValueError(
        f"mcp binding {binding.name!r} needs either 'command' (stdio) or 'url' "
        "(streamable_http/sse)"
    )


def _resolve_mcp_binding(
    binding: ToolBinding, mcp_policy: McpPolicy, extra_allowed: list[str]
) -> list[BaseTool]:
    connection = _build_connection(binding)

    async def fetch() -> list[BaseTool]:
        client = MultiServerMCPClient({binding.name: connection})
        return await client.get_tools()

    tools = asyncio.run(fetch())
    tools = [_bridge_to_sync(t) for t in tools]

    # §16 curated access: global (keyed on this binding's real connection
    # identity, not its chosen name — see tool_access.py's module docstring)
    # and binding ("skill") level combine into one deny set here, since only
    # here does the code still know which specific binding produced these
    # tools. `extra_allowed` is the *agent's own* allowed_tools (passed in
    # from resolve_agent_tools()) — without it here, a tool this stage drops
    # is gone before agent-level filtering ever runs, so agent-level allow
    # would have nothing left to override; "explicit allow wins" has to be
    # evaluated against every deny source at once, not just the one at its
    # own layer. Confirmed by hand: without this, a live agent config with
    # global deny + agent-level allowed_tools still couldn't call the tool —
    # the fix this parameter is here for.
    disallowed = [*global_denies_for_binding(mcp_policy, binding), *binding.disallowed_tools]
    allowed = [*binding.allowed_tools, *extra_allowed]
    return apply_allow_deny(tools, disallowed=disallowed, allowed=allowed)


_JSON_SCHEMA_TYPES: dict[str, type] = {
    "string": str,
    "integer": int,
    "number": float,
    "boolean": bool,
    "array": list,
    "object": dict,
}


def _build_args_schema(name: str, properties: dict) -> type[BaseModel]:
    """Confirmed by hand, a real bug this avoids: `StructuredTool.from_
    function` with no `args_schema` infers one from a plain `**kwargs`
    function signature — but that produces a schema with one field
    literally named `"kwargs"`, not "accept any top-level key," so a real
    call like `{"query": "x"}` silently resolves to an empty call, no error,
    no data. A permissive `model_config = ConfigDict(extra="allow")` with
    zero *declared* fields has the exact same problem — LangChain's own
    argument-forwarding only forwards fields it knows are declared.
    `pydantic.create_model` with the *real* field names/types (fetched from
    the remote skill's own schema — see `_resolve_a2a_binding`) is the
    fix, confirmed by hand: a concretely-declared field forwards correctly."""
    fields = {
        field_name: (_JSON_SCHEMA_TYPES.get(spec.get("type"), Any), ...)
        for field_name, spec in properties.items()
    }
    return create_model(f"{name}Args", **fields)


def _resolve_a2a_binding(binding: ToolBinding) -> list[BaseTool]:
    """§3/§8: `type: a2a` calls one named skill on another `serve`d agent.
    `binding.url` is that specific agent's own base URL — the same path
    `server.py`'s `/chat`/`/stream` endpoints live under, e.g.
    `http://localhost:8000/agents/memory-demo`. That base is identical
    whether the remote is multi-agent-hosted (`serve`, no positional agent)
    or standalone-served (`serve <agent> --port N`, v0.8) — `binding.url` is
    an opaque per-agent base either way, so an A2A config never needs to
    know or care which mode the remote actually runs in.
    `binding.skill` names which of that agent's own `a2a_skills` to call —
    `server.py`'s `/skills/{skill}` endpoint invokes that tool directly,
    bypassing the remote agent's own model/graph entirely: a plain
    passthrough, per §13's "default to native tools ... a dumb passthrough"
    framing, just reached over HTTP instead of in-process.

    Fetches the skill's real JSON-schema arg names/types from `server.py`'s
    `/skills/{skill}/schema` at *resolve* time (once, same as MCP's own
    `client.get_tools()` discovers real tool schemas over the wire) — the
    local tool's schema mirrors the remote one exactly, so the model calls
    it with the skill's real argument names, not a generic passthrough.

    A plain synchronous `httpx.Client` — no `asyncio.run()`/sync-bridge
    needed the way MCP's async-only tools require. `ToolNode` already
    dispatches every sync tool call (this one included) through its own
    worker thread, confirmed safe for exactly this reason (§6/§8).

    §15 identity propagation: `config: RunnableConfig` is an *additional*
    parameter alongside `**kwargs` — confirmed by hand this doesn't leak
    into the tool's own declared schema (LangChain recognizes `config` as a
    special injectable parameter regardless of whether `args_schema` is
    inferred or, as here, explicitly built) and that it really does arrive
    at a plain function-based tool's own call, through `ToolNode`'s
    threaded dispatch, inside a real compiled graph — not assumed from how
    graph nodes receive it. `identity`/`workspace` travel as headers, not
    the JSON body, so the wire format for the tool's own arguments never
    changes: a remote call carries no identity/workspace at all if the
    calling context has none, same "opt-in, no backing data -> absent, not
    an error" shape used elsewhere in this framework."""
    if not binding.url or not binding.skill:
        raise ValueError(f"a2a binding {binding.name!r} needs both 'url' and 'skill'")
    base = binding.url.rstrip("/")
    endpoint = f"{base}/skills/{binding.skill}"

    with httpx.Client(timeout=30.0) as client:
        schema_response = client.get(f"{endpoint}/schema")
        schema_response.raise_for_status()
        properties = schema_response.json()

    args_schema = _build_args_schema(binding.name, properties)

    def call(config: RunnableConfig, **kwargs):
        headers = {}
        configurable = (config or {}).get("configurable", {})
        identity = configurable.get("identity")
        workspace = configurable.get("workspace")
        if identity is not None:
            identity_dict = identity.model_dump() if isinstance(identity, Identity) else identity
            headers[A2A_IDENTITY_HEADER] = json.dumps(identity_dict)
        if workspace is not None:
            headers[A2A_WORKSPACE_HEADER] = workspace
        with httpx.Client(timeout=30.0) as client:
            response = client.post(endpoint, json=kwargs, headers=headers)
            response.raise_for_status()
            return response.json()["result"]

    return [
        StructuredTool.from_function(
            func=call,
            name=binding.name,
            description=f"Calls the {binding.skill!r} skill on the remote agent at {binding.url}.",
            args_schema=args_schema,
        )
    ]


class ToolRegistry:
    """Maps native tool names to bound LangChain tools."""

    def __init__(self, mcp_policy: McpPolicy | None = None) -> None:
        self._native: dict[str, BaseTool] = {}
        self._mcp_policy = mcp_policy or McpPolicy()

    def register(self, tool: BaseTool) -> None:
        self._native[tool.name] = tool

    def resolve(self, refs: list[ToolRef], *, agent_allowed_tools: list[str] | None = None) -> list[BaseTool]:
        """`agent_allowed_tools` (§16) is the *agent's own* allowed_tools —
        threaded down so an MCP binding's global/binding-level deny can be
        overridden by it too, not just by the binding's own allowed_tools.
        Without this, agent-level allow would have nothing left to override:
        a tool a global policy or binding-level disallowed_tools drops is
        gone before agent-level filtering (resolve_agent_tools()) ever runs."""
        extra_allowed = agent_allowed_tools or []
        resolved: list[BaseTool] = []
        for ref in refs:
            resolved.extend(self._resolve_one(ref, extra_allowed))
        return resolved

    def _resolve_one(self, ref: ToolRef, extra_allowed: list[str]) -> list[BaseTool]:
        if isinstance(ref, ToolBinding):
            if ref.type == "mcp":
                return _resolve_mcp_binding(ref, self._mcp_policy, extra_allowed)
            if ref.type == "a2a":
                return _resolve_a2a_binding(ref)
            if ref.type == "native":
                # §15: the same plain-name lookup a bare string in tools:
                # uses — a ToolBinding with type: native exists only to
                # carry an authorization: block (or, later, other per-tool
                # metadata) a bare string has no room for; it resolves
                # identically otherwise.
                return [self._resolve_native(ref.name)]
            raise NotImplementedError(
                f"tool binding type={ref.type!r} (name={ref.name!r}) is not wired "
                f"up until {_BINDING_MILESTONE[ref.type]} — see docs/design.md §3"
            )
        return [self._resolve_native(ref)]

    def _resolve_native(self, name: str) -> BaseTool:
        try:
            return self._native[name]
        except KeyError:
            raise KeyError(
                f"no native tool registered under name {name!r}; register it with "
                "ToolRegistry.register() before resolving"
            ) from None
