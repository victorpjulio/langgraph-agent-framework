import sys
import urllib.error
import urllib.request
from pathlib import Path

import httpx
import pytest
from langchain_core.tools import tool

from framework.config_schema import ToolBinding
from framework.tool_access import McpPolicy, McpPolicyMatch, McpPolicyRule
from framework.tool_registry import ToolRegistry, _build_connection

MCP_ECHO_SERVER = str(Path(__file__).parent / "fixtures" / "mcp_echo_server.py")
MCP_MULTI_TOOL_SERVER = str(Path(__file__).parent / "fixtures" / "mcp_multi_tool_server.py")
# The live HTTP server (started manually, outside this sandbox — see
# test_mcp_binding_over_real_http_transport) listens on 8791. The "nothing is
# listening" negative test below deliberately uses a different port so it
# doesn't spuriously start passing/failing depending on whether that server
# happens to be up when the suite runs.
HTTP_MCP_LIVE_PORT = 8791
HTTP_MCP_NOTHING_LISTENING_PORT = 18791


@tool
def word_count(text: str) -> int:
    """Count words in text."""
    return len(text.split())


def test_resolves_registered_native_tool():
    registry = ToolRegistry()
    registry.register(word_count)
    resolved = registry.resolve(["word_count"])
    assert resolved == [word_count]


def test_unregistered_native_tool_raises_key_error():
    registry = ToolRegistry()
    with pytest.raises(KeyError, match="word_count"):
        registry.resolve(["word_count"])


def test_type_native_binding_resolves_the_same_way_as_a_bare_string():
    """§15: a ToolBinding with type: native (the default when type is
    omitted) exists only to carry an authorization: block a bare string has
    no room for — resolution itself is identical to the plain-string path."""
    registry = ToolRegistry()
    registry.register(word_count)

    resolved = registry.resolve([ToolBinding(name="word_count")])

    assert resolved == [word_count]


def test_mcp_binding_resolves_real_stdio_server_and_invokes_it():
    """Not mocked: spawns the real fixture MCP server as a subprocess over
    stdio, fetches its real tool list via the real MCP protocol, and invokes
    the resolved (sync-bridged) tool for real."""
    registry = ToolRegistry()
    binding = ToolBinding(
        type="mcp", name="echo-server", command=sys.executable, args=[MCP_ECHO_SERVER]
    )
    resolved = registry.resolve([binding])

    assert [t.name for t in resolved] == ["echo_reverse"]
    result = resolved[0].invoke({"text": "hello"})
    assert result[0]["text"] == "olleh"


def test_mcp_connection_shape_stdio():
    binding = ToolBinding(type="mcp", name="s", command="python3", args=["server.py"])
    assert _build_connection(binding) == {
        "transport": "stdio",
        "command": "python3",
        "args": ["server.py"],
    }


def test_mcp_connection_shape_url_defaults_to_streamable_http():
    binding = ToolBinding(type="mcp", name="s", url="http://localhost:9000/mcp")
    # NOTE: the connection literal is "streamable_http" (underscore) — the
    # server-side FastMCP.run(transport=...) literal is "streamable-http"
    # (hyphen). Confirmed by hand: these are genuinely different strings for
    # the client vs. server side of the same transport.
    assert _build_connection(binding) == {
        "transport": "streamable_http",
        "url": "http://localhost:9000/mcp",
    }


def test_mcp_connection_shape_url_explicit_sse():
    binding = ToolBinding(
        type="mcp", name="s", url="http://localhost:9000/sse", transport="sse"
    )
    assert _build_connection(binding) == {
        "transport": "sse",
        "url": "http://localhost:9000/sse",
    }


def test_mcp_binding_with_url_reaches_real_connection_code_and_fails_cleanly():
    """Can't spin up a real listening MCP HTTP server in this sandbox (binding
    a TCP socket is denied here — confirmed by hand, distinct from the
    ollama-CLI dial restriction found earlier). This proves the honest next
    best thing: resolution reaches real outgoing-connection code and fails at
    "nothing is listening," not at a bug in connection construction/dispatch."""
    registry = ToolRegistry()
    binding = ToolBinding(
        type="mcp",
        name="nothing-here",
        url=f"http://127.0.0.1:{HTTP_MCP_NOTHING_LISTENING_PORT}/mcp",
    )
    with pytest.raises(ExceptionGroup):
        registry.resolve([binding])


def _http_mcp_server_reachable(port: int = HTTP_MCP_LIVE_PORT) -> bool:
    """Uses `urllib.request` (stdlib), deliberately not `socket.create_
    connection` — confirmed by hand: raw socket connects are denied in this
    sandbox (`PermissionError: Operation not permitted`) even when the target
    is genuinely reachable via a real HTTP client, the same pattern already
    documented for the `ollama` CLI binary's blocked raw dial, just hitting a
    plain reachability probe this time instead of a third-party binary."""
    try:
        urllib.request.urlopen(f"http://127.0.0.1:{port}/mcp", timeout=1)
        return True
    except urllib.error.HTTPError:
        return True  # reached the server; it just didn't like a bare GET
    except OSError:
        return False


@pytest.mark.skipif(
    not _http_mcp_server_reachable(),
    reason=(
        "needs `uv run python tests/fixtures/mcp_http_echo_server.py "
        "streamable-http` running on 127.0.0.1:8791, started manually outside "
        "this sandbox (binding a listening socket here is denied — confirmed "
        "by hand). Skips cleanly when it isn't there, so the suite's "
        "'never hits the real network by default' invariant stays true; runs "
        "for real whenever that server happens to be up."
    ),
)
def test_mcp_binding_over_real_http_transport():
    """The one MCP transport this suite otherwise only verifies to "reaches
    real connection code, fails correctly" (§3) — confirmed live, for real:
    real tool discovery and a real invocation against a real streamable-http
    MCP server, round-tripping through the actual sync bridge. Verified by
    hand outside this test too, including through a full compiled graph with
    ToolNode dispatch — this test covers the ToolRegistry-level round trip."""
    registry = ToolRegistry()
    binding = ToolBinding(
        type="mcp", name="echo-http", url=f"http://127.0.0.1:{HTTP_MCP_LIVE_PORT}/mcp"
    )
    resolved = registry.resolve([binding])

    assert [t.name for t in resolved] == ["echo_reverse"]
    result = resolved[0].invoke({"text": "hello streamable-http"})
    assert result[0]["text"] == "ptth-elbamaerts olleh"


def test_mcp_binding_without_command_raises_value_error():
    registry = ToolRegistry()
    binding = ToolBinding(type="mcp", name="broken")
    with pytest.raises(ValueError, match="command"):
        registry.resolve([binding])


def test_mcp_binding_level_disallowed_tools_narrows_a_real_server():
    """§16 "skill" level: a real, two-tool MCP server, narrowed to one tool
    by the binding's own disallowed_tools — no global policy involved."""
    registry = ToolRegistry()
    binding = ToolBinding(
        type="mcp",
        name="multi-tool-server",
        command=sys.executable,
        args=[MCP_MULTI_TOOL_SERVER],
        disallowed_tools=["delete_thing"],
    )
    resolved = registry.resolve([binding])

    assert [t.name for t in resolved] == ["read_thing"]


def test_mcp_binding_level_allowed_tools_overrides_disallowed():
    registry = ToolRegistry()
    binding = ToolBinding(
        type="mcp",
        name="multi-tool-server",
        command=sys.executable,
        args=[MCP_MULTI_TOOL_SERVER],
        disallowed_tools=["delete_thing"],
        allowed_tools=["delete_thing"],
    )
    resolved = registry.resolve([binding])

    assert {t.name for t in resolved} == {"read_thing", "delete_thing"}


def test_mcp_global_policy_denies_by_real_connection_identity():
    """§16 global level: the policy is keyed on the binding's real command +
    args, not on the locally-chosen `name:` — two bindings with different
    names but the same real target both get the same policy applied, which
    is the point (sidesteps claude-agent-framework's alias-bypass problem)."""
    policy = McpPolicy(
        policies=[
            McpPolicyRule(
                match=McpPolicyMatch(command=sys.executable, args=[MCP_MULTI_TOOL_SERVER]),
                disallowed_tools=["delete_thing"],
            )
        ]
    )
    registry = ToolRegistry(mcp_policy=policy)
    binding = ToolBinding(
        type="mcp",
        name="renamed-alias",  # deliberately different from any policy match field
        command=sys.executable,
        args=[MCP_MULTI_TOOL_SERVER],
    )
    resolved = registry.resolve([binding])

    assert [t.name for t in resolved] == ["read_thing"]


def test_mcp_global_policy_does_not_match_a_different_binding():
    policy = McpPolicy(
        policies=[
            McpPolicyRule(
                match=McpPolicyMatch(command=sys.executable, args=["some/other/server.py"]),
                disallowed_tools=["delete_thing"],
            )
        ]
    )
    registry = ToolRegistry(mcp_policy=policy)
    binding = ToolBinding(
        type="mcp", name="multi-tool-server", command=sys.executable, args=[MCP_MULTI_TOOL_SERVER]
    )
    resolved = registry.resolve([binding])

    assert {t.name for t in resolved} == {"read_thing", "delete_thing"}


def test_mcp_binding_level_allow_overrides_global_deny():
    """Explicit allow at the more specific (binding) layer overrides a global
    deny — same "explicit allow wins" rule composing across layers."""
    policy = McpPolicy(
        policies=[
            McpPolicyRule(
                match=McpPolicyMatch(command=sys.executable, args=[MCP_MULTI_TOOL_SERVER]),
                disallowed_tools=["delete_thing"],
            )
        ]
    )
    registry = ToolRegistry(mcp_policy=policy)
    binding = ToolBinding(
        type="mcp",
        name="multi-tool-server",
        command=sys.executable,
        args=[MCP_MULTI_TOOL_SERVER],
        allowed_tools=["delete_thing"],
    )
    resolved = registry.resolve([binding])

    assert {t.name for t in resolved} == {"read_thing", "delete_thing"}


def test_a2a_binding_calls_the_real_httpx_stack_via_a_mock_transport(monkeypatch):
    """§3/§8: not mocked at the httpx level — a real httpx.Client, real JSON
    request/response serialization, real raise_for_status() — only the
    actual network transport is swapped for httpx's own MockTransport, so
    this exercises the genuine HTTP client code path without a real socket
    (confirmed elsewhere in this session: binding/connecting a real one is
    denied in this sandbox). Resolution does a real schema GET first (same
    as MCP's own client.get_tools() discovering real schemas over the wire),
    then the actual call is a real POST with the discovered field name."""
    captured = {}

    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "GET":
            return httpx.Response(200, json={"query": {"type": "string"}})
        captured["url"] = str(request.url)
        captured["body"] = request.read()
        return httpx.Response(200, json={"result": "widgets are small parts"})

    real_client = httpx.Client
    monkeypatch.setattr(
        "framework.tool_registry.httpx.Client",
        lambda **kwargs: real_client(transport=httpx.MockTransport(handler), **kwargs),
    )

    registry = ToolRegistry()
    binding = ToolBinding(
        type="a2a", name="knowledge_base", url="http://localhost:8102/agents/rag-agent", skill="retrieve"
    )
    resolved = registry.resolve([binding])

    assert [t.name for t in resolved] == ["knowledge_base"]
    assert resolved[0].args == {"query": {"title": "Query", "type": "string"}}
    result = resolved[0].invoke({"query": "what are widgets"})

    assert result == "widgets are small parts"
    assert captured["url"] == "http://localhost:8102/agents/rag-agent/skills/retrieve"
    assert b"what are widgets" in captured["body"]


def test_a2a_binding_forwards_identity_and_workspace_as_headers(monkeypatch):
    """§15: identity/workspace travel as real HTTP headers, not the JSON
    body — confirmed here the header names match server.py's own constants
    and that the body still carries only the tool's own declared args."""
    captured = {}

    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "GET":
            return httpx.Response(200, json={"query": {"type": "string"}})
        captured["headers"] = dict(request.headers)
        captured["body"] = request.read()
        return httpx.Response(200, json={"result": "widgets are small parts"})

    real_client = httpx.Client
    monkeypatch.setattr(
        "framework.tool_registry.httpx.Client",
        lambda **kwargs: real_client(transport=httpx.MockTransport(handler), **kwargs),
    )

    registry = ToolRegistry()
    binding = ToolBinding(
        type="a2a", name="knowledge_base", url="http://localhost:8102/agents/rag-agent", skill="retrieve"
    )
    resolved = registry.resolve([binding])

    result = resolved[0].invoke(
        {"query": "what are widgets"},
        config={"configurable": {"identity": {"subject": "alice", "claims": {}}, "workspace": "ws-1"}},
    )

    assert result == "widgets are small parts"
    assert captured["headers"]["x-a2a-identity"] == '{"subject": "alice", "claims": {}}'
    assert captured["headers"]["x-a2a-workspace"] == "ws-1"
    assert captured["body"] == b'{"query":"what are widgets"}'


def test_a2a_binding_sends_no_identity_headers_when_configurable_has_none(monkeypatch):
    """Opt-in, no backing data -> absent, not an error — same shape used
    elsewhere in this framework (skill_registry=None, memory_store=None)."""
    captured = {}

    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "GET":
            return httpx.Response(200, json={"query": {"type": "string"}})
        captured["headers"] = dict(request.headers)
        return httpx.Response(200, json={"result": "widgets are small parts"})

    real_client = httpx.Client
    monkeypatch.setattr(
        "framework.tool_registry.httpx.Client",
        lambda **kwargs: real_client(transport=httpx.MockTransport(handler), **kwargs),
    )

    registry = ToolRegistry()
    binding = ToolBinding(
        type="a2a", name="knowledge_base", url="http://localhost:8102/agents/rag-agent", skill="retrieve"
    )
    resolved = registry.resolve([binding])

    resolved[0].invoke({"query": "what are widgets"})

    assert "x-a2a-identity" not in captured["headers"]
    assert "x-a2a-workspace" not in captured["headers"]


def test_a2a_binding_propagates_a_real_non_2xx_response(monkeypatch):
    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "GET":
            return httpx.Response(200, json={"query": {"type": "string"}})
        return httpx.Response(404, json={"detail": "no skill named 'nope'"})

    real_client = httpx.Client
    monkeypatch.setattr(
        "framework.tool_registry.httpx.Client",
        lambda **kwargs: real_client(transport=httpx.MockTransport(handler), **kwargs),
    )

    registry = ToolRegistry()
    binding = ToolBinding(type="a2a", name="broken", url="http://localhost:8102/agents/rag-agent", skill="nope")
    resolved = registry.resolve([binding])

    with pytest.raises(httpx.HTTPStatusError):
        resolved[0].invoke({"query": "x"})


def test_a2a_binding_without_url_or_skill_raises_value_error():
    registry = ToolRegistry()
    binding = ToolBinding(type="a2a", name="broken")
    with pytest.raises(ValueError, match="url.*skill"):
        registry.resolve([binding])
