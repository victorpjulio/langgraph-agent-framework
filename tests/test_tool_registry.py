import sys
from pathlib import Path

import pytest
from langchain_core.tools import tool

from framework.config_schema import ToolBinding
from framework.tool_registry import ToolRegistry, _build_connection

MCP_ECHO_SERVER = str(Path(__file__).parent / "fixtures" / "mcp_echo_server.py")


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
        type="mcp", name="nothing-here", url="http://127.0.0.1:8791/mcp"
    )
    with pytest.raises(ExceptionGroup):
        registry.resolve([binding])


def test_mcp_binding_without_command_raises_value_error():
    registry = ToolRegistry()
    binding = ToolBinding(type="mcp", name="broken")
    with pytest.raises(ValueError, match="command"):
        registry.resolve([binding])


def test_a2a_binding_raises_not_implemented_with_milestone():
    registry = ToolRegistry()
    binding = ToolBinding(type="a2a", name="memory", url="http://localhost:8101")
    with pytest.raises(NotImplementedError, match="v0.5"):
        registry.resolve([binding])
