import sys
from pathlib import Path

import pytest
from langchain_core.tools import tool

from framework.config_schema import ToolBinding
from framework.tool_registry import ToolRegistry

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


def test_mcp_binding_with_url_raises_not_implemented():
    registry = ToolRegistry()
    binding = ToolBinding(type="mcp", name="remote-mcp", url="http://localhost:9000")
    with pytest.raises(NotImplementedError, match="HTTP/SSE"):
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
