import pytest
from langchain_core.tools import tool

from framework.config_schema import ToolBinding
from framework.tool_registry import ToolRegistry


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


def test_mcp_binding_raises_not_implemented_with_milestone():
    registry = ToolRegistry()
    binding = ToolBinding(type="mcp", name="splunk")
    with pytest.raises(NotImplementedError, match="v0.2"):
        registry.resolve([binding])


def test_a2a_binding_raises_not_implemented_with_milestone():
    registry = ToolRegistry()
    binding = ToolBinding(type="a2a", name="memory", url="http://localhost:8101")
    with pytest.raises(NotImplementedError, match="v0.5"):
        registry.resolve([binding])
