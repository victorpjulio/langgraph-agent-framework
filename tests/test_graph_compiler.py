import sys
from pathlib import Path

import pytest
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.tools import tool

from framework.config_schema import (
    AgentConfig,
    ModelCandidate,
    ModelConfig,
    ModelRouterConfig,
    ToolBinding,
)
from framework.graph_compiler import compile_agent_graph
from framework.tool_registry import ToolRegistry

MCP_ECHO_SERVER = str(Path(__file__).parent / "fixtures" / "mcp_echo_server.py")


@tool
def word_count(text: str) -> int:
    """Count words in text."""
    return len(text.split())


class FakeToolCallingChatModel(GenericFakeChatModel):
    """GenericFakeChatModel's `bind_tools` raises NotImplementedError (the base
    class's default) — this override makes it a no-op so canned tool-call
    messages can be replayed without a real provider validating the schema."""

    def bind_tools(self, tools, *, tool_choice=None, **kwargs):
        return self


def _config(tools: list[str]) -> AgentConfig:
    return AgentConfig(
        name="test-agent",
        model=ModelConfig(provider="anthropic", model="claude-sonnet-4-6"),
        tools=tools,
    )


def _registry() -> ToolRegistry:
    registry = ToolRegistry()
    registry.register(word_count)
    return registry


def test_single_topology_no_tools_goes_straight_to_end():
    fake_model = GenericFakeChatModel(messages=iter([AIMessage(content="hi there")]))
    graph = compile_agent_graph(_config(tools=[]), ToolRegistry(), model=fake_model)

    result = graph.invoke({"messages": [HumanMessage("hello")], "scratch": {}})

    assert result["messages"][-1].content == "hi there"


def test_single_topology_loops_through_tool_call_then_ends():
    tool_call_msg = AIMessage(
        content="",
        tool_calls=[{"name": "word_count", "args": {"text": "hello world"}, "id": "1"}],
    )
    final_msg = AIMessage(content="there are 2 words")
    fake_model = FakeToolCallingChatModel(messages=iter([tool_call_msg, final_msg]))

    graph = compile_agent_graph(
        _config(tools=["word_count"]), _registry(), model=fake_model
    )
    result = graph.invoke(
        {"messages": [HumanMessage("count: hello world")], "scratch": {}}
    )

    messages = result["messages"]
    tool_messages = [m for m in messages if isinstance(m, ToolMessage)]
    assert len(tool_messages) == 1
    assert tool_messages[0].content == "2"
    assert messages[-1].content == "there are 2 words"
    assert not messages[-1].tool_calls


def test_unsupported_graph_type_raises_not_implemented():
    config = _config(tools=[])
    config.graph = "supervisor"
    with pytest.raises(NotImplementedError, match="v0.3"):
        compile_agent_graph(config, ToolRegistry(), model=GenericFakeChatModel(messages=iter([])))


def test_configured_fallback_model_is_used_when_primary_fails(monkeypatch):
    primary = FakeToolCallingChatModel(messages=iter([]))  # empty -> raises on invoke
    fallback = FakeToolCallingChatModel(messages=iter([AIMessage(content="from fallback")]))

    def fake_resolve_model(model_config):
        return primary if model_config.provider == "anthropic" else fallback

    monkeypatch.setattr("framework.model_provider.resolve_model", fake_resolve_model)

    config = _config(tools=[])
    config.fallback_model = ModelConfig(provider="openai", model="gpt-4o-mini")

    graph = compile_agent_graph(config, ToolRegistry())  # no model override -> real resolution path
    result = graph.invoke({"messages": [HumanMessage("hi")], "scratch": {}})
    assert result["messages"][-1].content == "from fallback"


def test_mcp_tool_works_through_a_real_compiled_graph():
    """Not mocked: real MCP subprocess, real ToolNode dispatch to the sync-
    bridged tool, inside a real compiled graph — the fake piece is only the
    model's canned tool-call message."""
    binding = ToolBinding(
        type="mcp", name="echo-server", command=sys.executable, args=[MCP_ECHO_SERVER]
    )
    tool_call_msg = AIMessage(
        content="",
        tool_calls=[{"name": "echo_reverse", "args": {"text": "hello"}, "id": "1"}],
    )
    final_msg = AIMessage(content="reversed it for you")
    fake_model = FakeToolCallingChatModel(messages=iter([tool_call_msg, final_msg]))

    graph = compile_agent_graph(_config(tools=[binding]), ToolRegistry(), model=fake_model)
    result = graph.invoke({"messages": [HumanMessage("reverse hello")], "scratch": {}})

    tool_messages = [m for m in result["messages"] if isinstance(m, ToolMessage)]
    assert len(tool_messages) == 1
    assert tool_messages[0].content[0]["text"] == "olleh"
    assert result["messages"][-1].content == "reversed it for you"


def test_model_router_picks_candidate_per_call_through_real_compiled_graph(monkeypatch):
    """§14: no model= override this time — the graph's own call_model closure
    must call into framework.model_router fresh, not resolve once at compile
    time. Two separate invocations of the SAME compiled graph route to two
    different fake models based on each prompt's content."""
    debug_model = GenericFakeChatModel(messages=iter([AIMessage(content="from debugger")]))
    summarize_model = GenericFakeChatModel(messages=iter([AIMessage(content="from summarizer")]))

    def fake_resolve_model(model_config):
        return debug_model if model_config.provider == "anthropic" else summarize_model

    monkeypatch.setattr("framework.model_router.resolve_model", fake_resolve_model)

    config = AgentConfig(
        name="routed-agent",
        model_router=ModelRouterConfig(
            candidates=[
                ModelCandidate(
                    provider="anthropic", model="claude-sonnet-4-6",
                    context_window=200000, speed_tier="medium", handles=["debug"],
                ),
                ModelCandidate(
                    provider="ollama", model="qwen3.8",
                    context_window=32000, speed_tier="fast", handles=["summarize"],
                    default=True,
                ),
            ]
        ),
    )
    graph = compile_agent_graph(config, ToolRegistry())

    result1 = graph.invoke({"messages": [HumanMessage("please debug this code")]})
    assert result1["messages"][-1].content == "from debugger"

    result2 = graph.invoke({"messages": [HumanMessage("please summarize this")]})
    assert result2["messages"][-1].content == "from summarizer"

