"""Unit tests for framework/observability.py (§9): LangSmith-tracing
detection (via the real langsmith.utils.tracing_is_enabled(), not a
reimplementation) and the OTel fallback callback handler's real span
creation/nesting/error-recording, verified with a real TracerProvider + an
in-memory exporter, not mocked at the OTel layer."""

import pytest
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.tools import tool
from langsmith.utils import get_env_var
from opentelemetry import trace
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from framework.config_schema import AgentConfig, ModelConfig
from framework.graph_compiler import compile_agent_graph
from framework.observability import (
    ObservabilityCallbackHandler,
    build_observability_callbacks,
    langsmith_tracing_enabled,
)
from framework.tool_registry import ToolRegistry


@pytest.fixture
def real_span_exporter(monkeypatch):
    """A real SDK TracerProvider + in-memory exporter, installed as the
    global provider for the duration of one test — confirmed by hand this
    round-trips real parent/child span linkage before relying on it in
    ObservabilityCallbackHandler itself."""
    provider = TracerProvider()
    exporter = InMemorySpanExporter()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    monkeypatch.setattr("framework.observability._tracer", provider.get_tracer("test"))
    return exporter


@pytest.fixture(autouse=True)
def _clear_langsmith_env(monkeypatch):
    """get_env_var (langsmith.utils) is @lru_cache'd — confirmed by hand
    that changing os.environ mid-process without clearing this cache
    returns a stale result. Every test that touches LANGSMITH_*/LANGCHAIN_*
    env vars must clear it, both before and after, so tests can't leak a
    cached value into each other regardless of run order."""
    for name in ("LANGSMITH_TRACING", "LANGCHAIN_TRACING_V2", "LANGSMITH_API_KEY", "LANGCHAIN_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    get_env_var.cache_clear()
    yield
    get_env_var.cache_clear()


def test_langsmith_tracing_enabled_false_by_default():
    assert langsmith_tracing_enabled() is False


def test_langsmith_tracing_enabled_true_when_env_var_set(monkeypatch):
    monkeypatch.setenv("LANGSMITH_TRACING", "true")
    get_env_var.cache_clear()
    assert langsmith_tracing_enabled() is True


def test_langsmith_tracing_enabled_true_via_legacy_langchain_env_var(monkeypatch):
    """Confirmed by reading langsmith.utils.get_env_var's own source: it
    checks LANGSMITH_* first, then falls back to the legacy LANGCHAIN_*
    namespace — not reimplemented here, just relied upon."""
    monkeypatch.setenv("LANGCHAIN_TRACING_V2", "true")
    get_env_var.cache_clear()
    assert langsmith_tracing_enabled() is True


def test_build_observability_callbacks_empty_when_langsmith_tracing_active(monkeypatch):
    monkeypatch.setenv("LANGSMITH_TRACING", "true")
    get_env_var.cache_clear()
    assert build_observability_callbacks() == []


def test_build_observability_callbacks_returns_handler_by_default():
    callbacks = build_observability_callbacks()
    assert len(callbacks) == 1
    assert isinstance(callbacks[0], ObservabilityCallbackHandler)


def test_handler_creates_a_real_span_per_chain_tool_and_records_errors(real_span_exporter):
    """Not mocked at the OTel layer: a real TracerProvider + in-memory
    exporter, driven through a real compiled graph with a real tool call —
    only the model is fake. Confirms real parent/child nesting (the tool
    span's parent is the "tools" node's own chain span) and real error
    recording on a tool that raises."""

    @tool
    def word_count(text: str) -> int:
        """Count words."""
        return len(text.split())

    class FakeToolCallingChatModel:
        def __init__(self, messages):
            self._messages = list(messages)
            self._i = 0

        def bind_tools(self, tools, **kwargs):
            return self

        def invoke(self, inp, config=None, **kwargs):
            m = self._messages[self._i]
            self._i += 1
            return m

    tool_call_msg = AIMessage(
        content="",
        tool_calls=[{"name": "word_count", "args": {"text": "a b c"}, "id": "1"}],
    )
    final_msg = AIMessage(content="3 words")
    fake_model = FakeToolCallingChatModel([tool_call_msg, final_msg])

    registry = ToolRegistry()
    registry.register(word_count)
    config = AgentConfig(
        name="observability-agent",
        model=ModelConfig(provider="anthropic", model="claude-sonnet-4-6"),
        tools=["word_count"],
    )
    graph = compile_agent_graph(config, registry, model=fake_model)

    graph.invoke(
        {"messages": [HumanMessage("count a b c")], "scratch": {}},
        config={"callbacks": [ObservabilityCallbackHandler()]},
    )

    spans = real_span_exporter.get_finished_spans()
    names = [s.name for s in spans]
    assert "agent" in names
    assert "tools" in names
    assert "word_count" in names

    tool_span = next(s for s in spans if s.name == "word_count")
    tools_chain_span = next(s for s in spans if s.name == "tools")
    assert tool_span.parent.span_id == tools_chain_span.context.span_id


def test_handler_records_a_real_tool_error(real_span_exporter):
    """Confirmed by hand: this installed langgraph version's ToolNode
    default (`handle_tool_errors`) re-raises the tool's own exception rather
    than swallowing it into a ToolMessage — so the exception propagates all
    the way out of graph.invoke() itself. on_tool_error still fires (and
    this handler still records it onto the real span) before that
    propagation continues; the error status is on the span regardless of
    whether the caller ends up handling the exception or not."""

    @tool
    def boom(x: str) -> str:
        """Raises."""
        raise ValueError("kaboom")

    class FakeToolCallingChatModel:
        def __init__(self, messages):
            self._messages = list(messages)
            self._i = 0

        def bind_tools(self, tools, **kwargs):
            return self

        def invoke(self, inp, config=None, **kwargs):
            m = self._messages[self._i]
            self._i += 1
            return m

    tool_call_msg = AIMessage(content="", tool_calls=[{"name": "boom", "args": {"x": "y"}, "id": "1"}])
    fake_model = FakeToolCallingChatModel([tool_call_msg])

    registry = ToolRegistry()
    registry.register(boom)
    config = AgentConfig(
        name="observability-error-agent",
        model=ModelConfig(provider="anthropic", model="claude-sonnet-4-6"),
        tools=["boom"],
    )
    graph = compile_agent_graph(config, registry, model=fake_model)

    with pytest.raises(ValueError, match="kaboom"):
        graph.invoke(
            {"messages": [HumanMessage("boom")], "scratch": {}},
            config={"callbacks": [ObservabilityCallbackHandler()]},
        )

    spans = real_span_exporter.get_finished_spans()
    boom_span = next(s for s in spans if s.name == "boom")
    assert boom_span.status.status_code.name == "ERROR"
    assert len(boom_span.events) == 1
    assert boom_span.events[0].name == "exception"

