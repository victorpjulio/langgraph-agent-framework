import pytest
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.tools import tool

from framework.config_schema import AgentConfig, ModelConfig
from framework.model_provider import resolve_agent_model, resolve_model
from framework.reliability import ReliabilityTracker


class FakeToolCallingChatModel(GenericFakeChatModel):
    """See tests/test_graph_compiler.py for why this override is needed:
    GenericFakeChatModel.bind_tools raises NotImplementedError (the base
    class's default)."""

    def bind_tools(self, tools, *, tool_choice=None, **kwargs):
        return self


@tool
def noop(text: str) -> str:
    """No-op tool."""
    return text


def test_resolves_anthropic_model():
    model = resolve_model(ModelConfig(provider="anthropic", model="claude-sonnet-4-6"))
    assert isinstance(model, BaseChatModel)
    assert model.model == "claude-sonnet-4-6"


def test_passes_through_kwargs():
    model = resolve_model(
        ModelConfig(
            provider="anthropic", model="claude-sonnet-4-6", kwargs={"temperature": 0}
        )
    )
    assert model.temperature == 0


def test_resolves_ollama_model():
    model = resolve_model(ModelConfig(provider="ollama", model="llama3.2"))
    assert isinstance(model, BaseChatModel)
    assert model.model == "llama3.2"


def test_resolves_openai_model():
    # ChatOpenAI validates credentials eagerly at construction, unlike
    # ChatAnthropic/ChatOllama (confirmed by hand) — a dummy key is required
    # just to build the object, real or not.
    model = resolve_model(
        ModelConfig(
            provider="openai", model="gpt-4o-mini", kwargs={"api_key": "test-key"}
        )
    )
    assert isinstance(model, BaseChatModel)
    assert model.model_name == "gpt-4o-mini"


def test_unsupported_provider_raises_value_error():
    """Providers not wired up raise ValueError at config-load time
    (via validation in `resolve_model`), not NotImplementedError later.
    Users get a clear error message naming what is available."""
    with pytest.raises(ValueError, match=r"provider 'google_genai' is not wired"):
        resolve_model(
            ModelConfig(
                provider="google_genai",
                model="gemini-2.0-flash",
                kwargs={"api_key": "test-key"},
            )
        )

    with pytest.raises(ValueError, match=r"provider 'google_vertexai' is not wired"):
        resolve_model(
            ModelConfig(
                provider="google_vertexai",
                model="gemini-2.0-flash",
                kwargs={"project": "test-project", "location": "us-central1"},
            )
        )

    with pytest.raises(ValueError, match=r"provider 'bedrock' is not wired"):
        resolve_model(
            ModelConfig(
                provider="bedrock",
                model="anthropic.claude-3-5-sonnet-20241022-v2:0",
                kwargs={"region_name": "us-east-1"},
            )
        )

    with pytest.raises(ValueError, match=r"provider 'bedrock_converse' is not wired"):
        resolve_model(
            ModelConfig(
                provider="bedrock_converse",
                model="anthropic.claude-3-5-sonnet-20241022-v2:0",
                kwargs={"region_name": "us-east-1"},
            )
        )


def test_resolve_agent_model_with_no_fallback():
    config = AgentConfig(
        name="a", model=ModelConfig(provider="anthropic", model="claude-sonnet-4-6")
    )
    model = resolve_agent_model(config)
    assert isinstance(model, BaseChatModel)


def test_resolve_agent_model_falls_back_when_primary_fails(monkeypatch):
    primary = FakeToolCallingChatModel(messages=iter([]))  # empty -> raises on invoke
    fallback = FakeToolCallingChatModel(messages=iter([AIMessage(content="fallback!")]))

    def fake_resolve_model(model_config: ModelConfig):
        return primary if model_config.provider == "anthropic" else fallback

    monkeypatch.setattr("framework.model_provider.resolve_model", fake_resolve_model)

    config = AgentConfig(
        name="a",
        model=ModelConfig(provider="anthropic", model="claude-sonnet-4-6"),
        fallback_model=ModelConfig(provider="openai", model="gpt-4o-mini"),
    )
    runnable = resolve_agent_model(config)
    result = runnable.invoke([HumanMessage("hi")])
    assert result.content == "fallback!"


def test_resolve_agent_model_binds_tools_before_chaining_fallback(monkeypatch):
    primary = FakeToolCallingChatModel(messages=iter([]))
    fallback = FakeToolCallingChatModel(
        messages=iter([AIMessage(content="fallback with tools")])
    )

    def fake_resolve_model(model_config: ModelConfig):
        return primary if model_config.provider == "anthropic" else fallback

    monkeypatch.setattr("framework.model_provider.resolve_model", fake_resolve_model)

    config = AgentConfig(
        name="a",
        model=ModelConfig(provider="anthropic", model="claude-sonnet-4-6"),
        fallback_model=ModelConfig(provider="openai", model="gpt-4o-mini"),
    )
    runnable = resolve_agent_model(config, tools=[noop])
    result = runnable.invoke([HumanMessage("hi")])
    assert result.content == "fallback with tools"


def test_resolve_agent_model_feeds_reliability_tracker_on_fallback(monkeypatch):
    """§14: fallback's existing try/except boundary feeds the shared
    ReliabilityTracker, without changing fallback's own behavior — primary is
    still always tried first, every time."""
    primary = FakeToolCallingChatModel(messages=iter([]))  # empty -> raises
    fallback = FakeToolCallingChatModel(messages=iter([AIMessage(content="ok")]))

    def fake_resolve_model(model_config: ModelConfig):
        return primary if model_config.provider == "anthropic" else fallback

    monkeypatch.setattr("framework.model_provider.resolve_model", fake_resolve_model)

    config = AgentConfig(
        name="a",
        model=ModelConfig(provider="anthropic", model="claude-sonnet-4-6"),
        fallback_model=ModelConfig(provider="openai", model="gpt-4o-mini"),
    )
    tracker = ReliabilityTracker(min_samples=1)
    runnable = resolve_agent_model(config, reliability_tracker=tracker)
    result = runnable.invoke([HumanMessage("hi")])

    assert result.content == "ok"
    assert tracker.is_open("anthropic", "claude-sonnet-4-6") is True  # primary failed
    assert tracker.is_open("openai", "gpt-4o-mini") is False  # fallback succeeded


def test_resolve_agent_model_records_success_without_tracker_change_in_behavior(monkeypatch):
    primary = FakeToolCallingChatModel(messages=iter([AIMessage(content="primary ok")]))

    monkeypatch.setattr("framework.model_provider.resolve_model", lambda cfg: primary)

    config = AgentConfig(
        name="a",
        model=ModelConfig(provider="anthropic", model="claude-sonnet-4-6"),
        fallback_model=ModelConfig(provider="openai", model="gpt-4o-mini"),
    )
    tracker = ReliabilityTracker(min_samples=1)
    runnable = resolve_agent_model(config, reliability_tracker=tracker)
    result = runnable.invoke([HumanMessage("hi")])

    assert result.content == "primary ok"
    assert tracker.is_open("anthropic", "claude-sonnet-4-6") is False
