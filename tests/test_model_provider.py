import pytest
from langchain_core.language_models.chat_models import BaseChatModel

from framework.config_schema import AgentConfig, ModelConfig
from framework.model_provider import resolve_agent_model, resolve_model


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


def test_unsupported_provider_raises_not_implemented():
    with pytest.raises(NotImplementedError, match="v0.2"):
        resolve_model(ModelConfig(provider="openai", model="gpt-4o-mini"))


def test_resolve_agent_model_with_no_fallback():
    config = AgentConfig(
        name="a", model=ModelConfig(provider="anthropic", model="claude-sonnet-4-6")
    )
    model = resolve_agent_model(config)
    assert isinstance(model, BaseChatModel)


def test_resolve_agent_model_raises_on_configured_fallback():
    config = AgentConfig(
        name="a",
        model=ModelConfig(provider="anthropic", model="claude-sonnet-4-6"),
        fallback_model=ModelConfig(provider="openai", model="gpt-4o-mini"),
    )
    with pytest.raises(NotImplementedError, match="fallback_model"):
        resolve_agent_model(config)

