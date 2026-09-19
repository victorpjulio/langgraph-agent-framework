import pytest
from langchain_core.language_models.chat_models import BaseChatModel

from framework.config_schema import ModelConfig
from framework.model_provider import resolve_model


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


def test_non_anthropic_provider_raises_not_implemented():
    with pytest.raises(NotImplementedError, match="v0.2"):
        resolve_model(ModelConfig(provider="openai", model="gpt-4o-mini"))
