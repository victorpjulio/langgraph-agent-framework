"""Model provider layer (§4): resolves a ModelConfig into a bound LangChain chat model.

Built on `init_chat_model`, which already dispatches across providers generically —
that's deliberate: v0.1 restricts to `provider: anthropic` (the milestone's stated
scope), but the multi-provider work in v0.2 should mean lifting the restriction below
and adding the provider packages as dependencies, not rewriting this module.
"""

from __future__ import annotations

from langchain.chat_models import init_chat_model
from langchain_core.language_models.chat_models import BaseChatModel

from framework.config_schema import ModelConfig

_V01_SUPPORTED_PROVIDERS = {"anthropic"}


def resolve_model(config: ModelConfig) -> BaseChatModel:
    if config.provider not in _V01_SUPPORTED_PROVIDERS:
        raise NotImplementedError(
            f"provider {config.provider!r} is not wired up until the v0.2 "
            "multi-provider model layer lands (PROJECT.md §4)"
        )
    return init_chat_model(
        config.model, model_provider=config.provider, **config.kwargs
    )
