"""Model provider layer (§4): resolves an agent's model config into a bound
LangChain chat model.

Built on `init_chat_model`, which already dispatches across providers generically —
that's deliberate: v0.1 restricts to `provider: anthropic` (the milestone's stated
scope), but the multi-provider work in v0.2 should mean lifting the restriction below
and adding the provider packages as dependencies, not rewriting this module.
"""

from __future__ import annotations

from langchain.chat_models import init_chat_model
from langchain_core.language_models.chat_models import BaseChatModel

from framework.config_schema import AgentConfig, ModelConfig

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


def resolve_agent_model(config: AgentConfig) -> BaseChatModel:
    """Resolves an agent's primary model. Raises loudly if `fallback_model` is
    set, rather than silently ignoring it — fallback chaining via
    `.with_fallbacks()` is v0.2 scope (§4), and a configured-but-inert fallback
    is exactly the kind of gap this module's other checks are meant to surface,
    not hide."""
    if config.fallback_model is not None:
        raise NotImplementedError(
            "fallback_model is configured but fallback chaining is not wired up "
            "until the v0.2 multi-provider model layer lands (PROJECT.md §4)"
        )
    return resolve_model(config.model)

