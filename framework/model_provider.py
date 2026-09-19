"""Model provider layer (§4): resolves an agent's model config into a bound
LangChain chat model, and assembles the full runnable an agent node calls —
primary model, tools bound, fallback model chained if configured.

Built on `init_chat_model`, which already dispatches across providers generically —
that's deliberate: providers are added to `_SUPPORTED_PROVIDERS` one at a time as their
package dependency is added, not by rewriting this module. All of
`anthropic`/`ollama`/`openai`/`google_genai`/`google_vertexai`/`bedrock`/
`bedrock_converse` are wired up now — every value in config_schema.py's `Provider`
literal resolves to something real.
"""

from __future__ import annotations

from collections.abc import Sequence

from langchain.chat_models import init_chat_model
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.runnables import Runnable
from langchain_core.tools import BaseTool

from framework.config_schema import AgentConfig, ModelConfig

_SUPPORTED_PROVIDERS = {
    "anthropic",
    "ollama",
    "openai",
    "google_genai",
    "google_vertexai",
    "bedrock",
    "bedrock_converse",
}


def resolve_model(config: ModelConfig) -> BaseChatModel:
    if config.provider not in _SUPPORTED_PROVIDERS:
        raise NotImplementedError(
            f"provider {config.provider!r} is not wired up until the v0.2 "
            "multi-provider model layer lands (PROJECT.md §4)"
        )
    return init_chat_model(
        config.model, model_provider=config.provider, **config.kwargs
    )


def resolve_agent_model(
    config: AgentConfig, tools: Sequence[BaseTool] = ()
) -> Runnable:
    """Builds the runnable an agent node actually invokes.

    Tools are bound to the primary and (if configured) the fallback model
    *before* `.with_fallbacks()` wraps them — never the other order.
    `RunnableWithFallbacks.bind_tools` proxies to the wrapped runnable via a
    `typing.get_type_hints` introspection that raises a bare `NameError` under
    this stack's langchain-core/Python combination — confirmed by hand, not
    assumed — so binding tools has to happen before the wrapping, not after.
    """
    primary: Runnable = resolve_model(config.model)
    if tools:
        primary = primary.bind_tools(list(tools))

    if config.fallback_model is None:
        return primary

    fallback: Runnable = resolve_model(config.fallback_model)
    if tools:
        fallback = fallback.bind_tools(list(tools))
    return primary.with_fallbacks([fallback])

