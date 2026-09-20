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
from langchain_core.runnables import Runnable, RunnableLambda
from langchain_core.tools import BaseTool

from framework.config_schema import AgentConfig, ModelConfig
from framework.reliability import ReliabilityTracker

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
    config: AgentConfig,
    tools: Sequence[BaseTool] = (),
    *,
    reliability_tracker: ReliabilityTracker | None = None,
) -> Runnable:
    """Builds the runnable an agent node actually invokes.

    Tools are bound to the primary and (if configured) the fallback model
    *before* `.with_fallbacks()` wraps them — never the other order.
    `RunnableWithFallbacks.bind_tools` proxies to the wrapped runnable via a
    `typing.get_type_hints` introspection that raises a bare `NameError` under
    this stack's langchain-core/Python combination — confirmed by hand, not
    assumed — so binding tools has to happen before the wrapping, not after.

    Only meaningful for the fixed-`model` path — a `model_router`-configured
    agent never calls this (see `framework/model_router.py` instead).
    """
    if config.model is None:
        raise ValueError(
            "resolve_agent_model() needs config.model set; a model_router-"
            "configured agent should go through framework.model_router instead"
        )
    primary: Runnable = resolve_model(config.model)
    if tools:
        primary = primary.bind_tools(list(tools))

    if config.fallback_model is None:
        return primary

    fallback: Runnable = resolve_model(config.fallback_model)
    if tools:
        fallback = fallback.bind_tools(list(tools))

    if reliability_tracker is None:
        return primary.with_fallbacks([fallback])

    # §14: fallback feeds the shared ReliabilityTracker, unchanged behavior
    # otherwise — primary is still always tried first, every time. This
    # replaces .with_fallbacks() (which has no hook for "which one actually
    # ran") only when a tracker is supplied; the no-tracker path above is
    # untouched.
    primary_provider, primary_model = config.model.provider, config.model.model
    fallback_provider, fallback_model = (
        config.fallback_model.provider,
        config.fallback_model.model,
    )

    def _invoke_with_tracking(input):
        try:
            result = primary.invoke(input)
            reliability_tracker.record_success(primary_provider, primary_model)
            return result
        except Exception:
            reliability_tracker.record_failure(primary_provider, primary_model)
            try:
                result = fallback.invoke(input)
                reliability_tracker.record_success(fallback_provider, fallback_model)
                return result
            except Exception:
                reliability_tracker.record_failure(fallback_provider, fallback_model)
                raise

    return RunnableLambda(_invoke_with_tracking)

