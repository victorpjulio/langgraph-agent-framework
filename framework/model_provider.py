"""Model provider layer (§4): resolves an agent's model config into a bound
LangChain chat model, and assembles the full runnable an agent node calls —
primary model, tools bound, fallback model chained if configured.

Built on `init_chat_model`, which already dispatches across providers generically.
Currently wired: `openai`, `ollama`, `anthropic` (all verify against
`init_chat_model`'s `_BUILTIN_PROVIDERS`). More planned (google_genai,
google_vertexai, bedrock, bedrock_converse) — see docs/design.md §4.
"""

from __future__ import annotations

from collections.abc import Sequence

from langchain.chat_models import init_chat_model
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.runnables import Runnable, RunnableLambda
from langchain_core.tools import BaseTool

from framework.config_schema import AgentConfig, ModelConfig, _sorted
from framework.reliability import ReliabilityTracker


def resolve_model(config: ModelConfig) -> BaseChatModel:
    # Providers verified against init_chat_model's _BUILTIN_PROVIDERS:
    # "openai", "ollama", "anthropic" all work (anthropic was planned but
    # never wired — ChatAnthropic constructs with no credentials, same as
    # ChatOllama).
    _PROVIDERS = {"openai", "ollama", "anthropic"}
    if config.provider not in _PROVIDERS:
        raise ValueError(
            f"provider {config.provider!r} is not wired up yet — only "
            f"{_sorted(_PROVIDERS)} are (planned: google_genai, "
            f"google_vertexai, bedrock, bedrock_converse — see "
            f"docs/design.md §4)"
        )
    return init_chat_model(
        config.model, model_provider=config.provider, **config.kwargs
    )


def wrap_with_tracked_fallback(
    primary: Runnable,
    primary_key: tuple[str, str],
    fallback: Runnable,
    fallback_key: tuple[str, str],
    tracker: ReliabilityTracker,
) -> Runnable:
    """Shared by `resolve_agent_model` (below) and the supervisor topology's
    own model resolution (§2, `graph_compiler.py`) — both need "try primary,
    record the outcome, fall back and record that outcome too" and neither
    should duplicate the try/except. `primary`/`fallback` must already have
    whatever per-model transform (tools bound, structured-output schema
    applied) they need — this wraps two finished runnables, it doesn't build
    them."""

    def _invoke_with_tracking(input):
        try:
            result = primary.invoke(input)
            tracker.record_success(*primary_key)
            return result
        except Exception:
            tracker.record_failure(*primary_key)
            try:
                result = fallback.invoke(input)
                tracker.record_success(*fallback_key)
                return result
            except Exception:
                tracker.record_failure(*fallback_key)
                raise

    return RunnableLambda(_invoke_with_tracking)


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
    (The same proxy also silently *drops the fallback* for
    `with_structured_output` instead of raising — confirmed by hand in
    `graph_compiler.py`'s supervisor model resolution — so this "bind before
    wrap" rule generalizes to any per-model transform, not just tools.)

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
    return wrap_with_tracked_fallback(
        primary,
        (config.model.provider, config.model.model),
        fallback,
        (config.fallback_model.provider, config.fallback_model.model),
        reliability_tracker,
    )

