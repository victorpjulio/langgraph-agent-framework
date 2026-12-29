"""Dynamic model routing (§14): pick a provider per model-call based on task
criteria, instead of one fixed `model`. Distinct from fallback (§4, reactive to
failure) and the supervisor topology (§2/v0.3, routes between agents, not
providers for one agent's own call) — see docs/design.md §14 for the full
reasoning on why these stay separate mechanisms sharing a milestone only for
scheduling.

Granularity is per model-call, not per graph-compile: `resolve_router_model()`
is meant to be called fresh from inside `call_model()` every time the agent
node runs, never once at compile time — only there does a router have real
conversation content to route on.
"""

from __future__ import annotations

import importlib
from collections.abc import Callable, Sequence

from langchain_core.messages import BaseMessage
from langchain_core.runnables import Runnable
from langchain_core.tools import BaseTool

from framework.config_schema import ModelCandidate, ModelConfig, ModelRouterConfig
from framework.model_provider import resolve_model
from framework.reliability import ReliabilityTracker

_SPEED_RANK = {"fast": 0, "medium": 1, "slow": 2}


def _estimate_input_size(messages: Sequence[BaseMessage]) -> int:
    """Rough token proxy: char count / 4. Not exact tokenization — that's
    provider-specific and explicitly out of scope for v0 (docs/design.md §14)."""
    total_chars = sum(len(str(m.content)) for m in messages)
    return total_chars // 4


def _latest_human_text(messages: Sequence[BaseMessage]) -> str:
    for message in reversed(messages):
        if message.type == "human":
            return str(message.content)
    return ""


def _tag_match_count(candidate: ModelCandidate, text: str) -> int:
    text_lower = text.lower()
    return sum(1 for tag in candidate.handles if tag.lower() in text_lower)


def select_candidate(
    router: ModelRouterConfig,
    messages: Sequence[BaseMessage],
    *,
    has_tools: bool,
    tracker: ReliabilityTracker | None = None,
) -> ModelCandidate:
    """The `strategy: criteria` pipeline — docs/design.md §14's numbered algorithm:
    1. hard-filter on context window + tool support
    2. hard-filter (softened if it would eliminate everyone) on reliability
    3. rank survivors by capability-tag match
    4. tiebreak by speed tier
    """
    input_size = _estimate_input_size(messages)

    survivors = [
        c
        for c in router.candidates
        if c.context_window >= input_size and (c.supports_tools or not has_tools)
    ]
    if not survivors:
        raise ValueError(
            "model_router: no candidate satisfies this turn's constraints "
            f"(estimated input size ~{input_size} tokens, tools required: {has_tools})"
        )

    if tracker is not None:
        open_survivors = [s for s in survivors if not tracker.is_open(s.provider, s.model)]
        if open_survivors:
            # every candidate the tracker still trusts; if that emptied the
            # list, fall through with all of them rather than leaving the
            # agent with nothing (§14 step 2's explicit exception).
            survivors = open_survivors

    latest_human = _latest_human_text(messages)
    ranked = sorted(
        survivors,
        key=lambda c: (-_tag_match_count(c, latest_human), _SPEED_RANK[c.speed_tier]),
    )
    return ranked[0]


def _load_ref(ref: str) -> Callable:
    """`"module.path:attr"` — same dotted-ref convention as §15's `authorizer:`."""
    module_path, _, attr = ref.partition(":")
    module = importlib.import_module(module_path)
    return getattr(module, attr)


def resolve_router_model(
    router: ModelRouterConfig,
    messages: Sequence[BaseMessage],
    *,
    tools: Sequence[BaseTool] = (),
    tracker: ReliabilityTracker | None = None,
) -> Runnable:
    """Resolves (and binds tools to) whichever model this turn's routing
    decision picks. Tools are bound here, per call, rather than once at
    compile time — cheap and pure, but a real behavioral difference from the
    non-router path (docs/design.md §14)."""
    if router.strategy == "custom":
        custom_router = _load_ref(router.custom_router)
        model_config = custom_router(messages)
    else:
        candidate = select_candidate(router, messages, has_tools=bool(tools), tracker=tracker)
        model_config = ModelConfig(
            provider=candidate.provider, model=candidate.model, kwargs=candidate.kwargs
        )

    model = resolve_model(model_config)
    if tools:
        model = model.bind_tools(list(tools))
    return model
