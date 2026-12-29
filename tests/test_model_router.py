from unittest.mock import patch

import pytest
from langchain_core.messages import HumanMessage

from framework.config_schema import ModelCandidate, ModelConfig, ModelRouterConfig
from framework.model_router import resolve_router_model, select_candidate
from framework.reliability import ReliabilityTracker

SMALL_LOCAL = ModelCandidate(
    provider="ollama",
    model="qwen3.8",
    context_window=32000,
    speed_tier="fast",
    supports_tools=True,
    handles=["simple", "summarize"],
)
BIG_CLOUD = ModelCandidate(
    provider="anthropic",
    model="claude-sonnet-4-6",
    context_window=200000,
    speed_tier="medium",
    supports_tools=True,
    handles=["complex", "code", "debug"],
    default=True,
)
NO_TOOLS = ModelCandidate(
    provider="google_genai",
    model="gemini-2.0-flash",
    context_window=1_000_000,
    speed_tier="fast",
    supports_tools=False,
    handles=["long-context"],
)


def _router(*candidates: ModelCandidate) -> ModelRouterConfig:
    return ModelRouterConfig(strategy="criteria", candidates=list(candidates))


def test_picks_candidate_matching_capability_tags():
    router = _router(SMALL_LOCAL, BIG_CLOUD)
    messages = [HumanMessage("please debug this code")]
    chosen = select_candidate(router, messages, has_tools=False)
    assert chosen is BIG_CLOUD  # matches "debug"/"code" tags, SMALL_LOCAL matches none


def test_falls_back_to_default_when_no_tags_match():
    router = _router(SMALL_LOCAL, BIG_CLOUD)
    messages = [HumanMessage("xyzzy plugh")]  # matches nothing
    chosen = select_candidate(router, messages, has_tools=False)
    # both have 0 tag matches -> tiebreak by speed_tier: SMALL_LOCAL is "fast",
    # BIG_CLOUD is "medium" -- fast wins the tiebreak over the default flag
    assert chosen is SMALL_LOCAL


def test_context_window_is_a_hard_filter():
    router = _router(SMALL_LOCAL, BIG_CLOUD)
    huge_message = HumanMessage("x" * 200_000)  # ~50k token estimate, over SMALL_LOCAL's window
    chosen = select_candidate(router, [huge_message], has_tools=False)
    assert chosen is BIG_CLOUD


def test_supports_tools_is_a_hard_filter_when_agent_has_tools():
    router = _router(NO_TOOLS, BIG_CLOUD)
    messages = [HumanMessage("hello")]
    chosen = select_candidate(router, messages, has_tools=True)
    assert chosen is BIG_CLOUD  # NO_TOOLS excluded outright, not just deprioritized


def test_no_survivors_raises_clear_error():
    tiny_router = ModelRouterConfig(
        strategy="criteria",
        candidates=[
            ModelCandidate(
                provider="ollama", model="x", context_window=10,
                speed_tier="fast", supports_tools=False, default=True,
            )
        ],
    )
    with pytest.raises(ValueError, match="no candidate satisfies"):
        select_candidate(tiny_router, [HumanMessage("x" * 1000)], has_tools=True)


def test_reliability_filter_excludes_open_candidates():
    tracker = ReliabilityTracker(min_samples=1, open_threshold=0.5)
    tracker.record_failure("ollama", "qwen3.8")  # makes SMALL_LOCAL "open"

    router = _router(SMALL_LOCAL, BIG_CLOUD)
    messages = [HumanMessage("xyzzy plugh")]  # would otherwise pick SMALL_LOCAL (speed tiebreak)
    chosen = select_candidate(router, messages, has_tools=False, tracker=tracker)
    assert chosen is BIG_CLOUD


def test_reliability_filter_falls_through_if_everyone_is_open():
    tracker = ReliabilityTracker(min_samples=1, open_threshold=0.5)
    tracker.record_failure("ollama", "qwen3.8")
    tracker.record_failure("anthropic", "claude-sonnet-4-6")

    router = _router(SMALL_LOCAL, BIG_CLOUD)
    messages = [HumanMessage("xyzzy plugh")]
    # both candidates are "open" -- must not raise/leave the agent with nothing
    chosen = select_candidate(router, messages, has_tools=False, tracker=tracker)
    assert chosen in (SMALL_LOCAL, BIG_CLOUD)


# ---- strategy: custom tests ----

def my_router(messages):
    """Module-level custom router — findable by importlib.import_module."""
    return ModelConfig(provider="ollama", model="qwen3.8")


def smart_router(messages):
    """Module-level custom router with conditional logic."""
    text = messages[-1].content if messages else ""
    if "urgent" in text:
        return ModelConfig(provider="anthropic", model="claude-sonnet-4-6")
    return ModelConfig(provider="ollama", model="qwen3.8")


def test_custom_router_receives_messages():
    """Custom router function receives the full message list and returns a ModelConfig."""

    router = ModelRouterConfig(strategy="custom", custom_router="tests.test_model_router:my_router")

    with patch("framework.model_router.resolve_model") as mock_resolve:
        mock_resolve.return_value = "fake-model"
        resolve_router_model(router, [HumanMessage("hello")])
        mock_resolve.assert_called_once_with(ModelConfig(provider="ollama", model="qwen3.8"))


def test_custom_router_can_conditionally_pick_model():
    """Custom router can make decisions based on message content."""

    router = ModelRouterConfig(strategy="custom", custom_router="tests.test_model_router:smart_router")

    with patch("framework.model_router.resolve_model") as mock_resolve:
        mock_resolve.return_value = "fake-model"

        # Urgent → anthropic
        resolve_router_model(router, [HumanMessage("urgent fix needed")])
        assert mock_resolve.call_args[0][0].model == "claude-sonnet-4-6"

        # Normal → ollama
        resolve_router_model(router, [HumanMessage("hello world")])
        assert mock_resolve.call_args[0][0].model == "qwen3.8"
