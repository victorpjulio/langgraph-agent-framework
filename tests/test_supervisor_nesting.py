"""§F-3 (v0.21): max_nesting depth enforcement.

A supervisor's `max_nesting` limits how deeply nested supervisor graphs can be
compiled. Default is 3 (opie → network → dnswatch). Deeper chains accumulate
repeated message history per level, hitting context limits and risking
undiscovered duplication bugs.
"""

from __future__ import annotations

import pytest
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage
from langgraph.checkpoint.memory import InMemorySaver
from pydantic import ValidationError

from framework.config_schema import AgentConfig, load_agent_config
from framework.graph_compiler import compile_agent_graph
from framework.tool_registry import ToolRegistry
from tests.test_graph_compiler import NESTED_SUPERVISOR_FIXTURE


def test_max_nesting_default_is_three():
    """Default max_nesting is 3 for supervisor graphs."""
    c = AgentConfig(
        name="x", graph="supervisor",
        model={"provider": "anthropic", "model": "m"},
        workers=[{"name": "w", "config": "/dev/null"}],
    )
    assert c.max_nesting == 3


def test_max_nesting_rejected_on_single_graph():
    """max_nesting only applies to graph: supervisor."""
    with pytest.raises(ValidationError, match="only apply to graph: supervisor"):
        AgentConfig(name="x", model={"provider": "anthropic", "model": "m"}, graph="single", max_nesting=5)


def test_max_nesting_zero_is_rejected():
    """max_nesting must be >= 1."""
    with pytest.raises(ValidationError):
        AgentConfig(name="x", model={"provider": "anthropic", "model": "m"}, graph="supervisor", max_nesting=0)


def test_max_nesting_field_is_accessible():
    """max_nesting is a regular field on AgentConfig."""
    c = AgentConfig(
        name="x", graph="supervisor",
        model={"provider": "anthropic", "model": "m"},
        workers=[{"name": "w", "config": "/dev/null"}],
        max_nesting=2,
    )
    assert c.max_nesting == 2


def test_max_nesting_none_means_no_limit():
    """max_nesting=None disables the check."""
    c = AgentConfig(
        name="x", graph="supervisor",
        model={"provider": "anthropic", "model": "m"},
        workers=[{"name": "w", "config": "/dev/null"}],
        max_nesting=None,
    )
    assert c.max_nesting is None


class _FakeModel(GenericFakeChatModel):
    """Fake model with bind_tools support."""
    def bind_tools(self, tools, **kwargs):
        return self


def test_at_max_depth_raises_on_nested_supervisor_compile(monkeypatch):
    """When a nested worker is itself a supervisor and depth hits max_nesting,
    compile raises ValueError with a helpful chain message."""

    fake = _FakeModel(
        messages=iter([
            AIMessage(content="", tool_calls=[
                {"name": "route_to_mid", "args": {"task": "test"}, "id": "1"},
            ]),
        ])
    )

    def _mock_resolve(model_config):
        return fake

    monkeypatch.setattr("framework.graph_compiler.resolve_model", _mock_resolve)
    monkeypatch.setattr("framework.model_provider.resolve_model", _mock_resolve)

    config = load_agent_config(NESTED_SUPERVISOR_FIXTURE)
    # Thread _max_nesting=1 through compile. Top supervisor at depth 0 compiles
    # fine, but mid (also a supervisor) would be at depth 1 which exceeds 1.

    with pytest.raises(ValueError, match=r"depth \(2\) exceeds max_nesting \(1\)"):
        compile_agent_graph(
            config, ToolRegistry(), checkpointer=InMemorySaver(), _max_nesting=1
        )
