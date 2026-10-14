"""A supervisor's scope: a question that is clearly not about what the agent covers gets one fixed reply and no worker runs.

Why it exists: a library agent asked "what is the capital of France" would search the library, find nothing, and say so after a
long tool loop. The reply is configuration, not model output, so it cannot be cut off or invent an answer."""

from __future__ import annotations

import json

import pytest
from langchain_core.messages import AIMessage
from pydantic import ValidationError

from framework.config_schema import AgentConfig, ScopeConfig
from tests.test_supervisor_depth import FINISH, ROUTE, WORKER_TEXT, _ask, _graph, _left

OUT = AIMessage(content=json.dumps({"next": "OUT_OF_SCOPE", "task": "France's capital is Paris"}))
SCOPE = ScopeConfig(covers="the household papers.", reply="That is outside what I can look at here.")


def test_scope_is_rejected_on_a_graph_that_is_not_a_supervisor():
    with pytest.raises(ValidationError, match="only apply to graph: supervisor"):
        AgentConfig(name="x", model={"provider": "anthropic", "model": "m"}, scope={"covers": "a", "reply": "b"})


@pytest.mark.parametrize("missing", ["covers", "reply"])
def test_scope_needs_both_parts_non_empty(missing):
    with pytest.raises(ValidationError):
        ScopeConfig(**{"covers": "a", "reply": "b", missing: ""})


def test_a_clearly_off_topic_question_gets_the_configured_reply_and_runs_no_worker(monkeypatch):
    graph, supervisor = _graph(monkeypatch, [OUT], scope=SCOPE)
    result = _ask(graph, "what is the capital of France?")
    assert result["messages"][-1].content == SCOPE.reply  # the model's own text ("Paris") is never shown
    assert "Paris" not in json.dumps([m.content for m in result["messages"]])
    assert not any(m.content == WORKER_TEXT for m in result["messages"])
    assert _left(supervisor) == 0


def test_an_in_scope_question_still_reaches_a_worker(monkeypatch):
    graph, _ = _graph(monkeypatch, [ROUTE("research"), FINISH("done")], scope=SCOPE)
    result = _ask(graph, depth="thorough")
    assert result["messages"][-1].content == "done"
    assert any(m.content == WORKER_TEXT for m in result["messages"])


def test_without_scope_the_decision_is_not_offered_and_is_rejected(monkeypatch):
    graph, _ = _graph(monkeypatch, [OUT])
    with pytest.raises(ValueError, match="unknown worker 'OUT_OF_SCOPE'"):
        _ask(graph)


def test_declining_after_a_worker_has_answered_keeps_the_workers_answer(monkeypatch):
    graph, _ = _graph(monkeypatch, [ROUTE("research"), OUT], scope=SCOPE)
    result = _ask(graph, depth="thorough")
    assert result["messages"][-1].content == WORKER_TEXT


@pytest.mark.parametrize("scope,offered", [(SCOPE, True), (None, False)])
def test_the_prompt_offers_the_decision_only_when_scope_is_set(monkeypatch, scope, offered):
    from tests.test_graph_compiler import FakeStructuredOutputChatModel

    prompts = []
    original = FakeStructuredOutputChatModel.invoke
    monkeypatch.setattr(FakeStructuredOutputChatModel, "invoke",
                        lambda self, input, *a, **k: (prompts.append(str(input)), original(self, input, *a, **k))[1])
    graph, _ = _graph(monkeypatch, [FINISH("hi")], **({"scope": scope} if scope else {}))
    _ask(graph)
    assert prompts, "the supervisor was never called"
    assert ("OUT_OF_SCOPE" in prompts[0]) is offered
    assert (SCOPE.covers in prompts[0]) is offered
