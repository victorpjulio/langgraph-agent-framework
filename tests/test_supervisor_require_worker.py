"""require_worker, and the one retry on a worker name the model got wrong.

Why it exists: on Opie, 6 of 25 live runs of one DNS question made no tool call and invented the result, on three paths, two of them a supervisor that
finished before any worker had looked; and one smoke run died with `supervisor selected unknown worker 'dns'` because the model abbreviated 'dnswatch'
(langgraph-agent-opie PROJECT.md, 2026-10-14 and 15)."""

from __future__ import annotations

import json

import pytest
from langchain_core.messages import AIMessage
from pydantic import ValidationError

from framework.config_schema import AgentConfig
from tests.test_supervisor_depth import FINISH, ROUTE, WORKER_TEXT, _ask, _graph, _left
from tests.test_supervisor_scope import OUT, SCOPE


def test_require_worker_is_off_by_default_and_a_supervisor_setting_only():
    assert AgentConfig(name="x", model={"provider": "anthropic", "model": "m"}).require_worker is False
    with pytest.raises(ValidationError, match="only apply to graph: supervisor"):
        AgentConfig(name="x", model={"provider": "anthropic", "model": "m"}, require_worker=True)


def test_without_it_a_supervisor_may_finish_first(monkeypatch):
    graph, supervisor = _graph(monkeypatch, [FINISH("from memory")])
    assert _ask(graph)["messages"][-1].content == "from memory" and _left(supervisor) == 0


def test_a_first_finish_is_retried_and_the_retry_that_names_a_worker_is_used(monkeypatch):
    graph, _ = _graph(monkeypatch, [FINISH("from memory"), ROUTE("research"), FINISH("done")], require_worker=True)
    result = _ask(graph, depth="thorough")
    assert any(m.content == WORKER_TEXT for m in result["messages"]) and result["messages"][-1].content == "done"


def test_a_retry_that_still_finishes_leaves_the_original_decision(monkeypatch):
    graph, supervisor = _graph(monkeypatch, [FINISH("first"), FINISH("second")], require_worker=True)
    result = _ask(graph)
    assert result["messages"][-1].content == "first" and not any(m.content == WORKER_TEXT for m in result["messages"]) and _left(supervisor) == 0


def test_a_finish_after_a_worker_has_answered_is_not_retried(monkeypatch):
    graph, supervisor = _graph(monkeypatch, [ROUTE("research"), FINISH("the answer")], require_worker=True)
    result = _ask(graph, depth="thorough")
    assert result["messages"][-1].content == "the answer" and _left(supervisor) == 0  # exactly two decisions were asked for: no retry on the second


def test_the_first_decision_is_per_question_not_per_thread(monkeypatch):
    graph, _ = _graph(monkeypatch, [ROUTE("research"), FINISH("a1"), FINISH("memory"), ROUTE("research"), FINISH("a2")], worker_texts=(WORKER_TEXT, WORKER_TEXT), require_worker=True)
    assert _ask(graph, "q1", thread="t", depth="thorough")["messages"][-1].content == "a1"
    assert _ask(graph, "q2", thread="t", depth="thorough")["messages"][-1].content == "a2"  # q2's first FINISH was retried


def test_declining_out_of_scope_is_not_retried(monkeypatch):
    graph, supervisor = _graph(monkeypatch, [OUT], scope=SCOPE, require_worker=True)
    assert _ask(graph)["messages"][-1].content == SCOPE.reply and _left(supervisor) == 0


def test_the_first_routed_key_is_named_for_the_supervisor(monkeypatch):
    graph, _ = _graph(monkeypatch, [ROUTE("research"), FINISH("x")], require_worker=True)
    assert any(k.startswith("routed:") for k in _ask(graph, depth="thorough")["scratch"])


# --- a worker name the model got wrong ----------------------------------------------------------------------------------------


def test_an_abbreviated_worker_name_is_asked_again_once(monkeypatch):
    graph, supervisor = _graph(monkeypatch, [ROUTE("res"), ROUTE("research"), FINISH("done")])
    result = _ask(graph, depth="thorough")
    assert any(m.content == WORKER_TEXT for m in result["messages"]) and _left(supervisor) == 0


def test_a_name_that_is_still_wrong_after_the_retry_raises_as_before(monkeypatch):
    graph, _ = _graph(monkeypatch, [ROUTE("res"), ROUTE("also-wrong")])
    with pytest.raises(ValueError, match="unknown worker 'res'"):
        _ask(graph)


def test_out_of_scope_without_a_scope_block_is_still_an_error(monkeypatch):
    graph, _ = _graph(monkeypatch, [OUT, OUT])
    with pytest.raises(ValueError, match="unknown worker"):
        _ask(graph)
