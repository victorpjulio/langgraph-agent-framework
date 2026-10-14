"""The scope-check runner: its pass rules, and that it measures the first decision only."""

from __future__ import annotations

import json

import pytest
from langchain_core.messages import AIMessage

from framework.scope_check import RULES, first_decision, run_sets
from tests.test_supervisor_depth import FINISH, ROUTE, _graph
from tests.test_supervisor_scope import OUT, SCOPE


@pytest.mark.parametrize(
    "rule,declined,total,passes",
    [("none", 0, 6, True), ("none", 1, 6, False), ("most", 9, 10, True), ("most", 8, 10, False), ("few", 1, 10, True), ("few", 2, 10, False), ("report", 6, 6, True), ("most", 0, 0, False)],
)
def test_the_pass_rules(rule, declined, total, passes):
    assert RULES[rule](declined, total) is passes


def test_the_first_decision_stops_before_any_worker_runs(monkeypatch):
    graph, supervisor = _graph(monkeypatch, [ROUTE("research"), OUT], scope=SCOPE)
    assert first_decision(graph, "a question", "t1") == "research"
    assert first_decision(graph, "another", "t2") == "OUT_OF_SCOPE"
    # Two questions, two decisions: had the first run gone on to its worker and back to the supervisor, the second question would have found none left.
    assert len(list(supervisor.messages)) == 0


def test_run_sets_reports_a_failure_per_rule_and_prints_unstable_questions(monkeypatch):
    lines = []
    graph, _ = _graph(monkeypatch, [OUT, ROUTE("research"), OUT, OUT], scope=SCOPE)
    failed = run_sets(graph, {"a": {"decline": "most", "questions": ["q1", "q2"]}, "b": {"decline": "report", "questions": ["q3", "q4"]}}, 1, out=lines.append)
    text = "\n".join(lines)
    assert failed and "a: declined 1/2 (50%)  FAILED" in text and "b: declined 2/2 (100%)  ok" in text


def test_an_unknown_rule_is_an_error_not_a_pass(monkeypatch):
    graph, _ = _graph(monkeypatch, [FINISH("x")], scope=SCOPE)
    with pytest.raises(SystemExit, match="unknown decline rule"):
        run_sets(graph, {"a": {"decline": "mostly", "questions": ["q"]}}, 1, out=lambda s: None)
