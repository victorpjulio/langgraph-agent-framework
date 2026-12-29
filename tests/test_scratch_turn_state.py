"""F-6: scratch turn-state validation with SqliteSaver.

The supervisor tracks question turns via `turn = sum(isinstance(m, HumanMessage) for m in state["messages"])`
and uses it to reset `hops` when a new question starts. This test verifies the mechanism works correctly
with real `SqliteSaver` persistence across separate `invoke()` calls (simulating separate CLI/HTTP requests).

Without this check, a stale `turn` value in `scratch` would cause `hops` from the previous question
to carry over, potentially hitting `max_hops` prematurely and causing the supervisor to stop routing.
"""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import pytest
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.checkpoint.sqlite import SqliteSaver
from pydantic import ConfigDict

from framework.agent_loader import load_agent_config
from framework.graph_compiler import compile_agent_graph
from framework.tool_registry import ToolRegistry

SUPERVISOR_FIXTURE = str(Path(__file__).parent / "fixtures" / "supervisor_agent.yaml")


class FakeSupervisorModel(GenericFakeChatModel):
    """Mocks the supervisor model to return canned routing decisions."""

    model_config = ConfigDict(extra="allow")

    def __init__(self, decisions: list[str]):
        super().__init__(messages=iter([]))
        self.decisions = decisions
        self.call_index = 0

    def invoke(self, messages, *args, **kwargs):
        decision = self.decisions[self.call_index]
        self.call_index += 1

        if decision.startswith("route_to_"):
            worker_name = decision.replace("route_to_", "", 1)
            return AIMessage(
                content="",
                tool_calls=[{"name": decision, "args": {"worker": worker_name}, "id": "tc1"}],
            )
        else:
            return AIMessage(content=decision)


class FakeWorkerModel(GenericFakeChatModel):
    """Mocks a worker model that always returns a canned answer."""

    model_config = ConfigDict(extra="allow")

    def __init__(self, answer: str = "Worker answer"):
        super().__init__(messages=iter([]))
        self.answer = answer

    def invoke(self, messages, *args, **kwargs):
        return AIMessage(content=self.answer)


def test_sqlite_scratch_turn_resets_between_questions(tmp_path: Path):
    """Second question on same thread must reset hops (same thread_id, separate invoke calls).

    Simulates two separate CLI/HTTP requests sharing the same thread_id:
    1. First request: question 1, turn=1, supervisor routes to research, gets answer
    2. Second request: question 2, turn=2, hops should reset to 0

    Each call opens its own SqliteSaver context (matching cli.py / server.py pattern).
    """
    db_path = str(tmp_path / "test_f6.db")

    # Shared state: models are created once but used across both invocations
    research_model = FakeWorkerModel("Research results")
    billing_model = FakeWorkerModel("Billing status")

    def fake_resolve_model_factory(supervisor_decisions: list[str]):
        def fake_resolve(model_config):
            name = model_config.model
            if name == "supervisor-fake":
                return FakeSupervisorModel(supervisor_decisions)
            if name == "worker-research-fake":
                return research_model
            return billing_model
        return fake_resolve

    # --- First question (turn 1) ---
    fake_resolve = fake_resolve_model_factory(["route_to_research", "FINISH"])
    with SqliteSaver.from_conn_string(db_path) as checkpointer1:
        with patch("framework.model_provider.resolve_model", fake_resolve):
            with patch("framework.graph_compiler.resolve_model", fake_resolve):
                config = load_agent_config(SUPERVISOR_FIXTURE)
                graph1 = compile_agent_graph(
                    config, ToolRegistry(), checkpointer=checkpointer1
                )

        result1 = graph1.invoke(
            {"messages": [HumanMessage("What are my research results?")]},
            config={"configurable": {"thread_id": "thread-1"}},
        )

        assert result1["messages"][-1].content == "FINISH"

    # --- Second question (turn 2) on same thread ---
    # New checkpointer instance, same DB file — simulates separate CLI/HTTP process
    fake_resolve = fake_resolve_model_factory(["route_to_research", "FINISH"])
    with SqliteSaver.from_conn_string(db_path) as checkpointer2:
        with patch("framework.model_provider.resolve_model", fake_resolve):
            with patch("framework.graph_compiler.resolve_model", fake_resolve):
                graph2 = compile_agent_graph(
                    load_agent_config(SUPERVISOR_FIXTURE),
                    ToolRegistry(),
                    checkpointer=checkpointer2,
                )

        result2 = graph2.invoke(
            {"messages": [HumanMessage("What is my billing status?")]},
            config={"configurable": {"thread_id": "thread-1"}},
        )

        assert result2["messages"][-1].content == "FINISH"


def test_sqlite_scratch_turn_resets_even_with_many_hops_in_previous_question(
    tmp_path: Path,
):
    """If previous question used up all hops, next question must still start fresh.

    This is the critical regression test for F-6: a scenario where question 1
    exhausted `max_hops` (by routing through many workers), and question 2
    should NOT inherit those hops.
    """
    from framework.config_schema import AgentConfig, ModelConfig

    db_path = str(tmp_path / "test_f6_hops.db")

    # Track model calls
    q1_calls = []
    q2_calls = []

    class TrackedSupervisor(GenericFakeChatModel):
        model_config = ConfigDict(extra="allow")

        def __init__(self, decisions: list[str], tracker: list):
            super().__init__(messages=iter([]))
            self.decisions = decisions
            self.index = 0
            self.tracker = tracker

        def invoke(self, messages, *args, **kwargs):
            decision = self.decisions[self.index]
            self.index += 1
            hm_count = len([m for m in messages if isinstance(m, HumanMessage)])
            self.tracker.append(hm_count)

            if decision.startswith("route_to_"):
                worker_name = decision.replace("route_to_", "", 1)
                return AIMessage(
                    content="",
                    tool_calls=[
                        {"name": decision, "args": {"worker": worker_name}, "id": "tc1"}
                    ],
                )
            return AIMessage(content=decision)

    class TrackedWorker(GenericFakeChatModel):
        model_config = ConfigDict(extra="allow")

        def __init__(self, tracker: list):
            super().__init__(messages=iter([]))
            self.tracker = tracker

        def invoke(self, messages, *args, **kwargs):
            hm_count = len([m for m in messages if isinstance(m, HumanMessage)])
            self.tracker.append(hm_count)
            return AIMessage(content="Worker answered")

    # Question 1: exhaust max_hops (2 hops, capped at hop 2)
    q1_model = TrackedSupervisor(
        ["route_to_research", "route_to_billing", "FINISH"], q1_calls
    )
    q1_worker = TrackedWorker(q1_calls)

    # Question 2: should start with hops=0, not inherit from question 1
    q2_model = TrackedSupervisor(["route_to_research", "FINISH"], q2_calls)
    q2_worker = TrackedWorker(q2_calls)

    def fake_resolve_q1(model_config):
        if model_config.model == "supervisor-fake":
            return q1_model
        return q1_worker

    def fake_resolve_q2(model_config):
        if model_config.model == "supervisor-fake":
            return q2_model
        return q2_worker

    # Load config from fixture and override max_hops
    config = load_agent_config(SUPERVISOR_FIXTURE)
    # Override max_hops on the config
    config.max_hops = 2

    # --- Question 1 (exhaust hops) ---
    with SqliteSaver.from_conn_string(db_path) as checkpointer1:
        with patch("framework.model_provider.resolve_model", fake_resolve_q1):
            with patch("framework.graph_compiler.resolve_model", fake_resolve_q1):
                graph1 = compile_agent_graph(
                    config, ToolRegistry(), checkpointer=checkpointer1
                )

        result1 = graph1.invoke(
            {"messages": [HumanMessage("First question")]},
            config={"configurable": {"thread_id": "thread-2"}},
        )

        # Verify the supervisor was called the expected number of times
        # (route_to_research + route_to_billing + forced FINISH = 3 calls)
        assert q1_model.index == 3, f"Expected 3 q1 model calls, got {q1_model.index}"
        # Verify the supervisor's scratch says FINISH
        assert result1.get("scratch", {}).get("next") == "FINISH"

    # --- Question 2 (should NOT inherit max_hops from question 1) ---
    with SqliteSaver.from_conn_string(db_path) as checkpointer2:
        with patch("framework.model_provider.resolve_model", fake_resolve_q2):
            with patch("framework.graph_compiler.resolve_model", fake_resolve_q2):
                graph2 = compile_agent_graph(
                    config, ToolRegistry(), checkpointer=checkpointer2
                )

        result2 = graph2.invoke(
            {"messages": [HumanMessage("Second question")]},
            config={"configurable": {"thread_id": "thread-2"}},
        )

        # Verify the supervisor's scratch says FINISH
        assert result2.get("scratch", {}).get("next") == "FINISH"

        # If hops were inherited from question 1 (which hit max_hops),
        # question 2 would have been immediately capped and FINISH would be
        # forced before the model was even consulted. The fact that q2_model
        # was called proves hops were reset.
        assert q2_model.index >= 1, (
            "q2 model was never called — hops from q1 were not reset, "
            "causing immediate max_hops cap on new question"
        )

        # Verify turn counts: question 1 had 1 HM, question 2 has 2 HMs
        assert q1_calls[0] == 1, f"Q1 first call should see 1 HM, saw {q1_calls[0]}"
        assert q2_calls[0] == 2, f"Q2 first call should see 2 HMs, saw {q2_calls[0]}"
