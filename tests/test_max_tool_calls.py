"""max_tool_calls: at the limit the model is called once more with no tools and told to answer from what it found.

Why it exists: a 9B worker asked for a document that is not in the library searched 26 times over 181 s, and with require_tool_use on, 2 to 4 of 18 runs
ended on the step limit with no answer at all (langgraph-agent-libby PROJECT.md, 2026-10-09)."""

from __future__ import annotations

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from pydantic import ValidationError

from framework.config_schema import AgentConfig, ModelConfig
from framework.graph_compiler import _tool_calls_this_turn, compile_agent_graph
from tests.test_graph_compiler import _config, _registry
from tests.test_require_tool_use import REFUSAL, Recorder

_n = iter(range(1000))


def call() -> AIMessage:
    """A fresh tool-call message each time: graphs merge messages that share an id, so a reused object would count as one call."""
    i = next(_n)
    return AIMessage(content="", tool_calls=[{"name": "word_count", "args": {"text": "a b c"}, "id": f"c{i}"}], id=f"call-{i}")


def _run(replies, *, cap, require=False, thread="t", question="find it"):
    from langgraph.checkpoint.memory import InMemorySaver

    Recorder.seen = []
    config = _config(["word_count"])
    config.max_tool_calls = cap
    config.require_tool_use = require
    graph = compile_agent_graph(config, _registry(), model=Recorder(messages=iter(replies)), checkpointer=InMemorySaver())
    result = graph.invoke({"messages": [HumanMessage(question)], "scratch": {}}, config={"configurable": {"thread_id": thread}})
    return result, Recorder.seen, graph


def _tool_results(result):
    return [m for m in result["messages"] if isinstance(m, ToolMessage)]


def test_no_limit_by_default_so_a_model_can_keep_calling_tools():
    result, seen, _ = _run([call(), call(), call(), AIMessage(content="done")], cap=None)
    assert len(_tool_results(result)) == 3 and result["messages"][-1].content == "done" and len(seen) == 4


def test_at_the_limit_the_model_is_told_to_answer_and_its_answer_is_final():
    result, seen, _ = _run([call(), call(), AIMessage(content="Found nothing; the folder has no such file.")], cap=2)
    assert len(_tool_results(result)) == 2  # exactly the allowed number ran
    assert result["messages"][-1].content == "Found nothing; the folder has no such file."
    last_input = seen[-1]
    assert "limit for one question" in last_input[-1].content and "Do not call any more tools" in last_input[-1].content


def test_the_wrap_up_instruction_is_shown_to_the_model_and_never_stored():
    result, _, _ = _run([call(), AIMessage(content="answer")], cap=1)
    assert not any("limit for one question" in str(m.content) for m in result["messages"])


def test_a_model_that_asks_for_another_tool_at_the_limit_gets_no_tool_run():
    result, seen, _ = _run([call(), call()], cap=1)  # the second reply, at the limit, still tries a tool call
    assert len(_tool_results(result)) == 1
    final = result["messages"][-1]
    assert not final.tool_calls and "tool calls allowed for one question" in final.content


def test_a_limit_of_one_is_worded_in_the_singular():
    _, seen, _ = _run([call(), AIMessage(content="x")], cap=1)
    assert "You have used 1 tool call," in seen[-1][-1].content


def test_the_count_restarts_with_each_question_in_a_thread():
    from langgraph.checkpoint.memory import InMemorySaver

    Recorder.seen = []
    config = _config(["word_count"])
    config.max_tool_calls = 1
    graph = compile_agent_graph(config, _registry(), model=Recorder(messages=iter([call(), AIMessage(content="one"), call(), AIMessage(content="two")])), checkpointer=InMemorySaver())
    cfg = {"configurable": {"thread_id": "same"}}
    graph.invoke({"messages": [HumanMessage("first")], "scratch": {}}, config=cfg)
    second = graph.invoke({"messages": [HumanMessage("second")]}, config=cfg)
    assert second["messages"][-1].content == "two"
    assert len([m for m in second["messages"] if isinstance(m, ToolMessage)]) == 2  # one per question: the second was allowed its own


def test_the_count_is_tool_results_since_the_latest_human_message():
    history = [HumanMessage("a"), call(), ToolMessage("1", tool_call_id="c1"), ToolMessage("2", tool_call_id="c2")]
    assert _tool_calls_this_turn(history) == 2
    assert _tool_calls_this_turn([*history, HumanMessage("b")]) == 0


def test_it_works_together_with_require_tool_use():
    result, seen, _ = _run([REFUSAL, call(), AIMessage(content="looked; nothing there")], cap=1, require=True)
    assert result["messages"][-1].content == "looked; nothing there" and len(_tool_results(result)) == 1


@pytest.mark.parametrize("bad", [0, -1])
def test_the_limit_must_be_at_least_one(bad):
    with pytest.raises(ValidationError):
        AgentConfig(name="x", model=ModelConfig(provider="anthropic", model="m"), max_tool_calls=bad)


def test_it_is_rejected_on_a_graph_that_is_not_single():
    with pytest.raises(ValidationError, match="only apply to graph: single"):
        AgentConfig(name="x", model=ModelConfig(provider="anthropic", model="m"), graph="supervisor",
                    workers=[{"name": "w", "config": "w.yaml"}], max_tool_calls=3)
