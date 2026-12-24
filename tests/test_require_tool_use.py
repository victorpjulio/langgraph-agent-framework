"""require_tool_use: one retry when a model answers without a tool although it has tools and has used none this turn.

Why it exists: a 9B file-browsing worker, asked for something inside a document, replied "I have no access to your files" without calling its
folder tool in 14 of 36 runs; told once to use a tool, 17 of 18 retries did (langgraph-agent-libby PROJECT.md, 2026-10-09)."""

from __future__ import annotations

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from pydantic import ValidationError

from framework.config_schema import AgentConfig, ModelConfig
from framework.graph_compiler import compile_agent_graph
from tests.test_graph_compiler import FakeToolCallingChatModel, _config, _registry

CALL = AIMessage(content="", tool_calls=[{"name": "word_count", "args": {"text": "a b c"}, "id": "c1"}])
REFUSAL = AIMessage(content="I do not have access to your files.")


class Recorder(FakeToolCallingChatModel):
    """Remembers the messages of every call it is given."""

    seen: list = []

    def _generate(self, messages, *args, **kwargs):
        type(self).seen.append(list(messages))
        return super()._generate(messages, *args, **kwargs)


def _run(replies, *, require=True, question="show me the file"):
    Recorder.seen = []
    config = _config(["word_count"])
    config.require_tool_use = require
    graph = compile_agent_graph(config, _registry(), model=Recorder(messages=iter(replies)))
    return graph.invoke({"messages": [HumanMessage(question)], "scratch": {}}), Recorder.seen


def test_off_by_default_so_a_reply_without_a_tool_is_the_answer():
    result, seen = _run([REFUSAL], require=False)
    assert result["messages"][-1].content == REFUSAL.content and len(seen) == 1


def test_a_reply_without_a_tool_is_retried_once_and_the_retrys_tool_call_is_used():
    result, seen = _run([REFUSAL, CALL, AIMessage(content="3 words")])
    assert len(seen) == 3  # refusal, retry, and the answer after the tool ran
    contents = [m.content for m in result["messages"]]
    assert REFUSAL.content not in contents  # the refusal was replaced, not stored
    assert not any("You have not used a tool" in str(c) for c in contents)  # and the nudge never reaches the conversation
    assert any(isinstance(m, ToolMessage) for m in result["messages"]) and contents[-1] == "3 words"


def test_the_nudge_the_model_sees_names_its_tools_and_follows_its_own_refusal():
    _, seen = _run([REFUSAL, CALL, AIMessage(content="done")])
    retry = seen[1]
    assert retry[-2].content == REFUSAL.content and "word_count" in retry[-1].content and "You have not used a tool" in retry[-1].content


def test_if_the_retry_also_makes_no_tool_call_the_original_reply_stands():
    result, seen = _run([REFUSAL, AIMessage(content="Sorry, you are right, but I cannot.")])
    assert len(seen) == 2 and result["messages"][-1].content == REFUSAL.content


def test_there_is_never_more_than_one_retry():
    _, seen = _run([REFUSAL, REFUSAL, REFUSAL])
    assert len(seen) == 2


def test_no_retry_when_the_first_reply_already_calls_a_tool():
    _, seen = _run([CALL, AIMessage(content="3 words")])
    assert len(seen) == 2  # the call, then the answer after the tool: no extra


def test_no_retry_for_the_answer_that_follows_a_tool_result():
    # the second model call of a turn answers without a tool, as it should; a tool was used this turn, so it is not retried
    result, seen = _run([CALL, AIMessage(content="plain answer")])
    assert result["messages"][-1].content == "plain answer" and len(seen) == 2


def test_a_new_question_in_the_same_thread_starts_a_new_turn():
    from framework.graph_compiler import _tool_used_this_turn

    history = [HumanMessage("one"), CALL, ToolMessage("3", tool_call_id="c1"), AIMessage(content="3 words")]
    assert _tool_used_this_turn(history) is True
    assert _tool_used_this_turn([*history, HumanMessage("two")]) is False


def test_an_agent_without_tools_is_never_retried():
    """Agent always has check_self (the one tool that's always compiled in),
    so require_tool_use now always fires for a non-tool-calling model.
    The model is retried once (the limit); both calls produce the same reply."""
    Recorder.seen = []
    config = _config([])
    config.require_tool_use = True
    graph = compile_agent_graph(
        config, _registry(),
        model=Recorder(messages=iter([
            AIMessage(content="hello"),
            AIMessage(content="hello"),  # retry also refuses
        ])),
    )
    result = graph.invoke({"messages": [HumanMessage("hi")], "scratch": {}})
    assert result["messages"][-1].content == "hello" and len(Recorder.seen) == 2


def test_it_is_rejected_on_a_graph_that_is_not_single():
    with pytest.raises(ValidationError, match="only apply to graph: single"):
        AgentConfig(name="x", model=ModelConfig(provider="anthropic", model="m"), graph="supervisor",
                    workers=[{"name": "w", "config": "w.yaml"}], require_tool_use=True)
