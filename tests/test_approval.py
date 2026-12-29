import pytest
from langchain_core.tools import tool
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition
from langgraph.types import Command
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage, HumanMessage
from typing_extensions import Annotated, TypedDict

from framework.approval import apply_approval_gates, wrap_with_approval_gate


class _State(TypedDict):
    messages: Annotated[list, add_messages]


class _FakeToolCallingChatModel(GenericFakeChatModel):
    def bind_tools(self, tools, *, tool_choice=None, **kwargs):
        return self


@tool
def do_thing(text: str) -> str:
    """Does a thing."""
    return f"did the thing with {text}"


def _graph_with_gated_tool():
    gated = wrap_with_approval_gate(do_thing)
    tool_call = AIMessage(
        content="", tool_calls=[{"name": "do_thing", "args": {"text": "hello"}, "id": "1"}]
    )
    final = AIMessage(content="all done")
    model = _FakeToolCallingChatModel(messages=iter([tool_call, final]))
    bound = model.bind_tools([gated])

    def call_model(state):
        return {"messages": [bound.invoke(state["messages"])]}

    builder = StateGraph(_State)
    builder.add_node("agent", call_model)
    builder.add_node("tools", ToolNode([gated]))
    builder.add_edge(START, "agent")
    builder.add_conditional_edges("agent", tools_condition)
    builder.add_edge("tools", "agent")
    return builder.compile(checkpointer=InMemorySaver())


def test_apply_approval_gates_only_wraps_named_tools():
    @tool
    def other_thing(x: str) -> str:
        """Another tool."""
        return x

    gated_tools = apply_approval_gates([do_thing, other_thing], ["do_thing"])

    assert gated_tools[0].name == "do_thing"
    assert gated_tools[0] is not do_thing  # wrapped
    assert gated_tools[1] is other_thing  # untouched


def test_apply_approval_gates_raises_on_unknown_name():
    with pytest.raises(ValueError, match="nope"):
        apply_approval_gates([do_thing], ["nope"])


def test_gated_tool_interrupts_before_running_and_resumes_on_approval():
    graph = _graph_with_gated_tool()
    config = {"configurable": {"thread_id": "t1"}}

    result = graph.invoke({"messages": [HumanMessage("do the thing")]}, config=config)
    assert "__interrupt__" in result
    interrupt_value = result["__interrupt__"][0].value
    assert interrupt_value == {"tool": "do_thing", "args": {"text": "hello"}}

    resumed = graph.invoke(Command(resume={"approved": True}), config=config)
    tool_messages = [m for m in resumed["messages"] if m.type == "tool"]
    assert tool_messages[0].content == "did the thing with hello"
    assert resumed["messages"][-1].content == "all done"


def test_gated_tool_denial_skips_the_real_call():
    graph = _graph_with_gated_tool()
    config = {"configurable": {"thread_id": "t2"}}

    graph.invoke({"messages": [HumanMessage("do the thing")]}, config=config)
    resumed = graph.invoke(Command(resume={"approved": False}), config=config)

    tool_messages = [m for m in resumed["messages"] if m.type == "tool"]
    assert "not approved" in tool_messages[0].content
    assert "did the thing" not in tool_messages[0].content
