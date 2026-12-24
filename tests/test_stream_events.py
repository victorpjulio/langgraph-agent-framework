"""The chat UI's event stream: what it must show, and what it must never show."""

from __future__ import annotations

import json
from pathlib import Path

from fastapi.testclient import TestClient
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from framework.stream_events import EventTranslator, sse
from tests.test_server import _app

SUPERVISOR = lambda nxt, task: {"supervisor": {"messages": [AIMessage(content=task)], "scratch": {"next": nxt}}}


def _run(*updates):
    t = EventTranslator()
    out = [e for ns, upd in updates for e in t.translate(ns, upd)]
    return t, out


def test_a_supervisor_handoff_is_a_route_event_not_text():
    _, out = _run(((), SUPERVISOR("libby-media", "Find the deposit clause")))
    assert out == [("route", {"worker": "libby-media", "task": "Find the deposit clause"})]


def test_finish_turns_the_supervisors_task_into_the_answer():
    t, out = _run(((), SUPERVISOR("FINISH", "The deposit is $900.")))
    assert out == [("answer", {"content": "The deposit is $900."})] and t.answered


def test_a_tool_call_inside_a_worker_is_a_start_then_an_end_with_the_same_id():
    ns = ("libby-media:abc123",)
    call = AIMessage(content="", tool_calls=[{"id": "c1", "name": "search_media_library", "args": {"query": "deposit"}}])
    result = ToolMessage(content='[{"path": "a.pdf"}]', tool_call_id="c1", name="search_media_library")
    _, out = _run((ns, {"agent": {"messages": [call]}}), (ns, {"tools": {"messages": [result]}}))
    assert out[0] == ("tool_start", {"id": "c1", "name": "search_media_library", "args": {"query": "deposit"}, "worker": "libby-media"})
    assert out[1] == ("tool_end", {"id": "c1", "name": "search_media_library", "ok": True, "content": '[{"path": "a.pdf"}]', "worker": "libby-media"})


def test_a_failed_tool_call_is_marked_not_ok():
    bad = ToolMessage(content="No such folder", tool_call_id="c2", name="list_directory", status="error")
    _, out = _run((("w:1",), {"tools": {"messages": [bad]}}))
    assert out[0][1]["ok"] is False and out[0][1]["content"] == "No such folder"


def test_a_workers_closing_text_is_a_note_not_the_answer():
    t, out = _run((("libby-media:x",), {"agent": {"messages": [AIMessage(content="Found two files.")]}}))
    assert out == [("worker_note", {"worker": "libby-media", "content": "Found two files."})] and not t.answered


def test_the_parents_repeat_of_a_workers_update_is_skipped():
    """A worker subgraph reports its messages again to the parent under its own name; showing both doubles every line."""
    ns = ("libby-media:x",)
    note = AIMessage(content="Found two files.")
    _, out = _run((ns, {"agent": {"messages": [note]}}), ((), {"libby-media": {"messages": [note]}}))
    assert [e for e, _ in out] == ["worker_note"]


def test_a_single_graph_agents_reply_is_the_answer():
    t, out = _run(((), {"agent": {"messages": [AIMessage(content="hi there")]}}))
    assert out == [("answer", {"content": "hi there"})] and t.answered


def test_a_long_tool_result_is_clipped_and_says_so():
    big = ToolMessage(content="x" * 9000, tool_call_id="c", name="read")
    _, out = _run((("w:1",), {"tools": {"messages": [big]}}))
    content = out[0][1]["content"]
    assert len(content) < 4200 and "more characters not shown" in content


def test_block_list_content_becomes_text():
    msg = AIMessage(content=[{"type": "text", "text": "part one "}, {"type": "text", "text": "part two"}])
    _, out = _run(((), {"agent": {"messages": [msg]}}))
    assert out[0][1]["content"] == "part one part two"


def test_updates_without_messages_are_ignored():
    _, out = _run(((), {"authorize": {"scratch": {"ok": True}}}), ((), {"x": None}))
    assert out == []


def test_an_interrupt_is_reported_and_counts_as_a_finished_stream():
    class Interrupt:
        value = {"tool": "delete", "args": {}}

    t, out = _run(((), {"__interrupt__": (Interrupt(),)}))
    assert out == [("interrupt", {"value": {"tool": "delete", "args": {}}})] and t.interrupted


def test_sse_wraps_a_payload_as_one_event():
    assert sse("route", {"a": 1}) == {"event": "route", "data": '{"a": 1}'}


# --- the endpoint -----------------------------------------------------------------------------------------------


def _events(body: str) -> list[tuple[str, dict]]:
    out, event = [], None
    for line in body.replace("\r\n", "\n").splitlines():
        if line.startswith("event:"):
            event = line.split(":", 1)[1].strip()
        elif line.startswith("data:") and event:
            data = line.split(":", 1)[1].strip()
            out.append((event, json.loads(data) if data else {}))
            event = None
    return out


def test_events_mode_streams_a_single_agents_answer_and_then_done():
    app = _app(models={"echo-agent": GenericFakeChatModel(messages=iter([AIMessage(content="hi there")]))})
    with TestClient(app).stream("POST", "/agents/echo-agent/stream", json={"prompt": "hi", "mode": "events"}) as r:
        events = _events("".join(r.iter_text()))
    assert [e for e, _ in events] == ["answer", "done"]
    assert events[0][1] == {"content": "hi there"}


def test_events_mode_reports_a_failed_run_as_an_error_event():
    class Boom(GenericFakeChatModel):
        def _generate(self, *a, **k):
            raise RuntimeError("model is down")

    app = _app(models={"echo-agent": Boom(messages=iter([]))})
    with TestClient(app).stream("POST", "/agents/echo-agent/stream", json={"prompt": "hi", "mode": "events"}) as r:
        events = _events("".join(r.iter_text()))
    assert events[0][0] == "error" and "model is down" in events[0][1]["message"] and events[-1][0] == "done"


def test_events_mode_shows_the_route_and_the_answer_of_a_real_supervisor_and_never_its_json(monkeypatch):
    """The reason this exists: the supervisor's routing decisions were JSON,
    and its FINISH `task` was the answer. Now routing uses tool calls instead.
    The event translator still produces the same event shapes."""
    from tests.test_graph_compiler import SUPERVISOR_FIXTURE, FakeToolCallingChatModel
    from framework.config_schema import load_agent_config
    from framework.graph_compiler import compile_agent_graph
    from framework.tool_registry import ToolRegistry

    supervisor = FakeToolCallingChatModel(messages=iter([
        AIMessage(content="", tool_calls=[
            {"name": "route_to_research", "args": {"task": "Look up widgets"}, "id": "1"},
        ]),
        AIMessage(content="", tool_calls=[
            {"name": "finish", "args": {"task": "Widgets are small parts."}, "id": "2"},
        ]),
    ]))
    research = GenericFakeChatModel(messages=iter([AIMessage(content="Widgets are small parts.")]))
    models = {"supervisor-fake": supervisor, "worker-research-fake": research,
              "worker-billing-fake": GenericFakeChatModel(messages=iter([]))}
    monkeypatch.setattr("framework.model_provider.resolve_model", lambda mc: models[mc.model])
    monkeypatch.setattr("framework.graph_compiler.resolve_model", lambda mc: models[mc.model])
    graph = compile_agent_graph(load_agent_config(SUPERVISOR_FIXTURE), ToolRegistry())

    import asyncio

    async def collect():
        t, out = EventTranslator(), []
        async for ns, chunk in graph.astream({"messages": [HumanMessage("what are widgets?")]}, stream_mode="updates", subgraphs=True):
            out += list(t.translate(ns, chunk))
        return t, out

    t, out = asyncio.run(collect())
    kinds = [e for e, _ in out]
    assert kinds[0] == "route" and out[0][1] == {"worker": "research", "task": "Look up widgets"}
    assert kinds[-1] == "answer" and out[-1][1] == {"content": "Widgets are small parts."} and t.answered
    assert "worker_note" in kinds and kinds.count("answer") == 1
    assert not any('"next"' in json.dumps(p) for _, p in out)  # no supervisor JSON reaches the page


# --- nesting: found by running a real three-level agent (opie -> network -> dnswatch) ------------------------------


def _nested_graph(monkeypatch):
    from langgraph.checkpoint.memory import InMemorySaver

    from framework.config_schema import load_agent_config
    from framework.graph_compiler import compile_agent_graph
    from framework.tool_registry import ToolRegistry
    from tests.test_graph_compiler import NESTED_SUPERVISOR_FIXTURE, FakeToolCallingChatModel

    models = {
        "top-fake": FakeToolCallingChatModel(messages=iter([
            AIMessage(content="", tool_calls=[{"name": "route_to_mid", "args": {"task": "run the check"}, "id": "1"}]),
            AIMessage(content="", tool_calls=[{"name": "finish", "args": {"task": "all done"}, "id": "2"}])])),
        "mid-fake": FakeToolCallingChatModel(messages=iter([
            AIMessage(content="", tool_calls=[{"name": "route_to_leaf", "args": {"task": "invoke the gated tool"}, "id": "1"}]),
            AIMessage(content="", tool_calls=[{"name": "finish", "args": {"task": "gated tool ran"}, "id": "2"}])])),
        "leaf-fake": FakeToolCallingChatModel(messages=iter([
            AIMessage(content="", tool_calls=[{"name": "gated_tool", "args": {"value": "x"}, "id": "1"}]),
            AIMessage(content="gated tool result relayed")])),
    }
    monkeypatch.setattr("framework.model_provider.resolve_model", lambda mc: models[mc.model])
    monkeypatch.setattr("framework.graph_compiler.resolve_model", lambda mc: models[mc.model])
    return compile_agent_graph(load_agent_config(NESTED_SUPERVISOR_FIXTURE), ToolRegistry(), checkpointer=InMemorySaver())


def _events_of(graph, graph_input, config):
    t, out = EventTranslator(), []  # a new translator per request, exactly as the server does
    for ns, chunk in graph.stream(graph_input, config=config, stream_mode="updates", subgraphs=True):
        out += list(t.translate(ns, chunk))
    return t, out


def test_a_nested_run_shows_each_tool_call_and_note_once_attributed_to_the_innermost_worker(monkeypatch):
    from langgraph.types import Command

    graph = _nested_graph(monkeypatch)
    config = {"configurable": {"thread_id": "nested"}}
    t1, first = _events_of(graph, {"messages": [HumanMessage("please run the check")]}, config)
    t2, second = _events_of(graph, Command(resume={"approved": True}), config)

    assert [(e, p.get("worker")) for e, p in first if e in ("route", "tool_start", "interrupt")] == [
        ("route", "mid"), ("route", "leaf"), ("tool_start", "leaf"), ("interrupt", None)]
    assert t1.interrupted and not t1.answered
    kinds = [e for e, _ in second]
    assert kinds.count("tool_end") == 1 and "tool_start" not in kinds  # the call was already shown, not replayed
    ends = [p for e, p in second if e == "tool_end"]
    assert ends[0]["worker"] == "leaf" and ends[0]["content"] == "executed with x"
    notes = [(p["worker"], p["content"]) for e, p in second if e == "worker_note"]
    assert notes == [("leaf", "gated tool result relayed"), ("mid", "gated tool ran")]  # once each, never a replayed history
    assert kinds.count("answer") == 1 and second[-1] == ("answer", {"content": "all done"}) and t2.answered


def test_a_message_the_translator_already_emitted_is_never_emitted_again():
    msg = AIMessage(content="Found two files.", id="m1")
    t = EventTranslator()
    first = list(t.translate(("w:1",), {"agent": {"messages": [msg]}}))
    again = list(t.translate(("w:1",), {"agent": {"messages": [msg]}}))
    assert len(first) == 1 and again == []
