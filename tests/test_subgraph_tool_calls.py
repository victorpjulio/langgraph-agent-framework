"""Test that subgraph (worker) tool calls are emitted as tool_start/tool_end events."""

import asyncio
from langchain_core.messages import AIMessage, HumanMessage

from framework.config_schema import load_agent_config
from framework.graph_compiler import compile_agent_graph
from framework.tool_registry import ToolRegistry
from framework.stream_events import EventTranslator
from tests.test_graph_compiler import SUPERVISOR_FIXTURE, FakeToolCallingChatModel


def test_subgraph_worker_tool_calls_are_emitted(monkeypatch):
    """Worker that makes a tool call should produce tool_start/tool_end events.
    
    This was found to be missing: when a worker subgraph calls tools,
    the tool_start/tool_end events were not appearing in the SSE stream.
    """
    # Supervisor routes, then finishes - both have 0 tool_calls (routing is internal)
    supervisor = FakeToolCallingChatModel(messages=iter([
        AIMessage(content="", tool_calls=[
            {"name": "route_to_research", "args": {"task": "Look up widgets"}, "id": "1"},
        ]),
        AIMessage(content="", tool_calls=[
            {"name": "finish", "args": {"task": "Widgets are small."}, "id": "2"},
        ]),
    ]))
    # Worker makes a tool call, then answers
    research = FakeToolCallingChatModel(messages=iter([
        AIMessage(content="", tool_calls=[
            {"name": "lookup_widget", "args": {"name": "widget-a"}, "id": "w1"},
        ]),
        AIMessage(content="Widget A is 2 inches wide"),
    ]))

    models = {
        'supervisor-fake': supervisor,
        'worker-research-fake': research,
        'worker-billing-fake': FakeToolCallingChatModel(messages=iter([])),
    }

    import framework.model_provider as mp
    import framework.graph_compiler as gc
    monkeypatch.setattr(mp, 'resolve_model', lambda mc: models[mc.model])
    monkeypatch.setattr(gc, 'resolve_model', lambda mc: models[mc.model])

    graph = compile_agent_graph(load_agent_config(SUPERVISOR_FIXTURE), ToolRegistry())

    translator = EventTranslator()
    all_events = []
    for ns, chunk in graph.stream({"messages": [HumanMessage("what are widgets?")]}, stream_mode="updates", subgraphs=True):
        for event, payload in translator.translate(ns, chunk):
            all_events.append((event, payload))

    event_kinds = [e for e, _ in all_events]
    print(f"\nAll events: {[(e, p.get('worker'), p.get('name', '')) for e, p in all_events]}")
    print(f"Event kinds: {event_kinds}")

    # Should have: route, tool_start, tool_end, answer
    assert "tool_start" in event_kinds, f"No tool_start in {event_kinds}"
    assert "tool_end" in event_kinds, f"No tool_end in {event_kinds}"
    tool_starts = [(e, p.get("name")) for e, p in all_events if e == "tool_start"]
    tool_ends = [(e, p.get("name")) for e, p in all_events if e == "tool_end"]
    assert len(tool_starts) == 1, f"Expected 1 tool_start, got {len(tool_starts)}: {tool_starts}"
    assert len(tool_ends) == 1, f"Expected 1 tool_end, got {len(tool_ends)}: {tool_ends}"
    assert tool_starts[0][1] == "lookup_widget"
    assert tool_ends[0][1] == "lookup_widget"
