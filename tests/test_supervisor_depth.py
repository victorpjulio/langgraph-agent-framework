"""A supervisor's two depths: fast (the worker's closing text is the answer) and thorough (the supervisor reads it, may ask
more workers, and writes the answer), with an optional limit on hand-offs.

Why it exists: on a 27B supervisor with 9B workers, the supervisor's rewrite of the worker's answer was 44 of 70 seconds for one question,
and a question the supervisor kept sending back to the same worker took nine minutes (PROJECT.md, langgraph-agent-libby)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.store.memory import InMemoryStore
from pydantic import ValidationError

from framework.config_schema import AgentConfig, load_agent_config
from framework.graph_compiler import compile_agent_graph
from framework.server import build_app
from framework.tool_registry import ToolRegistry
from tests.test_graph_compiler import SUPERVISOR_FIXTURE, FakeToolCallingChatModel

def _route_to(worker: str, task: str = "do it") -> AIMessage:
    """Tool-call message: route to a specific worker."""
    return AIMessage(
        content="",
        tool_calls=[{"name": f"route_to_{worker}", "args": {"task": task}, "id": "1"}],
    )

def _finish(answer: str = "done") -> AIMessage:
    """Tool-call message: finish with a final answer."""
    return AIMessage(
        content="",
        tool_calls=[{"name": "finish", "args": {"task": answer}, "id": "1"}],
    )

# Aliases for backward compatibility with test_scope_check
ROUTE = _route_to
FINISH = _finish

WORKER_TEXT = "WORKER ANSWER"


def _graph(monkeypatch, decisions, worker_texts=(WORKER_TEXT,), **config_changes):
    supervisor = FakeToolCallingChatModel(messages=iter(decisions))
    research = GenericFakeChatModel(messages=iter([AIMessage(content=t) for t in worker_texts]))
    models = {"supervisor-fake": supervisor, "worker-research-fake": research, "worker-billing-fake": GenericFakeChatModel(messages=iter([]))}
    monkeypatch.setattr("framework.model_provider.resolve_model", lambda mc: models[mc.model])
    monkeypatch.setattr("framework.graph_compiler.resolve_model", lambda mc: models[mc.model])
    config = load_agent_config(SUPERVISOR_FIXTURE)
    for key, value in config_changes.items():
        setattr(config, key, value)
    return compile_agent_graph(config, ToolRegistry(), checkpointer=InMemorySaver()), supervisor


def _ask(graph, question="what are widgets?", thread="t", depth=None):
    configurable = {"thread_id": thread, **({"depth": depth} if depth else {})}
    return graph.invoke({"messages": [HumanMessage(question)]}, config={"configurable": configurable})


def _left(model) -> int:
    return len(list(model.messages))  # decisions the fake supervisor was never asked for


# --- configuration --------------------------------------------------------------------------------------------------


def test_the_defaults_keep_the_old_behaviour():
    c = load_agent_config(SUPERVISOR_FIXTURE)
    assert c.default_depth == "thorough" and c.max_hops is None


@pytest.mark.parametrize("field,value", [("default_depth", "fast"), ("max_hops", 3)])
def test_depth_fields_are_rejected_on_a_graph_that_is_not_a_supervisor(field, value):
    with pytest.raises(ValidationError, match="only apply to graph: supervisor"):
        AgentConfig(name="x", model={"provider": "anthropic", "model": "m"}, **{field: value})


@pytest.mark.parametrize("bad", [0, -1])
def test_max_hops_must_be_at_least_one(bad):
    with pytest.raises(ValidationError):
        AgentConfig(name="x", model={"provider": "anthropic", "model": "m"}, graph="supervisor",
                    workers=[{"name": "w", "config": "w.yaml"}], max_hops=bad)


def test_an_unknown_depth_is_rejected_by_the_server_request():
    from framework.server import StreamRequest

    with pytest.raises(ValidationError):
        StreamRequest(prompt="hi", depth="deep")


# --- fast and thorough -----------------------------------------------------------------------------------------------


def test_thorough_is_the_default_and_the_supervisor_writes_the_answer(monkeypatch):
    graph, supervisor = _graph(monkeypatch, [_route_to("research"), _finish("SUPERVISOR REWRITE")])
    assert _ask(graph)["messages"][-1].content == "SUPERVISOR REWRITE"
    assert _left(supervisor) == 0  # both decisions were used


def test_fast_ends_on_the_workers_text_and_the_supervisor_is_not_asked_again(monkeypatch):
    graph, supervisor = _graph(monkeypatch, [_route_to("research"), _finish("SHOULD NEVER BE ASKED FOR")])
    result = _ask(graph, depth="fast")
    assert result["messages"][-1].content == WORKER_TEXT
    assert _left(supervisor) == 1  # the second decision (the rewrite) was never requested


def test_an_agents_default_depth_applies_when_the_request_says_nothing(monkeypatch):
    graph, supervisor = _graph(monkeypatch, [_route_to("research"), _finish("unused")], default_depth="fast")
    assert _ask(graph)["messages"][-1].content == WORKER_TEXT


def test_a_request_overrides_the_agents_default_in_both_directions(monkeypatch):
    graph, _ = _graph(monkeypatch, [_route_to("research"), _finish("REWRITE")], default_depth="fast")
    assert _ask(graph, depth="thorough")["messages"][-1].content == "REWRITE"


def test_fast_still_routes_first_so_the_right_worker_answers(monkeypatch):
    graph, _ = _graph(monkeypatch, [_route_to("research"), _finish("unused")])
    result = _ask(graph, depth="fast")
    assert [m.content for m in result["messages"]][1] == "do it"  # the supervisor's instruction reached the worker


# --- the limit on hand-offs --------------------------------------------------------------------------------------------


def test_without_a_limit_a_supervisor_can_send_the_worker_again(monkeypatch):
    graph, supervisor = _graph(monkeypatch, [_route_to("research"), _route_to("research"), _route_to("research"), _finish("done")],
                               worker_texts=("a", "b", "c"))
    assert _ask(graph)["messages"][-1].content == "done" and _left(supervisor) == 0


def test_at_the_limit_the_supervisor_is_told_to_answer_and_does(monkeypatch):
    graph, supervisor = _graph(monkeypatch, [_route_to("research"), _route_to("research"), _finish("FROM WHAT WAS FOUND")],
                               worker_texts=("a", "b"), max_hops=2)
    result = _ask(graph)
    assert result["messages"][-1].content == "FROM WHAT WAS FOUND" and _left(supervisor) == 0


def test_a_supervisor_that_ignores_the_limit_is_ended_with_the_last_workers_report(monkeypatch):
    graph, supervisor = _graph(monkeypatch, [_route_to("research"), _route_to("research"), _route_to("research", "again!")],
                               worker_texts=("first report", "LAST REPORT"), max_hops=2)
    result = _ask(graph)
    assert result["messages"][-1].content == "LAST REPORT"
    assert result["scratch"]["next"] == "FINISH" and _left(supervisor) == 0


def test_the_limit_is_per_question_not_per_thread(monkeypatch):
    graph, supervisor = _graph(
        monkeypatch,
        [_route_to("research"), _finish("one"), _route_to("research"), _finish("two")],
        worker_texts=("a", "b"), max_hops=1)
    assert _ask(graph, "first?")["messages"][-1].content == "one"
    # the same thread, a second question: hop 1 of 1 again, so the worker is reached, not skipped
    second = _ask(graph, "second?")
    assert second["messages"][-1].content == "two" and _left(supervisor) == 0


def test_fast_and_a_limit_together_need_one_hop(monkeypatch):
    graph, _ = _graph(monkeypatch, [_route_to("research"), _finish("unused")], max_hops=1)
    assert _ask(graph, depth="fast")["messages"][-1].content == WORKER_TEXT


# --- the server -------------------------------------------------------------------------------------------------------


def _agents_dir(tmp_path: Path, extra: str = "") -> Path:
    root = tmp_path / "agents" / "triage"
    (root / "workers").mkdir(parents=True)
    (root / "workers" / "research.yaml").write_text("name: research-worker\nmodel:\n  provider: anthropic\n  model: worker-research-fake\n")
    (root / "config.yaml").write_text(
        "name: triage\nmodel:\n  provider: anthropic\n  model: supervisor-fake\ngraph: supervisor\n"
        "workers:\n  - name: research\n    config: workers/research.yaml\n" + extra)
    return tmp_path / "agents"


def _events(body: str):
    out, event = [], None
    for line in body.replace("\r\n", "\n").splitlines():
        if line.startswith("event:"):
            event = line.split(":", 1)[1].strip()
        elif line.startswith("data:") and event:
            data = line.split(":", 1)[1].strip()
            out.append((event, json.loads(data) if data else {}))
            event = None
    return out


def _client(monkeypatch, tmp_path, decisions, extra=""):
    supervisor = FakeToolCallingChatModel(messages=iter(decisions))
    models = {"supervisor-fake": supervisor, "worker-research-fake": GenericFakeChatModel(messages=iter([AIMessage(content=WORKER_TEXT)]))}
    monkeypatch.setattr("framework.model_provider.resolve_model", lambda mc: models[mc.model])
    monkeypatch.setattr("framework.graph_compiler.resolve_model", lambda mc: models[mc.model])
    app = build_app(_agents_dir(tmp_path, extra), skills_dir=tmp_path / "skills", checkpointer=InMemorySaver(), memory_store=InMemoryStore())
    return TestClient(app), supervisor


def test_a_fast_stream_ends_with_the_workers_text_as_the_answer_and_no_error(monkeypatch, tmp_path):
    client, supervisor = _client(monkeypatch, tmp_path, [_route_to("research"), _finish("unused")])
    with client.stream("POST", "/agents/triage/stream", json={"prompt": "q", "mode": "events", "depth": "fast"}) as r:
        events = _events("".join(r.iter_text()))
    kinds = [e for e, _ in events]
    assert kinds.count("answer") == 1 and "error" not in kinds and kinds[-1] == "done"
    assert [p for e, p in events if e == "answer"] == [{"content": WORKER_TEXT}]
    assert _left(supervisor) == 1


def test_a_thorough_stream_has_the_supervisors_answer_and_not_a_second_one(monkeypatch, tmp_path):
    client, _ = _client(monkeypatch, tmp_path, [_route_to("research"), _finish("REWRITE")])
    with client.stream("POST", "/agents/triage/stream", json={"prompt": "q", "mode": "events", "depth": "thorough"}) as r:
        events = _events("".join(r.iter_text()))
    assert [p for e, p in events if e == "answer"] == [{"content": "REWRITE"}]


def test_the_default_depth_in_the_config_file_is_honoured_by_the_server(monkeypatch, tmp_path):
    client, supervisor = _client(monkeypatch, tmp_path, [_route_to("research"), _finish("unused")], extra="default_depth: fast\nmax_hops: 2\n")
    with client.stream("POST", "/agents/triage/stream", json={"prompt": "q", "mode": "events"}) as r:
        events = _events("".join(r.iter_text()))
    assert [p for e, p in events if e == "answer"] == [{"content": WORKER_TEXT}]


def test_chat_returns_the_workers_text_in_fast_depth(monkeypatch, tmp_path):
    client, _ = _client(monkeypatch, tmp_path, [_route_to("research"), _finish("unused")])
    response = client.post("/agents/triage/chat", json={"prompt": "q", "depth": "fast"})
    assert response.status_code == 200 and response.json()["response"] == WORKER_TEXT


# --- GET /agents/{name} and the page's menu ----------------------------------------------------------------------------


def test_agent_details_say_what_kind_of_agent_it_is_and_a_supervisors_depth_settings(monkeypatch, tmp_path):
    client, _ = _client(monkeypatch, tmp_path, [], extra="default_depth: fast\nmax_hops: 2\n")
    response = client.get("/agents/triage")
    assert response.status_code == 200
    assert response.json() == {"name": "triage", "graph": "supervisor", "default_depth": "fast", "max_hops": 2}


def test_a_supervisor_without_settings_reports_the_defaults(monkeypatch, tmp_path):
    client, _ = _client(monkeypatch, tmp_path, [])
    assert client.get("/agents/triage").json() == {"name": "triage", "graph": "supervisor", "default_depth": "thorough", "max_hops": None}


def test_a_single_graph_agent_reports_no_depth_fields():
    from tests.test_server import _app

    assert TestClient(_app()).get("/agents/echo-agent").json() == {"name": "echo-agent", "graph": "single"}


def test_an_unknown_agent_is_a_404_like_every_other_per_agent_route():
    from tests.test_server import _app

    assert TestClient(_app()).get("/agents/nobody").status_code == 404


def test_agent_details_need_the_same_token_as_the_other_routes(monkeypatch, tmp_path):
    from framework.server import ApiKeyAuth

    supervisor = FakeToolCallingChatModel(messages=iter([]))
    monkeypatch.setattr("framework.model_provider.resolve_model", lambda mc: supervisor)
    monkeypatch.setattr("framework.graph_compiler.resolve_model", lambda mc: supervisor)
    app = build_app(_agents_dir(tmp_path), skills_dir=tmp_path / "skills", checkpointer=InMemorySaver(), memory_store=InMemoryStore(), auth=ApiKeyAuth("secret"))
    client = TestClient(app)
    assert client.get("/agents/triage").status_code == 401
    assert client.get("/agents/triage", headers={"Authorization": "Bearer secret"}).status_code == 200


def _menus(*infos):
    import shutil
    import subprocess

    node = shutil.which("node")
    if node is None:
        pytest.skip("node is not installed")
    driver = Path(__file__).resolve().parent / "js" / "depth_driver.js"
    page = Path(__file__).resolve().parent.parent / "framework" / "static" / "index.html"
    done = subprocess.run([node, str(driver), str(page)], input=json.dumps([{"info": i} for i in infos]), capture_output=True, text=True, timeout=30)
    assert done.returncode == 0, done.stderr
    return json.loads(done.stdout)


def test_the_menu_is_shown_only_for_a_supervisor_and_starts_at_its_own_default():
    fast, thorough, single, unknown = _menus(
        {"graph": "supervisor", "default_depth": "fast", "max_hops": 3},
        {"graph": "supervisor", "default_depth": "thorough", "max_hops": None},
        {"graph": "single"},
        None,
    )
    assert fast["visible"] and fast["value"] == "fast" and not single["visible"] and not unknown["visible"]
    assert thorough["visible"] and thorough["value"] == "thorough"


def test_the_labels_say_what_each_choice_costs_and_use_the_agents_own_hop_limit():
    three, one, none = (m["labels"] for m in _menus(
        {"graph": "supervisor", "default_depth": "fast", "max_hops": 3},
        {"graph": "supervisor", "default_depth": "fast", "max_hops": 1},
        {"graph": "supervisor", "default_depth": "fast", "max_hops": None}))
    assert three["fast"] == "Fast: one worker, answer as written"
    assert "up to 3 times" in three["thorough"] and "rewrites" in three["thorough"] and "slower" in three["thorough"]
    assert "up to 1 time," in one["thorough"] and "any number of times" in none["thorough"]


def test_the_page_asks_for_the_agents_details_on_load_and_on_change_and_sends_depth_only_while_shown():
    page = (Path(__file__).resolve().parent.parent / "framework" / "static" / "index.html").read_text()
    menu = page[page.index('id="depth-select"'):page.index("</select>", page.index('id="depth-select"'))]
    assert " hidden " in menu and '<option value="fast" selected>' in menu and '<option value="thorough">' in menu  # unknown kind: hidden, fast
    assert "await applyAgentInfo(state.selectedAgent);" in page  # on load
    assert "applyAgentInfo(state.selectedAgent);" in page and "newConversation();" in page  # when the agent changes
    assert "return select.hidden ? {} : { depth: select.value };" in page and "...depthField()" in page

