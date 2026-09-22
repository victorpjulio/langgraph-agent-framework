import json

import pytest
from fastapi.testclient import TestClient
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.store.memory import InMemoryStore

from framework.server import ApiKeyAuth, NoAuth, build_app

FIXTURES_AGENTS_DIR = __import__("pathlib").Path(__file__).parent / "fixtures" / "server_agents"


def _app(models=None, **kwargs):
    """Defaults to a real InMemorySaver + InMemoryStore, matching cli.py's
    serve exactly — every served agent always has both attached. A prior
    version of this helper defaulted to no checkpointer at all, which let a
    real bug pass every test here while being broken in the one path that
    matters; memory_store had the identical gap once memory-agent's fixture
    started declaring a2a_skills naming its own memory tools — build_app()
    now validates a2a_skills against what actually resolved, and remember/
    recall don't resolve at all without a memory_store."""
    kwargs.setdefault("checkpointer", InMemorySaver())
    kwargs.setdefault("memory_store", InMemoryStore())
    return build_app(FIXTURES_AGENTS_DIR, skills_dir=FIXTURES_AGENTS_DIR / "skills", models=models, **kwargs)


def test_list_agents_returns_discovered_names():
    app = _app()
    client = TestClient(app)

    response = client.get("/agents")

    assert response.status_code == 200
    assert response.json() == {"agents": ["approval-agent", "echo-agent", "memory-agent"]}


def test_chat_returns_the_fake_models_response():
    fake_model = GenericFakeChatModel(messages=iter([AIMessage(content="hello from the agent")]))
    app = _app(models={"echo-agent": fake_model})
    client = TestClient(app)

    response = client.post("/agents/echo-agent/chat", json={"prompt": "hi"})

    assert response.status_code == 200
    body = response.json()
    assert body["response"] == "hello from the agent"
    assert body["interrupt"] is None
    assert body["thread_id"]


def test_chat_with_no_thread_id_still_works_when_a_checkpointer_is_attached():
    """Regression guard for a real, live-caught bug (PROJECT.md §8): every
    served agent always has a checkpointer attached, but a request is free
    to omit thread_id (it only matters if the caller wants to continue a
    conversation). The old _invoke_config passed config=None when thread_id
    was omitted — LangGraph raises ValueError("Checkpointer requires one or
    more of the following 'configurable' keys: thread_id, ...") the moment
    a graph with a checkpointer is invoked with no thread_id at all. 500 on
    every single no-thread_id request in real, live testing against a real
    running uvicorn process — not caught by any test until this one,
    because every other test's app had no checkpointer attached at all."""
    fake_model = GenericFakeChatModel(messages=iter([AIMessage(content="hello")]))
    app = _app(models={"echo-agent": fake_model})
    client = TestClient(app)

    response = client.post("/agents/echo-agent/chat", json={"prompt": "hi"})

    assert response.status_code == 200
    body = response.json()
    assert body["response"] == "hello"
    assert body["interrupt"] is None


def test_chat_against_unknown_agent_returns_404():
    app = _app()
    client = TestClient(app)

    response = client.post("/agents/nope/chat", json={"prompt": "hi"})

    assert response.status_code == 404


def test_no_auth_allows_requests_with_no_header():
    app = _app(auth=NoAuth())
    client = TestClient(app)

    response = client.get("/agents")

    assert response.status_code == 200


def test_api_key_auth_rejects_missing_or_wrong_token():
    app = _app(auth=ApiKeyAuth("secret123"))
    client = TestClient(app)

    assert client.get("/agents").status_code == 401
    assert client.get("/agents", headers={"Authorization": "Bearer wrong"}).status_code == 401


def test_api_key_auth_allows_the_correct_bearer_token():
    app = _app(auth=ApiKeyAuth("secret123"))
    client = TestClient(app)

    response = client.get("/agents", headers={"Authorization": "Bearer secret123"})

    assert response.status_code == 200


def test_stream_tokens_mode_yields_real_token_deltas():
    """stream_mode="messages" confirmed by hand to yield (AIMessageChunk,
    metadata) tuples — this asserts the SSE wire format built on top of it
    carries the real per-token content through, not the whole final message
    at once."""
    fake_model = GenericFakeChatModel(messages=iter([AIMessage(content="hi there")]))
    app = _app(models={"echo-agent": fake_model})
    client = TestClient(app)

    with client.stream(
        "POST", "/agents/echo-agent/stream", json={"prompt": "hi", "mode": "tokens"}
    ) as response:
        body = "".join(response.iter_text())

    assert "event: token" in body
    assert "event: done" in body
    deltas = [
        json.loads(line.removeprefix("data: "))["delta"]
        for line in body.splitlines()
        if line.startswith("data: ") and line != "data: "
    ]
    assert "".join(deltas) == "hi there"


def test_stream_steps_mode_yields_one_event_per_graph_step():
    fake_model = GenericFakeChatModel(messages=iter([AIMessage(content="final answer")]))
    app = _app(models={"echo-agent": fake_model})
    client = TestClient(app)

    with client.stream(
        "POST", "/agents/echo-agent/stream", json={"prompt": "hi", "mode": "steps"}
    ) as response:
        body = "".join(response.iter_text())

    assert "event: step" in body
    assert '"content": "final answer"' in body


def test_memory_store_is_shared_across_separate_requests_to_the_same_agent():
    """§13/§8: the actual point of compiling once at server startup — one
    Store instance, reused across independent requests, no checkpointer or
    thread_id involved. Uses a real InMemoryStore, not a fake, since this is
    testing server.py's own wiring, not memory.py's logic (already covered
    in test_memory.py)."""
    from langgraph.store.memory import InMemoryStore

    store = InMemoryStore()
    remember_call = AIMessage(
        content="", tool_calls=[{"name": "remember", "args": {"fact": "server fact"}, "id": "1"}]
    )
    remember_done = AIMessage(content="ok")
    recall_call = AIMessage(
        content="", tool_calls=[{"name": "recall", "args": {"query": "server"}, "id": "2"}]
    )
    recall_answer = AIMessage(content="server fact")

    class FakeToolCallingChatModel(GenericFakeChatModel):
        def bind_tools(self, tools, *, tool_choice=None, **kwargs):
            return self

    first_model = FakeToolCallingChatModel(messages=iter([remember_call, remember_done]))
    app = build_app(
        FIXTURES_AGENTS_DIR,
        skills_dir=FIXTURES_AGENTS_DIR / "skills",
        checkpointer=InMemorySaver(),
        memory_store=store,
        models={"memory-agent": first_model},
    )
    client = TestClient(app)
    client.post("/agents/memory-agent/chat", json={"prompt": "remember: server fact"})

    # A brand-new app build, same Store — simulates the server's own graphs
    # dict already existing at startup, a second request coming in later.
    second_model = FakeToolCallingChatModel(messages=iter([recall_call, recall_answer]))
    app2 = build_app(
        FIXTURES_AGENTS_DIR,
        skills_dir=FIXTURES_AGENTS_DIR / "skills",
        checkpointer=InMemorySaver(),
        memory_store=store,
        models={"memory-agent": second_model},
    )
    client2 = TestClient(app2)
    response = client2.post("/agents/memory-agent/chat", json={"prompt": "what do you remember?"})

    assert response.json()["response"] == "server fact"
    assert response.json()["interrupt"] is None


def test_approval_gate_pauses_then_resumes_over_two_separate_requests():
    """§6: the real HTTP shape of a paused approval gate — one request
    returns `interrupt` (not `response`), and `thread_id` is echoed back
    even though the caller never supplied one, specifically so a second
    request can resume it by name."""

    class FakeToolCallingChatModel(GenericFakeChatModel):
        def bind_tools(self, tools, *, tool_choice=None, **kwargs):
            return self

    tool_call = AIMessage(
        content="", tool_calls=[{"name": "send_email", "args": {"to": "a@b.com"}, "id": "1"}]
    )
    final = AIMessage(content="sent it")
    model = FakeToolCallingChatModel(messages=iter([tool_call, final]))
    app = _app(models={"approval-agent": model})
    client = TestClient(app)

    first = client.post("/agents/approval-agent/chat", json={"prompt": "email a@b.com"})
    assert first.json()["interrupt"] == {"tool": "send_email", "args": {"to": "a@b.com"}}
    assert first.json()["response"] is None
    thread_id = first.json()["thread_id"]
    assert thread_id  # echoed back — the caller never supplied one itself

    second = client.post(
        "/agents/approval-agent/chat",
        json={"resume": {"approved": True}, "thread_id": thread_id},
    )
    assert second.json() == {"response": "sent it", "interrupt": None, "thread_id": thread_id}


def test_resume_without_thread_id_is_rejected():
    app = _app()
    client = TestClient(app)

    response = client.post("/agents/approval-agent/chat", json={"resume": {"approved": True}})

    assert response.status_code == 422


def test_a2a_skill_schema_reflects_the_real_underlying_tool():
    app = _app()
    client = TestClient(app)

    response = client.get("/agents/memory-agent/skills/remember/schema")

    assert response.status_code == 200
    assert response.json() == {"fact": {"title": "Fact", "type": "string"}}


def test_a2a_skill_call_invokes_the_real_tool_directly_bypassing_the_model():
    """§3/§8: calling a skill never touches the agent's own model at all —
    confirmed here by not injecting a fake model for memory-agent and still
    getting a correct result; if this went through the model/graph it would
    need one (real credential-less construction doesn't mean a real answer)."""
    store = InMemoryStore()
    app = _app(memory_store=store)
    client = TestClient(app)

    remember_response = client.post(
        "/agents/memory-agent/skills/remember", json={"fact": "the sky is blue"}
    )
    assert remember_response.status_code == 200
    assert "the sky is blue" in remember_response.json()["result"]

    recall_response = client.post("/agents/memory-agent/skills/recall", json={"query": "sky"})
    assert recall_response.json()["result"] == [{"type": "text", "text": "the sky is blue"}]


def test_a2a_skill_call_against_unknown_skill_returns_404():
    app = _app()
    client = TestClient(app)

    response = client.post("/agents/memory-agent/skills/nope", json={})

    assert response.status_code == 404


def test_build_app_raises_when_a2a_skills_names_an_unresolved_tool(tmp_path):
    (tmp_path / "broken-agent").mkdir()
    (tmp_path / "broken-agent" / "config.yaml").write_text(
        "name: broken-agent\n"
        "model: {provider: anthropic, model: claude-sonnet-4-6}\n"
        "graph: single\n"
        "a2a_skills: [nonexistent_tool]\n"
    )

    with pytest.raises(ValueError, match="nonexistent_tool"):
        build_app(tmp_path, skills_dir=tmp_path / "skills")


def test_a2a_client_and_server_round_trip_end_to_end(monkeypatch):
    """The full loop, both sides, no real socket: an a2a-bound tool
    (tool_registry.py's real httpx client) calling this same server's real
    skill endpoints, with httpx's transport swapped for one that dispatches
    straight into this TestClient's own ASGI app instead of a real socket."""
    import httpx

    from framework.config_schema import ToolBinding
    from framework.tool_registry import ToolRegistry

    store = InMemoryStore()
    app = _app(memory_store=store)
    test_client = TestClient(app)
    test_client.post("/agents/memory-agent/skills/remember", json={"fact": "remote fact"})

    def handler(request: httpx.Request) -> httpx.Response:
        # Routes the "remote" call into the same in-process ASGI app via
        # TestClient's own transport, instead of a real socket connection.
        # content-type has to be forwarded explicitly — without it, the
        # receiving app can't tell the body is JSON at all.
        real_response = test_client.request(
            request.method,
            str(request.url).replace("http://test", ""),
            content=request.read(),
            headers={"content-type": request.headers.get("content-type", "")},
        )
        return httpx.Response(real_response.status_code, content=real_response.content)

    real_client = httpx.Client
    monkeypatch.setattr(
        "framework.tool_registry.httpx.Client",
        lambda **kwargs: real_client(transport=httpx.MockTransport(handler), **kwargs),
    )

    registry = ToolRegistry()
    binding = ToolBinding(
        type="a2a", name="memory_recall", url="http://test/agents/memory-agent", skill="recall"
    )
    resolved = registry.resolve([binding])

    result = resolved[0].invoke({"query": "remote"})
    assert result == [{"type": "text", "text": "remote fact"}]

