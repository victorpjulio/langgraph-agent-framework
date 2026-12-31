import json
import subprocess
import sys

import jwt
import pytest
from cryptography.hazmat.primitives.asymmetric import rsa
from fastapi import HTTPException
from fastapi.testclient import TestClient
from jwt.algorithms import RSAAlgorithm
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.store.memory import InMemoryStore

from framework.server import ApiKeyAuth, NoAuth, OidcAuth, build_app

FIXTURES_AGENTS_DIR = __import__("pathlib").Path(__file__).parent / "fixtures" / "server_agents"


def test_importing_framework_server_does_not_eagerly_import_jwt():
    """Confirmed by hand, live, against a real deployment target:
    `pyjwt[crypto]`'s own import chain reaches
    into `cryptography`'s compiled OpenSSL backend, which crashed with a
    real `Illegal instruction` (SIGILL) under a specific virtualized-
    ARM64 environment. `OidcAuth` is the only thing that needs `jwt` at
    all; a module-level `import jwt` in `framework/server.py` made every
    `serve` invocation pay that cost and that crash risk, even ones using
    the default `--auth none`/`ApiKeyAuth`, which never touch it. This test
    runs in a fresh subprocess, not the current process — `test_server.py`
    itself already imports `jwt` at its own module level for building test
    JWTs, so checking `sys.modules` in-process would trivially pass
    regardless of whether `framework.server` behaves correctly."""
    result = subprocess.run(
        [sys.executable, "-c", "import sys, framework.server; assert 'jwt' not in sys.modules"],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr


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
    data = response.json()
    assert "agents" in data
    assert len(data["agents"]) == 5
    # v0.11+: agents is a list of card summaries
    agent_names = {a["name"] for a in data["agents"]}
    assert agent_names == {"approval-agent", "authz-chat-agent", "echo-agent", "identity-echo-agent", "memory-agent"}
    # Each card summary has at least name, description, categories
    for a in data["agents"]:
        assert "name" in a
        assert "description" in a
        assert "categories" in a


def test_agent_card_endpoint_returns_full_card():
    app = _app()
    client = TestClient(app)

    response = client.get("/agents/echo-agent/card")

    assert response.status_code == 200
    card = response.json()
    assert card["name"] == "echo-agent"
    assert card["graph"] == "single"
    # echo-agent has no description or scope, so falls back to name
    assert card["description"] == "echo-agent"
    # echo-agent has no tools, so skills may be absent
    if "skills" in card:
        assert len(card["skills"]) >= 0


def test_agent_card_endpoint_404_for_unknown_agent():
    app = _app()
    client = TestClient(app)

    response = client.get("/agents/nonexistent/card")

    assert response.status_code == 404


def test_agent_card_with_scope_falls_back_to_first_sentence():
    """When no explicit description is set, the card should derive one from
    scope.covers (first sentence). Tests via the card compiler directly."""
    from framework.agent_card import compile_agent_card_summary
    from framework.config_schema import AgentConfig, ScopeConfig, WorkerConfig

    config = AgentConfig(
        name="test-agent",
        graph="supervisor",
        model={"provider": "ollama", "model": "qwen3.8"},
        workers=[{"name": "dummy", "config": "/dev/null"}],
        scope=ScopeConfig(
            covers="This is a long scope description that covers many topics and extends beyond what would fit in a short summary.",
            reply="Not in scope.",
        ),
    )
    summary = compile_agent_card_summary(config)
    # Should take the first sentence, not the full text
    assert "short summary" not in summary["description"]
    assert "long scope description" in summary["description"]


def test_index_serves_the_static_chat_ui_with_no_auth_required():
    """§17: the page itself carries no secret — confirmed here by using an
    auth strategy that would 401 every other route (ApiKeyAuth), and
    checking GET / succeeds anyway, not just that it succeeds under
    NoAuth (which would pass even if _require_auth had accidentally been
    left off every route, a weaker test than this one)."""
    app = _app(auth=ApiKeyAuth("secret-token"))
    client = TestClient(app)

    response = client.get("/")

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/html")
    assert "L.I.A.N." in response.text
    # the page must ask for structured events: `tokens` mode forwards a supervisor's JSON decisions as text
    assert '"events"' in response.text and 'id="tool-feed"' in response.text and 'id="status-dot"' in response.text
    # the actual API calls the page's own JS makes still require the token —
    # this isn't a blanket auth bypass, only the static HTML is exempt.
    assert client.get("/agents").status_code == 401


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
    """Regression guard for a real, live-caught bug (docs/design.md §8): every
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


def test_only_restricts_serving_to_one_agent_same_url_shape():
    """§7/§8 (v0.8): standalone `serve <agent> --port N` is `build_app(only=...)`
    — same `/agents/{name}/...` shape, just fewer agents compiled/mounted.
    Real compiled graphs for both agents exist in the fixture dir; `only`
    restricts which of them this app actually serves."""
    fake_model = GenericFakeChatModel(messages=iter([AIMessage(content="hello from echo-agent")]))
    app = _app(models={"echo-agent": fake_model}, only="echo-agent")
    client = TestClient(app)

    assert {"agents": [{"name": "echo-agent", "description": "echo-agent", "categories": []}]} == client.get("/agents").json()

    served = client.post("/agents/echo-agent/chat", json={"prompt": "hi"})
    assert served.status_code == 200
    assert served.json()["response"] == "hello from echo-agent"

    not_served = client.post("/agents/memory-agent/chat", json={"prompt": "hi"})
    assert not_served.status_code == 404


def test_only_naming_an_unknown_agent_raises_at_build_time():
    with pytest.raises(FileNotFoundError, match="no-such-agent"):
        _app(only="no-such-agent")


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


ISSUER = "https://issuer.example.com"
AUDIENCE = "my-service"
_KID = "test-key-1"



def _real_rsa_keypair():
    private_key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    return private_key, private_key.public_key()


def _oidc_auth_with_fake_jwks(monkeypatch, public_key) -> OidcAuth:
    """Real crypto, real JWKS document, real jwt.decode() verification — the
    only thing swapped is the outermost real network call PyJWKClient would
    otherwise make (jwks_url is never actually reached), same "swap only the
    real-network step" pattern test_tool_registry.py's A2A tests already use
    for httpx. Confirmed by hand this whole path works before wiring it into
    OidcAuth: generate a real key, build a real JWK, sign a real JWT, verify
    it through a monkeypatched PyJWKClient.fetch_data()."""
    jwk = RSAAlgorithm.to_jwk(public_key, as_dict=True)
    jwk["kid"] = _KID
    jwk["use"] = "sig"
    jwk["alg"] = "RS256"
    jwks = {"keys": [jwk]}

    auth = OidcAuth(issuer=ISSUER, audience=AUDIENCE, jwks_url="https://issuer.example.com/jwks.json")
    monkeypatch.setattr(auth._jwks_client, "fetch_data", lambda: jwks)
    return auth


def _sign_token(private_key, **claims) -> str:
    payload = {"sub": "user-123", "aud": AUDIENCE, "iss": ISSUER, **claims}
    return jwt.encode(payload, private_key, algorithm="RS256", headers={"kid": _KID})


def test_oidc_auth_accepts_a_real_valid_jwt(monkeypatch):
    private_key, public_key = _real_rsa_keypair()
    auth = _oidc_auth_with_fake_jwks(monkeypatch, public_key)
    token = _sign_token(private_key)
    app = _app(auth=auth)
    client = TestClient(app)

    response = client.get("/agents", headers={"Authorization": f"Bearer {token}"})

    assert response.status_code == 200


def test_oidc_auth_rejects_missing_header():
    auth = OidcAuth(issuer=ISSUER, audience=AUDIENCE, jwks_url="https://issuer.example.com/jwks.json")
    app = _app(auth=auth)
    client = TestClient(app)

    assert client.get("/agents").status_code == 401


def test_oidc_auth_rejects_a_token_signed_by_a_different_key(monkeypatch):
    """Real crypto proving this isn't just checking shape — a JWT signed by a
    genuinely different RSA private key, verified against the *real* JWKS
    for a different key, fails signature verification for real."""
    _wrong_private_key, public_key = _real_rsa_keypair()
    real_private_key, _ = _real_rsa_keypair()
    auth = _oidc_auth_with_fake_jwks(monkeypatch, public_key)
    token = _sign_token(real_private_key)  # signed by a key not in the JWKS
    app = _app(auth=auth)
    client = TestClient(app)

    assert client.get("/agents", headers={"Authorization": f"Bearer {token}"}).status_code == 401


def test_oidc_auth_rejects_wrong_audience(monkeypatch):
    private_key, public_key = _real_rsa_keypair()
    auth = _oidc_auth_with_fake_jwks(monkeypatch, public_key)
    token = _sign_token(private_key, aud="a-different-service")
    app = _app(auth=auth)
    client = TestClient(app)

    assert client.get("/agents", headers={"Authorization": f"Bearer {token}"}).status_code == 401


def test_oidc_auth_rejects_wrong_issuer(monkeypatch):
    private_key, public_key = _real_rsa_keypair()
    auth = _oidc_auth_with_fake_jwks(monkeypatch, public_key)
    token = _sign_token(private_key, iss="https://not-the-real-issuer.example.com")
    app = _app(auth=auth)
    client = TestClient(app)

    assert client.get("/agents", headers={"Authorization": f"Bearer {token}"}).status_code == 401


def test_oidc_auth_rejects_an_expired_token(monkeypatch):
    import datetime

    private_key, public_key = _real_rsa_keypair()
    auth = _oidc_auth_with_fake_jwks(monkeypatch, public_key)
    expired = datetime.datetime.now(datetime.timezone.utc) - datetime.timedelta(hours=1)
    token = _sign_token(private_key, exp=expired)
    app = _app(auth=auth)
    client = TestClient(app)

    assert client.get("/agents", headers={"Authorization": f"Bearer {token}"}).status_code == 401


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



def test_call_skill_threads_identity_and_workspace_headers_into_configurable():
    """§15: server.py's /skills/{skill} endpoint parses the two A2A header
    names tool_registry.py's client side sends, and makes them available to
    the invoked tool's own function via configurable — real end to end
    through a TestClient-driven ASGI request, not a direct function call."""
    app = _app()
    client = TestClient(app)

    response = client.post(
        "/agents/identity-echo-agent/skills/echo_identity",
        json={"x": "hi"},
        headers={
            "X-A2A-Identity": '{"subject": "alice", "claims": {}}',
            "X-A2A-Workspace": "ws-1",
        },
    )

    assert response.status_code == 200
    assert response.json() == {
        "result": {"identity": {"subject": "alice", "claims": {}}, "workspace": "ws-1"}
    }


def test_call_skill_with_no_identity_headers_gets_empty_configurable():
    app = _app()
    client = TestClient(app)

    response = client.post("/agents/identity-echo-agent/skills/echo_identity", json={"x": "hi"})

    assert response.status_code == 200
    assert response.json() == {"result": {}}


def test_call_skill_does_not_leak_ambient_langchain_config_when_no_headers_sent():
    """Regression test for a real bug caught live: a call with no identity
    headers must not inherit whatever *ambient* LangChain config happens to
    be active in the current context (LangChain's own contextvar-based
    propagation, `var_child_runnable_config`) — confirmed by hand that
    `.ainvoke(body, config=None)` does exactly that, while an explicit
    `{"configurable": {}}` doesn't. Reproduces the actual leakage shape: an
    ambient config set on the same context this request runs in (the same
    thing that happens for real when one agent's tool execution calls this
    endpoint from within its own already-running graph)."""
    from langchain_core.runnables.config import var_child_runnable_config

    app = _app()
    client = TestClient(app)

    token = var_child_runnable_config.set(
        {"configurable": {"identity": {"subject": "should-not-leak"}, "workspace": "should-not-leak"}}
    )
    try:
        response = client.post("/agents/identity-echo-agent/skills/echo_identity", json={"x": "hi"})
    finally:
        var_child_runnable_config.reset(token)

    assert response.json() == {"result": {}}


def test_build_app_raises_when_an_authorization_gated_tool_is_exposed_via_a2a_skills(tmp_path):
    """§15: a2a_skills bypasses the graph's authorize node entirely, so
    exposing an authorization:-gated tool this way would silently skip the
    only enforcement point that config declared — build_app() must catch
    this at startup, not let it be a live, silent gap."""
    agent_dir = tmp_path / "agents" / "gated-a2a-agent"
    agent_dir.mkdir(parents=True)
    (agent_dir / "config.yaml").write_text(
        """
name: gated-a2a-agent
model:
  provider: anthropic
  model: claude-sonnet-4-6
authorizer: tests.fixtures.fake_authorizer:ALWAYS_ALLOW
tools:
  - name: read_thing
    authorization:
      resource_type: thing
      action: viewer
      resource_id_from: thing_id
a2a_skills:
  - read_thing
"""
    )
    (agent_dir / "tools.py").write_text(
        "from langchain_core.tools import tool\n"
        "\n"
        "@tool\n"
        "def read_thing(thing_id: str) -> str:\n"
        '    """Read a thing."""\n'
        "    return f\"contents of {thing_id}\"\n"
        "\n"
        "TOOLS = [read_thing]\n"
    )

    with pytest.raises(ValueError, match="bypasses the graph's authorize node"):
        build_app(
            tmp_path / "agents",
            skills_dir=tmp_path / "agents" / "skills",
            checkpointer=InMemorySaver(),
            memory_store=InMemoryStore(),
        )


def test_chat_request_threads_identity_and_workspace_into_the_authorize_node(monkeypatch):
    """§15/§8 (v0.7): identity is now extracted from the OIDC JWT by
    OidcAuth.decode() and propagated into configurable for the authorize
    node and downstream memory tools. The route handler passes it via
    _invoke_config (configurable.user_id + configurable.identity).
    A real authorization-gated tool, reached through a real compiled
    graph's authorize node via a real HTTP /chat request, sees the
    exact identity the JWT carried."""
    from tests.fixtures import fake_authorizer

    fake_authorizer.CALLS.clear()
    tool_call_msg = AIMessage(
        content="", tool_calls=[{"name": "read_thing", "args": {"thing_id": "t-1"}, "id": "1"}]
    )
    final_msg = AIMessage(content="here it is")

    class FakeToolCallingChatModel(GenericFakeChatModel):
        def bind_tools(self, tools, *, tool_choice=None, **kwargs):
            return self

    private_key, public_key = _real_rsa_keypair()
    model = FakeToolCallingChatModel(messages=iter([tool_call_msg, final_msg]))
    auth = _oidc_auth_with_fake_jwks(monkeypatch, public_key)
    app = _app(models={"authz-chat-agent": model}, auth=auth)
    client = TestClient(app)

    token = jwt.encode({"sub": "alice", "aud": AUDIENCE, "iss": ISSUER}, private_key, algorithm="RS256", headers={"kid": _KID})
    response = client.post(
        "/agents/authz-chat-agent/chat",
        json={"prompt": "read t-1", "workspace": "ws-1"},
        headers={"Authorization": f"Bearer {token}"},
    )

    assert response.status_code == 200
    assert response.json()["response"] == "here it is"
    assert fake_authorizer.CALLS == [("alice", "ws-1", "thing", "t-1", "viewer")]


def test_chat_request_without_identity_raises_when_a_gated_tool_is_called():
    """The real authorize node's own raise (§15) surfaces through the HTTP
    path too — a request that omits identity/workspace entirely while a
    gated tool gets called is a real error, not a silent pass-through.
    `raise_server_exceptions=False`: confirmed by hand, TestClient's
    default re-raises an unhandled server-side exception into the test
    process itself (a debugging affordance) rather than returning the real
    HTTP 500 an actual client would see — this test wants the latter."""

    tool_call_msg = AIMessage(
        content="", tool_calls=[{"name": "read_thing", "args": {"thing_id": "t-1"}, "id": "1"}]
    )

    class FakeToolCallingChatModel(GenericFakeChatModel):
        def bind_tools(self, tools, *, tool_choice=None, **kwargs):
            return self

    model = FakeToolCallingChatModel(messages=iter([tool_call_msg]))
    # Use ApiKeyAuth so no user identity is produced
    app = _app(auth=ApiKeyAuth("secret"), models={"authz-chat-agent": model})
    client = TestClient(app, raise_server_exceptions=False)

    response = client.post(
        "/agents/authz-chat-agent/chat",
        json={"prompt": "read t-1"},
        headers={"Authorization": "Bearer secret"},
    )

    assert response.status_code == 500


def test_stream_request_threads_identity_and_workspace_into_the_authorize_node(monkeypatch):
    from tests.fixtures import fake_authorizer

    fake_authorizer.CALLS.clear()
    tool_call_msg = AIMessage(
        content="", tool_calls=[{"name": "read_thing", "args": {"thing_id": "t-1"}, "id": "1"}]
    )
    final_msg = AIMessage(content="here it is")

    class FakeToolCallingChatModel(GenericFakeChatModel):
        def bind_tools(self, tools, *, tool_choice=None, **kwargs):
            return self

    private_key, public_key = _real_rsa_keypair()
    model = FakeToolCallingChatModel(messages=iter([tool_call_msg, final_msg]))
    auth = _oidc_auth_with_fake_jwks(monkeypatch, public_key)
    app = _app(models={"authz-chat-agent": model}, auth=auth)
    client = TestClient(app)

    token = jwt.encode({"sub": "alice", "aud": AUDIENCE, "iss": ISSUER}, private_key, algorithm="RS256", headers={"kid": _KID})
    with client.stream(
        "POST",
        "/agents/authz-chat-agent/stream",
        json={"prompt": "read t-1", "mode": "steps", "workspace": "ws-1"},
        headers={"Authorization": f"Bearer {token}"},
    ) as response:
        for _ in response.iter_lines():
            pass

    assert fake_authorizer.CALLS == [("alice", "ws-1", "thing", "t-1", "viewer")]


def test_stream_request_requires_prompt_or_resume_not_both():
    from framework.server import StreamRequest

    with pytest.raises(ValueError, match="exactly one"):
        StreamRequest(prompt="hello", resume={"foo": "bar"})


def test_stream_request_resume_requires_thread_id():
    from framework.server import StreamRequest

    with pytest.raises(ValueError, match="resume requires thread_id"):
        StreamRequest(prompt=None, resume={"foo": "bar"})


def test_api_key_auth_decode_with_user_id():
    auth = ApiKeyAuth("my-secret-token")
    auth.verify("Bearer my-secret-token")

    # Without X-User-Id header → no identity
    identity = auth.decode("Bearer my-secret-token", identity_header=None)
    assert identity is None

    # With X-User-Id header → returns Identity with that subject
    identity = auth.decode("Bearer my-secret-token", identity_header="user-123")
    assert identity is not None
    assert identity.subject == "user-123"

    # Invalid token → None even with user_id header
    identity = auth.decode("Bearer wrong-token", identity_header="user-123")
    assert identity is None
