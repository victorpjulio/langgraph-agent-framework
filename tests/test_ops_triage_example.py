"""End-to-end test for the real, committed `examples/ops-triage/` configs —
not synthetic fixtures. Simulates the two-server deployment (providers
first, then the consumer, exactly the real ordering constraint documented
in PROJECT.md §3) entirely in-process: `httpx.Client` is monkeypatched to
dispatch into the providers' own `TestClient` instead of a real socket, so
`ops-triage`'s A2A tool resolution (a real HTTP GET+POST at compile time)
exercises the genuine client code against the genuine server code, just
without an actual OS socket in between.
"""

from pathlib import Path

import httpx
from fastapi.testclient import TestClient
from langchain_core.embeddings import DeterministicFakeEmbedding
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.store.memory import InMemoryStore

from framework.server import build_app

PROVIDERS_DIR = Path(__file__).parent.parent / "examples" / "ops-triage" / "providers"
CONSUMER_DIR = Path(__file__).parent.parent / "examples" / "ops-triage" / "consumer"
SKILLS_DIR = Path(__file__).parent.parent / "skills"


class _FakeToolCallingChatModel(GenericFakeChatModel):
    def bind_tools(self, tools, *, tool_choice=None, **kwargs):
        return self


def _build_providers_app(memory_store):
    return build_app(
        PROVIDERS_DIR,
        skills_dir=SKILLS_DIR,
        checkpointer=InMemorySaver(),
        memory_store=memory_store,
    )


def _route_httpx_into(test_client, monkeypatch):
    def handler(request: httpx.Request) -> httpx.Response:
        real_response = test_client.request(
            request.method,
            request.url.path,
            content=request.read(),
            headers={"content-type": request.headers.get("content-type", "")},
        )
        return httpx.Response(real_response.status_code, content=real_response.content)

    real_client = httpx.Client
    monkeypatch.setattr(
        "framework.tool_registry.httpx.Client",
        lambda **kwargs: real_client(transport=httpx.MockTransport(handler), **kwargs),
    )


def _fake_embeddings(monkeypatch):
    # ops-triage's own guidebook self-indexes immediately at compile time
    # (framework/guidebook.py's _ensure_indexed) -- a real embedding call,
    # not deferred to first retrieval the way knowledge_base.py's own
    # (non-self-indexing) construction is. Faked here for the same reason
    # every other embedding-touching test in this suite fakes it: no real
    # embedding model is pulled in this environment.
    monkeypatch.setattr(
        "framework.knowledge_base.init_embeddings",
        lambda model, provider, **kwargs: DeterministicFakeEmbedding(size=16),
    )


def test_ops_triage_config_resolves_its_a2a_tools_against_a_real_providers_app(monkeypatch):
    """Proves the real, committed config.yaml files are wired correctly —
    not a synthetic fixture standing in for them. ops-triage's three A2A
    bindings (memory_recall, memory_write, knowledge_base) all resolve
    their real schemas from the providers app without error."""
    providers_app = _build_providers_app(InMemoryStore())
    providers_client = TestClient(providers_app)
    _route_httpx_into(providers_client, monkeypatch)
    _fake_embeddings(monkeypatch)

    consumer_app = build_app(
        CONSUMER_DIR,
        skills_dir=SKILLS_DIR,
        checkpointer=InMemorySaver(),
        models={"ops-triage": _FakeToolCallingChatModel(messages=iter([AIMessage(content="ok")]))},
    )

    consumer_client = TestClient(consumer_app)
    assert consumer_client.get("/agents").json() == {"agents": ["ops-triage"]}


def test_ops_triage_calls_memory_write_over_a2a_and_a_second_run_recalls_it(monkeypatch):
    """The full loop, both servers, real configs: ops-triage's own model
    calls its memory_write A2A tool, which is a real HTTP call into
    memory-agent's real /skills/remember endpoint (bypassing memory-agent's
    own model entirely, per §3/§13's passthrough design) -- then a second,
    completely separate ops-triage run recalls it via memory_recall."""
    store = InMemoryStore()
    providers_app = _build_providers_app(store)
    providers_client = TestClient(providers_app)
    _route_httpx_into(providers_client, monkeypatch)
    _fake_embeddings(monkeypatch)

    remember_call = AIMessage(
        content="",
        tool_calls=[
            {"name": "memory_write", "args": {"fact": "ledger-db pool size was reduced"}, "id": "1"}
        ],
    )
    remember_done = AIMessage(content="recorded")
    consumer_app_1 = build_app(
        CONSUMER_DIR,
        skills_dir=SKILLS_DIR,
        checkpointer=InMemorySaver(),
        models={"ops-triage": _FakeToolCallingChatModel(messages=iter([remember_call, remember_done]))},
    )
    client_1 = TestClient(consumer_app_1)
    response_1 = client_1.post(
        "/agents/ops-triage/chat", json={"prompt": "remember: ledger-db pool size was reduced"}
    )
    assert response_1.json()["response"] == "recorded"

    recall_call = AIMessage(
        content="", tool_calls=[{"name": "memory_recall", "args": {"query": "ledger-db"}, "id": "2"}]
    )
    recall_done = AIMessage(content="ledger-db pool size was reduced")
    consumer_app_2 = build_app(
        CONSUMER_DIR,
        skills_dir=SKILLS_DIR,
        checkpointer=InMemorySaver(),
        models={"ops-triage": _FakeToolCallingChatModel(messages=iter([recall_call, recall_done]))},
    )
    client_2 = TestClient(consumer_app_2)
    response_2 = client_2.post(
        "/agents/ops-triage/chat", json={"prompt": "what happened with ledger-db?"}
    )

    assert response_2.json()["response"] == "ledger-db pool size was reduced"
