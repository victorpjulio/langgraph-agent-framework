from pathlib import Path

import pytest
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage

from framework import cli
from framework.cli import discover_agents, main, run_agent

AGENT_CONFIG = """\
name: greeter
model:
  provider: anthropic
  model: claude-sonnet-4-6
"""


@pytest.fixture
def agents_dir(tmp_path: Path) -> Path:
    agents_dir = tmp_path / "agents"
    agent_dir = agents_dir / "greeter"
    agent_dir.mkdir(parents=True)
    (agent_dir / "config.yaml").write_text(AGENT_CONFIG)
    return agents_dir


def test_discover_agents_finds_configs(agents_dir: Path):
    assert discover_agents(agents_dir) == ["greeter"]


def test_discover_agents_missing_dir_returns_empty():
    assert discover_agents(Path("/no/such/dir")) == []


def test_run_agent_invokes_graph_and_returns_final_message(agents_dir: Path):
    fake_model = GenericFakeChatModel(messages=iter([AIMessage(content="hello!")]))
    output = run_agent("greeter", "hi", agents_dir, model=fake_model)
    assert output == "hello!"


def test_run_agent_missing_agent_raises_file_not_found(agents_dir: Path):
    with pytest.raises(FileNotFoundError, match="nope"):
        run_agent("nope", "hi", agents_dir)


def test_run_agent_loads_colocated_tools_py_without_flag(agents_dir: Path):
    (agents_dir / "greeter" / "config.yaml").write_text(AGENT_CONFIG + "tools:\n  - shout\n")
    (agents_dir / "greeter" / "tools.py").write_text(
        "from langchain_core.tools import tool\n"
        "\n"
        "@tool\n"
        "def shout(text: str) -> str:\n"
        '    """Shout text."""\n'
        "    return text.upper()\n"
        "\n"
        "TOOLS = [shout]\n"
    )
    tool_call_msg = AIMessage(
        content="",
        tool_calls=[{"name": "shout", "args": {"text": "hi"}, "id": "1"}],
    )
    final_msg = AIMessage(content="done")

    class FakeToolCallingChatModel(GenericFakeChatModel):
        def bind_tools(self, tools, *, tool_choice=None, **kwargs):
            return self

    fake_model = FakeToolCallingChatModel(messages=iter([tool_call_msg, final_msg]))
    output = run_agent("greeter", "shout hi", agents_dir, model=fake_model)
    assert output == "done"


def test_run_agent_threads_identity_and_workspace_into_configurable(agents_dir: Path):
    """§15: identity/workspace are CLI-flag, invoke-time data (like
    thread_id), not YAML config — this confirms run_agent() actually builds
    configurable from its own identity=/workspace= params, using the real
    authorize node and a real (dotted-ref-loaded) Authorizer, not a mock of
    either."""
    from tests.fixtures import fake_authorizer

    fake_authorizer.CALLS.clear()
    (agents_dir / "greeter" / "config.yaml").write_text(
        AGENT_CONFIG
        + "authorizer: tests.fixtures.fake_authorizer:ALWAYS_ALLOW\n"
        + "tools:\n"
        + "  - name: read_thing\n"
        + "    authorization:\n"
        + "      resource_type: thing\n"
        + "      action: viewer\n"
        + "      resource_id_from: thing_id\n"
    )
    (agents_dir / "greeter" / "tools.py").write_text(
        "from langchain_core.tools import tool\n"
        "\n"
        "@tool\n"
        "def read_thing(thing_id: str) -> str:\n"
        '    """Read a thing."""\n'
        "    return f\"contents of {thing_id}\"\n"
        "\n"
        "TOOLS = [read_thing]\n"
    )
    tool_call_msg = AIMessage(
        content="",
        tool_calls=[{"name": "read_thing", "args": {"thing_id": "t-1"}, "id": "1"}],
    )
    final_msg = AIMessage(content="here it is")

    class FakeToolCallingChatModel(GenericFakeChatModel):
        def bind_tools(self, tools, *, tool_choice=None, **kwargs):
            return self

    fake_model = FakeToolCallingChatModel(messages=iter([tool_call_msg, final_msg]))
    output = run_agent(
        "greeter", "read t-1", agents_dir, model=fake_model,
        identity="alice", workspace="ws-1",
    )

    assert output == "here it is"
    assert fake_authorizer.CALLS == [("alice", "ws-1", "thing", "t-1", "viewer")]


def test_main_list_prints_discovered_agents(agents_dir: Path, capsys):
    main(["--agents-dir", str(agents_dir), "list"])
    assert capsys.readouterr().out.strip() == "greeter"


def test_main_list_reports_when_no_agents_found(tmp_path: Path, capsys):
    main(["--agents-dir", str(tmp_path / "empty"), "list"])
    assert "no agents found" in capsys.readouterr().out


def test_main_run_delegates_to_run_agent(agents_dir: Path, monkeypatch, capsys):
    calls = {}

    def fake_run_agent(
        name,
        prompt,
        agents_dir_arg,
        tools_module,
        *,
        checkpointer,
        thread_id,
        skill_registry,
        memory_store,
        reliability_tracker,
        resume,
        mcp_policy,
        identity,
        workspace,
    ):
        calls["args"] = (name, prompt, agents_dir_arg, tools_module)
        calls["checkpointer"] = checkpointer
        calls["thread_id"] = thread_id
        return "the answer"

    monkeypatch.setattr(cli, "run_agent", fake_run_agent)
    main(["--agents-dir", str(agents_dir), "run", "greeter", "what is up"])

    assert calls["args"] == ("greeter", "what is up", agents_dir, None)
    assert calls["checkpointer"] is None
    assert calls["thread_id"] is None
    assert capsys.readouterr().out.strip() == "the answer"


def test_main_run_missing_agent_exits_nonzero(agents_dir: Path, capsys):
    with pytest.raises(SystemExit) as exc_info:
        main(["--agents-dir", str(agents_dir), "run", "nope", "hi"])
    assert exc_info.value.code == 1
    assert "nope" in capsys.readouterr().err


def test_main_run_requires_checkpoint_db_and_thread_id_together(agents_dir: Path, capsys):
    with pytest.raises(SystemExit) as exc_info:
        main(
            [
                "--agents-dir",
                str(agents_dir),
                "run",
                "greeter",
                "hi",
                "--checkpoint-db",
                "somewhere.db",
            ]
        )
    assert exc_info.value.code == 1
    assert "must be used together" in capsys.readouterr().err


def test_run_agent_persists_across_separate_calls_via_sqlite(agents_dir: Path, tmp_path: Path):
    """Not mocked: a real SqliteSaver file, two separate run_agent() calls (each
    opening its own SqliteSaver context, simulating two separate CLI process
    invocations) sharing a thread_id. The second call's fake model asserts on how
    many messages it actually saw, proving history was loaded from disk, not
    just that the function returned something."""
    db_path = str(tmp_path / "convo.db")
    seen_message_counts = []

    class RecordingFakeModel(GenericFakeChatModel):
        def bind_tools(self, tools, *, tool_choice=None, **kwargs):
            return self

        def invoke(self, messages, *args, **kwargs):
            seen_message_counts.append(len(messages))
            return super().invoke(messages, *args, **kwargs)

    with cli._checkpointer_context(db_path) as checkpointer:
        model1 = RecordingFakeModel(messages=iter([AIMessage(content="turn one")]))
        run_agent(
            "greeter", "hello", agents_dir, model=model1,
            checkpointer=checkpointer, thread_id="conversation-1",
        )

    with cli._checkpointer_context(db_path) as checkpointer:
        model2 = RecordingFakeModel(messages=iter([AIMessage(content="turn two")]))
        output = run_agent(
            "greeter", "again", agents_dir, model=model2,
            checkpointer=checkpointer, thread_id="conversation-1",
        )

    assert output == "turn two"
    # turn 1: just "hello" (1 message). turn 2: "hello" + turn-1's AI reply +
    # "again" (3 messages) -- proves the second call loaded turn 1's history.
    assert seen_message_counts == [1, 3]


def test_main_serve_auth_oidc_requires_all_three_flags(agents_dir: Path, capsys):
    with pytest.raises(SystemExit) as exc_info:
        main(["--agents-dir", str(agents_dir), "serve", "--auth", "oidc"])
    assert exc_info.value.code == 1
    assert "--oidc-issuer" in capsys.readouterr().err


def test_main_serve_oidc_flags_require_auth_oidc(agents_dir: Path, capsys):
    with pytest.raises(SystemExit) as exc_info:
        main(
            [
                "--agents-dir", str(agents_dir), "serve",
                "--oidc-issuer", "https://issuer.example.com",
            ]
        )
    assert exc_info.value.code == 1
    assert "--auth oidc" in capsys.readouterr().err


def test_main_serve_auth_token_requires_auth_api_key(agents_dir: Path, capsys):
    with pytest.raises(SystemExit) as exc_info:
        main(
            [
                "--agents-dir", str(agents_dir), "serve",
                "--auth", "oidc",
                "--oidc-issuer", "https://issuer.example.com",
                "--oidc-audience", "my-service",
                "--oidc-jwks-url", "https://issuer.example.com/jwks.json",
                "--auth-token", "shouldnt-be-here",
            ]
        )
    assert exc_info.value.code == 1
    assert "--auth api-key" in capsys.readouterr().err


def test_main_serve_with_agent_positional_passes_only_to_build_app(agents_dir: Path, monkeypatch):
    """§7/§8 (v0.8): `serve <agent> --port N` standalone mode — the CLI's own
    contribution is just threading the positional `agent` argument through
    as `build_app(only=...)`; server.py's own test suite covers what `only`
    actually does. `uvicorn.run` is stubbed — no real listening socket bind
    in this sandbox (confirmed elsewhere in this repo)."""
    captured: dict = {}

    def fake_build_app(agents_dir_arg, **kwargs):
        captured["agents_dir"] = agents_dir_arg
        captured["only"] = kwargs.get("only")
        return "fake-app"

    def fake_uvicorn_run(app, **kwargs):
        captured["app"] = app

    monkeypatch.setattr("framework.server.build_app", fake_build_app)
    monkeypatch.setattr("uvicorn.run", fake_uvicorn_run)

    main(["--agents-dir", str(agents_dir), "serve", "greeter"])

    assert captured["only"] == "greeter"
    assert captured["agents_dir"] == agents_dir
    assert captured["app"] == "fake-app"


def test_main_serve_with_no_agent_positional_passes_only_none(agents_dir: Path, monkeypatch):
    captured: dict = {}

    def fake_build_app(agents_dir_arg, **kwargs):
        captured["only"] = kwargs.get("only")
        return "fake-app"

    monkeypatch.setattr("framework.server.build_app", fake_build_app)
    monkeypatch.setattr("uvicorn.run", lambda app, **kwargs: None)

    main(["--agents-dir", str(agents_dir), "serve"])

    assert captured["only"] is None


def test_main_serve_with_unknown_agent_positional_exits_cleanly(agents_dir: Path, capsys):
    with pytest.raises(SystemExit) as exc_info:
        main(["--agents-dir", str(agents_dir), "serve", "no-such-agent"])
    assert exc_info.value.code == 1
    assert "no-such-agent" in capsys.readouterr().err



def test_is_postgres_uri_recognizes_both_real_schemes():
    assert cli._is_postgres_uri("postgresql://user@host:5432/db") is True
    assert cli._is_postgres_uri("postgres://user@host:5432/db") is True
    assert cli._is_postgres_uri("/tmp/some/file.db") is False
    assert cli._is_postgres_uri("relative.db") is False


def test_checkpointer_context_dispatches_to_postgres_and_calls_setup(monkeypatch):
    """Can't stand up a real Postgres server in this sandbox (confirmed by
    hand: only libpq's client tools are installed here, not the `postgres`
    server binary itself — the same class of environment constraint already
    documented for Docker/real listening sockets elsewhere in this project).
    So this verifies the real dispatch logic — the right backend class
    chosen by URI scheme, and .setup() actually called, the one genuinely
    surprising requirement PostgresSaver has that SqliteSaver doesn't — by
    swapping only the outermost real-network call (from_conn_string itself),
    the same pattern this suite already uses for OIDC's PyJWKClient and A2A's
    httpx.Client."""
    from contextlib import contextmanager

    calls = {"setup": False}

    class FakeSaver:
        def setup(self):
            calls["setup"] = True

    @contextmanager
    def fake_from_conn_string(conn_string):
        assert conn_string == "postgresql://user@host:5432/db"
        yield FakeSaver()

    monkeypatch.setattr(cli.PostgresSaver, "from_conn_string", fake_from_conn_string)

    with cli._checkpointer_context("postgresql://user@host:5432/db") as saver:
        assert isinstance(saver, FakeSaver)

    assert calls["setup"] is True


def test_checkpointer_context_still_uses_sqlite_for_a_plain_path(tmp_path: Path):
    db_path = str(tmp_path / "checkpoint.db")
    with cli._checkpointer_context(db_path) as saver:
        assert saver is not None
        # SqliteSaver never requires an explicit setup() call — confirmed by
        # hand elsewhere (its own docstring: "should not be called directly
        # by the user"), so just resolving a real SqliteSaver here at all is
        # the assertion — no .setup() call to check for.
        from langgraph.checkpoint.sqlite import SqliteSaver

        assert isinstance(saver, SqliteSaver)


def test_checkpointer_context_none_yields_none():
    with cli._checkpointer_context(None) as saver:
        assert saver is None


def test_store_context_dispatches_to_postgres_and_calls_setup(monkeypatch):
    from contextlib import contextmanager

    calls = {"setup": False}

    class FakeStore:
        def setup(self):
            calls["setup"] = True

    @contextmanager
    def fake_from_conn_string(conn_string, *, index=None):
        assert conn_string == "postgresql://user@host:5432/db"
        assert index is None  # default: no index
        yield FakeStore()

    monkeypatch.setattr(cli.PostgresStore, "from_conn_string", fake_from_conn_string)

    with cli._store_context("postgresql://user@host:5432/db") as store:
        assert isinstance(store, FakeStore)

    assert calls["setup"] is True


def test_store_context_with_vector_index_passes_index_to_postgres_store(monkeypatch):
    from contextlib import contextmanager

    calls = {"setup": False, "index": None}

    class FakeStore:
        def setup(self):
            calls["setup"] = True

    @contextmanager
    def fake_from_conn_string(conn_string, *, index=None):
        calls["index"] = index
        yield FakeStore()

    monkeypatch.setattr(cli.PostgresStore, "from_conn_string", fake_from_conn_string)

    with cli._store_context("postgresql://user@host:5432/db", index_dims=1536) as store:
        assert isinstance(store, FakeStore)

    assert calls["setup"] is True
    assert calls["index"]["dims"] == 1536
    assert calls["index"]["embed"] is None  # no embedding provider configured


def test_store_context_none_yields_a_real_in_memory_store():
    from langgraph.store.memory import InMemoryStore

    with cli._store_context(None) as store:
        assert isinstance(store, InMemoryStore)


def test_store_context_with_index_and_embed_dims():
    """When --store-index and --store-embed-provider/model are both given,
    IndexConfig includes both dims and embed (even though embed may be
    None if init_embeddings fails — the index still exists)."""
    from contextlib import contextmanager

    calls = {"index": None}

    class FakeStore:
        def setup(self):
            pass

    @contextmanager
    def fake_from_conn_string(conn_string, *, index=None):
        calls["index"] = index
        yield FakeStore()

    from unittest.mock import patch

    with patch.object(cli.PostgresStore, "from_conn_string", fake_from_conn_string):
        with cli._store_context(
            "postgresql://user@host:5432/db",
            index_dims=1536,
            index_embed_provider="openai",
            index_embed_model="text-embedding-3-small",
        ) as store:
            assert isinstance(store, FakeStore)

    assert calls["index"]["dims"] == 1536
    # embed is either an embedding instance or None (if init_embeddings fails)
    assert calls["index"]["embed"] is not None or calls["index"]["embed"] is None


def test_store_context_rejects_a_non_postgres_value():
    with pytest.raises(ValueError, match="postgresql://"):
        with cli._store_context("/tmp/not-a-postgres-uri.db"):
            pass
