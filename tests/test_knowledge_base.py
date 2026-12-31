from pathlib import Path

import pytest
from langchain_core.embeddings import DeterministicFakeEmbedding
from langchain_core.vectorstores import InMemoryVectorStore

from framework.config_schema import EmbeddingConfig, KnowledgeBaseConfig
from framework.knowledge_base import (
    _normalize_pgvector_connection_string,
    build_retriever_tool,
    build_vector_store,
    ingest_texts,
)

# DeterministicFakeEmbedding hashes each unique string to the same vector every
# time (confirmed by hand: embed_query(x) == embed_documents([x])[0]) — a query
# identical to a corpus entry gets cosine similarity 1.0 with itself, which is
# enough to assert real top-1 retrieval behaviour without a real embedding
# provider call.
_PLACEHOLDER_EMBEDDING = EmbeddingConfig(provider="ollama", model="unused-in-these-tests")


def _config(**overrides) -> KnowledgeBaseConfig:
    defaults = dict(name="test_kb", backend="in_memory", embedding=_PLACEHOLDER_EMBEDDING)
    return KnowledgeBaseConfig(**{**defaults, **overrides})


def test_unbuilt_backend_raises_at_load_time():
    """Config validation rejects unbuilt backends at config-load time
    (ValueError from Pydantic), not NotImplementedError at build time.
    This is the "misconfigured must not silently degrade" posture — users
    get a clear error message when they type an unsupported backend."""
    with pytest.raises(ValueError, match="chroma.*is not wired up yet"):
        _config(backend="chroma")


def test_retriever_tool_returns_relevant_chunk():
    store = InMemoryVectorStore(DeterministicFakeEmbedding(size=16))
    store.add_texts(
        [
            "cats are small furry mammals",
            "the stock market fell today",
            "dogs are loyal companions",
        ]
    )
    tool = build_retriever_tool(_config(top_k=1), store=store)

    result = tool.invoke({"query": "cats are small furry mammals"})

    assert result[0]["text"] == "cats are small furry mammals"


def test_ingest_texts_persists_to_disk_and_reloads(tmp_path, monkeypatch):
    """Not mocked at the storage layer: a real `InMemoryVectorStore.dump()` and
    `.load()` round trip against a real file on disk — only the embedding
    provider call is faked, the same "fake the model, test real logic around
    it" split this codebase already uses for chat models."""
    monkeypatch.setattr(
        "framework.knowledge_base.init_embeddings",
        lambda model, provider, **kwargs: DeterministicFakeEmbedding(size=16),
    )
    persist_path = str(tmp_path / "kb.json")
    config = _config(persist_path=persist_path)

    ingest_texts(config, ["first fact", "second fact"])
    assert Path(persist_path).exists()

    reloaded = build_vector_store(config)
    results = reloaded.similarity_search("first fact", k=1)
    assert results[0].page_content == "first fact"

    # Ingesting again is additive, not destructive — loads what's on disk
    # first, confirmed by hand this is real reload-then-append, not overwrite.
    ingest_texts(config, ["third fact"])
    reloaded_again = build_vector_store(config)
    assert reloaded_again.similarity_search("second fact", k=1)[0].page_content == "second fact"
    assert reloaded_again.similarity_search("third fact", k=1)[0].page_content == "third fact"


def test_pgvector_requires_connection_string():
    with pytest.raises(ValueError, match="connection_string"):
        _config(backend="pgvector")


def test_normalize_pgvector_connection_string_rewrites_bare_schemes():
    """Real, hand-caught driver mismatch: SQLAlchemy's bare postgresql://
    scheme defaults to psycopg2 (not a dependency here — confirmed by hand,
    `ModuleNotFoundError: No module named 'psycopg2'`); postgresql+psycopg://
    is the real scheme for the psycopg v3 driver this project actually has.
    This keeps connection_string: accepting the exact same postgresql://
    convention --checkpoint-db/--store-db already use, rather than a second,
    SQLAlchemy-specific one."""
    assert (
        _normalize_pgvector_connection_string("postgresql://user@host:5432/db")
        == "postgresql+psycopg://user@host:5432/db"
    )
    assert (
        _normalize_pgvector_connection_string("postgres://user@host:5432/db")
        == "postgresql+psycopg://user@host:5432/db"
    )


def test_normalize_pgvector_connection_string_leaves_an_explicit_driver_alone():
    already_explicit = "postgresql+asyncpg://user@host:5432/db"
    assert _normalize_pgvector_connection_string(already_explicit) == already_explicit


def test_build_vector_store_constructs_pgvector_with_the_normalized_connection(monkeypatch):
    """Real dispatch logic, only PGVector's own constructor swapped — same
    "swap only the outermost real-network call" pattern this repo's
    OIDC/A2A/Postgres-checkpointer tests already use, since PGVector's real
    constructor immediately attempts a real connection (no real Postgres
    server is available in this sandbox — confirmed by hand elsewhere in
    this project)."""
    captured = {}

    class FakePGVector:
        def __init__(self, embeddings, *, connection, collection_name):
            captured["embeddings"] = embeddings
            captured["connection"] = connection
            captured["collection_name"] = collection_name

    monkeypatch.setattr("framework.knowledge_base.PGVector", FakePGVector)
    monkeypatch.setattr(
        "framework.knowledge_base.init_embeddings",
        lambda model, provider, **kwargs: DeterministicFakeEmbedding(size=16),
    )
    config = _config(
        name="pg_kb", backend="pgvector", connection_string="postgresql://user@host:5432/db"
    )

    store = build_vector_store(config)

    assert isinstance(store, FakePGVector)
    assert captured["connection"] == "postgresql+psycopg://user@host:5432/db"
    assert captured["collection_name"] == "pg_kb"


def test_pgvector_reaches_real_connection_code_and_fails_cleanly():
    """No real Postgres server in this sandbox (confirmed by hand elsewhere:
    only libpq's client tools are installed, not the postgres server binary
    itself) — this proves the honest next best thing: resolution reaches
    real connection code and fails at "nothing is listening," with a real
    psycopg.OperationalError, not the confusing ModuleNotFoundError the
    unfixed driver mismatch produced."""
    config = _config(
        backend="pgvector",
        connection_string="postgresql://nonexistent-host-for-this-test:5432/db",
    )

    with pytest.raises(Exception, match="psycopg.OperationalError"):
        build_vector_store(config)
