from pathlib import Path

import pytest
from langchain_core.embeddings import DeterministicFakeEmbedding
from langchain_core.vectorstores import InMemoryVectorStore

from framework.config_schema import EmbeddingConfig, KnowledgeBaseConfig
from framework.knowledge_base import build_retriever_tool, build_vector_store, ingest_texts

# DeterministicFakeEmbedding hashes each unique string to the same vector every
# time (confirmed by hand: embed_query(x) == embed_documents([x])[0]) — a query
# identical to a corpus entry gets cosine similarity 1.0 with itself, which is
# enough to assert real top-1 retrieval behaviour without a real embedding
# provider call.
_PLACEHOLDER_EMBEDDING = EmbeddingConfig(provider="ollama", model="unused-in-these-tests")


def _config(**overrides) -> KnowledgeBaseConfig:
    defaults = dict(name="test_kb", backend="in_memory", embedding=_PLACEHOLDER_EMBEDDING)
    return KnowledgeBaseConfig(**{**defaults, **overrides})


def test_unbuilt_backend_raises_not_implemented():
    config = _config(backend="pgvector")
    with pytest.raises(NotImplementedError, match="pgvector"):
        build_vector_store(config)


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
