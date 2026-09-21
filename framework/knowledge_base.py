"""Retriever tools for `knowledge_bases:` (§13) — RAG over a config-selectable
`VectorStore`, exposed as a plain tool any `graph: single` node can call.

v0.4 backend: `in_memory` (`langchain_core.vectorstores.InMemoryVectorStore`) —
already a `langchain-core` dependency, so this needs no new package. Real
persistence across process runs comes from its own `.dump()`/`.load()` to a
JSON file at `persist_path`, not from an external server. `backend` is
config-selectable precisely so pgvector/Chroma/Milvus/FAISS (all named in
§13) can be added later without changing how a node consumes the tool or
how `ingest_texts`/`build_retriever_tool` are called.
"""

from __future__ import annotations

from pathlib import Path

from langchain.embeddings import init_embeddings
from langchain_core.tools import StructuredTool
from langchain_core.vectorstores import InMemoryVectorStore, VectorStore

from framework.config_schema import KnowledgeBaseConfig

_BUILT_BACKENDS = {"in_memory"}


def _resolve_embedding(config: KnowledgeBaseConfig):
    return init_embeddings(
        config.embedding.model, provider=config.embedding.provider, **config.embedding.kwargs
    )


def build_vector_store(config: KnowledgeBaseConfig) -> VectorStore:
    """Loads the on-disk store at `persist_path` if one exists there already,
    otherwise starts empty. Raises `NotImplementedError` naming the milestone
    for any backend §13 names but this module doesn't build yet — the same
    loud-not-silent convention as `graph: pipeline` and `type: a2a`."""
    if config.backend not in _BUILT_BACKENDS:
        raise NotImplementedError(
            f"knowledge_base backend={config.backend!r} is not wired up yet — "
            f"only {sorted(_BUILT_BACKENDS)} is (v0.4); PROJECT.md §13 names "
            "pgvector/Chroma/Milvus/FAISS as later config-selectable options"
        )
    embedding = _resolve_embedding(config)
    if config.persist_path and Path(config.persist_path).exists():
        return InMemoryVectorStore.load(config.persist_path, embedding)
    return InMemoryVectorStore(embedding)


def ingest_texts(
    config: KnowledgeBaseConfig, texts: list[str], metadatas: list[dict] | None = None
) -> VectorStore:
    """The write side of the same store `build_retriever_tool` reads. Loads
    any existing `persist_path` first (so repeated ingestion is additive, not
    destructive), adds `texts`, and dumps back to `persist_path` when one is
    configured. Returns the store so a caller (tests, a future CLI ingest
    command) can use it immediately without a redundant reload."""
    store = build_vector_store(config)
    store.add_texts(texts, metadatas=metadatas)
    if config.persist_path:
        store.dump(config.persist_path)
    return store


def build_retriever_tool(
    config: KnowledgeBaseConfig, store: VectorStore | None = None
) -> StructuredTool:
    """`store=` is a test seam (same shape as `compile_agent_graph`'s `model=`
    override) — pass an already-populated store to avoid a redundant
    load-from-disk when a test just ingested into one directly."""
    store = store if store is not None else build_vector_store(config)
    retriever = store.as_retriever(search_kwargs={"k": config.top_k})

    def _retrieve(query: str) -> list[dict]:
        # `type: "text"` matters, not just style — it's one of LangGraph
        # ToolNode's recognized content-block types (`msg_content_output`,
        # confirmed by hand), so the list survives into `ToolMessage.content`
        # as-is. Without it, ToolNode JSON-stringifies the whole list instead.
        return [
            {"type": "text", "text": doc.page_content, "metadata": doc.metadata}
            for doc in retriever.invoke(query)
        ]

    return StructuredTool.from_function(
        func=_retrieve,
        name=config.name,
        description=f"Retrieve passages relevant to a query from the {config.name} knowledge base.",
    )


def build_knowledge_base_tools(configs: list[KnowledgeBaseConfig]) -> list[StructuredTool]:
    return [build_retriever_tool(c) for c in configs]
