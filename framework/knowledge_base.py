"""Retriever tools for `knowledge_bases:` (§13) — RAG over a config-selectable
`VectorStore`, exposed as a plain tool any `graph: single` node can call.

Two real backends: `in_memory` (v0.4, `langchain_core.vectorstores.
InMemoryVectorStore` — already a `langchain-core` dependency) and `pgvector`
(v0.8, `langchain_postgres.PGVector` — reuses the same `psycopg`/Postgres
connection story `--checkpoint-db`/`--store-db` (§5/§13) already added in
v0.7). `backend` is config-selectable precisely so Chroma/Milvus/FAISS (still
named in §13, still forward-declared) can be added later without changing
how a node consumes the tool or how `ingest_texts`/`build_retriever_tool` are
called.

⚠️ **`PGVector` self-manages its own setup at construction — the *opposite*
of `PostgresSaver`/`PostgresStore` (§5/§13, v0.7), confirmed by hand, not
assumed from the sibling Postgres integrations.** Its `__post_init__` calls
`create_vector_extension()`/`create_tables_if_not_exists()`/
`create_collection()` automatically every time (idempotent, all three are
real `CREATE ... IF NOT EXISTS`-shaped operations) — there is no separate
`.setup()` to call, unlike the checkpointer/`Store` backends this same
milestone's own predecessor added. Don't assume Postgres-backed things all
behave alike; check each one.

⚠️ **A second, real driver mismatch this pass found and fixed: a plain
`postgresql://...` URI — exactly what `--checkpoint-db`/`--store-db` (§5/§13)
already accept — fails against `PGVector` specifically.** `PGVector` builds
a plain SQLAlchemy engine from `connection` via `create_engine()`, and
SQLAlchemy's bare `postgresql://` scheme defaults to the `psycopg2` DBAPI —
confirmed by hand: `ModuleNotFoundError: No module named 'psycopg2'`, a
package this project never depends on (only `psycopg` v3, via
`psycopg[binary]`, added in v0.7 for the checkpointer/`Store`, which talk to
Postgres directly and never go through SQLAlchemy at all). SQLAlchemy's
psycopg-3 dialect needs an explicit `postgresql+psycopg://` scheme instead
— confirmed by hand this reaches real connection code and fails with a
genuine `psycopg.OperationalError` against an unreachable host, the same
honest failure shape §5/§13 already established. Rather than making every
`connection_string:` author learn this SQLAlchemy-specific detail,
`_normalize_pgvector_connection_string()` rewrites a bare `postgresql://`/
`postgres://` prefix to `postgresql+psycopg://` — so this config field
accepts the exact same convention as `--checkpoint-db`/`--store-db`
everywhere else in this framework, not a second, inconsistent one.
"""

from __future__ import annotations

from pathlib import Path

from langchain.embeddings import init_embeddings
from langchain_core.tools import StructuredTool
from langchain_core.vectorstores import InMemoryVectorStore, VectorStore
from langchain_postgres import PGVector

from framework.config_schema import KnowledgeBaseConfig

_BUILT_BACKENDS = {"in_memory", "pgvector"}


def _resolve_embedding(config: KnowledgeBaseConfig):
    return init_embeddings(
        config.embedding.model, provider=config.embedding.provider, **config.embedding.kwargs
    )


def _normalize_pgvector_connection_string(connection_string: str) -> str:
    """See this module's own docstring for why: SQLAlchemy's bare
    `postgresql://` scheme wants `psycopg2` (not a dependency here);
    `postgresql+psycopg://` is the real scheme for the `psycopg` v3 driver
    this project actually has. Only rewrites the two bare schemes this
    framework's own `--checkpoint-db`/`--store-db` convention produces —
    a connection string that already names a driver (`postgresql+asyncpg://`,
    etc.) is left untouched, on the assumption whoever wrote that meant it."""
    if connection_string.startswith("postgresql://"):
        return "postgresql+psycopg://" + connection_string.removeprefix("postgresql://")
    if connection_string.startswith("postgres://"):
        return "postgresql+psycopg://" + connection_string.removeprefix("postgres://")
    return connection_string


def build_vector_store(config: KnowledgeBaseConfig) -> VectorStore:
    """`in_memory` loads the on-disk store at `persist_path` if one exists
    there already, otherwise starts empty — real persistence is a local
    JSON file. `pgvector` has no such file: the store's persistence *is*
    the Postgres database itself, addressed by `connection_string`
    (validated as required for this backend at config-load time,
    `config_schema.py`), one collection per `config.name` so multiple
    knowledge bases can safely share one database. Backends not in
    `{in_memory, pgvector}` raise `ValueError` at config-load time
    (see `KnowledgeBaseConfig._check_pgvector_has_connection_string`);
    this `NotImplementedError` here is a defensive fallback — the same
    loud-not-silent convention as `graph: pipeline` (also validated at
    load time now) and `type: a2a`."""
    if config.backend not in _BUILT_BACKENDS:
        raise NotImplementedError(
            f"knowledge_base backend={config.backend!r} is not wired up yet — "
            f"only {sorted(_BUILT_BACKENDS)} is (v0.4/v0.8); docs/design.md §13 "
            "names Chroma/Milvus/FAISS as later config-selectable options"
        )
    embedding = _resolve_embedding(config)
    if config.backend == "pgvector":
        connection = _normalize_pgvector_connection_string(config.connection_string)
        return PGVector(embedding, connection=connection, collection_name=config.name)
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
