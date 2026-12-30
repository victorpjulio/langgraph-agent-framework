"""Long-term / cross-thread memory (§13) — the one genuinely new component
beyond what §5's checkpointer and §13's own RAG retriever already cover. A
checkpoint is scoped to one `thread_id`; this needs to survive *across*
threads (user preferences, facts learned in a past session), so it uses
LangGraph's own `Store` interface instead — a separate persistence
mechanism, injected at compile time the same way `checkpointer` and
`skill_registry` already are.

Scoped to explicit tool call only, per §13: a `remember(fact)`/`recall(query)`
pair the model calls deliberately — not automatic summarization or
write-every-turn, which is a consolidation pipeline with its own design
questions this project doesn't solve here.

v0 backend: `InMemoryStore` only — the same "SQLite not Postgres/Redis"
scoping §5's checkpointer already made. Confirmed by hand: unlike
`knowledge_base.py`'s `InMemoryVectorStore`, LangGraph's `InMemoryStore` has
no disk persistence at all (no `dump`/`load` — checked its real method
list). So it only demonstrates real cross-*thread* memory within one
long-running process; it cannot survive across separate CLI invocations the
way `--checkpoint-db` does. `PostgresStore` is the real answer for that,
deliberately out of v0 scope.

v0.13: memory namespace is built at runtime from the tool's context.
If `user_id` is present in the current `RunnableConfig` (set by the route
handler from OidcAuth.decode()), the namespace includes it — each user gets
their own memory bucket on the shared store. If `user_id` is absent
(ApiKeyAuth, NoAuth, or CLI), the default namespace is used for backwards
compatibility with agent-level (shared) memory.

The namespace is resolved via `var_child_runnable_config` contextvar —
LangGraph sets this during tool invocation, so the `config` is accessible
without being a tool parameter (keeping the schema clean for A2A calls)."""

from __future__ import annotations

import uuid

from langchain_core.runnables.config import var_child_runnable_config
from langchain_core.tools import StructuredTool
from langgraph.store.base import BaseStore


def build_memory_tools(store: BaseStore, default_namespace: tuple[str, ...]) -> list[StructuredTool]:
    """`default_namespace` scopes memory per agent (`("memory", config.name)` —
    see `graph_compiler.py`). At runtime, the namespace may be augmented with
    `user_id` from the current `RunnableConfig.configurable` (set by the route
    handler from OidcAuth.decode()) for per-user memory scoping."""

    def _remember(fact: str) -> str:
        ns = _runtime_namespace(default_namespace)
        store.put(ns, str(uuid.uuid4()), {"text": fact})
        return f"Remembered: {fact}"

    def _recall(query: str) -> list[dict]:
        # Confirmed by hand: BaseStore.search()'s query= only does semantic
        # ranking when the store was constructed with an index= (embeddings)
        # config — without one it's a silent no-op that returns everything
        # in the namespace, unranked (verified: query="pizza" against an
        # unindexed store returned every item, not a filtered subset). No
        # index is wired up here — an honest limitation for a small number
        # of personal facts, not a bug being papered over. See CLAUDE.md.
        #
        # `"type": "text"` matters, not just style: it's one of LangGraph
        # ToolNode's recognized content-block types, so this list survives
        # into ToolMessage.content as-is instead of being JSON-stringified
        # (confirmed by hand — same gotcha CLAUDE.md already documents for
        # knowledge_base.py's retriever tool; a plain list[str] here doesn't
        # even get that exemption, since a str isn't a dict at all).
        ns = _runtime_namespace(default_namespace)
        items = store.search(ns, query=query)
        return [{"type": "text", "text": item.value["text"]} for item in items]

    remember_tool = StructuredTool.from_function(
        func=_remember,
        name="remember",
        description="Save a fact to long-term memory, persisted across conversations.",
    )
    recall_tool = StructuredTool.from_function(
        func=_recall,
        name="recall",
        description="Recall facts previously saved to long-term memory.",
    )
    return [remember_tool, recall_tool]


def _runtime_namespace(default: tuple[str, ...]) -> tuple[str, ...]:
    """Build the store namespace at runtime from the current `RunnableConfig`
    context (set by LangGraph during tool invocation).

    If `user_id` is in `configurable` (set by the route handler when the auth
    strategy produced a verified user identity), the namespace includes it for
    per-user memory scoping. Otherwise, falls back to the compile-time
    `default` (agent-level, shared memory)."""
    config = var_child_runnable_config.get() or {}
    configurable = config.get("configurable", {})
    user_id = configurable.get("user_id")
    if user_id:
        return (*default, user_id)
    return default
