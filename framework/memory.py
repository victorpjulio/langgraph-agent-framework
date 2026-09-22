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
**no disk persistence at all** (no `dump`/`load` — checked its real method
list). So it only demonstrates real cross-*thread* memory within one
long-running process; it cannot survive across separate CLI invocations the
way `--checkpoint-db` does. `PostgresStore` is the real answer for that,
deliberately out of v0 scope.
"""

from __future__ import annotations

import uuid

from langchain_core.tools import StructuredTool
from langgraph.store.base import BaseStore


def build_memory_tools(store: BaseStore, namespace: tuple[str, ...]) -> list[StructuredTool]:
    """`namespace` scopes memory per agent (`("memory", config.name)` — see
    `graph_compiler.py`), not per user: this framework has no identity
    concept yet (§15 is design-only), so "cross-thread" here means "across
    every thread this agent ever runs," not "across every thread for one
    particular user." Revisit once §15 exists."""

    def _remember(fact: str) -> str:
        store.put(namespace, str(uuid.uuid4()), {"text": fact})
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
        items = store.search(namespace, query=query)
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
