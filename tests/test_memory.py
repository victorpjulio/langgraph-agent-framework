from langgraph.store.memory import InMemoryStore

from framework.memory import build_memory_tools


def _texts(recall_result: list[dict]) -> set[str]:
    return {item["text"] for item in recall_result}


def test_remember_then_recall_round_trips_a_fact():
    store = InMemoryStore()
    remember, recall = build_memory_tools(store, ("memory", "test-agent"))

    result = remember.invoke({"fact": "user prefers dark mode"})

    assert "user prefers dark mode" in result
    assert _texts(recall.invoke({"query": "dark mode"})) == {"user prefers dark mode"}


def test_recall_returns_every_fact_without_a_semantic_index():
    """Confirmed by hand: BaseStore.search()'s query= is a silent no-op
    without an index= (embeddings) config on the store — it returns every
    item in the namespace, unranked, not a filtered subset. This is the
    honest v0 behavior documented in memory.py, not a bug."""
    store = InMemoryStore()
    remember, recall = build_memory_tools(store, ("memory", "test-agent"))
    remember.invoke({"fact": "likes pizza"})
    remember.invoke({"fact": "lives in Seattle"})

    results = recall.invoke({"query": "completely unrelated query text"})

    assert _texts(results) == {"likes pizza", "lives in Seattle"}


def test_recall_result_shape_is_text_content_blocks():
    """`"type": "text"` matters, not just style — it's what lets a ToolNode
    pass this list through to ToolMessage.content as-is instead of
    JSON-stringifying it (confirmed by hand, same rule CLAUDE.md documents
    for knowledge_base.py's retriever tool)."""
    store = InMemoryStore()
    remember, recall = build_memory_tools(store, ("memory", "test-agent"))
    remember.invoke({"fact": "a fact"})

    results = recall.invoke({"query": ""})

    assert results == [{"type": "text", "text": "a fact"}]


def test_memory_is_namespaced_per_agent_not_shared_globally():
    store = InMemoryStore()
    agent_a_remember, agent_a_recall = build_memory_tools(store, ("memory", "agent-a"))
    agent_b_remember, agent_b_recall = build_memory_tools(store, ("memory", "agent-b"))

    agent_a_remember.invoke({"fact": "agent a's fact"})

    assert _texts(agent_a_recall.invoke({"query": ""})) == {"agent a's fact"}
    assert agent_b_recall.invoke({"query": ""}) == []


def test_memory_crosses_thread_boundaries_within_one_store():
    """The actual design goal (§13): the same Store, shared across two
    separate "conversations" (no checkpointer/thread_id involved at all —
    memory bypasses threads entirely, by design), sees what the other wrote."""
    store = InMemoryStore()
    remember, recall = build_memory_tools(store, ("memory", "test-agent"))

    remember.invoke({"fact": "fact from thread A"})
    # A brand-new build_memory_tools() call simulates a fresh graph compile
    # for a second, unrelated conversation — same store, no shared state
    # threaded through except the Store instance itself.
    _, recall_from_thread_b = build_memory_tools(store, ("memory", "test-agent"))

    assert _texts(recall_from_thread_b.invoke({"query": ""})) == {"fact from thread A"}
