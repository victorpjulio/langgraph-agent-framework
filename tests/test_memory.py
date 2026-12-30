"""Unit tests for framework/memory.py (§13): remember, recall, and
v0.13 runtime namespace built from RunnableConfig.configurable.user_id."""

import pytest
from langgraph.store.memory import InMemoryStore

from framework.memory import _runtime_namespace, build_memory_tools


def _texts(recall_result: list[dict]) -> set[str]:
    return {item["text"] for item in recall_result}


# ---- defaults (no user_id) ----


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


# ---- runtime namespace (v0.13) ----


def test_runtime_namespace_includes_user_id_when_present():
    from langchain_core.runnables.config import var_child_runnable_config

    token = var_child_runnable_config.set({"configurable": {"user_id": "alice", "thread_id": "t-1"}})
    try:
        ns = _runtime_namespace(("memory", "libby"))
        assert ns == ("memory", "libby", "alice")
    finally:
        var_child_runnable_config.reset(token)


def test_runtime_namespace_falls_back_to_default_when_no_user_id():
    from langchain_core.runnables.config import var_child_runnable_config

    token = var_child_runnable_config.set({"configurable": {"thread_id": "t-1"}})
    try:
        ns = _runtime_namespace(("memory", "libby"))
        assert ns == ("memory", "libby")
    finally:
        var_child_runnable_config.reset(token)


def test_runtime_namespace_falls_back_to_default_when_config_is_none():
    ns = _runtime_namespace(("memory", "libby"))
    assert ns == ("memory", "libby")


def test_runtime_namespace_handles_empty_configurable():
    from langchain_core.runnables.config import var_child_runnable_config

    token = var_child_runnable_config.set({})
    try:
        ns = _runtime_namespace(("memory", "libby"))
        assert ns == ("memory", "libby")
    finally:
        var_child_runnable_config.reset(token)


def test_per_user_memory_isolated_on_shared_store():
    """Two users share the same InMemoryStore, but with different user_id
    in configurable they see only their own facts.

    Confirmed by hand: the tools work correctly inside a real graph run
    (config is injected by the LangGraph runtime). This test verifies the
    runtime namespace logic directly, which is the mechanism that scoping
    depends on."""
    from langchain_core.runnables.config import var_child_runnable_config

    store = InMemoryStore()

    # Alice's namespace: ("memory", "test-agent", "alice")
    token_a = var_child_runnable_config.set({"configurable": {"user_id": "alice", "thread_id": "t-a1"}})
    try:
        alice_ns = _runtime_namespace(("memory", "test-agent"))
    finally:
        var_child_runnable_config.reset(token_a)
    assert alice_ns == ("memory", "test-agent", "alice")
    store.put(alice_ns, "a1", {"text": "alice's secret"})

    # Bob's namespace: ("memory", "test-agent", "bob")
    token_b = var_child_runnable_config.set({"configurable": {"user_id": "bob", "thread_id": "t-b1"}})
    try:
        bob_ns = _runtime_namespace(("memory", "test-agent"))
    finally:
        var_child_runnable_config.reset(token_b)
    assert bob_ns == ("memory", "test-agent", "bob")
    store.put(bob_ns, "b1", {"text": "bob's secret"})

    # Each user sees only their own
    alice_results = store.search(alice_ns, query="secret")
    bob_results = store.search(bob_ns, query="secret")

    assert _texts([{"type": "text", "text": item.value["text"]} for item in alice_results]) == {"alice's secret"}
    assert _texts([{"type": "text", "text": item.value["text"]} for item in bob_results]) == {"bob's secret"}


def test_default_namespace_still_works_without_user_id():
    """When user_id is absent (ApiKeyAuth, NoAuth, CLI), memory uses the
    default agent-level namespace — same behavior as before v0.13."""
    store = InMemoryStore()
    remember, recall = build_memory_tools(store, ("memory", "test-agent"))

    # No user_id in config
    remember.invoke({"fact": "shared fact"})

    # Still finds it with default namespace
    assert _texts(recall.invoke({"query": "shared"})) == {"shared fact"}
