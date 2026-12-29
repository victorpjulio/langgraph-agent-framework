"""Tests for framework/agent_card.py (v0.11)."""

from framework.agent_card import (
    _categories_from_scope,
    _shorten,
    compile_agent_card_summary,
    compile_agent_card,
)
from framework.config_schema import AgentConfig, ScopeConfig, WorkerConfig


class TestShorten:
    def test_splits_on_period(self):
        text = "This is the first sentence. And a second one."
        assert _shorten(text, limit=30) == "This is the first sentence."

    def test_truncates_when_no_period(self):
        text = "A very long sentence with no period at all that exceeds the limit"
        result = _shorten(text, limit=30)
        assert len(result) <= 33  # word-boundary chop + ellipsis
        assert result.endswith("...")

    def test_short_text_passes_through(self):
        text = "Short."
        assert _shorten(text) == "Short."

    def test_exactly_limit_characters(self):
        text = "Exactly 150 characters in this sentence which goes on and on and on."
        # Long enough that it should be truncated
        result = _shorten(text, limit=30)
        assert "..." in result


class TestCategoriesFromScope:
    def test_media_keywords(self):
        assert "media-search" in _categories_from_scope("Searches photos and videos")

    def test_document_keywords(self):
        assert "document-search" in _categories_from_scope("Searches leases, PDFs, and tax documents")

    def test_ops_keywords(self):
        assert "ops" in _categories_from_scope("Infrastructure operations and monitoring")

    def test_network_keywords(self):
        assert "network" in _categories_from_scope("DNS resolution and network diagnostics")

    def test_no_match(self):
        assert _categories_from_scope("A question about baking cookies") == []

    def test_multiple_categories(self):
        text = "Searches photos and videos for a household that also does operations monitoring"
        cats = _categories_from_scope(text)
        assert "media-search" in cats
        assert "ops" in cats


class TestCompileSummary:
    def test_explicit_description(self):
        config = AgentConfig(
            name="my-agent",
            graph="single",
            model={"provider": "ollama", "model": "qwen3.8"},
            description="A one-line description",
            categories=["test", "category"],
        )
        summary = compile_agent_card_summary(config)
        assert summary["name"] == "my-agent"
        assert summary["description"] == "A one-line description"
        assert summary["categories"] == ["test", "category"]

    def test_fallback_description_from_scope(self):
        config = AgentConfig(
            name="no-desc-agent",
            graph="supervisor",
            model={"provider": "ollama", "model": "qwen3.8"},
            workers=[{"name": "dummy", "config": "/dev/null"}],
            scope=ScopeConfig(
                covers="Agent that does X, Y, and Z. Additional detail that is long.",
                reply="No.",
            ),
        )
        summary = compile_agent_card_summary(config)
        assert summary["description"] == "Agent that does X, Y, and Z."

    def test_no_scope_fallback_to_name(self):
        config = AgentConfig(
            name="bare-agent",
            graph="single",
            model={"provider": "ollama", "model": "qwen3.8"},
        )
        summary = compile_agent_card_summary(config)
        assert summary["name"] == "bare-agent"
        assert summary["description"] == "bare-agent"
        assert summary["categories"] == []

    def test_auto_categories_from_scope(self):
        config = AgentConfig(
            name="media-agent",
            graph="supervisor",
            model={"provider": "ollama", "model": "qwen3.8"},
            workers=[{"name": "dummy", "config": "/dev/null"}],
            scope=ScopeConfig(
                covers="Searches photos and videos",
                reply="No.",
            ),
        )
        summary = compile_agent_card_summary(config)
        assert "media-search" in summary["categories"]


class TestCompileFullCard:
    def test_supervisor_card_includes_workers(self):
        from langchain_core.tools import tool

        @tool
        def dummy_tool() -> str:
            """A dummy tool."""
            return "ok"

        config = AgentConfig(
            name="supervisor-test",
            graph="supervisor",
            model={"provider": "ollama", "model": "qwen3.8"},
            default_depth="fast",
            max_hops=3,
            workers=[
                WorkerConfig(name="worker1", config="/dev/null", description="Worker 1 desc"),
            ],
        )
        card = compile_agent_card(config, [dummy_tool])
        assert card["name"] == "supervisor-test"
        assert card["graph"] == "supervisor"
        assert card["default_depth"] == "fast"
        assert card["max_hops"] == 3
        assert len(card["workers"]) == 1
        assert card["workers"][0]["name"] == "worker1"
        assert card["workers"][0]["description"] == "Worker 1 desc"
        assert len(card["skills"]) == 1
        assert card["skills"][0]["name"] == "dummy_tool"
        assert card["skills"][0]["description"] == "A dummy tool."

    def test_single_graph_card_no_workers(self):
        from langchain_core.tools import tool

        @tool
        def simple_tool() -> str:
            """Simple tool desc."""
            return "ok"

        config = AgentConfig(
            name="single-test",
            graph="single",
            model={"provider": "ollama", "model": "qwen3.8"},
        )
        card = compile_agent_card(config, [simple_tool])
        assert card["name"] == "single-test"
        assert card["graph"] == "single"
        assert "workers" not in card  # single-graph agents have no workers in card
