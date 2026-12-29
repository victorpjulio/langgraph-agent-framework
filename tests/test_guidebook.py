from pathlib import Path

import pytest
from langchain_core.embeddings import DeterministicFakeEmbedding

from framework.config_schema import EmbeddingConfig, GuidebookConfig, KnowledgeBaseConfig
from framework.guidebook import build_guidebook_tools, guidebook_fallback_name, split_sections

_SAMPLE = """\
# Widgets guidebook

### Case: widget won't spin
Check the motor bearing for debris.

### Case: widget spins but makes noise
Tighten the mounting bracket.
"""


def _config(tmp_path, path_content: str, **retriever_overrides) -> GuidebookConfig:
    guidebook_path = tmp_path / "guidebook.md"
    guidebook_path.write_text(path_content)
    defaults = dict(
        name="widgets_guidebook",
        backend="in_memory",
        embedding=EmbeddingConfig(provider="ollama", model="unused"),
        persist_path=str(tmp_path / "kb.json"),
    )
    return GuidebookConfig(
        path=str(guidebook_path),
        retriever=KnowledgeBaseConfig(**{**defaults, **retriever_overrides}),
    )


def test_split_sections_splits_on_headers_and_drops_leading_prose():
    sections = split_sections(_SAMPLE)

    assert len(sections) == 2
    assert sections[0].startswith("### Case: widget won't spin")
    assert "motor bearing" in sections[0]
    assert sections[1].startswith("### Case: widget spins but makes noise")
    assert "mounting bracket" in sections[1]


def test_split_sections_returns_empty_for_no_headers():
    assert split_sections("just some prose, no headers at all") == []


def test_build_guidebook_tools_returns_reader_and_retriever(tmp_path, monkeypatch):
    """Not mocked at the storage layer — real file read, real section split,
    real `InMemoryVectorStore` indexing and disk persistence. Only the
    embedding provider call is faked, same split as test_knowledge_base.py."""
    monkeypatch.setattr(
        "framework.knowledge_base.init_embeddings",
        lambda model, provider, **kwargs: DeterministicFakeEmbedding(size=16),
    )
    config = _config(tmp_path, _SAMPLE)

    tools = build_guidebook_tools([config])

    assert [t.name for t in tools] == ["read_widgets_guidebook", "widgets_guidebook"]

    reader_output = tools[0].invoke({})
    assert "### Case: widget won't spin" in reader_output
    assert "90% confident" in reader_output
    assert "widgets_guidebook" in reader_output  # names the fallback tool

    fallback_result = tools[1].invoke({"query": "widget spins but makes noise"})
    assert "mounting bracket" in fallback_result[0]["text"]


def test_ensure_indexed_is_idempotent_across_recompiles(tmp_path, monkeypatch):
    """Confirmed by hand: indexing runs once per persist_path, not once per
    graph compile — a second `build_guidebook_tools` call against the same
    persist_path reuses what's already on disk instead of re-splitting and
    re-adding the same sections again (which would double every result)."""
    monkeypatch.setattr(
        "framework.knowledge_base.init_embeddings",
        lambda model, provider, **kwargs: DeterministicFakeEmbedding(size=16),
    )
    config = _config(tmp_path, _SAMPLE)

    build_guidebook_tools([config])
    assert Path(config.retriever.persist_path).exists()
    tools_second_compile = build_guidebook_tools([config])

    result = tools_second_compile[1].invoke({"query": "widget won't spin"})
    matches = [r for r in result if "motor bearing" in r["text"]]
    assert len(matches) == 1  # not duplicated by re-indexing


def test_guidebook_config_requires_exactly_one_retriever_shape(tmp_path):
    guidebook_path = tmp_path / "guidebook.md"
    guidebook_path.write_text(_SAMPLE)

    with pytest.raises(ValueError, match="got neither"):
        GuidebookConfig(path=str(guidebook_path))

    with pytest.raises(ValueError, match="got both"):
        GuidebookConfig(
            path=str(guidebook_path),
            retriever=KnowledgeBaseConfig(
                name="x", backend="in_memory", embedding=EmbeddingConfig(provider="ollama", model="unused")
            ),
            remote_retriever="knowledge_base",
        )


def test_guidebook_fallback_name_reads_whichever_shape_is_set(tmp_path):
    guidebook_path = tmp_path / "guidebook.md"
    guidebook_path.write_text(_SAMPLE)

    remote_config = GuidebookConfig(path=str(guidebook_path), remote_retriever="knowledge_base")
    assert guidebook_fallback_name(remote_config) == "knowledge_base"

    local_config = _config(tmp_path, _SAMPLE)
    assert guidebook_fallback_name(local_config) == "widgets_guidebook"


def test_build_guidebook_tools_with_remote_retriever_builds_only_the_reader(tmp_path):
    """§10 (v0.7): closes the real, documented ops-triage gap — a
    remote_retriever guidebook builds no local retriever tool at all (the
    tool it falls back to already exists elsewhere, resolved from
    config.tools), and never touches the vector-store/indexing machinery —
    confirmed by never faking init_embeddings here at all; if this path
    tried to index anything, the real (unfaked) embedding call would raise
    or hang, not silently pass."""
    guidebook_path = tmp_path / "guidebook.md"
    guidebook_path.write_text(_SAMPLE)
    config = GuidebookConfig(path=str(guidebook_path), remote_retriever="knowledge_base")

    tools = build_guidebook_tools([config])

    assert [t.name for t in tools] == ["read_knowledge_base"]
    reader_output = tools[0].invoke({})
    assert "### Case: widget won't spin" in reader_output
    assert "knowledge_base" in reader_output  # names the remote fallback tool by name
