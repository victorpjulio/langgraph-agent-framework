"""Guidebook mechanism (§10) — a flat Markdown file with `### <marker>:`-headed
sections (the runbook pattern, generalized), read directly by the model with
instructions to trust its own section match above `confidence_threshold`,
falling through to a retriever tool over that same file's sections otherwise.

The fallback is one of two shapes (`GuidebookConfig`, `config_schema.py`):
`retriever:` (local — reuses §13's exact `VectorStore` plumbing, confirmed in
docs/design.md §10: "that retriever fallback is a special case of the general
`knowledge_bases:` tool") or `remote_retriever:` (v0.7 — the name of an
already-resolved tool from this same agent's own `tools:`, typically a
`type: a2a` binding pointing at another agent's `knowledge_base` skill). The
remote case builds no new tool at all — the reader's own fallback text just
names whichever tool `resolve_agent_tools()` already resolved.

Interim shape, not the final one: §10's design exposes the reader through a
*lazy* skill (`local_guidebook`, loaded on demand once `SkillRegistry`/
`load_skill` exist — still open in v0.4). Until then this is a plain,
always-on tool pair (reader + fallback retriever), same "no `tools:` opt-in
needed" shape as `knowledge_bases` — the retrieval-fallback logic doesn't
change when the lazy tier lands later, only how the reader tool gets bound.
"""

from __future__ import annotations

import re
from pathlib import Path

from langchain_core.tools import BaseTool, StructuredTool

from framework.config_schema import GuidebookConfig
from framework.knowledge_base import build_retriever_tool, build_vector_store

_SECTION_HEADER = re.compile(r"^### .+$", re.MULTILINE)


def split_sections(markdown_text: str) -> list[str]:
    """Splits on `### `-headed lines (§10's `### Case:`/`### Scenario:`
    marker, kept generic to any `### ` heading) — each chunk is one section,
    heading included, body up to the next header or end of file. Text before
    the first header (if any) is dropped — it's framing prose, not a section
    a query could match against."""
    starts = [m.start() for m in _SECTION_HEADER.finditer(markdown_text)]
    if not starts:
        return []
    starts.append(len(markdown_text))
    return [
        markdown_text[starts[i] : starts[i + 1]].strip() for i in range(len(starts) - 1)
    ]


def _ensure_indexed(config: GuidebookConfig) -> None:
    """Idempotent, confirmed by hand: `InMemoryVectorStore.store` (a plain
    public dict) is empty only on a fresh store, not one `build_vector_store`
    just loaded from an existing `persist_path` — so this indexes a guidebook
    exactly once per `persist_path`, not on every graph compile. `in_memory`-
    specific by nature of that check; revisit once `knowledge_base.py` wires
    up a second backend. Only called for the local (`retriever:`) shape —
    the remote shape indexes nothing here at all, that's the *other* agent's
    own `knowledge_bases:`/ingestion concern."""
    store = build_vector_store(config.retriever)
    if store.store:
        return
    sections = split_sections(Path(config.path).read_text())
    if not sections:
        return
    store.add_texts(sections)
    if config.retriever.persist_path:
        store.dump(config.retriever.persist_path)


def guidebook_fallback_name(config: GuidebookConfig) -> str:
    """The tool name the reader tells the model to fall back to — the local
    retriever's own name, or whichever already-resolved tool
    `remote_retriever` names. `GuidebookConfig`'s own validator guarantees
    exactly one of the two is set."""
    return config.retriever.name if config.retriever is not None else config.remote_retriever


def build_guidebook_tools(configs: list[GuidebookConfig]) -> list[BaseTool]:
    """One reader tool per configured guidebook, always exposed — a
    guidebook only exists to be read (and, below threshold, searched) by the
    agent that declares it. The *local* shape also gets its own retriever
    tool built and indexed here; the *remote* shape builds nothing new — the
    tool it falls back to already exists in `config.tools`, resolved
    elsewhere in `resolve_agent_tools()`."""
    tools: list[BaseTool] = []
    for config in configs:
        tools.append(_build_reader_tool(config))
        if config.retriever is not None:
            _ensure_indexed(config)
            tools.append(build_retriever_tool(config.retriever))
    return tools


def _build_reader_tool(config: GuidebookConfig) -> StructuredTool:
    content = Path(config.path).read_text()
    fallback_name = guidebook_fallback_name(config)

    def _read_guidebook() -> str:
        return (
            f"{content}\n\n---\n"
            f"Match the current task against the `### `-headed sections above. "
            f"Only act on a match you are at least {config.confidence_threshold:.0%} "
            f"confident in; otherwise call the `{fallback_name}` tool (searches "
            "this same guidebook's sections by similarity) instead."
        )

    return StructuredTool.from_function(
        func=_read_guidebook,
        name=f"read_{fallback_name}",
        description=f"Read the {fallback_name} guidebook and its section headers.",
    )
