"""Agent card (v0.11): compile a structured JSON card for each agent at
startup. The card describes what the agent does so an external router
(or OpenCode) can discover it, read its capabilities, and decide whether
to send it a prompt.

This is a simplified version of Google's A2A Agent Card — structured JSON
over REST, no JSON-RPC, no Task lifecycle, no Message/Part/Artifact
envelopes. Matches the spirit of the spec without implementing the wire
protocol.

Card compiled at startup from the agent's config.yaml and tool registry:
- name, description, graph from config
- categories from config (or auto-extracted from scope)
- workers list from config.workers[].description
- skills list from the tool registry (name + docstring)
- scopes from config.scope.covers

Two endpoints serve the result:
- GET /agents/: summary list (name, description, categories)
- GET /agents/{name}/card: full card (all fields above)
"""

from __future__ import annotations

import re
from typing import Any

from langchain_core.tools import BaseTool

from framework.config_schema import AgentConfig


def _shorten(text: str, limit: int = 150) -> str:
    """Take the first sentence or first `limit` characters of `text`."""
    # Try splitting on sentence-ending punctuation
    for match in re.finditer(r"[.!?]\s+", text):
        sentence = text[: match.end()].strip()
        if len(sentence) <= limit:
            return sentence
    # Fall back to character limit — only add ellipsis if we actually truncated
    short = text[:limit].rsplit(" ", 1)[0]
    if len(short) < len(text):
        return short + "..."
    return text


def _categories_from_scope(covers: str) -> list[str]:
    """Auto-extract categories from the scope text.

    Looks for recognizable domain words in the scope covers text.
    Returns a small set of canonical categories.
    """
    covers_lower = covers.lower()
    _DOMAIN_WORDS: dict[str, list[str]] = {
        "media-search": ["photo", "video", "media", "image", "movie"],
        "document-search": ["document", "pdf", "word", "lease", "tax", "insurance", "estate"],
        "household-files": ["education", "health", "government", "property", "tenancy", "warranty", "career", "phone", "home"],
        "ops": ["ops", "operations", "infrastructure", "system", "server", "monitor"],
        "network": ["dns", "network", "resolve", "host", "ping", "traceroute", "port", "routing"],
        "monitoring": ["monitor", "log", "syslog", "health", "uptime", "cpu", "memory", "disk"],
        "infrastructure": ["server", "cluster", "storage", "compute", "security", "firewall"],
    }
    found = []
    for category, keywords in _DOMAIN_WORDS.items():
        if any(kw in covers_lower for kw in keywords):
            found.append(category)
    return found


def _extract_skill_name(doc: str | None) -> str:
    """Get the base name from a tool description — first line before
    the first colon, newline, or period."""
    if not doc:
        return ""
    # Return the first meaningful chunk of the description
    for sep in [":", "\n", "."]:
        if sep in doc:
            return doc.split(sep, 1)[0].strip()
    return doc.strip()


def compile_agent_card(
    config: AgentConfig,
    tools: list[BaseTool],
) -> dict[str, Any]:
    """Compile an agent card from config and resolved tools.

    Called once at server startup for each agent.
    """
    # Description: explicit one-liner, or first sentence of scope.covers
    if config.description:
        description = config.description
    elif config.scope:
        description = _shorten(config.scope.covers)
    else:
        description = config.name

    # Categories: explicit or auto-extracted
    if config.categories:
        categories = config.categories
    elif config.scope:
        categories = _categories_from_scope(config.scope.covers)
    else:
        categories = []

    # Workers: name + description
    workers = [
        {
            "name": w.name,
            "description": w.description or "",
        }
        for w in config.workers
    ]

    # Skills: each tool gets its name + docstring
    skills = [
        {
            "name": t.name,
            "description": t.description or "",
        }
        for t in tools
    ]

    # If graph_skill is enabled, include it in the card's skills list
    if config.graph_skill:
        skills.append({
            "name": "__graph__",
            "description": f"Ask the entire {config.name} agent a question — the full supervisor-mediated graph, not just one leaf tool.",
        })

    # Scopes: full scope text (for detailed matching)
    scopes = config.scope.covers if config.scope else ""

    card: dict[str, Any] = {
        "name": config.name,
        "description": description,
        "graph": config.graph,
        "categories": categories,
        "scopes": scopes,
    }

    # Supervisor-only fields
    if config.graph == "supervisor":
        if hasattr(config, "default_depth"):
            card["default_depth"] = config.default_depth
        if hasattr(config, "max_hops") and config.max_hops is not None:
            card["max_hops"] = config.max_hops
        if workers:
            card["workers"] = workers

    # If no tools resolved (tools list may be empty for a supervisor
    # that has no direct tools, only workers) — the card still has
    # workers to guide routing.
    if skills:
        card["skills"] = skills

    # v0.10: graph_skill exposes the full graph as one skill.
    if config.graph_skill:
        card["graph_skill"] = True

    return card


def compile_agent_card_summary(
    config: AgentConfig,
) -> dict[str, Any]:
    """Compile a summary card for GET /agents (just the fields a router
    needs to pick the right agent — no skills list, no scopes)."""
    if config.description:
        description = config.description
    elif config.scope:
        description = _shorten(config.scope.covers)
    else:
        description = config.name

    if config.categories:
        categories = config.categories
    elif config.scope:
        categories = _categories_from_scope(config.scope.covers)
    else:
        categories = []

    return {
        "name": config.name,
        "description": description,
        "categories": categories,
    }
