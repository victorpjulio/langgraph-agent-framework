"""Native tools for the research-lookup example (§3 v0.1: native tools only).

Loaded automatically by the CLI's colocated-tools mechanism (framework/cli.py) —
no --tools-module flag needed for this example.
"""

from __future__ import annotations

import re

import httpx
from langchain_core.tools import tool

_TAG_RE = re.compile(r"<[^>]+>")
_MAX_CHARS = 4000


@tool
def web_fetch(url: str) -> str:
    """Fetch a URL and return its visible text content, stripped of HTML tags
    and truncated to ~4000 characters."""
    response = httpx.get(url, timeout=10.0, follow_redirects=True)
    response.raise_for_status()
    text = _TAG_RE.sub(" ", response.text)
    text = " ".join(text.split())
    return text[:_MAX_CHARS]


TOOLS = [web_fetch]
