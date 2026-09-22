"""Human-in-the-loop approval gates (§6) — a real pause/resume point before
an approval-gated tool's own logic runs, via LangGraph's `interrupt()`. A
genuine capability gap this rewrite closes, not something the original
`claude-agent-framework` has an equivalent of.

Enforced by wrapping the resolved tool, not by a new graph node or topology
change — the interrupt happens *inside* the tool's own call, from within
`ToolNode`'s own worker thread. Confirmed by hand this composes cleanly:
`interrupt()`/resume is checkpoint- and thread_id-based, not event-loop
based, so it's unaffected by the same `ThreadPoolExecutor` dispatch the MCP
sync bridge (`tool_registry.py`) already relies on — no special-casing
needed between the two.

⚠️ Resuming requires a checkpointer — interrupt/resume state is
checkpoint-persisted, keyed by `thread_id`. An approval-gated tool compiled
with no checkpointer at all could interrupt but nothing could ever resume
it, so `graph_compiler.py` raises loudly at compile time instead of letting
that be discovered mid-conversation.
"""

from __future__ import annotations

from typing import Any

from langchain_core.tools import BaseTool, StructuredTool
from langgraph.types import interrupt


def wrap_with_approval_gate(tool: BaseTool) -> BaseTool:
    def _gated(**kwargs: Any) -> Any:
        decision = interrupt({"tool": tool.name, "args": kwargs})
        if not isinstance(decision, dict) or not decision.get("approved"):
            return f"Tool call to {tool.name!r} was not approved; it did not run."
        # tool.invoke(), not tool.func() — works for any BaseTool, not just
        # ones built via StructuredTool.from_function (which is every tool
        # this framework builds itself, but not necessarily a caller's own).
        return tool.invoke(kwargs)

    return StructuredTool.from_function(
        func=_gated,
        name=tool.name,
        description=tool.description,
        args_schema=tool.args_schema,
    )


def apply_approval_gates(tools: list[BaseTool], requires_approval: list[str]) -> list[BaseTool]:
    """A name in `requires_approval` not found among `tools` raises —
    deliberately *not* the same "silently inert" precedent `skill_registry`
    uses for an unresolved name. A missing skill degrades gracefully; a
    misspelled or renamed approval-gated tool would silently run *without*
    the gate its own config claims exists, which is a materially worse
    failure than a loud error at compile time."""
    tool_names = {t.name for t in tools}
    unknown = set(requires_approval) - tool_names
    if unknown:
        raise ValueError(
            f"requires_approval names {sorted(unknown)} match no resolved tool "
            f"(resolved: {sorted(tool_names)}) — check for a typo or a renamed tool"
        )
    gated_names = set(requires_approval)
    return [wrap_with_approval_gate(t) if t.name in gated_names else t for t in tools]
