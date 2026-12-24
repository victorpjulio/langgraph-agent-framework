"""Diagnostic tool (§19, v0.13): `check_self` — reports the agent's own
version, model, graph topology, deployed workers, and secret status.

Always built into every agent at compile time (like knowledge bases and
guidebooks), so operators can always ask "what version are you?" without
a tool-call, model dependency, or network round-trip.

Loaded by `graph_compiler.resolve_agent_tools()`.

§12 (v0.14): validates declared secrets and reports their status. Each
secret's validation is idempotent — calling it again from check_self just
re-reads the same env vars. The "real" validation happens in
resolve_agent_tools() where a missing required secret raises. check_self
is the diagnostic reporting path, not the error path.
"""

from __future__ import annotations

import importlib.metadata

from langchain_core.tools import StructuredTool

from framework.config_schema import AgentConfig
from framework.secrets import report_secrets, validate_secrets


def _meta(check_self_prompt: str | None = None) -> str:
    """Return diagnostic metadata as a formatted string."""
    lines = [
        f"Framework: {importlib.metadata.version('langgraph_agent_framework')}",
    ]
    return "\n".join(lines)


def build_check_self_tool(
    config: AgentConfig,
) -> StructuredTool:
    """Build the `check_self` diagnostic tool for the given agent config.

    Reports the agent's name, graph type, model, workers (if supervisor),
    framework version, and declared secret status.

    `check_self_prompt` is a per-agent override for the model's own
    instruction about when to call this tool. If not set, the model gets
    the default from `_SYSTEM_PROMPT`.
    """
    model_name = config.model.model if hasattr(config.model, "model") else str(config.model)

    parts = [
        f"Agent: {config.name}",
        f"Graph: {config.graph}",
        f"Model: {model_name}",
    ]

    if config.graph == "supervisor":
        worker_names = [w.name for w in config.workers]
        parts.append(f"Workers: {', '.join(worker_names)}")
        if config.default_depth:
            parts.append(f"Default depth: {config.default_depth}")
        if config.max_hops is not None:
            parts.append(f"Max hops: {config.max_hops}")

    parts.append(_meta())

    # §12: resolve and report secrets. `resolve_secrets()` both validates
    # (required=True raises) and resolves (returns value dict). This call
    # is idempotent — resolve_agent_tools() already called it, so this just
    # re-reads the same env vars for diagnostics. The config's secret values
    # are read from os.environ; if a secret is missing at this point, the
    # tool will fail gracefully (os.environ.get returns None).
    if config.secrets:
        try:
            statuses, _resolved = resolve_secrets(config.secrets)
            parts.append(f"Secrets: {report_secrets(config.secrets, statuses)}")
        except ValueError:
            # Should not happen — resolve_agent_tools() already validated.
            # But if it does, report partial status.
            parts.append("Secrets: (error reading secrets)")

    description = (
        "Returns diagnostic metadata about this agent: its name, graph type, "
        "model, deployed workers, framework version, and declared secret "
        "status. Use when asked 'what version are you?' or to verify the "
        "agent's configuration is what is expected."
    )

    return StructuredTool.from_function(
        func=lambda: "\n".join(parts),
        name="check_self",
        description=description,
    )
