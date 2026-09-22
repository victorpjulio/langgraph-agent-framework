"""Curated tool access (§16): three layers of allow/deny over resolved tools,
modeled on claude-agent-framework's real, hard-won pattern (its
`agent_factory.py` `MUTATING_K8S_TOOLS`/`_with_k8s_mutation_denies`,
`AgentConfig.allowed_tools`/`disallowed_tools`) but adapted to this
framework's config-driven positioning and its own alias-bypass finding:

- **Global** (`McpPolicy`, this module): a YAML policy file, loaded once, that
  curates default-deny lists for MCP servers. Deliberately *not* a hardcoded
  Python tuple the way claude-agent-framework's is — this framework's whole
  positioning is config-driven, not code. Deliberately keyed on a binding's
  real connection identity (`command`+`args` for stdio, `url` for HTTP), not
  on the locally-chosen `name:` a config author picks for a binding.
  claude-agent-framework's own alias-bypass problem (`K8S_TOOL_ALIASES`, with
  a dedicated test guarding it) exists specifically because its policy is
  keyed on a chosen alias, so two tool-agents fronting the same real server
  under different names can silently diverge. Keying on the real target
  instead means two bindings that point at the same server are *always*
  covered by the same policy rule, with nothing to keep in sync by hand.
- **Agent** (`AgentConfig.allowed_tools`/`disallowed_tools`, config_schema.py):
  applies across every resolved tool, not just MCP.
- **Binding** ("skill" level — `ToolBinding.allowed_tools`/`disallowed_tools`,
  config_schema.py): narrows one `type: mcp` entry's own exposed tools,
  independent of the whole agent's list.

All three layers share the same precedence rule as claude-agent-framework's
two: **explicit allow wins over deny**, applied via `apply_allow_deny` below.
A tool is excluded only if it's named in a deny list and *not* named in the
allow list that pairs with it.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import yaml
from langchain_core.tools import BaseTool
from pydantic import BaseModel, Field

if TYPE_CHECKING:
    from framework.config_schema import ToolBinding


def apply_allow_deny(
    tools: list[BaseTool], *, disallowed: list[str], allowed: list[str]
) -> list[BaseTool]:
    """Shared filter for every layer: keep a tool unless it's named in
    `disallowed` and not also named in `allowed`. No validation that a name
    matches a resolved tool — unlike `approval.apply_approval_gates`, an
    unmatched deny name is a harmless no-op (nothing to turn off), not a
    false sense of security the way a silently-unenforced approval gate
    would be, so this deliberately doesn't raise."""
    if not disallowed:
        return tools
    denies = set(disallowed)
    allows = set(allowed)
    return [t for t in tools if t.name not in denies or t.name in allows]


class McpPolicyMatch(BaseModel):
    """Matches a `ToolBinding` by its real connection identity. For a stdio
    binding, give `command` (and `args` if the command is a generic
    interpreter like `python3`/`npx` shared by more than one server — the
    real identity is the full invocation, not just the interpreter). For an
    HTTP binding, give `url`. Exactly one of `url` or `command` should be set
    per rule, matching how `ToolBinding` itself is either stdio or HTTP."""

    command: str | None = None
    args: list[str] | None = None
    url: str | None = None


class McpPolicyRule(BaseModel):
    match: McpPolicyMatch
    disallowed_tools: list[str] = Field(default_factory=list)


class McpPolicy(BaseModel):
    policies: list[McpPolicyRule] = Field(default_factory=list)


def load_mcp_policy(path: Path | str | None) -> McpPolicy:
    """No file given, or the given path doesn't exist -> an empty policy
    (no global denies) — same "opted in, no backing resource -> inert"
    precedent as `skill_registry=None`/`memory_store=None` elsewhere in this
    framework, not an error."""
    if path is None:
        return McpPolicy()
    resolved = Path(path)
    if not resolved.is_file():
        return McpPolicy()
    with resolved.open() as f:
        raw = yaml.safe_load(f) or {}
    return McpPolicy.model_validate(raw)


def _binding_matches(binding: "ToolBinding", match: McpPolicyMatch) -> bool:
    if match.url is not None:
        return binding.url == match.url
    if match.command is not None:
        if binding.command != match.command:
            return False
        return match.args is None or binding.args == match.args
    return False


def global_denies_for_binding(policy: McpPolicy, binding: "ToolBinding") -> list[str]:
    denies: list[str] = []
    for rule in policy.policies:
        if _binding_matches(binding, rule.match):
            denies.extend(rule.disallowed_tools)
    return denies
