"""Unit tests for framework/tool_access.py (§16 curated access): the shared
allow/deny filter and the global MCP policy's file-loading + connection-
identity matching. Real MCP round-trips through the filter live in
test_tool_registry.py; this file is the pure-logic layer underneath that."""

from pathlib import Path

from langchain_core.tools import tool

from framework.config_schema import ToolBinding
from framework.tool_access import (
    McpPolicy,
    McpPolicyMatch,
    McpPolicyRule,
    apply_allow_deny,
    global_denies_for_binding,
    load_mcp_policy,
)


@tool
def read_thing(name: str) -> str:
    """Read a thing."""
    return f"contents of {name}"


@tool
def delete_thing(name: str) -> str:
    """Delete a thing."""
    return f"deleted {name}"


def test_apply_allow_deny_with_no_disallowed_is_a_no_op():
    result = apply_allow_deny([read_thing, delete_thing], disallowed=[], allowed=[])
    assert result == [read_thing, delete_thing]


def test_apply_allow_deny_drops_a_disallowed_name():
    result = apply_allow_deny(
        [read_thing, delete_thing], disallowed=["delete_thing"], allowed=[]
    )
    assert result == [read_thing]


def test_apply_allow_deny_allowed_overrides_disallowed():
    result = apply_allow_deny(
        [read_thing, delete_thing], disallowed=["delete_thing"], allowed=["delete_thing"]
    )
    assert result == [read_thing, delete_thing]


def test_apply_allow_deny_ignores_a_disallowed_name_with_no_matching_tool():
    """A deny for a name that matches nothing is a harmless no-op, unlike
    approval.apply_approval_gates — see tool_access.py's own docstring for
    why the two mechanisms deliberately differ here."""
    result = apply_allow_deny([read_thing], disallowed=["nonexistent_tool"], allowed=[])
    assert result == [read_thing]


def test_load_mcp_policy_with_no_path_is_empty():
    assert load_mcp_policy(None) == McpPolicy()


def test_load_mcp_policy_with_nonexistent_path_is_empty():
    assert load_mcp_policy("/nonexistent/mcp_policy.yaml") == McpPolicy()


def test_load_mcp_policy_reads_a_real_yaml_file(tmp_path: Path):
    policy_file = tmp_path / "mcp_policy.yaml"
    policy_file.write_text(
        """
policies:
  - match:
      command: python3
      args: ["server.py"]
    disallowed_tools: [delete_thing]
  - match:
      url: "https://internal-mcp.example.com/mcp"
    disallowed_tools: [wipe_all]
"""
    )
    policy = load_mcp_policy(policy_file)

    assert policy == McpPolicy(
        policies=[
            McpPolicyRule(
                match=McpPolicyMatch(command="python3", args=["server.py"]),
                disallowed_tools=["delete_thing"],
            ),
            McpPolicyRule(
                match=McpPolicyMatch(url="https://internal-mcp.example.com/mcp"),
                disallowed_tools=["wipe_all"],
            ),
        ]
    )


def test_global_denies_for_binding_matches_on_command_and_args():
    policy = McpPolicy(
        policies=[
            McpPolicyRule(
                match=McpPolicyMatch(command="python3", args=["server.py"]),
                disallowed_tools=["delete_thing"],
            )
        ]
    )
    matching = ToolBinding(type="mcp", name="a", command="python3", args=["server.py"])
    assert global_denies_for_binding(policy, matching) == ["delete_thing"]


def test_global_denies_for_binding_command_alone_matches_any_args():
    """Omitting `args` in a rule's match means "any invocation of this
    command" — deliberately broader, for a server whose args genuinely never
    vary in this deployment and a config author doesn't want to repeat them."""
    policy = McpPolicy(
        policies=[McpPolicyRule(match=McpPolicyMatch(command="python3"), disallowed_tools=["x"])]
    )
    binding = ToolBinding(type="mcp", name="a", command="python3", args=["anything.py"])
    assert global_denies_for_binding(policy, binding) == ["x"]


def test_global_denies_for_binding_does_not_match_different_args():
    policy = McpPolicy(
        policies=[
            McpPolicyRule(
                match=McpPolicyMatch(command="python3", args=["server.py"]),
                disallowed_tools=["delete_thing"],
            )
        ]
    )
    other = ToolBinding(type="mcp", name="a", command="python3", args=["other.py"])
    assert global_denies_for_binding(policy, other) == []


def test_global_denies_for_binding_matches_on_url_not_name():
    """The whole point of keying on connection identity: two bindings with
    different chosen names but the same real url both match the same rule —
    unlike claude-agent-framework's alias-keyed policy, there's no separate
    alias list to keep in sync."""
    policy = McpPolicy(
        policies=[
            McpPolicyRule(
                match=McpPolicyMatch(url="https://internal-mcp.example.com/mcp"),
                disallowed_tools=["wipe_all"],
            )
        ]
    )
    aliased = ToolBinding(
        type="mcp", name="totally-different-alias", url="https://internal-mcp.example.com/mcp"
    )
    assert global_denies_for_binding(policy, aliased) == ["wipe_all"]


def test_global_denies_for_binding_with_no_matching_rule_is_empty():
    policy = McpPolicy(
        policies=[
            McpPolicyRule(
                match=McpPolicyMatch(url="https://internal-mcp.example.com/mcp"),
                disallowed_tools=["wipe_all"],
            )
        ]
    )
    unrelated = ToolBinding(type="mcp", name="a", url="https://other.example.com/mcp")
    assert global_denies_for_binding(policy, unrelated) == []
