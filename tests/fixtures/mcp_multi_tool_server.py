"""A real, minimal MCP server (stdio transport) exposing more than one tool —
used only to test curated access (§16) binding/global-level allow/deny
against a genuine multi-tool server, since `mcp_echo_server.py` exposes just
one and can't exercise "keep this tool, drop that one." Run as a subprocess
by langchain-mcp-adapters' StdioConnection, never imported directly.
"""

from mcp.server.fastmcp import FastMCP

mcp = FastMCP("multi-tool-server")


@mcp.tool()
def read_thing(name: str) -> str:
    """Read a thing by name."""
    return f"contents of {name}"


@mcp.tool()
def delete_thing(name: str) -> str:
    """Delete a thing by name."""
    return f"deleted {name}"


if __name__ == "__main__":
    mcp.run(transport="stdio")
