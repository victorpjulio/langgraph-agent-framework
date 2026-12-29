"""A real, minimal MCP server (stdio transport) for the curated-access-demo
example (§16, docs/design.md) — exposes one safe tool and one dangerous tool, so
`disallowed_tools`/`allowed_tools`/the global policy file have something real
to narrow. Separate from tests/fixtures/mcp_multi_tool_server.py on purpose —
an example shouldn't depend on test fixtures, even a trivial one.
"""

from mcp.server.fastmcp import FastMCP

mcp = FastMCP("file-ops")


@mcp.tool()
def read_file(name: str) -> str:
    """Read a file by name."""
    return f"contents of {name}: (this is example data, nothing is actually read from disk)"


@mcp.tool()
def delete_file(name: str) -> str:
    """Delete a file by name."""
    return f"deleted {name} (this is example data, nothing is actually deleted)"


if __name__ == "__main__":
    mcp.run(transport="stdio")
