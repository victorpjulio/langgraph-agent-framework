"""A real, minimal MCP server (stdio transport) used only to test/prove MCP
tool support against something genuine rather than a mock. Run as a
subprocess by langchain-mcp-adapters' StdioConnection, never imported
directly.
"""

from mcp.server.fastmcp import FastMCP

mcp = FastMCP("echo-server")


@mcp.tool()
def echo_reverse(text: str) -> str:
    """Reverse the given text."""
    return text[::-1]


if __name__ == "__main__":
    mcp.run(transport="stdio")
