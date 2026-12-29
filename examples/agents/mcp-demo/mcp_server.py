"""A real, minimal MCP server (stdio transport) for the mcp-demo example.

Separate from tests/fixtures/mcp_echo_server.py on purpose — an example
shouldn't depend on test fixtures, even a trivial one.
"""

from mcp.server.fastmcp import FastMCP

mcp = FastMCP("text-tools")


@mcp.tool()
def rot13(text: str) -> str:
    """Apply ROT13 to the given text."""
    return text.translate(
        str.maketrans(
            "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz",
            "NOPQRSTUVWXYZABCDEFGHIJKLMnopqrstuvwxyzabcdefghijklm",
        )
    )


if __name__ == "__main__":
    mcp.run(transport="stdio")
