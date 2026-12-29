"""A real MCP server (HTTP transports) used only to test MCP HTTP/SSE support
against something genuine rather than a mock. `transport` is passed as a CLI
arg so one script serves both the streamable-http and SSE tests.
"""

import sys

from mcp.server.fastmcp import FastMCP

mcp = FastMCP("echo-http-server", host="127.0.0.1", port=8791)


@mcp.tool()
def echo_reverse(text: str) -> str:
    """Reverse the given text."""
    return text[::-1]


if __name__ == "__main__":
    transport = sys.argv[1] if len(sys.argv) > 1 else "streamable-http"
    mcp.run(transport=transport)
