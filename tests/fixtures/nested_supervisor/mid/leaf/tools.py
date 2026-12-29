from langchain_core.tools import tool


@tool
def gated_tool(value: str) -> str:
    """A tool gated behind approval."""
    return f"executed with {value}"


TOOLS = [gated_tool]
