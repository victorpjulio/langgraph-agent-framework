from langchain_core.tools import tool


@tool
def read_thing(thing_id: str) -> str:
    """Read a thing."""
    return f"contents of {thing_id}"


TOOLS = [read_thing]
