from langchain_core.tools import tool


@tool
def delete_file(path: str) -> str:
    """Deletes a file. Destructive — irreversible once approved."""
    return f"deleted {path}"


TOOLS = [delete_file]
