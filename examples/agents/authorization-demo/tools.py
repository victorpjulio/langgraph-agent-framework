"""Native tools for examples/agents/authorization-demo/config.yaml (§15) —
deliberately trivial in-memory data, not real storage; the point is
demonstrating authorization: gating, not notebook management.
"""

from langchain_core.tools import tool

_NOTEBOOKS = {"nb-1": "Q3 planning notes (example data, nothing is actually stored)"}


@tool
def read_notebook(notebook_id: str) -> str:
    """Read a notebook's contents by id."""
    return _NOTEBOOKS.get(notebook_id, f"no such notebook {notebook_id}")


@tool
def delete_notebook(notebook_id: str) -> str:
    """Delete a notebook by id."""
    _NOTEBOOKS.pop(notebook_id, None)
    return f"deleted {notebook_id} (example data, nothing is actually deleted)"


TOOLS = [read_notebook, delete_notebook]
