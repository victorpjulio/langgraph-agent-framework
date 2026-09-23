from langchain_core.runnables import RunnableConfig
from langchain_core.tools import tool


@tool
def echo_identity(x: str, config: RunnableConfig) -> dict:
    """Echoes back the invocation's own configurable dict — used only to
    confirm §15 A2A identity propagation reaches a2a_skills-invoked tools."""
    return dict((config or {}).get("configurable", {}))


TOOLS = [echo_identity]
