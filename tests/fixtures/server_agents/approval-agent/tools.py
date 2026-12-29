from langchain_core.tools import tool


@tool
def send_email(to: str) -> str:
    """Sends an email."""
    return f"sent to {to}"


TOOLS = [send_email]
