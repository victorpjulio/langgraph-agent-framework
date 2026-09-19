"""End-to-end proof that the research-lookup example — real config.yaml, real
tools.py, real web_fetch tool — actually compiles and runs. The only thing
faked is the network call (httpx.get) and the model (a canned tool-calling
sequence), per §11: control flow verified without hitting a real provider API
or the real internet.
"""

from pathlib import Path

import httpx
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage

from framework.cli import run_agent

AGENTS_DIR = Path(__file__).parent.parent / "examples" / "agents"


class FakeToolCallingChatModel(GenericFakeChatModel):
    def bind_tools(self, tools, *, tool_choice=None, **kwargs):
        return self


def test_research_lookup_fetches_url_and_cites_it(monkeypatch):
    def fake_get(url, timeout=None, follow_redirects=None):
        return httpx.Response(
            200, request=httpx.Request("GET", url), text="<html><body>Widgets are great.</body></html>"
        )

    monkeypatch.setattr(httpx, "get", fake_get)

    tool_call_msg = AIMessage(
        content="",
        tool_calls=[
            {
                "name": "web_fetch",
                "args": {"url": "https://example.com/widgets"},
                "id": "1",
            }
        ],
    )
    final_msg = AIMessage(
        content="Widgets are great (source: https://example.com/widgets)"
    )
    fake_model = FakeToolCallingChatModel(messages=iter([tool_call_msg, final_msg]))

    output = run_agent(
        "research-lookup", "what does example.com say about widgets?", AGENTS_DIR, model=fake_model
    )

    assert output == "Widgets are great (source: https://example.com/widgets)"
