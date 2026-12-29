"""End-to-end proof that the local-echo example — real config.yaml, provider:
openai pointed at a local OpenAI-compatible server (a local model server) — actually compiles
and runs. The model is faked (§11: no test depends on a real provider, and
that now includes not depending on a locally-running model server being
available in CI); a real, unfaked smoke test against an actual local server
was run manually instead (see PROJECT.md/session notes).
"""

from pathlib import Path

from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage

from framework.cli import run_agent

AGENTS_DIR = Path(__file__).parent.parent / "examples" / "agents"


def test_local_echo_runs_with_local_openai_compatible_provider_config():
    fake_model = GenericFakeChatModel(messages=iter([AIMessage(content="hi from local")]))
    output = run_agent("local-echo", "hello", AGENTS_DIR, model=fake_model)
    assert output == "hi from local"
