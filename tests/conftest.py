"""Shared test helpers for langgraph-agent-framework tests."""

from httpx import ConnectError
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
import httpx
import pytest

# Capture the ORIGINAL httpx.Client.get before any test runs.
# This is set at module import time — before any fixture or test
# has a chance to monkeypatch the class.
_ORIGINAL_HTTPX_GET = httpx.Client.get
_LIAN_URL = "http://host.docker.internal:8003/agents/lian"


def _intercept_lian(_self, url, *args, **kwargs):
    if url == _LIAN_URL:
        raise ConnectError("Lian not reachable")
    # Delegate to the original function captured at module level
    return _ORIGINAL_HTTPX_GET(_self, url, *args, **kwargs)


@pytest.fixture(autouse=True)
def _mock_lian_httpx():
    httpx.Client.get = _intercept_lian  # type: ignore[assignment]
    yield
    # Restore by re-importing
    import importlib
    importlib.reload(httpx)


# GenericFakeChatModel.bind_tools raises NotImplementedError (BaseChatModel's
# default). Every test in this suite that compiles a graph with tools (which
# now includes the built-in check_self tool) hits bind_tools at compile time.
# This monkeypatch makes it a no-op for the entire test session so the tests
# focus on the real logic, not on bind_tools implementation.
_original_bind_tools = GenericFakeChatModel.bind_tools


@pytest.fixture(autouse=True)
def _patch_fake_bind_tools():
    GenericFakeChatModel.bind_tools = lambda self, tools, *, tool_choice=None, **kwargs: self  # noqa: E731
    yield
    GenericFakeChatModel.bind_tools = _original_bind_tools  # restore after each test


class FakeToolChatModel(GenericFakeChatModel):
    """Same override, for tests that instantiate their own Fake subclass."""

    def bind_tools(self, tools, *, tool_choice=None, **kwargs):
        return self
