"""Shared test helpers for langgraph-agent-framework tests."""

from httpx import ConnectError
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
import pytest

# Mock only the Lian discovery HTTP call so the framework's try/except
# silently skips it.  Other tests that need real HTTP (e.g. A2A bindings)
# are not affected because this only intercepts the known Lian URL.
_LIAN_URL = "http://host.docker.internal:8003/agents/lian"
_original_httpx_get = None


def _intercept_lian(url, *args, **kwargs):
    if url == _LIAN_URL:
        raise ConnectError("Lian not reachable")
    return _original_httpx_get(url, *args, **kwargs)


@pytest.fixture(autouse=True)
def _mock_lian_httpx():
    import httpx
    global _original_httpx_get
    _original_httpx_get = httpx.Client.get
    httpx.Client.get = _intercept_lian  # type: ignore[assignment]
    yield
    if _original_httpx_get is not None:
        httpx.Client.get = _original_httpx_get
        _original_httpx_get = None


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
