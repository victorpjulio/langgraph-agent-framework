"""Shared test helpers for langgraph-agent-framework tests."""

from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
import pytest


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
