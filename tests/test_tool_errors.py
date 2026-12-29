"""Tests for F-4: tool result protocol (§F-4, v0.23).

Verifies that ToolResult, @_bind_result, and the conversion functions
work correctly, and that agents can distinguish error types.
"""

import asyncio
import json
import logging
import pytest
from langchain_core.tools import tool

from framework.tool_errors import (
    ToolResult,
    tool_result_to_content,
    tool_result_from_string,
    _bind_result,
    _ensure_tool_result,
    validate_tool_results,
)


class TestToolResult:
    """Test the ToolResult dataclass."""

    def test_success_with_data(self):
        result = ToolResult(success=True, data={"status": "healthy"})
        assert result.success is True
        assert result.data == {"status": "healthy"}
        assert result.error is None
        assert result.error_type is None
        assert result.retryable is False

    def test_success_with_string_data(self):
        result = ToolResult(success=True, data="all good")
        assert result.success is True
        assert result.data == "all good"

    def test_failure(self):
        result = ToolResult(success=False, error="Connection timeout",
                          error_type="connectivity", retryable=True)
        assert result.success is False
        assert result.error == "Connection timeout"
        assert result.error_type == "connectivity"
        assert result.retryable is True

    def test_bool_conversion(self):
        assert bool(ToolResult(success=True)) is True
        assert bool(ToolResult(success=False)) is False

    def test_default_values(self):
        result = ToolResult(success=True)
        assert result.data is None
        assert result.error is None
        assert result.error_type is None
        assert result.retryable is False


class TestToolResultToContent:
    """Test ToolResult → string conversion for ToolMessage content."""

    def test_success_with_dict(self):
        result = ToolResult(success=True, data={"status": "healthy"})
        content = tool_result_to_content(result)
        # Dict gets JSON-serialized
        assert isinstance(content, str)
        parsed = json.loads(content)
        assert parsed["status"] == "healthy"

    def test_success_with_string(self):
        result = ToolResult(success=True, data="all good")
        content = tool_result_to_content(result)
        assert content == "all good"

    def test_success_with_none_data(self):
        result = ToolResult(success=True)
        content = tool_result_to_content(result)
        assert content == "Tool completed successfully with no data."

    def test_failure_with_type(self):
        result = ToolResult(success=False, error="403 Forbidden",
                          error_type="auth")
        content = tool_result_to_content(result)
        assert "Failed [auth]: 403 Forbidden" in content
        assert "(retryable)" not in content

    def test_failure_retryable(self):
        result = ToolResult(success=False, error="Connection timeout",
                          error_type="connectivity", retryable=True)
        content = tool_result_to_content(result)
        assert "(retryable)" in content

    def test_failure_without_type(self):
        result = ToolResult(success=False, error="Unknown error")
        content = tool_result_to_content(result)
        assert "Failed: Unknown error" in content
        assert "[None]" not in content


class TestToolResultFromString:
    """Test legacy error string → ToolResult conversion."""

    def test_auth_error(self):
        result = tool_result_from_string("403 Forbidden: access denied")
        assert result.success is False
        assert result.error_type == "auth"
        assert "403 Forbidden: access denied" in result.error

    def test_not_found_error(self):
        result = tool_result_from_string("Error: resource not found")
        assert result.error_type == "not_found"

    def test_connectivity_error(self):
        result = tool_result_from_string("Connection refused")
        assert result.error_type == "connectivity"
        assert result.retryable is True

    def test_internal_error(self):
        result = tool_result_from_string("HTTP 500 Internal Server Error")
        assert result.error_type == "internal"

    def test_unknown_error_defaults_to_internal(self):
        result = tool_result_from_string("Something went wrong")
        assert result.error_type == "internal"

    def test_explicit_error_type(self):
        result = tool_result_from_string("Error message", error_type="auth")
        assert result.error_type == "auth"


class TestBindResultDecorator:
    """Test @_bind_result decorator on tools."""

    def test_sync_success(self):
        @_bind_result
        @tool
        def get_status() -> str:
            """Get system status."""
            return "healthy"

        result = get_status.invoke({})
        assert isinstance(result, ToolResult)
        assert result.success is True
        assert result.data == "healthy"

    def test_sync_success_with_dict(self):
        @_bind_result
        @tool
        def get_data() -> dict:
            """Returns a dict."""
            return {"status": "ok"}

        result = get_data.invoke({})
        assert isinstance(result, ToolResult)
        assert result.success is True
        assert result.data == {"status": "ok"}

    def test_sync_none_return(self):
        @_bind_result
        @tool
        def empty_tool() -> None:
            """Returns nothing."""
            return None

        result = empty_tool.invoke({})
        assert isinstance(result, ToolResult)
        assert result.success is False
        assert "no result" in result.error

    def test_sync_existing_tool_result(self):
        @_bind_result
        @tool
        def good_tool() -> ToolResult:
            """Returns a ToolResult directly."""
            return ToolResult(success=True, data={"ok": True})

        result = good_tool.invoke({})
        assert isinstance(result, ToolResult)
        assert result.success is True
        assert result.data == {"ok": True}

    def test_sync_error_via_tool_result(self):
        """Tools should return ToolResult(success=False, ...) for failures."""
        @_bind_result
        @tool
        def fail_tool() -> ToolResult:
            """Returns explicit error."""
            return ToolResult(success=False, error="connection refused",
                            error_type="connectivity", retryable=True)

        result = fail_tool.invoke({})
        assert isinstance(result, ToolResult)
        assert result.success is False
        assert "connection refused" in result.error
        assert result.error_type == "connectivity"
        assert result.retryable is True

    def test_async_success(self):
        @_bind_result
        @tool
        async def async_get_status() -> str:
            """Async status check."""
            return "healthy"

        result = asyncio.run(async_get_status.ainvoke({}))
        assert isinstance(result, ToolResult)
        assert result.success is True

    def test_async_error_via_tool_result(self):
        """Async tool returns explicit error."""
        @_bind_result
        @tool
        async def async_fail_tool() -> ToolResult:
            """Async tool that fails."""
            return ToolResult(success=False, error="403 Forbidden",
                            error_type="auth")

        result = asyncio.run(async_fail_tool.ainvoke({}))
        assert isinstance(result, ToolResult)
        assert result.success is False
        assert result.error_type == "auth"


class TestEnsureToolResult:
    """Test the _ensure_tool_result conversion function."""

    def test_already_tool_result(self):
        original = ToolResult(success=True, data={"x": 1})
        result = _ensure_tool_result(original)
        assert result is original  # identity preserved

    def test_string_becomes_success(self):
        result = _ensure_tool_result("Error: timeout")
        assert result.success is True
        assert result.data == "Error: timeout"

    def test_none_becomes_failure(self):
        result = _ensure_tool_result(None)
        assert result.success is False
        assert "no result" in result.error

    def test_dict_becomes_success(self):
        result = _ensure_tool_result({"status": "ok"})
        assert result.success is True
        assert result.data == {"status": "ok"}

    def test_string_becomes_success(self):
        result = _ensure_tool_result("all good")
        assert result.success is True
        assert result.data == "all good"


class TestValidateToolResults:
    """Test compile-time validation detects unmigrated tools."""

    def test_validates_migrated_sync_tool(self):
        @_bind_result
        @tool
        def good_tool() -> str:
            """A migrated tool."""
            return "ok"

        result = validate_tool_results([good_tool])
        assert result == [good_tool]

    def test_validates_migrated_async_tool(self):
        @_bind_result
        @tool
        async def good_async_tool() -> str:
            """A migrated async tool."""
            return "ok"

        result = validate_tool_results([good_async_tool])
        assert result == [good_async_tool]

    def test_detects_unmigrated_tool(self, caplog):
        @tool
        def unmigrated_tool() -> str:
            """An unmigrated tool."""
            return "ok"

        with caplog.at_level(logging.WARNING):
            result = validate_tool_results([unmigrated_tool])
        assert result == [unmigrated_tool]
        assert "unmigrated_tool" in caplog.text
        assert "not decorated with @_bind_result" in caplog.text
