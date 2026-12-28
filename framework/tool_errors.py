"""Tool errors and result protocols (§19, v0.23).

By default a tool that raises ends the whole run (`ToolNode` re-raises), which is right for a bug in the tool but wrong
for a model that simply passed a bad argument, such as a path that does not exist. A tool raises `ToolInputError` for
the second kind: the framework turns it into the tool's result, the model reads the message and tries again. Any
other exception still propagates, so real bugs stay loud.

Tool result protocol (§F-4, v0.23):
    All tools should return a `ToolResult` dataclass that declares success/failure
    and provides structured error information. This lets agents distinguish
    auth failures from "no data" from "service down" and decide whether to retry.

    The framework provides `@_bind_result` decorator that wraps a tool to ensure
    it returns a `ToolResult`. The decorator converts:
      - Success values → `ToolResult(success=True, data=<value>)`
      - Error strings → `ToolResult(success=False, error=<str>, error_type=<guessed>)`
      - None returns → `ToolResult(success=False, error="Tool returned no result")`
      - Existing ToolResult → passed through unchanged

    **Decorator order: `@_bind_result` goes AFTER `@tool`**
        @_bind_result           ← wraps the StructuredTool
        @tool                   ← creates the StructuredTool
        async def my_tool(...): ← the function

    This is opposite of `@_bind_secrets` (which goes BEFORE `@tool`). The reason:
    `@tool` creates a `StructuredTool` whose return value we want to wrap.
    If `@_bind_result` goes before `@tool`, it wraps the raw function, then `@tool`
    wraps the wrapper into a StructuredTool, and the marker gets lost.

    Migration checklist (per tool):
        1. Add `@_bind_result` **after** `@tool` (outermost decorator).
        2. Update error strings to use explicit error types where possible.
        3. For `None` returns, replace with explicit `ToolResult(success=False, ...)`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from langchain_core.tools import BaseTool, StructuredTool


# ---------------------------------------------------------------------------
# Tool result protocol
# ---------------------------------------------------------------------------

@dataclass
class ToolResult:
    """Structured tool result (§F-4).

    Every tool should return one of these. The agent reads the fields to
    decide what to do: retry, report to user, skip, etc.

    Attributes:
        success: True if the tool completed its job, False if it failed.
        data: Tool output when success=True. Should be a dict or serializable type.
        error: Human-readable error message when success=False.
        error_type: Classification of the error. Known values:
            "auth" — authentication/authorization failure (401/403)
            "not_found" — requested resource does not exist
            "connectivity" — network/service unreachable
            "timeout" — request timed out
            "internal" — unexpected error inside the tool
            None — error_type not set (legacy tools)
        retryable: True if calling the tool again might succeed.
    """
    success: bool
    data: Any | None = None        # present when success=True
    error: str | None = None      # present when success=False
    error_type: str | None = None # one of the known types above
    retryable: bool = False       # default: don't retry

    def __bool__(self) -> bool:
        return self.success


def tool_result_to_content(result: ToolResult) -> str:
    """Convert a ToolResult to a string for ToolMessage content.

    When success=True, returns the serialized data.
    When success=False, returns the error message with type annotation.
    """
    if result.success:
        if result.data is None:
            return "Tool completed successfully with no data."
        # If data is already a string, return as-is
        if isinstance(result.data, str):
            return result.data
        # Otherwise JSON-serialize
        import json
        return json.dumps(result.data, default=str, ensure_ascii=False)
    else:
        type_str = f" [{result.error_type}]" if result.error_type else ""
        retry_hint = " (retryable)" if result.retryable else ""
        return f"Failed{type_str}: {result.error}{retry_hint}"


def tool_result_from_tool_result(result: ToolResult) -> ToolResult:
    """Identity — return the result as-is. Used by @_bind_result decorator."""
    return result


def tool_result_from_string(content: str, error_type: str | None = None) -> ToolResult:
    """Convert an existing error string to a ToolResult.

    Used during migration: wraps legacy error strings into ToolResult format.
    Guesses error_type from common patterns in the string.
    """
    lower = content.lower()
    if error_type is None:
        if any(kw in lower for kw in ("403", "401", "forbidden", "unauthorized", "auth", "permission")):
            error_type = "auth"
        elif any(kw in lower for kw in ("404", "not found", "does not exist", "no result")):
            error_type = "not_found"
        elif any(kw in lower for kw in ("connection", "timeout", "unreachable", "dns", "network")):
            error_type = "connectivity"
        elif any(kw in lower for kw in ("http", "5")):
            error_type = "internal"
        else:
            error_type = "internal"
    return ToolResult(success=False, error=content, error_type=error_type, retryable=error_type in ("connectivity",))


# ---------------------------------------------------------------------------
# ToolInputError (existing — kept for backwards compatibility)
# ---------------------------------------------------------------------------

class ToolInputError(ValueError):
    """The arguments the model supplied are wrong in a way it can fix on its next turn.

    The message is shown to the model verbatim, so make it actionable: say what was wrong and what would be valid
    (for example, the entries that do exist). Subclasses `ValueError` so code already catching that keeps working.
    """


def tool_input_error_message(error: ToolInputError) -> str:
    # ToolNode reads the exception type from this annotation and catches only that type; the return value
    # becomes the ToolMessage content.
    return str(error)


# ---------------------------------------------------------------------------
# Decorator: @_bind_result — wraps a tool to ensure ToolResult returns
# ---------------------------------------------------------------------------
# Correct order (preferred): @_bind_result AFTER @tool
#     @_bind_result           ← wraps the StructuredTool
#     @tool                   ← creates the StructuredTool
#     async def my_tool(...):
#
# Also supports reverse order for backwards compatibility:
#     @tool                   ← creates the StructuredTool
#     @_bind_result           ← wraps the raw function (then @tool wraps it)
#     async def my_tool(...):
# In the reverse case, the marker is on the wrapper function and the
# validation function checks all tools by traversing func/coroutine.

def _bind_result(func):
    """Decorator that wraps a tool function to convert its return value to ToolResult.

    Works both ways:
    - After @tool (preferred): wraps the StructuredTool, marking its coroutine
    - Before @tool (backwards compat): wraps the raw function, @tool wraps the wrapper

    Returns the tool with __tool_result_bound__ = True on the internal func/coroutine.
    """
    from langchain_core.tools import BaseTool

    # Case 1: applied AFTER @tool — func is a StructuredTool/BaseTool
    if isinstance(func, BaseTool):
        return _wrap_structured_tool(func)

    # Case 2: applied BEFORE @tool — func is a raw function
    # Wrap it, add marker, let @tool pick it up
    import inspect
    is_async = inspect.iscoroutinefunction(func)

    if is_async:
        async def _wrapper(*args, **kwargs):
            result = await func(*args, **kwargs)
            return _ensure_tool_result(result)
        _wrapper.__name__ = getattr(func, '__name__', 'anonymous')
        _wrapper.__doc__ = getattr(func, '__doc__', '')
        _wrapper.__tool_result_bound__ = True
        return _wrapper
    else:
        def _wrapper(*args, **kwargs):
            result = func(*args, **kwargs)
            return _ensure_tool_result(result)
        _wrapper.__name__ = getattr(func, '__name__', 'anonymous')
        _wrapper.__doc__ = getattr(func, '__doc__', '')
        _wrapper.__tool_result_bound__ = True
        return _wrapper


def _wrap_structured_tool(tool):
    """Wrap a StructuredTool to convert its return value to ToolResult.

    Wraps the underlying func or coroutine to ensure ToolResult returns.
    """
    from langchain_core.tools import StructuredTool

    # Check if this is an async tool
    is_async = hasattr(tool, "coroutine") and tool.coroutine is not None

    if is_async:
        original_coro = tool.coroutine

        async def _wrapped_coroutine(*args, **kwargs):
            result = await original_coro(*args, **kwargs)
            return _ensure_tool_result(result)

        _wrapped_coroutine.__tool_result_bound__ = True

        result = StructuredTool.from_function(
            func=tool.func,
            coroutine=_wrapped_coroutine,
            name=tool.name,
            description=tool.description,
            args_schema=tool.args_schema,
        )
        # Also mark the func if present
        if result.func is not None:
            result.func.__tool_result_bound__ = True
        return result
    else:
        original_func = tool.func

        def _wrapped_func(*args, **kwargs):
            result = original_func(*args, **kwargs)
            return _ensure_tool_result(result)

        _wrapped_func.__tool_result_bound__ = True

        return StructuredTool.from_function(
            func=_wrapped_func,
            name=tool.name,
            description=tool.description,
            args_schema=tool.args_schema,
        )


def _ensure_tool_result(result: Any) -> ToolResult:
    """Convert any return value to a ToolResult.

    This is the core conversion logic used by @_bind_result.
    Convention: strings are success data (tools return text/JSON results).
    None is a failure (tool returned nothing).
    When a ToolResult(success=False, ...) is returned, convert it to a
    string so LangGraph's ToolNode treats it as normal output (not an
    exception). The model reads the error message and tries a different
    tool or answers from what was found.
    """
    if isinstance(result, ToolResult):
        if result.success:
            return result
        # Tool failed — convert to string so ToolNode handles it normally
        # (not as an exception that propagates up).
        return ToolResult(success=False, error=result.error,
                          error_type=result.error_type,
                          retryable=result.retryable,
                          data=tool_result_to_content(result))
    if result is None:
        return ToolResult(success=False, error="Tool returned no result")
    # Success case — wrap in ToolResult
    return ToolResult(success=True, data=result)


# ---------------------------------------------------------------------------
# Compile-time validation: check that all tools return ToolResult
# ---------------------------------------------------------------------------

def validate_tool_results(tools: list[BaseTool], *, warn: bool = True) -> list[BaseTool]:
    """Validate that all tools are decorated with @_bind_result.

    Checks every tool for the __tool_result_bound__ marker on func or coroutine.
    If a tool lacks the marker, it will NOT return ToolResult from .invoke() —
    its original return value (string, JSON, None) will be passed through as-is.

    Args:
        tools: List of tools to validate (from ToolRegistry or manual list).
        warn: If True, prints a warning for unmigrated tools. If False,
              returns silently. In production, pass warn=True so issues are visible.

    Returns:
        The tools list unchanged.

    Usage:
        # Called from graph_compiler.py after building each node's tool list
        from framework.tool_errors import validate_tool_results
        tools = validate_tool_results(my_tools)
    """
    import logging
    logger = logging.getLogger(__name__)

    unmigrated = []
    for tool in tools:
        name = getattr(tool, 'name', str(tool))
        has_marker = False

        # Check func (sync tool)
        func = getattr(tool, 'func', None)
        if func is not None and hasattr(func, '__tool_result_bound__'):
            has_marker = True

        # Check coroutine (async tool)
        if not has_marker:
            coro = getattr(tool, 'coroutine', None)
            if coro is not None and hasattr(coro, '__tool_result_bound__'):
                has_marker = True

        # Check if the raw function itself has the marker (backwards compat case)
        if not has_marker and func is not None:
            # Check the __wrapped__ chain in case @tool or another decorator
            # wrapped the function and the marker is on an inner function
            inner = func
            while hasattr(inner, '__wrapped__'):
                inner = inner.__wrapped__
                if hasattr(inner, '__tool_result_bound__'):
                    has_marker = True
                    break

        if not has_marker:
            unmigrated.append(name)

    if unmigrated and warn:
        logger.warning(
            "F-4: %d tool(s) not decorated with @_bind_result — "
            "they will return their original type (string/None) instead of ToolResult: %s",
            len(unmigrated), ", ".join(sorted(unmigrated))
        )

    return tools
