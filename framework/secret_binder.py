"""Secret binding for tools (§12, v0.15): injects resolved secrets into tool
call signatures at compile time.

Phase 2: tools declare which secrets they need via a `__secrets__` class
attribute (a dict mapping internal secret name → parameter name). The binder
wraps tool instances to inject resolved values before invocation.

Example:
    # Tool declares it needs the "forgejo_api_key" secret,
    # bound to the "api_key" parameter of the function.
    class _ToolSecrets:
        __secrets__ = {"forgejo_api_key": "api_key"}

    @tool
    async def check_ci_status(api_key: str) -> str:
        _ToolSecrets.__secrets__  # declared on the class or as a module-level attr

    # Binder wraps the tool so that every call gets api_key resolved from config.

The bound secret appears in the tool's schema (so the model passes it),
and the framework fills in the resolved value before invoking the underlying
tool. The model doesn't need to know about secrets — they're transparent.
"""

from __future__ import annotations

from typing import Any

from langchain_core.tools import BaseTool, StructuredTool


def _find_secret_decl(target: Any) -> dict[str, str] | None:
    """Find the __secrets__ declaration on a tool or its wrapped function.

    Looks for __secrets__ on the target itself, or on __func__ (for StructuredTool).
    Returns the dict mapping secret_name → parameter_name, or None.
    """
    for obj in (target, getattr(target, "__func__", None), target.func if hasattr(target, "func") else None):
        if obj is not None:
            secrets = getattr(obj, "__secrets__", None)
            if secrets is not None:
                return secrets
    return None


def bind_tool_secrets(tool: BaseTool, resolved: dict[str, str]) -> BaseTool:
    """Wrap a tool to inject resolved secret values into its arguments.

    The tool must declare which secrets it needs via a `__secrets__` attribute
    on its own function or class. This is a dict: {secret_name: param_name}.

    Returns a wrapped tool that injects the resolved values before calling
    the underlying tool. The model sees the original schema — secrets are
    transparent.

    If the tool declares no secrets or the secret is not in `resolved`,
    the tool is returned unchanged.
    """
    secret_decl = _find_secret_decl(tool)
    if not secret_decl:
        return tool

    # Check if any declared secrets are in the resolved dict
    needed = {name: param for name, param in secret_decl.items() if name in resolved}
    if not needed:
        return tool

    # Determine if this is an async tool
    is_async = hasattr(tool, "coroutine") and tool.coroutine is not None

    def _inject_kwargs(**kwargs: Any) -> Any:
        """Inject resolved secrets into kwargs before calling the tool."""
        for secret_name, param_name in needed.items():
            resolved_value = resolved[secret_name]
            # Only inject if the parameter isn't already present
            if param_name not in kwargs:
                kwargs[param_name] = resolved_value
        return kwargs

    # Wrap the tool to inject secrets before invocation
    if is_async:
        original_coro = tool.coroutine

        async def _wrapped_coroutine(**kwargs: Any) -> Any:
            kwargs = _inject_kwargs(**kwargs)
            return await original_coro(**kwargs)

        return StructuredTool.from_function(
            func=tool.func,
            coroutine=_wrapped_coroutine,
            name=tool.name,
            description=tool.description,
            args_schema=tool.args_schema,
        )
    else:
        original_func = tool.func

        def _wrapped_func(**kwargs: Any) -> Any:
            kwargs = _inject_kwargs(**kwargs)
            return original_func(**kwargs)

        return StructuredTool.from_function(
            func=_wrapped_func,
            name=tool.name,
            description=tool.description,
            args_schema=tool.args_schema,
        )


def bind_secrets_to_tools(
    tools: list[BaseTool],
    resolved: dict[str, str],
) -> list[BaseTool]:
    """Bind resolved secrets to a list of tools.

    Returns a new list with wrapped tools. Unchanged if no secrets are
    declared or no secrets are resolved.
    """
    if not resolved:
        return tools
    return [bind_tool_secrets(t, resolved) for t in tools]
