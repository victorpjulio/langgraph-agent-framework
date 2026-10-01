"""Tool errors the model can recover from.

By default a tool that raises ends the whole run (`ToolNode` re-raises), which is right for a bug in the tool but wrong
for a model that simply passed a bad argument, such as a path that does not exist. A tool raises `ToolInputError` for
the second kind: the framework turns it into the tool's result, the model reads the message and tries again. Any
other exception still propagates, so real bugs stay loud.
"""

from __future__ import annotations


class ToolInputError(ValueError):
    """The arguments the model supplied are wrong in a way it can fix on its next turn.

    The message is shown to the model verbatim, so make it actionable: say what was wrong and what would be valid
    (for example, the entries that do exist). Subclasses `ValueError` so code already catching that keeps working.
    """


def tool_input_error_message(error: ToolInputError) -> str:
    # ToolNode reads the exception type from this annotation and catches only that type; the return value
    # becomes the ToolMessage content.
    return str(error)
