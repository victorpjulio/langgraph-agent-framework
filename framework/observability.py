"""Observability (§9, v0.6): LangSmith tracing is a native, zero-code fit for
LangGraph — setting `LANGSMITH_TRACING=true` (or the legacy
`LANGCHAIN_TRACING_V2`) plus an API key makes every graph/model/tool call
trace to LangSmith automatically, via LangChain's own global tracer
registration. Nothing in this module is needed for that path; it exists
purely for the *fallback*.

That fallback is structured logging + real OpenTelemetry spans, active only
when LangSmith tracing isn't configured, so the two mechanisms never
double-instrument the same run. `langsmith_tracing_enabled()` calls the
real, official `langsmith.utils.tracing_is_enabled()` rather than
reimplementing env-var detection — confirmed by reading its own source: it
checks both the `LANGSMITH_*` and legacy `LANGCHAIN_*` namespaces (via
`get_env_var`'s own `namespaces=("LANGSMITH", "LANGCHAIN")` default) plus a
few in-process context overrides. Reusing it means this module can never
drift from whatever LangSmith itself actually checks.

Only the OTel *API* is a core dependency, never the SDK — this framework
calls `get_tracer()`/`start_span()`, which are safe no-ops without a
configured `TracerProvider`. Configuring a real `TracerProvider`/exporter
(console, OTLP, whatever) is the deploying application's decision, the same
"never pick a default silently" posture as every other access/observability
choice in this repo (§15's `Authorizer.fail_open_on_unavailable`, §16's
global MCP policy file).

Real span nesting confirmed by hand, not assumed, against a full compiled
graph (not just an isolated model/tool call): LangGraph's own node
invocations fire `on_chain_start`/`on_chain_end` with a real `name` *keyword
argument* equal to the node's own name — `serialized.get("name")` is often
`None` for LangGraph's internal wrapper `Runnable`s, but the `name` kwarg is
`"agent"`/`"tools"` for this framework's own node names and `"LangGraph"`
for the top-level graph invocation itself. `run_id`/`parent_run_id` are
real, distinct UUIDs forming a genuine call tree matching the graph's own
structure — confirmed by hand, printing the full (non-truncated) UUIDs
through a real compiled single-topology graph with a real tool call.
"""

from __future__ import annotations

import logging
from typing import Any
from uuid import UUID

from langchain_core.callbacks.base import BaseCallbackHandler
from langsmith.utils import tracing_is_enabled
from opentelemetry import trace
from opentelemetry.trace import Span, Status, StatusCode

logger = logging.getLogger("framework.observability")

_tracer = trace.get_tracer("langgraph-agent-framework")


def langsmith_tracing_enabled() -> bool:
    """The real `langsmith` helper — see this module's own docstring for why
    this isn't reimplemented."""
    return bool(tracing_is_enabled())


class ObservabilityCallbackHandler(BaseCallbackHandler):
    """One real OTel span per chain/llm/tool run, correctly nested via
    `run_id`/`parent_run_id`, plus a structured log line per start/end/error.
    Meant to be attached only when `langsmith_tracing_enabled()` is
    `False` — see `build_observability_callbacks()`."""

    def __init__(self) -> None:
        self._spans: dict[UUID, Span] = {}

    def _start_span(self, name: str, run_id: UUID, parent_run_id: UUID | None, kind: str) -> None:
        parent_span = self._spans.get(parent_run_id) if parent_run_id is not None else None
        context = trace.set_span_in_context(parent_span) if parent_span is not None else None
        span = _tracer.start_span(name, context=context)
        self._spans[run_id] = span
        logger.info(
            "%s start: %s", kind, name,
            extra={"otel_kind": kind, "otel_name": name, "run_id": str(run_id)},
        )

    def _end_span(self, run_id: UUID, *, error: BaseException | None = None) -> None:
        span = self._spans.pop(run_id, None)
        if span is None:
            return
        if error is not None:
            span.record_exception(error)
            span.set_status(Status(StatusCode.ERROR, str(error)))
            logger.info("error: %s", error, extra={"run_id": str(run_id), "error": str(error)})
        else:
            logger.info("end", extra={"run_id": str(run_id)})
        span.end()

    def on_chain_start(
        self, serialized, inputs, *, run_id, parent_run_id=None, tags=None, metadata=None, **kwargs: Any
    ) -> None:
        name = kwargs.get("name") or (serialized or {}).get("name") or "chain"
        self._start_span(name, run_id, parent_run_id, "chain")

    def on_chain_end(self, outputs, *, run_id, parent_run_id=None, **kwargs: Any) -> None:
        self._end_span(run_id)

    def on_chain_error(self, error, *, run_id, parent_run_id=None, **kwargs: Any) -> None:
        self._end_span(run_id, error=error)

    def _on_model_start(self, serialized, run_id, parent_run_id, **kwargs: Any) -> None:
        name = kwargs.get("name") or (serialized or {}).get("name") or "chat_model"
        self._start_span(name, run_id, parent_run_id, "llm")

    def on_llm_start(
        self, serialized, prompts, *, run_id, parent_run_id=None, tags=None, metadata=None, **kwargs: Any
    ) -> None:
        self._on_model_start(serialized, run_id, parent_run_id, **kwargs)

    def on_chat_model_start(
        self, serialized, messages, *, run_id, parent_run_id=None, tags=None, metadata=None, **kwargs: Any
    ) -> None:
        self._on_model_start(serialized, run_id, parent_run_id, **kwargs)

    def on_llm_end(self, response, *, run_id, parent_run_id=None, tags=None, **kwargs: Any) -> None:
        self._end_span(run_id)

    def on_llm_error(self, error, *, run_id, parent_run_id=None, tags=None, **kwargs: Any) -> None:
        self._end_span(run_id, error=error)

    def on_tool_start(
        self, serialized, input_str, *, run_id, parent_run_id=None, tags=None, metadata=None, inputs=None,
        **kwargs: Any,
    ) -> None:
        name = kwargs.get("name") or (serialized or {}).get("name") or "tool"
        self._start_span(name, run_id, parent_run_id, "tool")

    def on_tool_end(self, output, *, run_id, parent_run_id=None, **kwargs: Any) -> None:
        self._end_span(run_id)

    def on_tool_error(self, error, *, run_id, parent_run_id=None, **kwargs: Any) -> None:
        self._end_span(run_id, error=error)


def build_observability_callbacks() -> list[BaseCallbackHandler]:
    """`[]` when LangSmith tracing is active — attaching this handler too
    would double-instrument every run for no benefit, since LangSmith's own
    tracer is a separate, already-global mechanism this module doesn't
    control. The caller merges this into whichever `config={"callbacks":
    [...]}` list it's already building per invocation (`cli.py`'s
    `run_agent`, `server.py`'s chat/stream endpoints) — callbacks set at the
    top-level `.invoke()`/`.stream()` call propagate to every nested model/
    tool call inside the graph, so no change to `compile_agent_graph`
    itself is needed."""
    if langsmith_tracing_enabled():
        return []
    return [ObservabilityCallbackHandler()]
