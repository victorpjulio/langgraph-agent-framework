"""Turns a graph's `updates` stream into the small set of events the chat UI draws.

The raw stream is not fit to show: a supervisor's decisions are structured output (`{"next": ..., "task": ...}`), and on
FINISH that `task` *is* the final answer, so a UI that prints model tokens shows JSON and never a clean answer. Here each
update becomes one of:

    route        the supervisor handed a task to a worker          {worker, task}
    tool_start   a tool call was requested                         {id, name, args, worker}
    tool_end     that call returned                                {id, name, ok, content, worker}
    worker_note  a worker's own closing text (not the answer)      {worker, content}
    answer       the reply for the user                            {content}
    sources      files cited by the answer (emitted with answer)    {items}
    interrupt    the run paused for approval                       {value}

`worker` is the innermost supervisor worker the event happened inside (`dnswatch`, not the `network` that contains it),
or None at the top level. Pure functions over message objects, so it is tested without a server or a model.

Nesting is where a naive translation breaks, found by running a three-level agent: when a subgraph finishes it reports
its *entire* message history to its parent as one update, and so does each ancestor in turn. Every tool call and note
then appears once per level. Two defences: a message already emitted (by id) is never emitted again, and an update
that is just a known subgraph reporting under its own name is skipped.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Iterator

from langchain_core.messages import AIMessage, BaseMessage, ToolMessage

from framework.file_links import candidates_from

_MAX_RESULT_CHARS = 4000  # a tool result can be a whole file; the UI shows a preview, not the megabytes


def _text(content: Any) -> str:
    """Message content as text: a plain string, or the text parts of a block list."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(p.get("text", "") if isinstance(p, dict) else str(p) for p in content)
    return "" if content is None else str(content)


def _clip(text: str) -> str:
    if len(text) <= _MAX_RESULT_CHARS:
        return text
    return text[:_MAX_RESULT_CHARS] + f"\n… ({len(text) - _MAX_RESULT_CHARS} more characters not shown)"


@dataclass
class EventTranslator:
    """Holds the little state the translation needs across updates of one run."""

    subgraphs_seen: set[str] = field(default_factory=set)
    emitted: set[str] = field(default_factory=set)  # ids of messages already turned into events
    answered: bool = False
    interrupted: bool = False  # a paused run is a complete stream even though it gave no answer
    last_note: str = ""
    found_paths: dict[str, int | None] = field(default_factory=dict)  # {path: page} from every tool result seen, for file links
    agent: str = ""  # top-level agent name; set in translate() from namespace[0] if not provided
    linker: Any = None  # FileLinker instance (optional; passed from the server)

    def _compute_sources(self, answer_text: str) -> list[dict]:
        """Compute sources events from found_paths and answer text. Never raises."""
        if self.linker is None:
            return []
        try:
            items = self.linker.sources(self.agent, self.found_paths, answer_text)
            return [{"event": "sources", "data": json.dumps({"items": items})}] if items else []
        except Exception:
            return []

    def translate(self, namespace: tuple[str, ...], update: dict[str, Any]) -> Iterator[tuple[str, dict]]:
        names = [part.split(":", 1)[0] for part in namespace]
        self.subgraphs_seen.update(names)
        # namespace[0] is the top-level agent name; propagate it to route events
        # so callers can distinguish agent-level routing from nested supervisor decisions
        self.agent = self.agent or (names[0] if names else "")
        worker = names[-1] if names else None  # the innermost worker; None at the top level
        for node, value in update.items():
            if node == "__interrupt__":
                if self.interrupted:
                    continue  # one pause is reported by every level it passes through; show it once
                interrupts = value if isinstance(value, (list, tuple)) else [value]
                self.interrupted = True
                for item in interrupts:
                    yield "interrupt", {"value": getattr(item, "value", item)}
                continue
            # A subgraph reports its messages to its parent as one update under its own name, at every level. Its
            # tool calls and text were already seen as they happened inside it, so skip the repeat.
            if node in self.subgraphs_seen:
                continue
            messages = value.get("messages") if isinstance(value, dict) else None
            if not messages:
                continue
            scratch = value.get("scratch") if isinstance(value, dict) else None
            yield from self._messages(worker, node, messages, scratch)

    def _messages(self, worker, node, messages, scratch) -> Iterator[tuple[str, dict]]:
        if isinstance(messages, BaseMessage):
            messages = [messages]
        for message in messages:
            if message.id is not None:
                if message.id in self.emitted:
                    continue
                self.emitted.add(message.id)
            if isinstance(message, ToolMessage):
                text_content = _text(message.content)
                # Unwrap ToolResult string: ToolResult(success=True, data='...') -> data
                if text_content.startswith("ToolResult(") and "data='" in text_content:
                    try:
                        import re
                        m = re.search(r"data='(.*?)'", text_content, re.DOTALL)
                        if m:
                            text_content = m.group(1)
                    except Exception:
                        pass
                for path, page in candidates_from(text_content).items():
                    self.found_paths.setdefault(path, page)
                yield "tool_end", {
                    "id": message.tool_call_id,
                    "name": message.name or "",
                    "ok": getattr(message, "status", "success") != "error",
                    "content": _clip(_text(message.content)),
                    "worker": worker,
                }
            elif isinstance(message, AIMessage):
                for call in message.tool_calls:
                    yield "tool_start", {
                        "id": call.get("id"),
                        "name": call["name"],
                        "args": call.get("args", {}),
                        "worker": worker,
                    }
                if message.tool_calls:
                    continue
                text = _text(message.content).strip()
                if node == "supervisor" and scratch is not None:
                    chosen = scratch.get("next")
                    if chosen not in (None, "FINISH"):
                        route_event = {"worker": chosen, "task": text}
                        if self.agent:  # only include agent when set (non-empty)
                            route_event["agent"] = self.agent
                        yield "route", route_event  # a hand-off, at any depth
                    elif worker is None:
                        self.answered = True
                        yield "answer", {"content": text}
                        # Emit sources immediately as part of the stream
                        for extra in self._compute_sources(text):
                            yield extra
                    elif text:  # a nested supervisor finishing is that worker's report, not the answer
                        self.last_note = text
                        yield "worker_note", {"worker": worker, "content": text}
                elif worker is None:
                    self.answered = True  # a single-graph agent's own reply is the answer
                    yield "answer", {"content": text}
                    # Emit sources immediately as part of the stream
                    for extra in self._compute_sources(text):
                        yield extra
                elif text:
                    self.last_note = text
                    yield "worker_note", {"worker": worker, "content": text}


def sse(event: str, payload: dict) -> dict:
    """The dict `sse_starlette` turns into one `event:`/`data:` block."""
    return {"event": event, "data": json.dumps(payload, default=str)}
