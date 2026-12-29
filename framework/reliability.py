"""Shared ReliabilityTracker (§14): fed by fallback's error-observation point,
read by the router as a circuit-breaker-style filter.

Only two mechanically-detectable signals feed this, deliberately: API/transport
errors and tool-call schema validation failures. It cannot and does not try to
catch a well-formed-but-wrong answer (the actual `llama3.2:1b` failure mode this
session hit) — that needs a grader call, explicitly out of scope. See docs/design.md
§14 for why "confidence" folds into this rather than being a separate mechanism.

§14 (v0.7): optionally backed by a `Store` (the same one `memory: true` already
uses, a different namespace) for cross-restart/cross-replica persistence — the
"natural fit for `Store` once it exists" this module's own v0.3 docstring named.
`store=None` (the default, and every existing test's shape) keeps the original
in-memory-only-for-this-process behavior exactly as before.
"""

from __future__ import annotations

from collections import deque

from langgraph.store.base import BaseStore

_NAMESPACE = ("reliability",)


def _store_key(provider: str, model: str) -> str:
    return f"{provider}:{model}"


class ReliabilityTracker:
    """Per-(provider, model) rolling outcome counts."""

    def __init__(
        self,
        *,
        window: int = 20,
        open_threshold: float = 0.5,
        min_samples: int = 3,
        store: BaseStore | None = None,
    ) -> None:
        self._window = window
        self._open_threshold = open_threshold
        self._min_samples = min_samples
        self._store = store
        self._outcomes: dict[tuple[str, str], deque[bool]] = {}

    def _deque_for(self, provider: str, model: str) -> deque[bool]:
        """First access for a given (provider, model) in this process seeds
        the in-memory deque from the `Store`, if one is configured and has
        prior history — a fresh process (or another `serve` replica sharing
        a Postgres-backed `Store`) picks up where earlier ones left off,
        rather than starting `is_open()` cold. Every access after the first
        reads the in-memory deque directly, no repeated `Store` round trip."""
        key = (provider, model)
        if key not in self._outcomes:
            initial: list[bool] = []
            if self._store is not None:
                item = self._store.get(_NAMESPACE, _store_key(provider, model))
                if item is not None:
                    initial = item.value.get("outcomes", [])
            self._outcomes[key] = deque(initial, maxlen=self._window)
        return self._outcomes[key]

    def _persist(self, provider: str, model: str) -> None:
        # Correct, not fast — one Store.put() per recorded outcome, same
        # "no batching" shape memory.py's own remember tool already has.
        # No-op entirely when no store is configured (the default).
        if self._store is not None:
            outcomes = self._outcomes[(provider, model)]
            self._store.put(_NAMESPACE, _store_key(provider, model), {"outcomes": list(outcomes)})

    def record_success(self, provider: str, model: str) -> None:
        self._deque_for(provider, model).append(True)
        self._persist(provider, model)

    def record_failure(self, provider: str, model: str) -> None:
        self._deque_for(provider, model).append(False)
        self._persist(provider, model)

    def is_open(self, provider: str, model: str) -> bool:
        """True if this candidate's rolling error rate is over threshold and
        there are enough samples to trust it — i.e. the router should treat it
        as temporarily ineligible rather than permanently excluded or silently
        left in the rotation (§14's circuit-breaker framing)."""
        outcomes = self._deque_for(provider, model)
        if len(outcomes) < self._min_samples:
            return False
        error_rate = 1 - (sum(outcomes) / len(outcomes))
        return error_rate > self._open_threshold
