"""Shared ReliabilityTracker (§14): fed by fallback's error-observation point,
read by the router as a circuit-breaker-style filter. Owned by neither —
in-memory only for v0 (no cross-restart persistence; a natural fit for §13's
`Store` once it exists, not a v0.3 requirement).

Only two mechanically-detectable signals feed this, deliberately: API/transport
errors and tool-call schema validation failures. It cannot and does not try to
catch a well-formed-but-wrong answer (the actual `llama3.2:1b` failure mode this
session hit) — that needs a grader call, explicitly out of scope. See PROJECT.md
§14 for why "confidence" folds into this rather than being a separate mechanism.
"""

from __future__ import annotations

from collections import deque


class ReliabilityTracker:
    """Per-(provider, model) rolling outcome counts."""

    def __init__(
        self, *, window: int = 20, open_threshold: float = 0.5, min_samples: int = 3
    ) -> None:
        self._window = window
        self._open_threshold = open_threshold
        self._min_samples = min_samples
        self._outcomes: dict[tuple[str, str], deque[bool]] = {}

    def _deque_for(self, provider: str, model: str) -> deque[bool]:
        key = (provider, model)
        if key not in self._outcomes:
            self._outcomes[key] = deque(maxlen=self._window)
        return self._outcomes[key]

    def record_success(self, provider: str, model: str) -> None:
        self._deque_for(provider, model).append(True)

    def record_failure(self, provider: str, model: str) -> None:
        self._deque_for(provider, model).append(False)

    def is_open(self, provider: str, model: str) -> bool:
        """True if this candidate's rolling error rate is over threshold and
        there are enough samples to trust it — i.e. the router should treat it
        as temporarily ineligible rather than permanently excluded or silently
        left in the rotation (§14's circuit-breaker framing)."""
        outcomes = self._outcomes.get((provider, model))
        if outcomes is None or len(outcomes) < self._min_samples:
            return False
        error_rate = 1 - (sum(outcomes) / len(outcomes))
        return error_rate > self._open_threshold
