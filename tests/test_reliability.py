from framework.reliability import ReliabilityTracker


def test_is_open_false_with_no_data():
    tracker = ReliabilityTracker()
    assert tracker.is_open("anthropic", "claude-sonnet-4-6") is False


def test_is_open_false_below_min_samples_even_if_all_failed():
    tracker = ReliabilityTracker(min_samples=3)
    tracker.record_failure("ollama", "llama3.2:1b")
    tracker.record_failure("ollama", "llama3.2:1b")
    assert tracker.is_open("ollama", "llama3.2:1b") is False


def test_is_open_true_once_error_rate_crosses_threshold():
    tracker = ReliabilityTracker(min_samples=3, open_threshold=0.5)
    tracker.record_failure("ollama", "llama3.2:1b")
    tracker.record_failure("ollama", "llama3.2:1b")
    tracker.record_success("ollama", "llama3.2:1b")
    # 2/3 failed -> error rate 0.667 > 0.5 threshold
    assert tracker.is_open("ollama", "llama3.2:1b") is True


def test_is_open_false_when_mostly_successful():
    tracker = ReliabilityTracker(min_samples=3, open_threshold=0.5)
    tracker.record_success("anthropic", "claude-sonnet-4-6")
    tracker.record_success("anthropic", "claude-sonnet-4-6")
    tracker.record_failure("anthropic", "claude-sonnet-4-6")
    assert tracker.is_open("anthropic", "claude-sonnet-4-6") is False


def test_tracks_candidates_independently():
    tracker = ReliabilityTracker(min_samples=1, open_threshold=0.5)
    tracker.record_failure("ollama", "llama3.2:1b")
    assert tracker.is_open("ollama", "llama3.2:1b") is True
    assert tracker.is_open("anthropic", "claude-sonnet-4-6") is False


def test_rolling_window_forgets_old_outcomes():
    tracker = ReliabilityTracker(window=2, min_samples=1, open_threshold=0.5)
    tracker.record_failure("ollama", "llama3.2:1b")
    tracker.record_success("ollama", "llama3.2:1b")
    tracker.record_success("ollama", "llama3.2:1b")  # pushes the failure out of the window
    assert tracker.is_open("ollama", "llama3.2:1b") is False


def test_persists_outcomes_to_a_real_store():
    """Real InMemoryStore, real store.put()/get() calls — not mocked. A
    second, independent ReliabilityTracker sharing the same Store instance
    (simulating a fresh process, or another serve replica sharing a real
    Postgres-backed Store) sees the first tracker's own recorded history."""
    from langgraph.store.memory import InMemoryStore

    store = InMemoryStore()
    tracker1 = ReliabilityTracker(min_samples=3, open_threshold=0.5, store=store)
    tracker1.record_failure("ollama", "llama3.2:1b")
    tracker1.record_failure("ollama", "llama3.2:1b")
    tracker1.record_success("ollama", "llama3.2:1b")

    tracker2 = ReliabilityTracker(min_samples=3, open_threshold=0.5, store=store)
    assert tracker2.is_open("ollama", "llama3.2:1b") is True


def test_no_store_configured_never_touches_persistence():
    """The default — no store= at all — behaves exactly as before this
    existed: purely in-memory, scoped to one tracker instance."""
    tracker1 = ReliabilityTracker(min_samples=1, open_threshold=0.5)
    tracker1.record_failure("ollama", "llama3.2:1b")

    tracker2 = ReliabilityTracker(min_samples=1, open_threshold=0.5)
    assert tracker2.is_open("ollama", "llama3.2:1b") is False


def test_store_records_are_real_and_readable_directly():
    """Confirms the actual persisted shape via the Store's own real .get(),
    not just round-tripped through another tracker — the exact namespace/
    key/value shape a deployer might want to inspect for real."""
    from langgraph.store.memory import InMemoryStore

    store = InMemoryStore()
    tracker = ReliabilityTracker(store=store)
    tracker.record_success("anthropic", "claude-sonnet-4-6")
    tracker.record_failure("anthropic", "claude-sonnet-4-6")

    item = store.get(("reliability",), "anthropic:claude-sonnet-4-6")
    assert item.value == {"outcomes": [True, False]}


def test_rolling_window_is_respected_after_reloading_from_store():
    """The persisted list can be longer than a differently-configured
    tracker's own window — reloading must still respect *this* tracker's
    maxlen, not blindly replay everything ever persisted."""
    from langgraph.store.memory import InMemoryStore

    store = InMemoryStore()
    wide_tracker = ReliabilityTracker(window=10, store=store)
    for _ in range(5):
        wide_tracker.record_failure("ollama", "llama3.2:1b")

    narrow_tracker = ReliabilityTracker(window=2, min_samples=1, open_threshold=0.5, store=store)
    # Only the two most recent outcomes should survive into the narrower window.
    assert len(narrow_tracker._deque_for("ollama", "llama3.2:1b")) == 2
