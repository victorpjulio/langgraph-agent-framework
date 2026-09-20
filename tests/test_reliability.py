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
