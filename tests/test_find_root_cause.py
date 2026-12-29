import importlib.util
from pathlib import Path

_TOOLS_PATH = Path(__file__).parent.parent / "examples" / "ops-triage" / "consumer" / "ops-triage" / "tools.py"
_spec = importlib.util.spec_from_file_location("ops_triage_tools", _TOOLS_PATH)
_tools_module = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_tools_module)
find_root_cause = _tools_module.find_root_cause


def test_single_active_entity_is_single_alert():
    result = find_root_cause({"checkout-service"}, {})

    assert result == {"root_causes": ["checkout-service"], "label": "single_alert", "fan_in": {}}


def test_two_unrelated_active_entities_correlate_to_nothing():
    """Neither is within max_depth of the other in the dependency graph at
    all -- they're independent alerts, not a correlated incident."""
    adjacency = {"a": {"x"}, "b": {"y"}}

    result = find_root_cause({"a", "b"}, adjacency)

    assert result["label"] == "single_alert"
    assert result["root_causes"] == ["a", "b"]


def test_simple_chain_finds_the_deepest_active_node_as_root():
    """checkout-service -> payments-api -> ledger-db, all three alerting.
    ledger-db has no active dependency of its own -- it's the one leaf,
    and nothing else active depends on it directly (fan_in <= 1), so this
    is a single dependency chain, not a shared-dependency fan-out."""
    adjacency = {
        "checkout-service": {"payments-api"},
        "payments-api": {"ledger-db"},
        "ledger-db": set(),
    }
    active = {"checkout-service", "payments-api", "ledger-db"}

    result = find_root_cause(active, adjacency)

    assert result["root_causes"] == ["ledger-db"]
    assert result["label"] == "deepest_downstream"
    assert result["fan_in"]["ledger-db"] == 1


def test_shared_dependency_fanning_out_is_common_dependency():
    """checkout-service and orders-service both depend directly on
    ledger-db; all three are alerting. ledger-db is the one leaf, and TWO
    other active entities depend on it -- a shared dependency explaining
    both symptoms, not a single linear chain."""
    adjacency = {
        "checkout-service": {"ledger-db"},
        "orders-service": {"ledger-db"},
        "ledger-db": set(),
    }
    active = {"checkout-service", "orders-service", "ledger-db"}

    result = find_root_cause(active, adjacency)

    assert result["root_causes"] == ["ledger-db"]
    assert result["label"] == "common_dependency"
    assert result["fan_in"]["ledger-db"] == 2


def test_two_independent_leaves_within_the_same_correlated_set_is_ambiguous():
    """a and b both depend on shared-hub, but shared-hub itself is NOT
    active -- a and b are correlated with each other (within max_depth via
    shared-hub) but each has no *active* dependency of its own, so both
    are leaves: two equally-plausible root candidates, genuinely
    ambiguous."""
    adjacency = {
        "a": {"shared-hub"},
        "b": {"shared-hub"},
        "shared-hub": set(),
    }
    active = {"a", "b"}

    result = find_root_cause(active, adjacency)

    assert set(result["root_causes"]) == {"a", "b"}
    assert result["label"] == "ambiguous"


def test_root_causes_ranked_by_fan_in_descending_then_name():
    adjacency = {
        "svc-a": {"hub"},
        "svc-b": {"hub"},
        "svc-c": {"hub2"},
        "hub": set(),
        "hub2": set(),
    }
    active = {"svc-a", "svc-b", "svc-c", "hub", "hub2"}

    result = find_root_cause(active, adjacency)

    # hub has fan_in 2 (svc-a, svc-b), hub2 has fan_in 1 (svc-c) -- hub
    # ranks first despite "hub2" > "hub" alphabetically.
    assert result["root_causes"][0] == "hub"
    assert result["label"] == "ambiguous"  # two leaves: hub and hub2


def test_max_depth_excludes_entities_too_far_apart():
    """A long chain where the two active entities are more hops apart than
    max_depth -- they don't correlate, same as being on separate branches."""
    adjacency = {"a": {"b"}, "b": {"c"}, "c": {"d"}, "d": {"e"}, "e": set()}

    result = find_root_cause({"a", "e"}, adjacency, max_depth=1)

    assert result["label"] == "single_alert"
    assert result["root_causes"] == ["a", "e"]
