"""Tools for the `ops-triage` example agent (PROJECT.md's Decision 4 — the
`businessconnect`-shaped complex example). Every tool here except
`find_root_cause` is a deliberate stub, clearly labeled as one — there's no
real Splunk/TigerGraph/k8s/Kafka/PagerDuty/GitHub backend behind this
example, and the framework's tool registry (§3) treats an arbitrary
computational tool identically to one backed by a real API, so a stub
exercises the same real tool-calling path a live integration would.
"""

from __future__ import annotations

from langchain_core.tools import tool


def find_root_cause(
    active_entities: set[str], adjacency: dict[str, set[str]], max_depth: int = 3
) -> dict:
    """Domain-agnostic correlation core, informed by a real Apple-internal
    alert-correlation pipeline (Kafka ingestion -> TigerGraph topology ->
    PagerDuty status) but not ported from it — only the graph-analysis core
    is domain-agnostic; entity resolution and alert-specific state stay out
    (PROJECT.md's Decision 4). `adjacency[x]` is the set of nodes `x`
    directly depends on (upstream); this function takes plain data, not a
    framework dependency — a real deployment sources `adjacency` from
    `tigergraph_query` or any other topology-shaped tool.

    Algorithm (this project's own, deliberately-designed interpretation of
    the informal description in docs/design.md — not a literal port, since the
    original English spec underdetermines exact tie-breaking/labeling
    rules; documented here rather than left implicit):

    1. Restrict to active entities reachable within `max_depth` hops of
       *some other* active entity via `adjacency` (undirected) — an active
       entity with no active neighbor within range correlates with nothing
       and is excluded from the induced subgraph entirely.
    2. For each active entity in that subgraph, its "active dependencies"
       are `adjacency.get(node, set()) & active_entities`.
    3. Leaves are active entities with *no* active dependencies — nothing
       upstream of them, among what's currently active, is also broken, so
       they're the root-cause candidates.
    4. `fan_in[n]` = how many other active entities have `n` in their own
       active dependencies (how many other active things depend on `n`).
    5. Root causes = leaves, ranked by `fan_in` descending, ties broken by
       name for determinism.
    6. Label:
       - `single_alert` — only one active entity total, nothing to
         correlate.
       - `common_dependency` — exactly one leaf, and `fan_in > 1` for it
         (a shared dependency explaining multiple other active symptoms).
       - `deepest_downstream` — exactly one leaf, `fan_in <= 1` (a single
         dependency chain; the leaf is the deepest active node in it).
       - `ambiguous` — more than one leaf; no single clear cause.

    Returns `{"root_causes": [...], "label": ..., "fan_in": {...}}`.
    """
    if len(active_entities) <= 1:
        return {
            "root_causes": sorted(active_entities),
            "label": "single_alert",
            "fan_in": {},
        }

    def _active_deps(node: str) -> set[str]:
        return adjacency.get(node, set()) & active_entities

    # Step 1: undirected BFS from every active entity, up to max_depth hops,
    # over both directions of adjacency — an entity reachable from another
    # active entity within range stays in the correlation set even if the
    # path between them runs through inactive nodes.
    reverse_adjacency: dict[str, set[str]] = {}
    for node, deps in adjacency.items():
        for dep in deps:
            reverse_adjacency.setdefault(dep, set()).add(node)

    correlated: set[str] = set()
    for start in active_entities:
        frontier = {start}
        seen = {start}
        for _ in range(max_depth):
            next_frontier: set[str] = set()
            for node in frontier:
                neighbors = adjacency.get(node, set()) | reverse_adjacency.get(node, set())
                next_frontier |= neighbors - seen
            if not next_frontier:
                break
            seen |= next_frontier
            frontier = next_frontier
        if seen & active_entities - {start}:
            correlated.add(start)

    if not correlated:
        # No active entity is within range of any other — each is its own
        # island; nothing to correlate, same shape as a single alert.
        return {
            "root_causes": sorted(active_entities),
            "label": "single_alert",
            "fan_in": {},
        }

    # Steps 3-4.
    leaves = [n for n in correlated if not _active_deps(n)]
    fan_in = {n: 0 for n in correlated}
    for node in correlated:
        for dep in _active_deps(node):
            fan_in[dep] = fan_in.get(dep, 0) + 1

    root_causes = sorted(leaves, key=lambda n: (-fan_in.get(n, 0), n))

    if len(leaves) == 1:
        label = "common_dependency" if fan_in.get(leaves[0], 0) > 1 else "deepest_downstream"
    elif len(leaves) > 1:
        label = "ambiguous"
    else:
        # Every correlated node has an active dependency -- a cycle, or a
        # chain whose deepest node fell outside max_depth. Report every
        # correlated node; nothing clearly stands out as a leaf.
        root_causes = sorted(correlated, key=lambda n: (-fan_in.get(n, 0), n))
        label = "ambiguous"

    return {"root_causes": root_causes, "label": label, "fan_in": fan_in}


@tool
def splunk_search(query: str) -> str:
    """STUB — searches Splunk logs. Returns canned results, not a real query."""
    return f"[stub] 3 log lines matched {query!r}: connection timeout, retry exhausted, circuit breaker open."


@tool
def tigergraph_query(entity: str) -> dict:
    """STUB — queries the TigerGraph topology for an entity's dependencies.
    Returns a small canned dependency graph, not a real query."""
    return {
        "entity": entity,
        "adjacency": {
            "checkout-service": ["payments-api"],
            "payments-api": ["ledger-db"],
            "ledger-db": [],
        },
    }


@tool
def k8s_inspect(deployment: str) -> str:
    """STUB — inspects a Kubernetes deployment's pod status. Returns a
    canned status, not a real cluster query."""
    return f"[stub] {deployment}: 2/3 pods Running, 1 pod CrashLoopBackOff (restarts=7)."


@tool
def kafka_lag(topic: str) -> str:
    """STUB — checks consumer lag on a Kafka topic. Returns a canned
    reading, not a real broker query."""
    return f"[stub] {topic}: consumer group lag = 14,203 messages, rising."


@tool
def pagerduty_incidents(service: str) -> str:
    """STUB — lists open PagerDuty incidents for a service. Returns canned
    incidents, not a real API call."""
    return f"[stub] {service}: 1 open incident (SEV-2, triggered 12m ago, unacknowledged)."


@tool
def github_lookup(repo: str, query: str) -> str:
    """STUB — searches a GitHub repo's recent commits/issues. Returns a
    canned result, not a real API call."""
    return f"[stub] {repo}: most recent relevant change — 'fix: increase ledger-db pool size' (3 days ago)."


@tool
def find_root_cause_tool(active_entities: list[str], adjacency: dict[str, list[str]]) -> dict:
    """Correlates a set of currently-active/alerting entities against a
    dependency graph and returns likely root cause(s). `adjacency[x]` lists
    what `x` depends on. Use this once you have both a set of alerting
    entities (e.g. from pagerduty_incidents) and their dependency graph
    (e.g. from tigergraph_query)."""
    return find_root_cause(
        set(active_entities), {k: set(v) for k, v in adjacency.items()}
    )


TOOLS = [
    splunk_search,
    tigergraph_query,
    k8s_inspect,
    kafka_lag,
    pagerduty_incidents,
    github_lookup,
    find_root_cause_tool,
]
