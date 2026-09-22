# Ops-triage guidebook

### Case: checkout or payments failing with database errors

Symptoms: `checkout-service` or `payments-api` erroring, often mentioning
connection timeouts or a circuit breaker. Usually caused by `ledger-db`
running out of connections.

Steps:
1. Run `k8s_inspect` on `ledger-db` to check pod health.
2. Run `kafka_lag` on `ledger-writes` if writes seem delayed rather than
   erroring outright.
3. Check `github_lookup` for recent changes to `ledger-db`'s connection
   pool configuration — a recent pool-size change is a common cause.
4. If multiple services depend on `ledger-db`, use `find_root_cause` with
   the current alerting set and `tigergraph_query`'s adjacency to confirm
   it's a shared-dependency incident (`common_dependency`), not two
   unrelated problems.

### Case: a single service degraded with no clear downstream impact

Symptoms: one service alerting, `pagerduty_incidents` shows exactly one
open incident, no other services affected.

Steps:
1. Run `splunk_search` for the service's own recent error logs.
2. Run `k8s_inspect` on the service's own deployment.
3. This is usually a `single_alert` — don't over-correlate a lone symptom
   against unrelated services.

### Case: many services alerting at once with no obvious common cause

Symptoms: `pagerduty_incidents` shows several open incidents across
unrelated-looking services.

Steps:
1. Run `tigergraph_query` to get the dependency graph for the affected
   services.
2. Run `find_root_cause` with the full alerting set and that adjacency.
3. If the result is `ambiguous`, say so plainly rather than guessing —
   report all candidate root causes, not just the first one.
