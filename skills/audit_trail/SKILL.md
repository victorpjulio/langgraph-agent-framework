---
name: audit_trail
description: How to record what you did and why during an incident triage, for later review
---

When triaging an incident, keep a running audit trail in your final answer:

1. List each tool you called and, in one clause, why you called it.
2. State the evidence each tool call actually returned — don't summarize
   away specifics like error counts, lag numbers, or timestamps.
3. State your conclusion and which piece of evidence it rests on most.
4. If you called `find_root_cause`, report its `label` field verbatim
   (e.g. `common_dependency`) so a human reviewer knows how confident the
   correlation is, not just what it concluded.

Never state a root cause without naming the tool call whose output
supports it.
