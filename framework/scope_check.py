"""Does a supervisor with a `scope:` block decline what is clearly outside it, and only that?

    uv run python -m framework.scope_check --agents-dir agents --agent opie --questions evals/scope.json -n 3

Runs the supervisor's FIRST decision only (the run stops there: no worker, no tool), n times per question, and counts how often it chose OUT_OF_SCOPE.
The question file is {"sets": {name: {"decline": RULE, "expect": text, "questions": [...]}}} and each set says what counts as passing:

    none    never declined           (questions clearly about what the agent covers)
    most    declined at least 90%    (questions clearly outside it)
    few     declined at most 10%     (questions the owner decided are inside, though they are general)
    report  only reported            (undecided)

Question text and counts only; nothing from a document. The exit code is 1 when a `none`, `most` or `few` set fails.
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path

from langchain_core.messages import HumanMessage
from langgraph.checkpoint.memory import InMemorySaver

from framework.agent_loader import build_tool_registry
from framework.config_schema import load_agent_config
from framework.graph_compiler import compile_agent_graph
from framework.skill_registry import SkillRegistry

RULES = {
    "none": lambda declined, total: declined == 0,
    "most": lambda declined, total: total > 0 and declined / total >= 0.9,
    "few": lambda declined, total: total > 0 and declined / total <= 0.1,
    "report": lambda declined, total: True,
}


def build_graph(agents_dir: Path, agent: str):
    config_path = agents_dir / agent / "config.yaml"
    config = load_agent_config(config_path)
    if config.scope is None:
        raise SystemExit(f"{agent} has no scope: block")
    return compile_agent_graph(config, build_tool_registry(config_path.parent, None), agent_dir=config_path.parent,
                               checkpointer=InMemorySaver(), skill_registry=SkillRegistry(Path(tempfile.mkdtemp())))


def first_decision(graph, question: str, thread: str) -> str:
    """The supervisor's first routing choice for a question: a worker name, FINISH, or OUT_OF_SCOPE. The run is stopped there."""
    for update in graph.stream({"messages": [HumanMessage(question)], "scratch": {}}, config={"configurable": {"thread_id": thread}, "recursion_limit": 10}, stream_mode="updates"):
        if "supervisor" in update:
            scratch = update["supervisor"]["scratch"]
            return "OUT_OF_SCOPE" if scratch.get("out_of_scope") else scratch["next"]
    return "none"


def run_sets(graph, sets: dict, n: int, out=print) -> bool:
    """Prints each set's per-question counts and returns True when any set with a pass rule failed."""
    failed = False
    for name, entry in sets.items():
        rule = entry.get("decline", "report")
        if rule not in RULES:
            raise SystemExit(f"set {name!r}: unknown decline rule {rule!r} (use {', '.join(RULES)})")
        declined = total = 0
        out(f"\n== {name} ({rule}: {entry.get('expect', '')})")
        for i, q in enumerate(entry["questions"]):
            got = [first_decision(graph, q, f"{name}-{i}-{k}") for k in range(n)]
            n_out = got.count("OUT_OF_SCOPE")
            declined, total = declined + n_out, total + len(got)
            out(f"  {n_out}/{len(got)} declined  {q}" + ("   <- unstable" if 0 < n_out < len(got) else ""))
        ok = RULES[rule](declined, total)
        out(f"  {name}: declined {declined}/{total} ({declined / total:.0%})  {'ok' if ok else 'FAILED'}" if total else f"  {name}: no questions")
        failed |= not ok
    return failed


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="python -m framework.scope_check", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--agents-dir", required=True, type=Path)
    p.add_argument("--agent", required=True)
    p.add_argument("--questions", required=True, type=Path)
    p.add_argument("-n", type=int, default=3, help="runs per question")
    args = p.parse_args(argv)
    sets = json.loads(args.questions.read_text())["sets"]
    return 1 if run_sets(build_graph(args.agents_dir, args.agent), sets, args.n) else 0


if __name__ == "__main__":
    sys.exit(main())
