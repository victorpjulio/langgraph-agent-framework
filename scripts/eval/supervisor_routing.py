#!/usr/bin/env python3
"""Measure how a supervisor routes: which worker it picks first for each question, and how often it finishes at step one.

Only the supervisor's *first* decision is read (`graph.stream(..., stream_mode="updates")`, then stop), so a trial costs
one model call, not a whole run. Two numbers matter, and the second is easy to forget:

  * routing: the share of first decisions that name the worker a question should go to;
  * step-one FINISH: the supervisor answering from its own knowledge without asking any worker. A prompt change that
    improves routing can raise this (a description-wording change took it from 0/48 to 4/48), and a step-one FINISH is an
    invented answer. Re-measure it after any wording change.

It must run in the environment that can import the agent's tools (the consumer repo's, not this one's), against a real
model. Questions are JSON, so the numbers in a PROJECT.md can be regenerated:

    cd ../langgraph-agent-libby && export LIBBY_MODEL_API_KEY=... LIBBY_MODEL_BASE_URL=http://localhost:8000/v1 \\
        LIBBY_EMBED_BASE_URL=http://localhost:8000/v1 LIBBY_MEDIA_INDEX_DIR=~/libby-index LIBBY_NAS_ROOT=/some/root
    uv run python ../langgraph-agent-framework/scripts/eval/supervisor_routing.py \\
        --agents-dir agents --agent libby --questions evals/routing.json --set heldout -n 5

Questions file: {"questions": [{"q": "...", "expect": "<worker name, or a substring of it>", "set": "tuning"|"heldout"}]}.
Keep a "heldout" set that wording was never tuned on: a number measured on the tuning questions is optimistic.
"""

from __future__ import annotations

import argparse
import collections
import json
import sys
from pathlib import Path

from langchain_core.messages import HumanMessage

from framework.agent_loader import build_tool_registry
from framework.config_schema import load_agent_config
from framework.graph_compiler import compile_agent_graph


def first_decision(graph, question: str) -> str:
    """The `next` of the supervisor's first decision, or '?<node>' if the first update was not a supervisor's."""
    for update in graph.stream({"messages": [HumanMessage(question)]}, stream_mode="updates"):
        for node, value in update.items():
            scratch = value.get("scratch") if isinstance(value, dict) else None
            if isinstance(scratch, dict) and "next" in scratch:
                return str(scratch["next"])
        return "?" + ",".join(update)
    return "?none"


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--agents-dir", required=True, type=Path)
    p.add_argument("--agent", required=True)
    p.add_argument("--questions", required=True, type=Path)
    p.add_argument("--set", dest="which", help="only questions with this \"set\" value (e.g. heldout)")
    p.add_argument("-n", type=int, default=3, help="runs per question (default 3)")
    p.add_argument(
        "--model",
        default=None,
        help="Supervisor model config as JSON string "
             '(e.g. \'{"provider":"ollama","model":"qwen3.8","kwargs":{"base_url":"http://localhost:11434/v1"}}\')',
    )
    args = p.parse_args()

    questions = json.loads(args.questions.read_text())["questions"]
    if args.which:
        questions = [q for q in questions if q.get("set") == args.which]
    if not questions:
        sys.exit("no questions selected")
    agent_dir = args.agents_dir / args.agent
    supervisor_model = json.loads(args.model) if args.model else None
    graph = compile_agent_graph(
        load_agent_config(agent_dir / "config.yaml"), build_tool_registry(agent_dir, None),
        agent_dir=agent_dir, model=supervisor_model,
    )

    right = total = finish = 0
    for q in questions:
        got = collections.Counter(first_decision(graph, q["q"]) for _ in range(args.n))
        good = sum(c for name, c in got.items() if q["expect"] in name)
        right += good
        total += args.n
        finish += got.get("FINISH", 0)
        print(f"{good}/{args.n}  want {q['expect']:14} {dict(got)}  {q['q'][:50]}", flush=True)
    print(f"\nfirst routing correct: {right}/{total} = {100 * right / total:.0f}%   step-one FINISH: {finish}/{total}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
