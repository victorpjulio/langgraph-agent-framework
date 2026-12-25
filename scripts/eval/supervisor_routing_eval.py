#!/usr/bin/env python3
"""Framework-level supervisor routing eval: shared question set, --model override.

The existing `supervisor_routing.py` loads a real agent's config and compiles its
graph (all workers and tools). This script is a **self-contained framework eval**:
it creates a minimal supervisor with two synthetic workers (network, security),
mocks the workers' internal logic, and lets you swap only the supervisor's model
to compare routing accuracy across models.

Usage:

    # Test harness (no real model needed):
    uv run python scripts/eval/supervisor_routing_eval.py --test-model -n 2

    # Specific model:
    uv run python scripts/eval/supervisor_routing_eval.py \
        --model '{"provider":"ollama","model":"qwen3.8","kwargs":{"base_url":"http://localhost:11434/v1"}}' \
        --set heldout -n 5

    # Only heldout questions (never used for tuning):
    uv run python scripts/eval/supervisor_routing_eval.py --model ... --set heldout

    # Use a custom question file:
    uv run python scripts/eval/supervisor_routing_eval.py --model ... --questions /path/to/questions.json

The infrastructure question set lives in evals/questions.json — a shared set
testing whether the supervisor routes to the correct worker (`network` vs
`security`) for domain-appropriate questions.

Why this exists (F-2): before v0.19, each agent measured routing accuracy
against its own questions, but there was no shared set. A prompt fix that
helps one model might break another. This harness lets you compare models
against the same questions, isolating the supervisor's routing decision
from worker answer quality.
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path
from typing import Any
from unittest.mock import patch

from langchain_core.messages import AIMessage, HumanMessage

from framework.config_schema import load_agent_config
from framework.graph_compiler import AgentState, compile_agent_graph
from framework.tool_registry import ToolRegistry


# ---------------------------------------------------------------------------
# Shared infrastructure question set
# ---------------------------------------------------------------------------

INFRASTRUCTURE_QUESTIONS: list[dict[str, str]] = [
    {"q": "How do I check the status of a DNS zone using the Forgejo API?", "expect": "network"},
    {"q": "What's the safest way to rotate API tokens across ten services?", "expect": "security"},
    {"q": "How do I configure a firewall rule to allow only HTTPS traffic?", "expect": "network"},
    {"q": "A deployment failed with a 403 error on a repository endpoint — what should I check?", "expect": "security"},
    {"q": "How do I set up DNS failover between two datacenters?", "expect": "network"},
    {"q": "What's the difference between TLS and mTLS, and when should I use each?", "expect": "security"},
    {"q": "How do I list all active sessions for a user in the Forgejo API?", "expect": "network"},
    {"q": "An employee reported suspicious login activity — what's my first step?", "expect": "security"},
    {"q": "How do I configure rate limiting on a reverse proxy?", "expect": "network"},
    {"q": "What encryption standards should I use for data at rest?", "expect": "security"},
    {"q": "How do I check which services are running on my infrastructure?", "expect": "network"},
    {"q": "A service account key was exposed in a git commit — what do I do?", "expect": "security"},
]


def _get_questions_file() -> Path:
    """Return the path to the shared infrastructure question set."""
    root = Path(__file__).resolve().parent.parent.parent  # framework root
    return root / "evals" / "questions.json"


def _load_questions(path: Path | None) -> list[dict[str, str]]:
    """Load questions from a JSON file or fall back to the built-in set."""
    if path:
        return json.loads(path.read_text())["questions"]
    shared = _get_questions_file()
    if shared.exists():
        return json.loads(shared.read_text())["questions"]
    # Inline fallback
    return [{"q": q["q"], "expect": q["expect"], "set": "infrastructure"}
            for q in INFRASTRUCTURE_QUESTIONS]


# ---------------------------------------------------------------------------
# Agent config builder
# ---------------------------------------------------------------------------

def _build_eval_config(
    agents_dir: Path,
    supervisor_model: dict | None,
) -> AgentConfig:
    """Create a minimal supervisor config with two synthetic workers."""
    workers_dir = agents_dir / "network" / "workers"
    workers_dir.mkdir(parents=True)

    mc = supervisor_model or {"provider": "ollama", "model": "qwen3.8"}
    kw = mc.get("kwargs", {})
    kw_block = ""
    if kw:
        kw_lines = "\n".join(f"    {k}: {v}" for k, v in kw.items())
        kw_block = f"\n  kwargs:\n{kw_lines}"
    (agents_dir / "config.yaml").write_text(
        f"name: eval-supervisor\ngraph: supervisor\n"
        f"model:\n"
        f"  provider: {mc['provider']}\n"
        f"  model: {mc['model']}{kw_block}\n"
        f"workers:\n"
        f"  - name: network\n    config: workers/network.yaml\n"
        f"  - name: security\n    config: workers/security.yaml\n"
    )

    for name in ("network", "security"):
        (workers_dir / f"{name}.yaml").write_text(
            f"name: {name}-worker\n"
            f"graph: single\n"
            f"tools: []\n"
            f"model:\n"
            f"  provider: {mc['provider']}\n"
            f"  model: {mc['model']}{kw_block}\n"
        )

    return load_agent_config(agents_dir / "config.yaml")


# ---------------------------------------------------------------------------
# Synthetic worker graph builder
# ---------------------------------------------------------------------------

def _make_synthetic_graph(checkpointer: Any = None):
    """A single-node graph that returns a canned answer — used to mock workers."""

    def _answer(state: dict[str, Any]) -> dict[str, Any]:
        task = (state.get("scratch") or {}).get("_task", "")
        return {
            "messages": [AIMessage(content=f"Canned answer: {task}")],
            "scratch": {"_worker_done": True},
        }

    from langgraph.graph import END, START, StateGraph

    builder = StateGraph(AgentState)
    builder.add_node("worker", _answer)
    builder.add_edge(START, "worker")
    builder.add_edge("worker", END)
    return builder.compile(checkpointer=checkpointer)


# ---------------------------------------------------------------------------
# Eval helpers
# ---------------------------------------------------------------------------

def get_first_decision(graph, question: str) -> str:
    """Return the `next` from the supervisor's first decision, or '?<node>'."""
    for update in graph.stream({"messages": [HumanMessage(question)]}, stream_mode="updates"):
        for node, value in update.items():
            scratch = value.get("scratch") if isinstance(value, dict) else None
            if isinstance(scratch, dict) and "next" in scratch:
                return str(scratch["next"])
        return "?" + ",".join(update)
    return "?none"


# ---------------------------------------------------------------------------
# Main eval runner
# ---------------------------------------------------------------------------

def run_eval(
    supervisor_model: dict | None = None,
    *,
    questions: list[dict[str, str]] | None = None,
    which_set: str | None = None,
    n: int = 3,
    mock_workers: bool = True,
    checkpointer: Any = None,
    test_mode: bool = False,
) -> dict[str, Any]:
    """Run the supervisor routing eval and return results."""
    questions = questions or _load_questions(None)
    if which_set:
        questions = [q for q in questions if q.get("set") == which_set]
    if not questions:
        sys.exit("no questions selected")

    with tempfile.TemporaryDirectory() as tmp:
        agents_dir = Path(tmp)
        config = _build_eval_config(agents_dir, supervisor_model)
        tool_registry = ToolRegistry()

        # Build the mock function for workers
        mock_fn = lambda *a, **kw: _make_synthetic_graph(checkpointer=None)

        # Decide how to compile the supervisor graph.
        if test_mode:
            # Minimal tool-calling model for testing — always routes to network.
            from langchain_core.messages import AIMessage
            from langchain_core.outputs import ChatGeneration, ChatResult
            from langchain_core.language_models.chat_models import BaseChatModel

            class _AlwaysNetwork(BaseChatModel):
                """Always returns a tool call routing to 'network'."""
                @property
                def _llm_type(self) -> str:
                    return "test-fake"
                def _generate(self, messages, stop=None, **kwargs):
                    return ChatResult(
                        generations=[ChatGeneration(
                            message=AIMessage(
                                content="",
                                tool_calls=[
                                    {"name": "route_to_network", "args": {"task": "test"}, "id": "1"},
                                ],
                            )
                        )]
                    )
                bind_tools = lambda self, tools, **kw: self  # no-op

            fake = _AlwaysNetwork()

            def _mock_resolve(model_config):
                return fake

            with patch("framework.agent_loader.load_and_compile_agent", mock_fn):
                with patch("framework.graph_compiler.resolve_model", _mock_resolve):
                    with patch("framework.model_provider.resolve_model", _mock_resolve):
                        graph = compile_agent_graph(
                            config, tool_registry,
                            model=None, checkpointer=checkpointer,
                            agent_dir=agents_dir,
                        )

        elif mock_workers:
            # Mock workers but use real model for supervisor.
            with patch("framework.agent_loader.load_and_compile_agent", mock_fn):
                graph = compile_agent_graph(
                    config, tool_registry,
                    model=None, checkpointer=checkpointer,
                    agent_dir=agents_dir,
                )

        else:
            # No mocking — use real worker configs (requires --agents-dir setup).
            graph = compile_agent_graph(
                config, tool_registry,
                model=None, checkpointer=checkpointer,
                agent_dir=agents_dir,
            )

        right = total = finish = 0
        for q in questions:
            got_counts: dict[str, int] = {}
            for _ in range(n):
                decision = get_first_decision(graph, q["q"])
                got_counts[decision] = got_counts.get(decision, 0) + 1
            good = sum(c for name, c in got_counts.items() if q["expect"] in name)
            right += good
            total += n
            finish += got_counts.get("FINISH", 0)
            print(f"{good}/{n}  want {q['expect']:14} {json.dumps(got_counts)}  {q['q'][:50]}", flush=True)

        routing_pct = 100 * right / total if total else 0
        finish_pct = 100 * finish / total if total else 0
        print(f"\nfirst routing correct: {right}/{total} = {routing_pct:.0f}%   step-one FINISH: {finish}/{total}")
        print(f"step-one FINISH rate:  {finish_pct:.0f}%")

        return {
            "routing_correct": right,
            "total": total,
            "routing_pct": round(routing_pct, 1),
            "step_one_finish": finish,
            "step_one_finish_pct": round(finish_pct, 1),
            "questions": len(questions),
            "runs_per_question": n,
        }


def main() -> int:
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument(
        "--model",
        default=None,
        help="Supervisor model config as JSON string "
             "(required for real model eval; e.g. "
             "'{\"provider\":\"ollama\",\"model\":\"qwen3.8\",\"kwargs\":{\"base_url\":\"http://localhost:11434/v1\"}}')",
    )
    p.add_argument(
        "--test-model",
        action="store_true",
        help="Use GenericFakeChatModel for testing the harness (no real model needed)",
    )
    p.add_argument(
        "--mock-workers",
        action="store_true",
        default=True,
        help="Use synthetic worker graphs (default: True — only supervisor model varies)",
    )
    p.add_argument(
        "--no-mock-workers",
        action="store_true",
        help="Do NOT mock workers — use real worker agent configs",
    )
    p.add_argument(
        "--questions",
        type=Path,
        default=None,
        help="Custom question file path (JSON with {\"questions\": [...]})",
    )
    p.add_argument(
        "--set",
        dest="which",
        help="Only questions with this set value (e.g. heldout, tuning, infrastructure)",
    )
    p.add_argument(
        "-n",
        type=int,
        default=3,
        help="Runs per question (default 3)",
    )
    args = p.parse_args()

    if not args.model and not args.test_model:
        print("WARNING: no --model specified, defaulting to ollama/qwen3.8 on localhost:11434/v1", file=sys.stderr)
        print("         Provide --model or --test-model to override (see usage above)", file=sys.stderr)
        print(file=sys.stderr)

    supervisor_model = json.loads(args.model) if args.model else None
    mock_workers = not args.no_mock_workers

    questions = _load_questions(args.questions)
    if args.which:
        questions = [q for q in questions if q.get("set") == args.which]
    if not questions:
        sys.exit("no questions selected")

    result = run_eval(
        supervisor_model=supervisor_model,
        questions=questions,
        which_set=args.which,
        n=args.n,
        mock_workers=mock_workers,
        test_mode=args.test_model,
    )

    print(f"\nSummary: routing={result['routing_pct']}%  finish_step1={result['step_one_finish_pct']}%  "
          f"questions={result['questions']}  runs_per={result['runs_per_question']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
