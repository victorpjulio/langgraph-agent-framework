# langgraph-agent-framework

A no-code, config-driven framework for building and running agents — LangGraph for
orchestration, LangChain for the model-provider layer, so the same agent config can
target Claude, GPT, Gemini, Bedrock, or a local model by editing YAML, not code.

Design rationale, decisions, and the milestone roadmap live in [`PROJECT.md`](PROJECT.md)
— read that first for *why* something is built the way it is. This file is just
orientation and how to run things.

## Status

**v0.1 complete**: config schema + `extends` inheritance, the single-agent ReAct graph
compiler, a model provider layer (Anthropic-only for now), a native tool registry, and
a CLI (`list`/`run`) — all exercised end to end by the `research-lookup` example.
MCP tools, multi-provider fallback, multi-agent topologies, memory/RAG, and serving are
not built yet; see `PROJECT.md`'s milestone table for what's next.

## Quickstart

```bash
uv sync --extra dev --extra examples
uv run pytest tests/ -v

# list the example agents
uv run python -m framework --agents-dir examples/agents list

# run one (needs a real ANTHROPIC_API_KEY — the framework code itself has no
# network dependency until this point, which is why `list` above works without one)
export ANTHROPIC_API_KEY=...
uv run python -m framework --agents-dir examples/agents run research-lookup "what's on example.com?"
```

## Layout

```
framework/        the importable package — this is what gets built/shipped
examples/agents/  worked example agents (config.yaml + a colocated tools.py) —
                  not shipped in the wheel; bring-your-own-agents is the point
tests/            unit + integration tests; no test hits a real provider API
                  or the real network — see PROJECT.md §11 and CLAUDE.md
PROJECT.md        design doc: architecture, decisions, open questions, roadmap
```

Each example agent is its own directory under `examples/agents/<name>/`:
`config.yaml` (required), an optional colocated `tools.py` exposing a `TOOLS` list
of native LangChain tools, and an optional `skills/` directory.
