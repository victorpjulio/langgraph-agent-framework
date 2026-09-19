# langgraph-agent-framework

A no-code, config-driven framework for building and running agents — LangGraph for
orchestration, LangChain for the model-provider layer, so the same agent config can
target Claude, GPT, Gemini, Bedrock, or a local model by editing YAML, not code.

Each agent is a directory: `config.yaml` (model, tools, graph topology, skills), an
optional colocated `tools.py` exposing a `TOOLS` list of native LangChain tools, and an
optional `skills/` directory. This framework ships no agents of its own — bring your
own under an `agents/` (or `examples/agents/`) directory.

Architecture, design decisions, and the roadmap live in [`PROJECT.md`](PROJECT.md).

## Usage

```bash
uv sync --extra dev --extra examples

# list agents under a directory of <name>/config.yaml subdirectories
uv run python -m framework --agents-dir examples/agents list

# run one (needs ANTHROPIC_API_KEY set — only the primary provider is supported today)
export ANTHROPIC_API_KEY=...
uv run python -m framework --agents-dir examples/agents run research-lookup "what's on example.com?"

# run the test suite
uv run pytest tests/ -v
```
