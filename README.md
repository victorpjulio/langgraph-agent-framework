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

# run one — needs a real credential for whichever provider(s) the agent's
# config.yaml names; research-lookup's fallback_model is a local ollama model,
# so it still answers even with no ANTHROPIC_API_KEY set, just from the fallback
export ANTHROPIC_API_KEY=...
uv run python -m framework --agents-dir examples/agents run research-lookup "what's on example.com?"

# persist a conversation across separate runs — same --thread-id resumes it
uv run python -m framework --agents-dir examples/agents run local-echo "remember: 42" \
  --checkpoint-db /tmp/convo.db --thread-id demo
uv run python -m framework --agents-dir examples/agents run local-echo "what did I say to remember?" \
  --checkpoint-db /tmp/convo.db --thread-id demo

# a multi-agent supervisor (graph: supervisor) routing to one of several
# workers — triage-supervisor is entirely local, no credential needed
uv run python -m framework --agents-dir examples/agents run triage-supervisor "What is 15% of 40?"

# run the test suite
uv run pytest tests/ -v
```
