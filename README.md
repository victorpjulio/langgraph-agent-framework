# langgraph-agent-framework

A config-driven framework for building and running multi-agent systems. One `config.yaml` per agent, compiled into a LangGraph state machine at startup. Supports single-agent ReAct loops, multi-agent supervisor routing, MCP tools, streaming, persistence, and long-term memory.

**Not a hosted product.** The built artifact is a plain Python package — install it with pip or embed it with `import framework`. No Docker image, no managed hosting.

## Quick start

```bash
pip install langgraph-agent-framework
```

Create an agent config:

```yaml
# agents/greeter/config.yaml
name: greeter
model:
  provider: openai
  model: gpt-4o-mini
```

Run it:

```bash
langgraph-agent --agents-dir agents run greeter "say hello"
```

Or serve an HTTP API:

```bash
langgraph-agent --agents-dir agents serve --port 8000
```

Then chat via the web UI at `http://localhost:8000/` or with curl:

```bash
curl -s -X POST http://localhost:8000/agents/greeter/chat \
  -H 'Content-Type: application/json' \
  -d '{"prompt": "say hello"}'
```

## Agent configuration

Each agent is a directory with a `config.yaml`:

```yaml
name: my-agent

# Model — which LLM to use
model:
  provider: openai        # openai, ollama, anthropic
  model: gpt-4o-mini
  # Optional fallback when the primary fails
  fallback_model:
    provider: ollama
    model: qwen3.8

# Graph topology — how the agent operates
graph: single             # single (default) or supervisor

# Tools — what the agent can do
tools:
  - web_fetch             # native tool from tools.py
  - type: mcp             # or MCP server over stdio
    name: my-server
    command: python3
    args: [my_mcp_server.py]

# Long-term memory — remember and recall facts across conversations
memory: true

# Knowledge bases — RAG over documents
knowledge_bases:
  - name: docs
    backend: in_memory    # or pgvector
    embedding:
      provider: openai
      model: text-embedding-3-small
    top_k: 4

# Skills — reusable behavioral patterns
skills:
  agent:
    - execution_planning

# Guidebooks — structured runbooks with confidence-based retrieval
guidebooks:
  - path: guidebooks/runbook.md
    confidence_threshold: 0.90
    retriever:
      name: runbook_index
      backend: in_memory
      embedding:
        provider: openai
        model: text-embedding-3-small
```

## Graph topologies

### `single` (default) — ReAct loop

The agent calls tools until it has enough information to answer.

```yaml
# Optional settings for single-agent tuning
require_tool_use: true    # force tool use on first reply (off by default)
max_tool_calls: 4         # limit tool calls per request
```

### `supervisor` — multi-worker routing

A supervisor agent routes questions to specialized worker agents.

```yaml
graph: supervisor
workers:
  - name: math
    description: Solves math and calculation problems
    config: workers/math.yaml
  - name: research
    description: Searches the web and summarizes findings
    config: workers/research.yaml
```

Optional supervisor settings:

```yaml
default_depth: thorough   # fast or thorough (default: thorough)
max_hops: 3               # max worker hand-offs per question
scope:
  covers: support for our product only
  reply: I can only help with product support questions.
```

## Persistence

### In-memory (default)

Every `run` is stateless. Use `--checkpoint-db` for conversation history:

```bash
langgraph-agent --agents-dir agents run greeter "remember my name is Alice" \
  --checkpoint-db /tmp/convo.db --thread-id user-1

langgraph-agent --agents-dir agents run greeter "what's my name?" \
  --checkpoint-db /tmp/convo.db --thread-id user-1
```

### Postgres (shared across processes)

```bash
langgraph-agent --agents-dir agents serve \
  --checkpoint-db postgresql://user:pass@host:5432/agentdb \
  --store-db postgresql://user:pass@host:5432/agentdb
```

`--store-db` enables long-term memory and vector indexes:

```bash
langgraph-agent --agents-dir agents serve \
  --store-db postgresql://user:pass@host:5432/agentdb \
  --store-index 1536   # dims for vector index
```

## Authentication

```bash
# No auth (default)
langgraph-agent --agents-dir agents serve --port 8000

# API key auth
langgraph-agent --agents-dir agents serve --auth api-key --auth-token <token>

# OIDC (JWT + JWKS)
langgraph-agent --agents-dir agents serve \
  --auth oidc \
  --oidc-issuer https://auth.example.com \
  --oidc-audience my-agents \
  --oidc-jwks-url https://auth.example.com/.well-known/jwks.json
```

With OIDC, long-term memory is scoped per user. Without OIDC, memory is shared across all users.

## Embedding (for memory, knowledge bases, guidebooks)

Specify an embedding provider in the relevant config field:

```yaml
embedding:
  provider: openai
  model: text-embedding-3-small
```

Supported embedding providers: `openai`, `ollama`, `cohere`, `huggingface`, `azure_openai`, `azure_ai`, `mistralai`, `google_vertexai`, `bedrock`.

## Developing

```bash
uv sync --extra dev --extra examples
uv run python -m framework --agents-dir examples/agents list
uv run pytest tests/ -v
```

## API

### Chat (JSON)

```bash
curl -s -X POST http://localhost:8000/agents/<name>/chat \
  -H 'Content-Type: application/json' \
  -d '{"prompt": "hello"}'
```

### Streaming (SSE)

```bash
curl -s -N -X POST http://localhost:8000/agents/<name>/stream \
  -H 'Content-Type: application/json' \
  -d '{"prompt": "hello", "mode": "events"}'
```

Modes: `tokens` (per-token deltas), `steps` (one event per graph step), `events` (structured events including tool calls).

### Agent list

```bash
curl -s http://localhost:8000/agents
```

## Python embedding

```python
from framework.config_schema import load_agent_config
from framework.graph_compiler import compile_agent_graph
from framework.tool_registry import ToolRegistry
from langchain_core.messages import HumanMessage

config = load_agent_config("agents/greeter/config.yaml")
graph = compile_agent_graph(config, ToolRegistry())
result = graph.invoke({"messages": [HumanMessage("say hello")]})
print(result["messages"][-1].content)
```

## Project structure

```
framework/          # Core library (installed as `framework`)
  config_schema.py  # Agent config validation
  graph_compiler.py # Compiles config → LangGraph StateGraph
  model_provider.py # LLM provider resolution + fallback
  tool_registry.py  # Tool resolution (native, MCP, A2A)
  memory.py         # Long-term memory (remember/recall)
  knowledge_base.py # RAG / vector store support
  guidebook.py      # Structured runbooks
  skill_registry.py # Lazy + inlined skill loading
  server.py         # HTTP server (chat + streaming)
  authorization.py  # Per-user resource authorization
  observability.py  # LangSmith + OpenTelemetry fallback
examples/           # Example agents (not shipped with the package)
tests/              # Test suite
docs/design.md      # Architecture reference
```
