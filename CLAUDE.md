# langgraph-agent-framework — Development Guide

## Setup

```bash
# Install dependencies (core + dev)
uv sync --extra dev

# Run tests
uv run pytest tests/ -v

# Run a single test file
uv run pytest tests/test_graph_compiler.py -v

# Run an example agent
uv run python -m framework --agents-dir examples/agents list
```

## Project structure

```
framework/          # Importable package (installed via pip)
  config_schema.py  # Agent config validation (Pydantic)
  graph_compiler.py # Compiles config.yaml → LangGraph StateGraph
  model_provider.py # LLM provider resolution + fallback chaining
  tool_registry.py  # Tool resolution (native, MCP, A2A)
  server.py         # FastAPI HTTP server (chat + streaming)
  memory.py         # Long-term memory (remember/recall via LangGraph Store)
  knowledge_base.py # RAG via VectorStore (in_memory, pgvector)
  guidebook.py      # Structured runbooks with confidence-based retrieval
  skill_registry.py # Lazy + inlined skill loading
  authorization.py  # Per-user resource authorization (OIDC)
  observability.py  # LangSmith tracing + OpenTelemetry fallback
  reliability.py    # Cross-agent fallback tracking
tests/              # Test suite (pytest, no external dependencies)
examples/           # Example agents (excluded from the wheel)
docs/design.md      # Architecture reference
```

## Adding a model provider

1. Add the langchain provider package to `[project.dependencies]` in `pyproject.toml`.
2. Add the provider name to the `_PROVIDERS` set in `framework/model_provider.py`.
3. Verify: `Chat<Provider>` is lazy (constructs without credentials) or eager (raises at construction). Tests should account for this.

## Adding a tool

Native tools go in `<agent_dir>/tools.py` as a `TOOLS` list of `@tool` functions:

```python
from langchain_core.tools import tool

@tool
def my_tool(query: str) -> str:
    """What the model sees as the tool description."""
    return do_something(query)

TOOLS = [my_tool]
```

Key gotchas:
- MCP tools are async-only; `_bridge_to_sync` wraps them with `asyncio.run()`.
- `bind_tools()` must happen before `.with_fallbacks()` — the reverse crashes.
- If a tool's return value contains `list[dict]`, each dict needs a `type` key (`"text"`, `"image_url"`, etc.) or LangChain stringifies the whole list.

## Testing

- Model calls are faked with `GenericFakeChatModel` — override `bind_tools` to return `self` for tool-calling tests.
- HTTP calls are faked by monkeypatching the client (`httpx.get`), not the tool.
- `compile_agent_graph()` and `run_agent()` accept a `model=` override for testing.
- MCP stdio subprocesses are the only real network calls in tests.

## Design principles

- **No orchestration code.** Everything is config-driven. The framework compiles YAML into LangGraph.
- **Silent failure is worse than loud failure.** Unimplemented features raise `ValueError` at config-load time, not `NotImplementedError` at runtime.
- **No default services.** This framework never configures a `TracerProvider`, never picks an embedding model, never decides auth. The deploying application makes all those choices.
- **One compile, many requests.** `serve` compiles every agent once at startup, sharing checkpointer and Store across all requests.
