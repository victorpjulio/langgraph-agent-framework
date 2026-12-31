# Contributing to langgraph-agent-framework

Thank you for your interest in contributing! This project is a library, not a hosted product — contributions are welcome for bug fixes, improvements, and new features.

## Getting started

```bash
git clone https://github.com/victorpjulio/langgraph-agent-framework.git
cd langgraph-agent-framework
uv sync --extra dev
uv run pytest tests/ -v
```

## Project structure

```
framework/          # Importable package (pip installable)
tests/              # Test suite (pytest)
examples/           # Example agents (excluded from the wheel)
docs/               # Architecture reference
```

The `framework/` directory is the only thing shipped via pip. All other directories are development scaffolding.

## How to contribute

### Bug fixes

1. Write a failing test that reproduces the bug.
2. Fix the code.
3. Verify all tests pass: `uv run pytest tests/ -v`.

### New features

1. Open an issue first to discuss the feature.
2. Add tests covering the new behavior.
3. Update `PROJECT.md` with the component status.
4. Update `README.md` if the feature changes user-facing configuration.

### Coding conventions

- **No orchestration code.** Everything is config-driven. The framework compiles YAML into LangGraph.
- **Silent failure is worse than loud failure.** Unimplemented features raise `ValueError` at config-load time.
- **No default services.** Never configure a `TracerProvider`, embedding model, or auth strategy inside the framework.
- **Exact version pins** for `langgraph` and `langchain-core` to avoid silent API breakage.
- **One commit per logical change.** Commit messages should be descriptive.

### Testing

- All tests run without real API calls or network access.
- Model calls are faked with `GenericFakeChatModel`.
- HTTP calls are monkeypatched.
- MCP subprocesses are the only real network calls.

## Pull requests

1. Fork and create a feature branch.
2. Make your changes, add tests, ensure all tests pass.
3. Open a PR against `main`.
4. CI will run the full test suite. Green CI is required for merge.

## Code of Conduct

This project follows the [Contributor Covenant Code of Conduct](CODE_OF_CONDUCT.md).
