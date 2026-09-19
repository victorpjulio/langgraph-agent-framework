# langgraph-agent-framework — Claude Guide

A no-code, config-driven framework for building and running agents. Orientation and
how to run things are in [`README.md`](README.md); architecture, decisions, and the
roadmap are in [`PROJECT.md`](PROJECT.md). This file is the rules for acting, so
there's one place to change when they change — the same split this framework's own
design reference (`claude-agent-framework`) and its parent repo use.

## Never guess a dependency version — resolve it, then pin it

`PROJECT.md`'s "Engineering conventions" call for exact pins on `langgraph` and
`langchain-core`. The first attempt at those pins (written from general knowledge, not
checked) guessed `langgraph==0.2.60` / `langchain-core==0.3.28` — both are now at major
version `1.x`, and the guessed pins failed dependency resolution outright rather than
just being stale. The procedure that actually works: add the dependency **unpinned**,
run `uv sync`, read back what it resolved against live PyPI, *then* pin that exact
version. Never write a version number into `pyproject.toml` you haven't seen `uv`
actually resolve.

## An unbuilt feature raises, it never silently no-ops

Every not-yet-implemented path in this codebase raises `NotImplementedError` naming the
milestone that will add it: non-`anthropic` providers, non-`single` graph types,
`mcp`/`a2a` tool bindings, a configured `fallback_model`. This was a deliberate fix, not
the original design — `fallback_model` initially validated fine and was then silently
never read by anything, which is worse than an error because it looks wired up. If you
add a config field with no execution path yet, either wire a loud check where it's
resolved, or don't add the field until you're building the thing that reads it.

## Agent directory names are not guaranteed valid Python identifiers

`research-lookup` has a hyphen. Tool loading in `framework/cli.py` uses
`importlib.util.spec_from_file_location` against a colocated `<agent-dir>/tools.py` for
exactly this reason — `importlib.import_module` on a dotted path silently can't reach a
directory like that. Don't reintroduce dotted-import assumptions into anything that
walks `examples/agents/*` by name.

## Tests never hit a real provider API or the real network

Model calls are faked with `langchain_core.language_models.fake_chat_models.
GenericFakeChatModel` — note its `bind_tools` raises `NotImplementedError` (inherited
from `BaseChatModel`'s default), so any test exercising a tool-calling loop needs a
trivial subclass overriding `bind_tools` to a no-op. HTTP calls (e.g. `web_fetch`) are
faked by monkeypatching the client call (`httpx.get`), not by mocking the tool itself —
the point is proving the real tool logic against a fake transport, not skipping the
logic. `compile_agent_graph()` and `run_agent()` both accept an optional `model=`
override for exactly this; use it instead of inventing a new seam.

## `examples/` is not shipped — its dependencies aren't core dependencies either

`framework/` is the importable package (`pyproject.toml`'s `[tool.hatch.build.targets.
wheel]`); `examples/` is excluded. A dependency used only by example code (`httpx`, for
`web_fetch`) belongs in the `examples` extra, not the top-level `dependencies` list —
even though it may already be present transitively via another package, which is
fragile to rely on. Declare it explicitly where it's actually used.

## Keep `PROJECT.md` in sync with what's actually built

Sketches in `PROJECT.md` are design targets, not documentation of finished work. When
an implementation detail changes while building something it sketched (the
`research-lookup` example's `fallback_model` field had to be dropped; `web_search`
became `web_fetch`), update the doc in the same pass — it's the thing future work reads
to know what's real.
