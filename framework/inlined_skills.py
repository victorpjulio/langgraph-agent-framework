"""Inlined skill tiers (§10) — agent-local and repo-root-common skills,
string-concatenated into a node's system prompt at graph-build time, no tool
call involved. Distinct from `framework/skill_registry.py`'s *lazy* tier
(`SKILL.md` under `<skills_dir>/<name>/`, fetched on demand via `load_skill`)
— and checked *after* it, never before: a name found in the lazy registry is
tool-callable only, never also inlined (confirmed in docs/design.md §10).

Two of the three locations §10 names are wired up here:
- `<agent_dir>/skills/*.md|.py` (agent-local)
- `<skills_dir>/*.md|.py` (repo-root common — the *same* directory the lazy
  tier scans for `<name>/SKILL.md` subdirectories, distinguished by shape: a
  flat file here, a subdirectory there)

The third, `tools/<tool>/skills/*.md|.py` (per-tool), is **not** wired up —
deliberately, not an oversight. This framework has no first-class, shared,
named "tool" directory to hang a skill off of: a native tool is either a
colocated `<agent_dir>/tools.py` function (no shared identity across agents)
or an external MCP/A2A binding (no local files at all). Inventing a
`tools/<name>/` convention just to give this one tier somewhere to live
would be structure the rest of the framework doesn't use, not a real gap
being filled — revisit only if an actual per-tool skill need shows up.

`.md` files use the same frontmatter shape as the lazy tier's `SKILL.md`
(`name` + `description`, then a body) — a name is required so `config.
skills.agent` can address it and first-match-wins precedence can work.
`.py` files export module-level `NAME: str` and `BODY: str`.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import yaml
from langchain_core.messages import SystemMessage

_SUPPORTED_SUFFIXES = (".md", ".py")


def _parse_md_skill(path: Path) -> tuple[str, str]:
    text = path.read_text()
    if not text.startswith("---"):
        raise ValueError(f"{path} has no YAML frontmatter (must start with '---')")
    _, frontmatter, body = text.split("---", 2)
    meta = yaml.safe_load(frontmatter)
    return meta["name"], body.strip()


def _parse_py_skill(path: Path) -> tuple[str, str]:
    spec = importlib.util.spec_from_file_location(f"inlined_skill_{path.stem}", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)  # type: ignore[union-attr]
    return module.NAME, module.BODY


def _scan_dir_for_name(directory: Path, name: str) -> str | None:
    if not directory.is_dir():
        return None
    for path in sorted(directory.iterdir()):
        # is_dir() specifically excludes the lazy tier's <name>/SKILL.md
        # subdirectories when directory is the shared repo-root skills_dir —
        # confirmed by hand this is the only thing distinguishing the two
        # tiers when they live in the same physical directory.
        if path.is_dir() or path.suffix not in _SUPPORTED_SUFFIXES:
            continue
        skill_name, body = (
            _parse_md_skill(path) if path.suffix == ".md" else _parse_py_skill(path)
        )
        if skill_name == name:
            return body
    return None


def resolve_inlined_skill(
    name: str, *, agent_dir: Path | None, skills_dir: Path | str
) -> str | None:
    """First match wins: agent-local, then repo-root common — see the module
    docstring for why the per-tool tier isn't checked here at all."""
    if agent_dir is not None:
        found = _scan_dir_for_name(agent_dir / "skills", name)
        if found is not None:
            return found
    return _scan_dir_for_name(Path(skills_dir), name)


def build_inlined_skill_message(
    names: list[str], *, agent_dir: Path | None, skills_dir: Path | str
) -> SystemMessage | None:
    """Concatenates every resolved skill's body, headed by its name, into one
    `SystemMessage` — inlined content has no "listing vs. full body" split
    the way the lazy tier does; there's nothing to load on demand, it's
    always there. A name resolving to nothing (in neither tier) is silently
    dropped, matching `SkillRegistry.resolve()`'s own precedent."""
    sections = [
        f"## {name}\n{body}"
        for name in names
        if (body := resolve_inlined_skill(name, agent_dir=agent_dir, skills_dir=skills_dir))
        is not None
    ]
    return SystemMessage("\n\n".join(sections)) if sections else None
