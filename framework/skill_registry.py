"""Lazy skill tier (§10) — a `SkillRegistry` scans `<skills_dir>/<name>/SKILL.md`
at graph-compile time and keeps only each skill's frontmatter (`name` +
`description`) in context; the full body is fetched on demand via one
generic `load_skill` tool bound to any node whose `config.skills.agent`
names it — confirmed cheap and provider-agnostic since it's a plain
LangChain tool, not a CLI-native feature.

Distinct from the *inlined* tiers (agent-local/per-tool/common `*.md|.py`,
always string-inlined into the system prompt at build time) — not built
yet. A name in `config.skills.agent` that isn't found in this registry is
left unresolved for now, not an error: `examples/agents/research-lookup`'s
`citation_style` lives under the agent-local *inlined* path
(`examples/agents/research-lookup/skills/citation_style.md`), not this
tier's `skills/<name>/SKILL.md` shape, and its own config comment already
says it's "parsed but not yet loaded" — this module doesn't change that.
Once the inlined tiers land, an unresolved name should probably become a
real error; don't add that check before there's a second tier for a name
to legitimately fall through to.
"""

from __future__ import annotations

from pathlib import Path

import yaml
from langchain_core.tools import StructuredTool
from pydantic import BaseModel


class SkillMeta(BaseModel):
    name: str
    description: str
    path: Path


def _parse_skill_md(path: Path) -> SkillMeta:
    text = path.read_text()
    if not text.startswith("---"):
        raise ValueError(f"{path} has no YAML frontmatter (must start with '---')")
    _, frontmatter, _body = text.split("---", 2)
    meta = yaml.safe_load(frontmatter)
    return SkillMeta(name=meta["name"], description=meta["description"], path=path)


class SkillRegistry:
    """Scans once at construction — confirmed by hand this matches the
    framework's existing "resolve once at compile time, not per turn"
    pattern (tools, knowledge bases, and guidebooks all do the same)."""

    def __init__(self, skills_dir: Path | str):
        self.skills_dir = Path(skills_dir)
        self._skills: dict[str, SkillMeta] = {}
        if not self.skills_dir.is_dir():
            return
        for entry in sorted(self.skills_dir.iterdir()):
            skill_md = entry / "SKILL.md"
            if skill_md.is_file():
                meta = _parse_skill_md(skill_md)
                self._skills[meta.name] = meta

    def resolve(self, names: list[str]) -> list[SkillMeta]:
        """Only names actually present in this registry — see the module
        docstring for why an unresolved name isn't (yet) an error."""
        return [self._skills[n] for n in names if n in self._skills]

    def read_body(self, name: str) -> str:
        text = self._skills[name].path.read_text()
        _, _frontmatter, body = text.split("---", 2)
        return body.strip()


def build_skill_listing(skills: list[SkillMeta]) -> str:
    """One line per skill — name + description, no bodies. This, plus a
    bound `load_skill` tool, is the entire lazy tier: everything else is
    the model's own judgment about when a skill applies."""
    lines = "\n".join(f"- {s.name}: {s.description}" for s in skills)
    return (
        "Available skills (call load_skill with one of these exact names for "
        f"full instructions):\n{lines}"
    )


def build_load_skill_tool(registry: SkillRegistry, skills: list[SkillMeta]) -> StructuredTool:
    """One generic tool per node, not one per skill — docs/design.md §10: "one
    generic load_skill(name: str) tool bound to it." Deliberately scoped to
    only the names this node actually declared, not every name in the
    registry — an agent shouldn't be able to pull in a skill it never asked
    for just because some other agent's config happens to name one."""
    allowed = {s.name for s in skills}

    def _load_skill(name: str) -> str:
        if name not in allowed:
            raise ValueError(
                f"skill {name!r} is not available to this agent; available: {sorted(allowed)}"
            )
        return registry.read_body(name)

    return StructuredTool.from_function(
        func=_load_skill,
        name="load_skill",
        description=(
            "Load the full instructions for one of this agent's available skills "
            "— see the skill listing in your system prompt for names and descriptions."
        ),
    )
