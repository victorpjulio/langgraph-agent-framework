import pytest

from framework.skill_registry import (
    SkillRegistry,
    build_load_skill_tool,
    build_skill_listing,
)


def _write_skill(skills_dir, name, description, body):
    skill_dir = skills_dir / name
    skill_dir.mkdir(parents=True)
    (skill_dir / "SKILL.md").write_text(
        f"---\nname: {name}\ndescription: {description}\n---\n\n{body}\n"
    )


def test_registry_scans_skill_md_files(tmp_path):
    _write_skill(tmp_path, "citation_style", "How to cite sources", "Always cite.")
    _write_skill(tmp_path, "execution_planning", "How to plan work", "Plan first.")

    registry = SkillRegistry(tmp_path)
    resolved = registry.resolve(["citation_style", "execution_planning"])

    assert {s.name for s in resolved} == {"citation_style", "execution_planning"}
    assert registry.read_body("citation_style") == "Always cite."


def test_registry_ignores_directories_without_skill_md(tmp_path):
    (tmp_path / "not_a_skill").mkdir()
    (tmp_path / "not_a_skill" / "README.md").write_text("not a skill file")

    registry = SkillRegistry(tmp_path)

    assert registry.resolve(["not_a_skill"]) == []


def test_resolve_silently_drops_unknown_names_not_an_error(tmp_path):
    """§10: a name absent from the lazy registry isn't (yet) an error — see
    skill_registry.py's module docstring. citation_style-shaped names live
    under the *inlined* tier instead, which this module doesn't resolve."""
    _write_skill(tmp_path, "citation_style", "How to cite sources", "Always cite.")

    registry = SkillRegistry(tmp_path)

    assert registry.resolve(["citation_style", "not_registered_anywhere"]) == [
        registry.resolve(["citation_style"])[0]
    ]


def test_registry_on_missing_dir_resolves_nothing(tmp_path):
    registry = SkillRegistry(tmp_path / "does_not_exist")

    assert registry.resolve(["anything"]) == []


def test_build_skill_listing_names_every_skill_and_description(tmp_path):
    _write_skill(tmp_path, "citation_style", "How to cite sources", "body")
    registry = SkillRegistry(tmp_path)

    listing = build_skill_listing(registry.resolve(["citation_style"]))

    assert "citation_style: How to cite sources" in listing
    assert "load_skill" in listing


def test_load_skill_tool_returns_body_for_allowed_name(tmp_path):
    _write_skill(tmp_path, "citation_style", "How to cite sources", "Always cite.")
    registry = SkillRegistry(tmp_path)
    skills = registry.resolve(["citation_style"])

    tool = build_load_skill_tool(registry, skills)

    assert tool.invoke({"name": "citation_style"}) == "Always cite."


def test_load_skill_tool_rejects_a_name_not_declared_by_this_agent(tmp_path):
    """Deliberately scoped: even if the registry knows about another skill,
    a node only gets load_skill access to names its own config declared."""
    _write_skill(tmp_path, "citation_style", "How to cite sources", "Always cite.")
    _write_skill(tmp_path, "execution_planning", "How to plan work", "Plan first.")
    registry = SkillRegistry(tmp_path)
    only_citation = registry.resolve(["citation_style"])

    tool = build_load_skill_tool(registry, only_citation)

    with pytest.raises(ValueError, match="execution_planning"):
        tool.invoke({"name": "execution_planning"})
