import pytest

from framework.inlined_skills import build_inlined_skill_message, resolve_inlined_skill


def _write_md_skill(directory, filename, name, description, body):
    directory.mkdir(parents=True, exist_ok=True)
    (directory / filename).write_text(
        f"---\nname: {name}\ndescription: {description}\n---\n\n{body}\n"
    )


def _write_py_skill(directory, filename, name, body):
    directory.mkdir(parents=True, exist_ok=True)
    (directory / filename).write_text(f"NAME = {name!r}\nBODY = {body!r}\n")


def test_resolves_agent_local_md_skill(tmp_path):
    agent_dir = tmp_path / "my-agent"
    _write_md_skill(
        agent_dir / "skills", "citation_style.md", "citation_style", "how to cite", "Cite it."
    )

    found = resolve_inlined_skill("citation_style", agent_dir=agent_dir, skills_dir=tmp_path / "skills")

    assert found == "Cite it."


def test_resolves_repo_root_common_md_skill_when_no_agent_local_match(tmp_path):
    skills_dir = tmp_path / "skills"
    _write_md_skill(skills_dir, "shared.md", "shared_style", "shared", "Shared body.")

    found = resolve_inlined_skill(
        "shared_style", agent_dir=tmp_path / "some-agent", skills_dir=skills_dir
    )

    assert found == "Shared body."


def test_agent_local_wins_over_common_when_both_declare_the_same_name(tmp_path):
    agent_dir = tmp_path / "my-agent"
    skills_dir = tmp_path / "skills"
    _write_md_skill(agent_dir / "skills", "x.md", "shared_name", "d", "agent-local body")
    _write_md_skill(skills_dir, "y.md", "shared_name", "d", "common body")

    found = resolve_inlined_skill("shared_name", agent_dir=agent_dir, skills_dir=skills_dir)

    assert found == "agent-local body"


def test_resolves_py_skill(tmp_path):
    agent_dir = tmp_path / "my-agent"
    _write_py_skill(agent_dir / "skills", "dynamic.py", "dynamic_skill", "Dynamic body.")

    found = resolve_inlined_skill(
        "dynamic_skill", agent_dir=agent_dir, skills_dir=tmp_path / "skills"
    )

    assert found == "Dynamic body."


def test_lazy_tier_subdirectories_in_the_shared_skills_dir_are_not_picked_up_as_flat_common_skills(
    tmp_path,
):
    """The repo-root skills_dir is shared with the lazy tier's <name>/SKILL.md
    layout — a subdirectory there must never be mistaken for a flat inlined
    file, confirmed by hand this is exactly what distinguishes the two."""
    skills_dir = tmp_path / "skills"
    lazy_dir = skills_dir / "execution_planning"
    _write_md_skill(lazy_dir, "SKILL.md", "execution_planning", "d", "lazy body")

    found = resolve_inlined_skill("execution_planning", agent_dir=None, skills_dir=skills_dir)

    assert found is None


def test_unresolved_name_is_not_an_error(tmp_path):
    assert resolve_inlined_skill("nope", agent_dir=None, skills_dir=tmp_path / "skills") is None


def test_build_inlined_skill_message_concatenates_every_resolved_body(tmp_path):
    skills_dir = tmp_path / "skills"
    _write_md_skill(skills_dir, "a.md", "skill_a", "d", "body a")
    _write_md_skill(skills_dir, "b.md", "skill_b", "d", "body b")

    message = build_inlined_skill_message(
        ["skill_a", "skill_b", "unresolved"], agent_dir=None, skills_dir=skills_dir
    )

    assert "body a" in message.content
    assert "body b" in message.content
    assert "unresolved" not in message.content


def test_build_inlined_skill_message_returns_none_when_nothing_resolves(tmp_path):
    message = build_inlined_skill_message(
        ["nope"], agent_dir=None, skills_dir=tmp_path / "skills"
    )

    assert message is None


def test_md_skill_without_frontmatter_raises_value_error(tmp_path):
    agent_dir = tmp_path / "my-agent"
    (agent_dir / "skills").mkdir(parents=True)
    (agent_dir / "skills" / "bad.md").write_text("no frontmatter here")

    with pytest.raises(ValueError, match="frontmatter"):
        resolve_inlined_skill("anything", agent_dir=agent_dir, skills_dir=tmp_path / "skills")
