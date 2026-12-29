"""graph_skill (v0.10): verify that an agent with `graph_skill: true` exposes
its compiled graph as an A2A skill called `__graph__`."""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from framework.server import NoAuth, build_app


def _write_agent(tmp_path: Path, name: str, graph_skill: bool = False) -> None:
    """Create a minimal agent with optional graph_skill."""
    agent_dir = tmp_path / name
    agent_dir.mkdir()
    (agent_dir / "config.yaml").write_text(
        f"""\
name: {name}
model:
  provider: ollama
  model: qwen3:latest
graph: single
tools: []
{'graph_skill: true' if graph_skill else ''}
"""
    )
    # A minimal tools.py that returns an empty list
    (agent_dir / "tools.py").write_text("# empty")


@pytest.fixture()
def app_with_graph_skill(tmp_path: Path):
    """Create an app with one agent that has graph_skill: true."""
    _write_agent(tmp_path, "test-agent", graph_skill=True)
    app = build_app(
        agents_dir=tmp_path,
        skills_dir=tmp_path,
        auth=NoAuth(),
        models=None,
        checkpointer=None,
        memory_store=None,
    )
    return app


def test_graph_skill_appears_in_agent_card(app_with_graph_skill, tmp_path: Path):
    """The agent card should include graph_skill: true and the __graph__ skill."""
    client = TestClient(app_with_graph_skill)
    res = client.get("/agents/test-agent/card")
    assert res.status_code == 200
    card = res.json()
    assert card["graph_skill"] is True
    assert "__graph__" in [s["name"] for s in card["skills"]]


def test_graph_skill_appears_in_agents_summary(app_with_graph_skill):
    """GET /agents should list the agent."""
    client = TestClient(app_with_graph_skill)
    res = client.get("/agents")
    assert res.status_code == 200
    data = res.json()
    assert len(data["agents"]) == 1
    assert data["agents"][0]["name"] == "test-agent"


def test_graph_skill_schema(app_with_graph_skill):
    """The __graph__ skill should have a prompt arg."""
    client = TestClient(app_with_graph_skill)
    res = client.get("/agents/test-agent/skills/__graph__/schema")
    assert res.status_code == 200
    schema = res.json()
    assert "prompt" in schema
    assert schema["prompt"]["type"] == "string"


def test_graph_skill_not_enabled_by_default(tmp_path: Path):
    """An agent without graph_skill: true should not have __graph__."""
    _write_agent(tmp_path, "plain-agent", graph_skill=False)
    app = build_app(
        agents_dir=tmp_path,
        skills_dir=tmp_path,
        auth=NoAuth(),
        models=None,
        checkpointer=None,
        memory_store=None,
    )
    client = TestClient(app)

    # Plain agent card should not have graph_skill field
    res = client.get("/agents/plain-agent/card")
    assert res.status_code == 200
    card = res.json()
    assert "graph_skill" not in card

    # __graph__ skill should not exist
    res = client.get("/agents/plain-agent/skills/__graph__/schema")
    assert res.status_code == 404
