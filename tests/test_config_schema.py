from pathlib import Path

import pytest

from framework.config_schema import (
    AgentConfig,
    ModelCandidate,
    ModelRouterConfig,
    ToolBinding,
    load_agent_config,
)

FIXTURES = Path(__file__).parent / "fixtures"


def test_loads_flat_config():
    config = load_agent_config(FIXTURES / "base.yaml")
    assert config.name == "base-agent"
    assert config.model.provider == "anthropic"
    assert config.tools == ["web_search"]
    assert config.skills.agent == ["citation_style"]


def test_extends_merges_and_overrides():
    config = load_agent_config(FIXTURES / "child.yaml")
    # overridden
    assert config.name == "child-agent"
    assert config.fallback_model.provider == "openai"
    # inherited from base, not overridden
    assert config.model.provider == "anthropic"
    assert config.skills.agent == ["citation_style"]
    # lists replace wholesale, not append
    assert config.tools == ["web_search", "calculator"]


def test_parses_a2a_tool_binding_and_forward_looking_fields():
    config = load_agent_config(FIXTURES / "ops_triage.yaml")
    assert config.tools[0] == "splunk_search"
    binding = config.tools[1]
    assert isinstance(binding, ToolBinding)
    assert binding.type == "a2a"
    assert binding.url == "http://localhost:8101"
    assert config.knowledge_bases[0].name == "ops_kb"
    assert config.memory is True
    assert config.port == 8018


def test_type_native_is_the_default_for_a_tool_binding_dict():
    """§15: a config author attaching authorization: to a native tool never
    has to write type: native explicitly — matches the config shape in
    docs/design.md §15's own example, which omits type entirely."""
    binding = ToolBinding(name="read_notebook")
    assert binding.type == "native"


def test_native_binding_with_a_connection_field_raises():
    """Catches the real mistake this default enables: forgetting type: mcp
    on a binding that has command/url set, which would otherwise silently
    resolve as a native-tool lookup and fail later with a confusing KeyError
    instead of a clear error at config-load time."""
    with pytest.raises(ValueError, match="did you forget"):
        ToolBinding(name="broken", command="python3", args=["server.py"])


def test_mcp_binding_with_authorization_raises():
    """§15: authorization: can't attach to a type: mcp binding — one binding
    resolves to every tool its server exposes, so a single block can't name
    which one it gates."""
    with pytest.raises(ValueError, match="type: mcp"):
        ToolBinding(
            type="mcp",
            name="k8s",
            command="python3",
            args=["k8s_mcp_server.py"],
            authorization={"resource_type": "pod", "action": "viewer"},
        )


def test_rejects_unknown_provider():
    with pytest.raises(ValueError):
        AgentConfig.model_validate(
            {"name": "bad", "model": {"provider": "not-a-real-provider", "model": "x"}}
        )


def test_requires_name_and_model():
    with pytest.raises(ValueError):
        AgentConfig.model_validate({"model": {"provider": "anthropic", "model": "x"}})


def test_requires_one_of_model_or_model_router():
    with pytest.raises(ValueError, match="one of model or model_router"):
        AgentConfig.model_validate({"name": "a"})


def test_model_and_model_router_are_mutually_exclusive():
    with pytest.raises(ValueError, match="mutually exclusive"):
        AgentConfig.model_validate(
            {
                "name": "a",
                "model": {"provider": "anthropic", "model": "x"},
                "model_router": {
                    "candidates": [
                        {
                            "provider": "ollama", "model": "y", "context_window": 1,
                            "speed_tier": "fast", "default": True,
                        }
                    ]
                },
            }
        )


def test_model_router_criteria_requires_exactly_one_default():
    with pytest.raises(ValueError, match="exactly one candidate with default"):
        ModelRouterConfig(
            candidates=[
                ModelCandidate(
                    provider="ollama", model="a", context_window=1, speed_tier="fast"
                ),
                ModelCandidate(
                    provider="anthropic", model="b", context_window=1, speed_tier="fast"
                ),
            ]
        )


def test_model_router_custom_strategy_requires_custom_router():
    with pytest.raises(ValueError, match="requires custom_router"):
        ModelRouterConfig(strategy="custom")


def test_model_router_accepts_agent_config_with_no_model():
    config = AgentConfig.model_validate(
        {
            "name": "routed-agent",
            "model_router": {
                "candidates": [
                    {
                        "provider": "ollama", "model": "y", "context_window": 1,
                        "speed_tier": "fast", "default": True,
                    }
                ]
            },
        }
    )
    assert config.model is None
    assert config.model_router.candidates[0].provider == "ollama"


def test_supervisor_requires_at_least_one_worker():
    with pytest.raises(ValueError, match="requires at least one entry in workers"):
        AgentConfig.model_validate(
            {
                "name": "sup",
                "model": {"provider": "anthropic", "model": "x"},
                "graph": "supervisor",
            }
        )


def test_supervisor_worker_config_paths_resolve_to_absolute():
    config = load_agent_config(FIXTURES / "supervisor_agent.yaml")
    assert config.graph == "supervisor"
    assert len(config.workers) == 2
    for worker in config.workers:
        assert Path(worker.config).is_absolute()
        assert Path(worker.config).exists()
    assert config.workers[0].name == "research"
    assert config.workers[0].config.endswith("workers/worker_research.yaml")


def test_env_var_interpolation_substitutes_a_set_variable(tmp_path, monkeypatch):
    monkeypatch.setenv("TEST_BASE_URL", "http://host.docker.internal:11434")
    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        "name: agent\n"
        "model:\n"
        "  provider: ollama\n"
        "  model: qwen3.8\n"
        "  kwargs:\n"
        "    base_url: ${TEST_BASE_URL}\n"
    )

    config = load_agent_config(config_path)

    assert config.model.kwargs["base_url"] == "http://host.docker.internal:11434"


def test_env_var_interpolation_substitutes_inside_a_larger_string(tmp_path, monkeypatch):
    monkeypatch.setenv("TEST_HOST", "host.docker.internal")
    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        "name: agent\n"
        "model:\n"
        "  provider: ollama\n"
        "  model: qwen3.8\n"
        "  kwargs:\n"
        "    base_url: http://${TEST_HOST}:11434\n"
    )

    config = load_agent_config(config_path)

    assert config.model.kwargs["base_url"] == "http://host.docker.internal:11434"


def test_env_var_interpolation_raises_when_the_variable_is_unset(tmp_path, monkeypatch):
    monkeypatch.delenv("TEST_UNSET_VAR", raising=False)
    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        "name: agent\n"
        "model:\n"
        "  provider: ollama\n"
        "  model: qwen3.8\n"
        "  kwargs:\n"
        "    base_url: ${TEST_UNSET_VAR}\n"
    )

    with pytest.raises(ValueError, match=r"\$\{TEST_UNSET_VAR\}.*no such environment variable"):
        load_agent_config(config_path)


def test_env_var_interpolation_is_a_no_op_without_the_syntax(tmp_path):
    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        "name: agent\n"
        "model:\n"
        "  provider: ollama\n"
        "  model: qwen3.8\n"
        "  kwargs:\n"
        "    base_url: http://localhost:11434\n"
    )

    config = load_agent_config(config_path)

    assert config.model.kwargs["base_url"] == "http://localhost:11434"


def test_env_var_interpolation_default_syntax_applies_when_unset(tmp_path, monkeypatch):
    monkeypatch.delenv("TEST_MODEL_BASE_URL", raising=False)
    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        "name: agent\n"
        "model:\n"
        "  provider: ollama\n"
        "  model: qwen3.8\n"
        "  kwargs:\n"
        "    base_url: ${TEST_MODEL_BASE_URL:-http://localhost:11434}\n"
    )

    config = load_agent_config(config_path)

    assert config.model.kwargs["base_url"] == "http://localhost:11434"


def test_env_var_interpolation_default_syntax_is_overridden_when_set(tmp_path, monkeypatch):
    monkeypatch.setenv("TEST_MODEL_BASE_URL", "http://host.docker.internal:11434")
    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        "name: agent\n"
        "model:\n"
        "  provider: ollama\n"
        "  model: qwen3.8\n"
        "  kwargs:\n"
        "    base_url: ${TEST_MODEL_BASE_URL:-http://localhost:11434}\n"
    )

    config = load_agent_config(config_path)

    assert config.model.kwargs["base_url"] == "http://host.docker.internal:11434"
