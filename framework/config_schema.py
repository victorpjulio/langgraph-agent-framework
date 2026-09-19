"""Agent config schema and YAML loader.

Implements PROJECT.md §1: YAML agent configs with `extends`-based inheritance,
validated into a typed `AgentConfig`. Fields for later milestones (tool bindings
beyond a plain name, `knowledge_bases`, `memory`, `a2a_skills`) are accepted here
so config files can be written against the full §3/§13 shape now — the graph
compiler decides what it actually wires up per milestone, not this module.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal, Union

import yaml
from pydantic import BaseModel, Field

# Values match init_chat_model's real provider-dispatch keys exactly (confirmed
# against langchain.chat_models.base._BUILTIN_PROVIDERS) — "google" was in an
# earlier draft of this literal and is NOT a real key; Google's two integrations
# are "google_genai" (Gemini Developer API, a plain API key) and "google_vertexai"
# (GCP project + Application Default Credentials). "bedrock" and "bedrock_converse"
# are both real AWS integrations (legacy Bedrock API vs. AWS's newer unified
# Converse API) — kept as two distinct values rather than picking one, since
# AWS/LangChain recommend bedrock_converse for new integrations but bedrock is
# still what a lot of existing AWS setups already use.
Provider = Literal[
    "anthropic", "openai", "google_genai", "google_vertexai",
    "bedrock", "bedrock_converse", "ollama",
]


class ModelConfig(BaseModel):
    provider: Provider
    model: str
    kwargs: dict[str, Any] = Field(default_factory=dict)


class ToolBinding(BaseModel):
    """A tool binding beyond a plain name — an MCP server or a remote agent (§3).

    For `type: mcp`: either `command` + `args` (stdio) or `url` (+ optional
    `transport`, `streamable_http` or `sse` — defaults to `streamable_http`,
    MCP's current standard for remote servers) connect to a real server. `name`
    labels the server binding, not a single tool — resolving it returns every
    tool the server exposes.
    """

    type: Literal["mcp", "a2a"]
    name: str
    url: str | None = None
    transport: Literal["streamable_http", "sse"] | None = None
    skill: str | None = None
    command: str | None = None
    args: list[str] = Field(default_factory=list)


ToolRef = Union[str, ToolBinding]


class SkillsConfig(BaseModel):
    agent: list[str] = Field(default_factory=list)
    tools: Union[list[str], Literal["*"]] = Field(default_factory=list)


class KnowledgeBaseConfig(BaseModel):
    name: str
    backend: str


class AgentConfig(BaseModel):
    name: str
    model: ModelConfig
    fallback_model: ModelConfig | None = None
    graph: str = "single"
    tools: list[ToolRef] = Field(default_factory=list)
    skills: SkillsConfig = Field(default_factory=SkillsConfig)
    guidebooks: list[str] = Field(default_factory=list)
    knowledge_bases: list[KnowledgeBaseConfig] = Field(default_factory=list)
    memory: bool = False
    a2a_skills: list[str] = Field(default_factory=list)
    port: int | None = None


def _read_yaml(path: Path) -> dict[str, Any]:
    with path.open() as f:
        return yaml.safe_load(f) or {}


def _merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    """Merge `override` onto `base`; nested dicts merge recursively, everything
    else (including lists) is replaced wholesale — most-specific-wins, same rule
    runbooks/README.md uses for scope precedence."""
    merged = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def _load_merged_raw(path: Path) -> dict[str, Any]:
    raw = _read_yaml(path)
    extends = raw.pop("extends", None)
    if extends:
        parent_path = (path.parent / extends).resolve()
        raw = _merge(_load_merged_raw(parent_path), raw)
    return raw


def load_agent_config(path: str | Path) -> AgentConfig:
    """Load an agent config, resolving `extends` inheritance relative to `path`."""
    raw = _load_merged_raw(Path(path))
    return AgentConfig.model_validate(raw)
