"""Agent config schema and YAML loader.

Implements docs/design.md §1: YAML agent configs with `extends`-based inheritance,
validated into a typed `AgentConfig`. Fields for later milestones (tool bindings
beyond a plain name, `knowledge_bases`, `memory`, `a2a_skills`) are accepted here
so config files can be written against the full §3/§13 shape now — the graph
compiler decides what it actually wires up per milestone, not this module.
"""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any, Literal, Union

import yaml
from pydantic import BaseModel, Field, model_validator

_SUPPORTED_KB_BACKENDS = {"in_memory", "pgvector"}


def _sorted(s: set[str]) -> str:
    """Return a comma-separated sorted string of a set, for error messages."""
    return ", ".join(sorted(s))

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


class AuthorizationConfig(BaseModel):
    """§15: attaches a per-tool authorization requirement to a `ToolBinding`.
    `action` is the real role hierarchy the reference system this design was
    informed by uses — `"readonly"` is a deprecated alias for `"executor"`
    there, not a fifth peer value, so it's deliberately not offered here
    either. `resource_id_from` names which tool-call argument supplies the
    resource id; omitting it means a workspace-level check (list/create —
    nothing exists yet to check ownership of)."""

    resource_type: str
    action: Literal["owner", "editor", "executor", "viewer"]
    resource_id_from: str | None = None


class ToolBinding(BaseModel):
    """A tool binding beyond a plain name — an MCP server, a remote agent, or
    (§15) a native tool that needs an `authorization:` block a bare string
    in `tools:` has no room for (§3).

    For `type: mcp`: either `command` + `args` (stdio) or `url` (+ optional
    `transport`, `streamable_http` or `sse` — defaults to `streamable_http`,
    MCP's current standard for remote servers) connect to a real server. `name`
    labels the server binding, not a single tool — resolving it returns every
    tool the server exposes.

    `type` defaults to `"native"` — a config author attaching `authorization:`
    to a plain native tool never has to write `type: native` explicitly (the
    original §15 design sketch's own config examples never do); this also
    means a binding accidentally missing `type: mcp`/`type: a2a` fails loudly
    at load time (see the validator below) instead of silently resolving as
    a native-tool lookup that then raises a confusing `KeyError` deep inside
    resolution.
    """

    type: Literal["mcp", "a2a", "native"] = "native"
    name: str
    url: str | None = None
    transport: Literal["streamable_http", "sse"] | None = None
    skill: str | None = None
    command: str | None = None
    args: list[str] = Field(default_factory=list)
    # §16 curated access, binding ("skill") level — narrows an MCP server's own
    # exposed tools to a subset, independent of any agent-level allow/deny.
    # Only meaningful for type: mcp; ignored for a2a (a single named skill is
    # already as narrow as a binding gets). Allow wins over deny, same rule as
    # every other layer — see framework/tool_access.py.
    allowed_tools: list[str] = Field(default_factory=list)
    disallowed_tools: list[str] = Field(default_factory=list)
    # §15 — only meaningful for type: native/a2a, both of which resolve to
    # exactly one tool whose name is this binding's own `name`. Rejected on
    # type: mcp (see the validator below): a single MCP binding resolves to
    # every tool its server exposes, so one authorization: block can't say
    # which of them it applies to.
    authorization: AuthorizationConfig | None = None

    @model_validator(mode="after")
    def _check_type_matches_fields(self) -> "ToolBinding":
        if self.type == "native" and (self.url or self.command or self.skill or self.transport or self.args):
            raise ValueError(
                f"tool binding {self.name!r} has type: native (the default when "
                "type is omitted) but also sets a connection field (url/command/"
                "skill/transport/args) — did you forget 'type: mcp' or 'type: a2a'?"
            )
        if self.type == "mcp" and self.authorization is not None:
            raise ValueError(
                f"tool binding {self.name!r}: authorization: isn't supported on "
                "type: mcp bindings — one binding resolves to every tool its "
                "server exposes, so a single authorization: block can't name "
                "which one it applies to. Use type: native or type: a2a instead, "
                "one binding per authorization-gated tool."
            )
        return self


ToolRef = Union[str, ToolBinding]


class SkillsConfig(BaseModel):
    agent: list[str] = Field(default_factory=list)
    tools: Union[list[str], Literal["*"]] = Field(default_factory=list)


class EmbeddingConfig(BaseModel):
    """Mirrors `ModelConfig`'s shape, but `provider` is deliberately plain `str`,
    not the `Provider` literal — `init_embeddings`'s supported providers
    (`openai`, `ollama`, `bedrock`, `cohere`, `google_vertexai`, `azure_ai`,
    `azure_openai`, `mistralai`, `huggingface`) are a different, overlapping-but-
    not-identical set from chat's `_SUPPORTED_PROVIDERS` (confirmed by hand
    against `langchain.embeddings.base.init_embeddings` — e.g. `bedrock_converse`
    and `google_genai` aren't embedding providers at all). Reusing `Provider`
    here would accept values that fail at call time instead of at config-load
    time."""

    provider: str
    model: str
    kwargs: dict[str, Any] = Field(default_factory=dict)


class KnowledgeBaseConfig(BaseModel):
    """§13: RAG over a config-selectable `VectorStore`. `backend` names every
    store §13 calls out even though only `in_memory` (v0.4) and `pgvector`
    (v0.8) are wired up in `framework/knowledge_base.py` — `chroma`/`faiss`/
    `milvus` are accepted in the schema for forward-compatibility but are
    validated at load time (see `_check_pgvector_has_connection_string`).
    `persist_path` is `in_memory`-only (a local JSON file); `connection_string`
    is `pgvector`-only (a real `postgresql://...` URI — the store's persistence
    *is* that database, there's nothing to dump/load locally the way `in_memory`
    has)."""

    name: str
    backend: Literal["in_memory", "chroma", "faiss", "pgvector", "milvus"]
    embedding: EmbeddingConfig
    persist_path: str | None = None
    connection_string: str | None = None
    top_k: int = 4

    @model_validator(mode="after")
    def _check_pgvector_has_connection_string(self) -> "KnowledgeBaseConfig":
        if self.backend == "pgvector" and not self.connection_string:
            raise ValueError(
                f"knowledge_base {self.name!r}: backend: pgvector requires "
                "connection_string (a postgresql://... URI)"
            )
        _SUPPORTED = {"in_memory", "pgvector"}
        if self.backend not in _SUPPORTED:
            raise ValueError(
                f"knowledge_base {self.name!r}: backend={self.backend!r} is not "
                f"wired up yet — only {_sorted(_SUPPORTED)} are available "
                f"(planned: chroma, faiss, milvus — see docs/design.md §13)"
            )
        return self


class GuidebookConfig(BaseModel):
    """§10: a flat Markdown file with `### <marker>:`-headed sections (e.g.
    `### Case:`), read directly by the model and matched against the current
    task by the model's own judgment — `confidence_threshold` is advisory
    text embedded in the reader tool's instructions, not a score this
    framework computes itself. The below-threshold fallback is exactly one
    of two shapes, not both:

    - `retriever`: a *local* fallback — the same `KnowledgeBaseConfig`/
      `VectorStore` plumbing as §13, indexed automatically over this file's
      own sections (confirmed in §10: "that retriever fallback is a special
      case of the general `knowledge_bases:` tool").
    - `remote_retriever` (v0.7): a *remote* fallback — the name of an
      already-resolved tool from this same agent's `tools:` (typically a
      `type: a2a` binding pointing at another agent's own `knowledge_base`
      skill). Closes a real, previously-documented gap: the original design
      sketch for a shared knowledge base across services assumed this
      shape, but `guidebook.py` only ever supported the local one until
      now. No new tool gets built for this case — the reader's own
      fallback instructions just name whichever tool `config.tools` already
      resolved; `resolve_agent_tools()` (`graph_compiler.py`) validates the
      name actually matches something, the same loud-on-misconfiguration
      posture `a2a_skills`/`requires_approval` already use."""

    path: str
    confidence_threshold: float = 0.90
    retriever: KnowledgeBaseConfig | None = None
    remote_retriever: str | None = None

    @model_validator(mode="after")
    def _check_exactly_one_retriever(self) -> "GuidebookConfig":
        if (self.retriever is None) == (self.remote_retriever is None):
            raise ValueError(
                "guidebook config needs exactly one of 'retriever' (local) or "
                "'remote_retriever' (a tool name from this agent's own tools:) "
                "— got "
                + (
                    "neither"
                    if self.retriever is None and self.remote_retriever is None
                    else "both"
                )
            )
        return self


class ModelCandidate(BaseModel):
    """One option in a `model_router`'s `criteria` strategy (§14). Static,
    declared properties only — `default` marks the tiebreak-of-last-resort
    among filter survivors, not an override of the hard filters."""

    provider: Provider
    model: str
    context_window: int
    speed_tier: Literal["fast", "medium", "slow"]
    supports_tools: bool = False
    handles: list[str] = Field(default_factory=list)
    default: bool = False
    kwargs: dict[str, Any] = Field(default_factory=dict)


class ModelRouterConfig(BaseModel):
    """§14: pick a provider per model-call based on task criteria, instead of
    one fixed `model`. `strategy: criteria` is the built-in — declarative,
    no LLM classifier call. `strategy: custom` is the escape hatch, mirroring
    `graph:`'s custom-builder-function pattern (§2)."""

    strategy: Literal["criteria", "custom"] = "criteria"
    candidates: list[ModelCandidate] = Field(default_factory=list)
    custom_router: str | None = None

    @model_validator(mode="after")
    def _check_strategy_requirements(self) -> "ModelRouterConfig":
        if self.strategy == "criteria":
            defaults = [c for c in self.candidates if c.default]
            if len(defaults) != 1:
                raise ValueError(
                    "model_router with strategy: criteria requires exactly one "
                    f"candidate with default: true, found {len(defaults)}"
                )
        elif self.strategy == "custom" and not self.custom_router:
            raise ValueError("model_router with strategy: custom requires custom_router")
        return self


class WorkerConfig(BaseModel):
    """One worker in a `graph: supervisor` agent (§2). `config` is a path to the
    worker's own, independent agent config.yaml — resolved to an absolute path
    at load time (see `_resolve_worker_paths`), the same way `extends` is."""

    name: str
    config: str
    # What this worker is for, shown to the supervisor. Without it the supervisor chooses on the worker's name alone,
    # and a name cannot carry "reads inside documents" or "cannot read inside documents".
    description: str | None = None


class ScopeConfig(BaseModel):
    """What a supervisor agent is for. A question that is clearly not about `covers` is answered with `reply`, word for word, and no worker runs.
    The reply is configuration, not model output: it cannot be cut off, vary between runs or invent anything."""

    covers: str = Field(min_length=1)  # what is in scope, in the supervisor's own words: topics with a short note on what each holds
    reply: str = Field(min_length=1)  # shown to the user when the question is clearly outside it


class FilesConfig(BaseModel):
    """Lets the chat page link to the files an answer names. `root` is the directory the agent's tools report paths relative to."""

    root: str = Field(min_length=1)
    link_ttl_seconds: int = Field(default=28800, ge=60)  # how long a link works; 8 h, so a chat left open over lunch still opens its files


class SecretsConfig(BaseModel):
    """§12 (v0.14): declares which environment variables this agent needs.
    Validates required secrets at config-load time (not at first tool call),
    prevents duplicate env-name declarations, and exposes a status summary
    for diagnostic reporting.

    Each entry is keyed by an internal secret name (used by the agent's own
    tools and diagnostics). The `env:` field names the actual environment
    variable to read. A `default:` value is used when the env var is absent
    and `required:` is false. Missing a required secret raises `ValueError`
    at load time — same "misconfigured must not silently degrade" posture
    as the rest of this schema.

    Phase 1 only supports `source: env` (the current os.environ behavior).
    Future phases will add `source: file` and `source: vault`.
    """

    name: str = Field(min_length=1)  # internal name used by diagnostics
    env: str = Field(min_length=1)  # actual environment variable name
    required: bool = True  # raises at load time if missing and True
    default: str | None = None  # fallback value when required=False and env is absent


class AgentConfig(BaseModel):
    name: str
    model: ModelConfig | None = None
    fallback_model: ModelConfig | None = None
    model_router: ModelRouterConfig | None = None
    graph: str = "single"
    workers: list[WorkerConfig] = Field(default_factory=list)
    tools: list[ToolRef] = Field(default_factory=list)
    skills: SkillsConfig = Field(default_factory=SkillsConfig)
    guidebooks: list[GuidebookConfig] = Field(default_factory=list)
    knowledge_bases: list[KnowledgeBaseConfig] = Field(default_factory=list)
    memory: bool = False
    a2a_skills: list[str] = Field(default_factory=list)
    # §3 (v0.10): expose the whole agent graph as one A2A skill. Other agents
    # can call this to "ask a question to Libby/Opie" without merging repos or
    # calling individual tools — the full supervisor-mediated answer comes back.
    graph_skill: bool = False
    port: int | None = None
    requires_approval: list[str] = Field(default_factory=list)
    # Agent card fields (v0.11): one-line purpose for discovery, tags for
    # routing classification. Optional — if omitted, description falls back to
    # the first sentence of scope.covers and categories are auto-extracted.
    description: str | None = None
    categories: list[str] = Field(default_factory=list)
    # §16 curated access, agent level — applies across every resolved tool
    # (native, MCP, knowledge_base, guidebook, memory, load_skill), not just
    # config.tools entries, same scope as requires_approval above. Allow wins
    # over deny; see framework/tool_access.py for the shared filter and how
    # this composes with the binding-level fields on ToolBinding and the
    # global, connection-identity-keyed policy file.
    allowed_tools: list[str] = Field(default_factory=list)
    disallowed_tools: list[str] = Field(default_factory=list)
    # §15 — dotted "module.path:attribute_name" ref to an already-constructed
    # Authorizer instance, mirroring --tools-module's own dotted-path
    # convention. Optional: only required when at least one tool binding
    # declares authorization: — enforced at compile time (graph_compiler.py),
    # not here, since this module doesn't resolve tools.
    authorizer: str | None = None
    # `graph: supervisor` only. "thorough": a finished worker hands control back to the supervisor, which may send a
    # worker again or write the final answer. "fast": the worker's closing text is the answer and the supervisor does
    # not read it again, which skips one supervisor call (and its rewrite of the answer). A request can override this
    # per question (`depth` on /agents/<name>/stream and /agents/<name>/chat).
    default_depth: Literal["fast", "thorough"] = "thorough"
    # `graph: supervisor` only. At most this many hand-offs to a worker per question; at the limit the supervisor is
    # told no more workers are available and must answer. None keeps the old behaviour: no limit.
    max_hops: int | None = Field(default=None, ge=1)
    # `graph: supervisor` only. Maximum nesting depth of supervisor graphs. At 3, the chain is
    # opie → network → dnswatch. Deeper chains accumulate repeated message history per level,
    # hitting context limits and risking undiscovered duplication bugs. None keeps the old
    # behaviour: no limit. Default 3.
    max_nesting: int | None = Field(default=3, ge=1)
    # `graph: single` only. A model that is asked something its tools could answer sometimes replies from nothing ("I have no access to your
    # files") and never calls one. With this on, if the first reply of a turn has no tool call and no tool has been used yet this turn,
    # the model is called once more with a plain instruction to use one of its tools; the retry replaces the first reply only if it
    # calls a tool. At most one extra model call, and only when the defect happens. Wrong for an agent that is often right to
    # answer without a tool (a chat agent), so it is opt-in.
    require_tool_use: bool = False
    # `graph: single` only. At most this many tool calls per question (a question is everything after the latest human message). At the
    # limit the model is called once more with no tools and told to answer from what it has found and to say what it could not find;
    # without a limit a small model can search for a document that is not there until the step limit ends the run with no answer at all.
    max_tool_calls: int | None = Field(default=None, ge=1)
    # `graph: supervisor` only. Lets the supervisor decline a question that is clearly not about `scope.covers` with the fixed `scope.reply`.
    scope: ScopeConfig | None = None
    # `graph: supervisor` only. A supervisor that has not yet handed this question to a worker may not finish: its first FINISH is retried once with an
    # instruction to choose a worker, and the retry is kept only if it names one. For an agent whose every in-scope question needs a worker's tool or
    # reference material, so a supervisor-written answer would be made up (framework/graph_compiler.py).
    require_worker: bool = False
    # Any graph kind. See framework/file_links.py: links are made from the tool results, never written by the model.
    files: FilesConfig | None = None
    # §12 (v0.14): declares runtime secrets the agent needs. Validates required
    # secrets at load time, prevents duplicate env-name declarations, and exposes
    # status for diagnostics. Backwards compatible: if omitted, no validation runs
    # and tools continue reading os.environ directly.
    secrets: list[SecretsConfig] = Field(default_factory=list)

    @model_validator(mode="after")
    def _check_secrets_no_duplicate_envs(self) -> "AgentConfig":
        # §12: one env var, many tools — declared once in config, resolved once.
        env_names = [s.env for s in self.secrets]
        if len(env_names) != len(set(env_names)):
            dups = [n for n in env_names if env_names.count(n) > 1]
            raise ValueError(
                f"secrets declares duplicate env names: {', '.join(set(dups))} "
                f"— declare the env once and let all tools share it"
            )
        return self

    @model_validator(mode="after")
    def _check_require_tool_use_is_for_single_graphs(self) -> "AgentConfig":
        if (self.require_tool_use or self.max_tool_calls is not None) and self.graph != "single":
            raise ValueError("require_tool_use and max_tool_calls only apply to graph: single")
        return self

    @model_validator(mode="after")
    def _check_depth_fields_are_for_supervisors(self) -> "AgentConfig":
        if self.graph != "supervisor" and ({"default_depth", "max_hops", "max_nesting", "scope", "require_worker"} & self.model_fields_set):
            raise ValueError("default_depth, max_hops, max_nesting, scope and require_worker only apply to graph: supervisor")
        return self

    @model_validator(mode="after")
    def _check_model_selection(self) -> "AgentConfig":
        # model_router (§14) and model/fallback_model (§4) are mutually exclusive
        # — one agent, one model-selection strategy, per docs/design.md §14.
        if self.model is not None and self.model_router is not None:
            raise ValueError("model and model_router are mutually exclusive")
        if self.model is None and self.model_router is None:
            raise ValueError("one of model or model_router is required")
        return self

    @model_validator(mode="after")
    def _check_supervisor_has_workers(self) -> "AgentConfig":
        if self.graph == "supervisor" and not self.workers:
            raise ValueError("graph: supervisor requires at least one entry in workers")
        return self

    @model_validator(mode="after")
    def _check_graph_is_available(self) -> "AgentConfig":
        # Validate graph topology at config-load time so users get a clear
        # message when they type an unsupported graph name, rather than
        # encountering a NotImplementedError deep inside graph compilation.
        _SUPPORTED = {"single", "supervisor"}
        if self.graph not in _SUPPORTED:
            raise ValueError(
                f"graph={self.graph!r} is not supported — only {_sorted(_SUPPORTED)} "
                f"are available (planned: pipeline, custom graph-builder references)"
            )
        return self


def _read_yaml(path: Path) -> dict[str, Any]:
    with path.open() as f:
        return yaml.safe_load(f) or {}


_ENV_VAR_PATTERN = re.compile(r"\$\{(\w+)(?::-([^}]*))?\}")


def _interpolate_env_vars(value: Any) -> Any:
    """Substitutes `${VAR_NAME}` (or `${VAR_NAME:-default}`) in any string
    value (recursively, through dicts/lists) with `os.environ[VAR_NAME]` —
    a real deployment need, found live rather than speculated: the same
    committed `config.yaml` has to point a model's `base_url` at
    `localhost` for host-native dev and at `host.docker.internal` for a
    containerized deployment, and there's no way to express that with one
    static string. `${VAR_NAME}` with no default raises immediately, at
    load time, if the var isn't set — same "misconfigured must not
    silently degrade" posture as everything else safety/correctness
    relevant in this codebase (`requires_approval`, `a2a_skills` vs
    `authorization:`), rather than passing a literal unresolved `${VAR}`
    string through to whatever eventually tries to use it as real data.
    `${VAR_NAME:-default}` (shell-style fallback syntax) is the escape
    hatch for exactly the base_url case above — host-native dev sets
    nothing and gets the default; a container's real entrypoint sets the
    var and overrides it — without this, adding the var to any existing
    config would have been a breaking change for every already-working
    host-native invocation of it."""
    if isinstance(value, str):
        def _replace(match: re.Match) -> str:
            name, default = match.group(1), match.group(2)
            if name in os.environ:
                return os.environ[name]
            if default is not None:
                return default
            raise ValueError(
                f"config references ${{{name}}}, but no such environment "
                "variable is set"
            )

        return _ENV_VAR_PATTERN.sub(_replace, value)
    if isinstance(value, dict):
        return {k: _interpolate_env_vars(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_interpolate_env_vars(v) for v in value]
    return value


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
    if raw.get("workers"):
        # Resolved here, not in WorkerConfig itself, for the same reason `extends`
        # is resolved here: only the loader knows which file's directory a
        # relative path is relative to.
        for worker in raw["workers"]:
            worker["config"] = str((path.parent / worker["config"]).resolve())
    if raw.get("guidebooks"):
        # Same reasoning, same bug class as workers[].config above — found
        # live, not by inspection: examples/ops-triage's real config used a
        # path relative to its own directory (guidebooks/ops-triage.md) and
        # guidebook.py read it relative to cwd instead, raising
        # FileNotFoundError the moment anything ran this config from
        # somewhere other than that exact directory.
        for guidebook in raw["guidebooks"]:
            guidebook["path"] = str((path.parent / guidebook["path"]).resolve())
    return raw


def load_agent_config(path: str | Path) -> AgentConfig:
    """Load an agent config, resolving `extends` inheritance relative to `path`.

    `${VAR_NAME}` interpolation (`_interpolate_env_vars`) applies once, here,
    on the fully `extends`-merged raw dict — not inside `_load_merged_raw`
    itself, which recurses once per `extends` level and would otherwise
    re-run substitution redundantly at every level of the chain."""
    raw = _load_merged_raw(Path(path))
    raw = _interpolate_env_vars(raw)
    return AgentConfig.model_validate(raw)
