"""Graph compiler (§2): compiles an AgentConfig into a runnable LangGraph graph.

Two topologies now: `single` (v0.1) — a one-node ReAct loop (agent -> tools ->
agent, routed by the prebuilt `tools_condition`, never `Command`, per Decision
2) — and `supervisor` (v0.3) — see `_compile_supervisor_graph`. `pipeline` and
custom graph-builder references are still open (docs/design.md §2) — requesting
them raises NotImplementedError naming the gap rather than silently falling
back to `single`.

§14 (v0.3): when `config.model_router` is set, `call_model` resolves (and binds
tools to) a model *fresh on every visit* via `framework.model_router`, instead of
once at compile time — only there is there real conversation content to route on.
"""

from __future__ import annotations

from pathlib import Path
from typing import Annotated, Any, Callable

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.graph.state import CompiledStateGraph
from langgraph.prebuilt import ToolNode, tools_condition
from langgraph.store.base import BaseStore
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.runnables import Runnable, RunnableConfig
from langchain_core.tools import BaseTool
from pydantic import BaseModel
from typing_extensions import TypedDict

from framework.approval import apply_approval_gates
from framework.authorization import Authorizer, build_authorize_node, load_authorizer
from framework.check_self import build_check_self_tool
from framework.config_schema import AgentConfig, AuthorizationConfig, ToolBinding
from framework.guidebook import build_guidebook_tools
from framework.inlined_skills import build_inlined_skill_message
from framework.knowledge_base import build_knowledge_base_tools
from framework.memory import build_memory_tools
from framework.secrets import SecretStatus, resolve_secrets, report_secrets
from framework.secret_binder import bind_secrets_to_tools
from framework.model_provider import resolve_agent_model, resolve_model, wrap_with_tracked_fallback
from framework.tool_errors import tool_input_error_message
from framework.model_router import resolve_router_model
from framework.reliability import ReliabilityTracker
from framework.skill_registry import SkillRegistry, build_load_skill_tool, build_skill_listing
from framework.tool_access import McpPolicy, apply_allow_deny
from framework.tool_registry import ToolRegistry

_SUPPORTED_GRAPHS = {"single", "supervisor"}


class AgentState(TypedDict):
    """Default state schema (§5): one shared schema for the whole graph, used
    identically by the top-level graph and every worker subgraph in a
    `supervisor` topology — confirmed by hand that a compiled `StateGraph`
    works as a node in another `StateGraph` with no state-shape translation,
    as long as they share this same schema (§5's "punts full subgraph-state-
    mapping" decision paying off exactly as anticipated). `scratch["next"]` is
    the supervisor's routing decision — control-flow state, not memory, but §5
    already earmarked `scratch` as the escape hatch for a multi-node topology
    needing somewhere to put per-node state, and this is that moment."""

    messages: Annotated[list, add_messages]
    scratch: dict[str, Any]


class SupervisorDecision(BaseModel):
    """Structured output for the supervisor node (§2). `next` must be a
    configured worker's name, or the literal `"FINISH"` sentinel meaning the
    supervisor considers the task done. `task` is the instruction handed to
    that worker — or, when `next == "FINISH"`, the final answer itself."""

    next: str
    task: str


def compile_agent_graph(
    config: AgentConfig,
    tool_registry: ToolRegistry,
    *,
    model: BaseChatModel | None = None,
    checkpointer: BaseCheckpointSaver | None = None,
    reliability_tracker: ReliabilityTracker | None = None,
    skill_registry: SkillRegistry | None = None,
    memory_store: BaseStore | None = None,
    agent_dir: Path | None = None,
    precomputed_tools: tuple[list[BaseTool], list[SystemMessage]] | None = None,
    mcp_policy: McpPolicy | None = None,
) -> CompiledStateGraph:
    """`precomputed_tools` is a seam for a caller (`server.py`'s §3 A2A skill
    exposure) that already called `resolve_agent_tools()` itself and needs
    the *same* resolved tools inside the compiled graph too — without this,
    every MCP server/knowledge base/etc. this config names would resolve
    twice, once for the caller's own use and once more inside compile.
    `mcp_policy` (§16) only matters for `graph: supervisor`: each worker
    builds its *own* tool registry recursively via `load_and_compile_agent`,
    so the global policy has to be threaded down explicitly to reach them —
    `graph: single`'s tool_registry is already built (and already carries
    the policy) by the caller before this function ever runs."""
    if config.graph not in _SUPPORTED_GRAPHS:
        raise NotImplementedError(
            f"graph={config.graph!r} is not wired up yet — only 'single' and "
            "'supervisor' are (docs/design.md §2: 'pipeline' and custom "
            "graph-builder references are still open)"
        )

    if config.graph == "supervisor":
        return _compile_supervisor_graph(
            config,
            model=model,
            checkpointer=checkpointer,
            reliability_tracker=reliability_tracker,
            skill_registry=skill_registry,
            memory_store=memory_store,
            mcp_policy=mcp_policy,
        )
    return _compile_single_graph(
        config,
        tool_registry,
        model=model,
        checkpointer=checkpointer,
        reliability_tracker=reliability_tracker,
        skill_registry=skill_registry,
        memory_store=memory_store,
        agent_dir=agent_dir,
        precomputed_tools=precomputed_tools,
    )


def resolve_agent_tools(
    config: AgentConfig,
    tool_registry: ToolRegistry,
    *,
    checkpointer: BaseCheckpointSaver | None,
    skill_registry: SkillRegistry | None = None,
    memory_store: BaseStore | None = None,
    agent_dir: Path | None = None,
) -> tuple[list[BaseTool], list[SystemMessage], dict[str, AuthorizationConfig], Authorizer | None]:
    """Assembles the final tool list + any system messages every consumer of
    this config's tools needs — extracted out of `_compile_single_graph` so
    `framework/server.py` can expose the *same* resolved tools individually
    (§3's `type: a2a` — a served agent's `a2a_skills` are its own already-
    resolved tools, not a second resolution path) without duplicating this
    logic or needing to re-derive it from a compiled graph, which doesn't
    expose its own tool list back out. The third/fourth return values (§15)
    are `resolve_agent_tools`'s call to make, not `_compile_single_graph`'s
    — resolving the real `Authorizer` (a dotted-ref import) is exactly the
    kind of "do it once, here" resolution work this function already does
    for tools/knowledge bases/etc.

    §12 (v0.15): secrets are resolved once and bound into tool arguments
    via `secret_binder.py`. Tools declare their secret dependencies via
    a `__secrets__` attribute. The framework injects resolved values before
    each tool call — the model sees the original schema, secrets are
    transparent. Backwards compatible: if `secrets:` is absent from config,
    no resolution or binding happens and tools continue reading os.environ
    directly.
    """
    # §12 (v0.15): resolve secrets (validates required, prevents dupes) and
    # bind resolved values into tools that declare secret dependencies.
    secret_statuses: list[SecretStatus] = []
    secret_resolved: dict[str, str] = {}
    if config.secrets:
        secret_statuses, secret_resolved = resolve_secrets(config.secrets)
    # §13: every configured knowledge_bases entry is always exposed as a tool
    # to this node — unlike config.tools, it isn't opt-in-by-name, since a
    # knowledge base only exists to be retrieved from by the agent that owns it.
    # §10: guidebooks get the same always-on treatment, one reader tool + a
    # fallback per configured guidebook — a local retriever tool guidebook.py
    # builds itself, or (v0.7) an already-resolved tool from config.tools a
    # remote_retriever names instead.
    resolved_config_tools = tool_registry.resolve(config.tools, agent_allowed_tools=config.allowed_tools)

    # §10 (v0.7): validated here, not inside guidebook.py — this is the one
    # place that still has config.tools' own resolved names before they get
    # combined with knowledge_base/guidebook tools. Same "misconfigured
    # safety/functionality-relevant field must raise loudly" posture as
    # a2a_skills/requires_approval's own compile-time validation, not the
    # skill_registry-style "unresolved name silently does nothing" leniency
    # — a guidebook telling the model to call a tool that doesn't exist
    # would just fail confusingly at the model's own call time instead.
    resolved_tool_names = {t.name for t in resolved_config_tools}
    for guidebook in config.guidebooks:
        if guidebook.remote_retriever is not None and guidebook.remote_retriever not in resolved_tool_names:
            raise ValueError(
                f"guidebook {guidebook.path!r}: remote_retriever="
                f"{guidebook.remote_retriever!r} matches no resolved tool in "
                f"tools: (resolved: {sorted(resolved_tool_names)}) — check for "
                "a typo, or that the type: a2a binding it names is actually "
                "listed in tools:"
            )

    # §12 (v0.15): bind resolved secrets into tools that declare secret
    # dependencies. Only applies to config tools — knowledge bases and
    # guidebooks don't declare secrets (they're framework-built).
    if secret_resolved:
        resolved_config_tools = bind_secrets_to_tools(resolved_config_tools, secret_resolved)

    # §19 (v0.13): built-in diagnostic tool — every agent gets `check_self`
    # for "what version are you?" queries. No config, no opt-in: it's just
    # metadata about the compiled agent, always available.
    check_self = build_check_self_tool(config)
    tools = (
        [check_self]
        + resolved_config_tools
        + build_knowledge_base_tools(config.knowledge_bases)
        + build_guidebook_tools(config.guidebooks)
    )

    # §13: memory: true opts in, but a caller that didn't provide a
    # memory_store (same "opted in, no backing resource" shape as
    # skill_registry=None above) gets no remember/recall tools, silently —
    # not an error. Namespaced per agent name, not per user: see
    # memory.py's build_memory_tools docstring for why.
    #
    # Confirmed live, by hand, against a real local model (qwen3.8): without
    # an explicit nudge, a real model asked "what is my favorite color?" in
    # a brand-new conversation just answered "I don't have memory of past
    # conversations" and never even tried calling recall — the tool's own
    # description alone wasn't enough, same class of finding as the
    # supervisor needing an explicit system prompt naming valid workers (§2).
    memory_message = None
    if config.memory and memory_store is not None:
        tools = [*tools, *build_memory_tools(memory_store, ("memory", config.name))]
        memory_message = SystemMessage(
            "You have long-term memory tools (remember/recall) that persist "
            "across conversations. If a question might depend on a fact "
            "remembered in a past conversation, call recall before answering."
        )

    # §10 lazy tier: names in config.skills.agent not found in skill_registry
    # (or given no registry at all) resolve to nothing here — not an error,
    # see framework/skill_registry.py's module docstring for why. Only a
    # nonempty match gets a listing message + the shared load_skill tool.
    resolved_skills = skill_registry.resolve(config.skills.agent) if skill_registry else []
    skill_message = SystemMessage(build_skill_listing(resolved_skills)) if resolved_skills else None
    if resolved_skills:
        tools = [*tools, build_load_skill_tool(skill_registry, resolved_skills)]

    # §10 inlined tiers: precedence is lazy-first — only names the lazy
    # registry didn't resolve fall through to the agent-local/common
    # search. Gated on skill_registry being present at all, same single
    # "skills are enabled for this compile" toggle the lazy tier uses,
    # rather than agent-local skills working independently of it.
    inlined_message = None
    if skill_registry is not None:
        unresolved_names = [
            n for n in config.skills.agent if n not in {s.name for s in resolved_skills}
        ]
        inlined_message = build_inlined_skill_message(
            unresolved_names, agent_dir=agent_dir, skills_dir=skill_registry.skills_dir
        )

    # §16: agent-level curated access applies next, over every resolved tool
    # so far (native, MCP, knowledge bases, guidebooks, memory, load_skill) —
    # same "any resolved tool by name" scope as requires_approval below, and
    # applied before it: a denied tool is unavailable outright, a materially
    # different restriction from an allowed tool that needs per-call consent.
    # No checkpointer requirement here, unlike requires_approval — nothing
    # about a deny list depends on being able to pause and resume.
    if config.disallowed_tools:
        tools = apply_allow_deny(
            tools, disallowed=config.disallowed_tools, allowed=config.allowed_tools
        )

    # §6: gates apply last, over every resolved tool (native, MCP, knowledge
    # bases, guidebooks, memory, load_skill) — a name here can be any of
    # them, not just config.tools entries. Requires a checkpointer: an
    # interrupt with nothing to resume it later is a config that can start a
    # conversation but never finish it, so this raises at compile time
    # rather than letting that be discovered mid-conversation.
    if config.requires_approval and checkpointer is None:
        raise ValueError(
            f"requires_approval={config.requires_approval} needs a checkpointer to "
            "resume from — interrupt()/resume state is checkpoint-persisted; "
            "compile_agent_graph() was called with checkpointer=None"
        )
    if config.requires_approval:
        tools = apply_approval_gates(tools, config.requires_approval)

    # §15: gathered from config.tools directly (not from `tools` above,
    # which has already lost per-binding provenance by this point) — only
    # type: native/a2a bindings can carry authorization: (rejected on
    # type: mcp at config-load time, see ToolBinding's own validator), and
    # for both of those the binding's own `name` IS the resolved tool's
    # name. Loading the real Authorizer (a dotted-ref import) happens here,
    # once, same as every other real resolution this function already does
    # — not re-derived per compile the way `resolve_router_model` (§14)
    # deliberately is, since there's no per-turn content to route on here.
    tool_authorizations: dict[str, AuthorizationConfig] = {
        ref.name: ref.authorization
        for ref in config.tools
        if isinstance(ref, ToolBinding) and ref.authorization is not None
    }
    authorizer: Authorizer | None = None
    if tool_authorizations:
        if not config.authorizer:
            raise ValueError(
                f"tool(s) {sorted(tool_authorizations)} declare authorization: but "
                "no authorizer is configured — set authorizer: 'module.path:"
                "attribute_name' on the agent config (§15)"
            )
        authorizer = load_authorizer(config.authorizer)

    extra_system_messages = [
        m for m in (skill_message, inlined_message, memory_message) if m is not None
    ]
    return tools, extra_system_messages, tool_authorizations, authorizer


def _tool_used_this_turn(messages: list) -> bool:
    """A tool result after the latest human message: the model has already looked at something this turn."""
    for m in reversed(messages):
        if isinstance(m, ToolMessage):
            return True
        if isinstance(m, HumanMessage):
            return False
    return False


def _tool_calls_this_turn(messages: list) -> int:
    """Tool results since the latest human message."""
    n = 0
    for m in reversed(messages):
        if isinstance(m, HumanMessage):
            break
        n += isinstance(m, ToolMessage)
    return n


def _compile_single_graph(
    config: AgentConfig,
    tool_registry: ToolRegistry,
    *,
    model: BaseChatModel | None,
    checkpointer: BaseCheckpointSaver | None,
    reliability_tracker: ReliabilityTracker | None,
    skill_registry: SkillRegistry | None = None,
    memory_store: BaseStore | None = None,
    agent_dir: Path | None = None,
    precomputed_tools: tuple[
        list[BaseTool], list[SystemMessage], dict[str, AuthorizationConfig], Authorizer | None
    ]
    | None = None,
) -> CompiledStateGraph:
    tools, extra_system_messages, tool_authorizations, authorizer = precomputed_tools or resolve_agent_tools(
        config,
        tool_registry,
        checkpointer=checkpointer,
        skill_registry=skill_registry,
        memory_store=memory_store,
        agent_dir=agent_dir,
    )

    def _with_extra_system_messages(messages: list) -> list:
        return [*extra_system_messages, *messages] if extra_system_messages else messages

    def _invoke(invoke: Callable[[list], Any], state_messages: list, invoke_without_tools: Callable[[list], Any]) -> Any:
        """One model call. With max_tool_calls: at the limit, a call with no tools and an instruction to answer from what was found.
        With require_tool_use: one retry if it answered without a tool when none had been used this turn."""
        messages = _with_extra_system_messages(state_messages)
        if config.max_tool_calls is not None and _tool_calls_this_turn(state_messages) >= config.max_tool_calls:
            wrap_up = HumanMessage(
                f"You have used {config.max_tool_calls} tool call{'s' if config.max_tool_calls != 1 else ''}, which is the limit for one question. "
                "Do not call any more tools. Answer now from the results above. Say plainly what you found, and what you could not find or confirm."
            )
            reply = invoke_without_tools([*messages, wrap_up])
            if reply.tool_calls:  # a model that asks for a tool anyway gets no tool run: its text, or a plain statement, is the answer
                return AIMessage(content=reply.content or f"I used all {config.max_tool_calls} tool calls allowed for one question without reaching an answer.")
            return reply
        reply = invoke(messages)
        if not (config.require_tool_use and tools) or reply.tool_calls or _tool_used_this_turn(state_messages):
            return reply
        nudge = HumanMessage(
            "You have not used a tool yet. Your tools are "
            + ", ".join(t.name for t in tools)
            + ". Call one of them now to look for what was asked, then answer from its result."
        )
        retry = invoke([*messages, reply, nudge])  # the refusal and the nudge are shown to the model once and never stored in the conversation
        return retry if retry.tool_calls else reply

    if model is not None:
        # test-injection seam: the caller supplied a model directly, so there's
        # no fallback/routing to do — bind tools ourselves rather than going
        # through resolve_agent_model/model_router, neither of which apply here.
        bound_model = model.bind_tools(tools) if tools else model

        def call_model(state: AgentState) -> dict[str, Any]:
            return {"messages": [_invoke(bound_model.invoke, state["messages"], model.invoke)]}

    elif config.model_router is not None:
        # §14: fresh resolution every time this node runs, not once here.
        def call_model(state: AgentState) -> dict[str, Any]:
            routed_model = resolve_router_model(
                config.model_router,
                state["messages"],
                tools=tools,
                tracker=reliability_tracker,
            )
            unbound = (
                resolve_router_model(config.model_router, state["messages"], tools=[], tracker=reliability_tracker)
                if config.max_tool_calls is not None
                else routed_model
            )
            return {"messages": [_invoke(routed_model.invoke, state["messages"], unbound.invoke)]}

    else:
        bound_model = resolve_agent_model(
            config, tools, reliability_tracker=reliability_tracker
        )

        unbound_model = resolve_agent_model(config, [], reliability_tracker=reliability_tracker) if config.max_tool_calls is not None else None

        def call_model(state: AgentState) -> dict[str, Any]:
            return {"messages": [_invoke(bound_model.invoke, state["messages"], unbound_model.invoke if unbound_model else bound_model.invoke)]}

    builder = StateGraph(AgentState)
    builder.add_node("agent", call_model)
    builder.add_edge(START, "agent")

    # §15: the authorize node only exists when at least one bound tool
    # declares authorization: — an agent with no protected tools gets the
    # exact same graph shape as before this existed. path_map redirects
    # tools_condition's "tools" destination to "authorize" instead, reusing
    # the prebuilt condition function unchanged (confirmed by hand: END's
    # own literal value is "__end__", the same string tools_condition
    # already returns for "no tool calls", so this path_map is exhaustive).
    if tool_authorizations:
        builder.add_node("authorize", build_authorize_node(authorizer, tool_authorizations))
        builder.add_node("tools", ToolNode(tools, handle_tool_errors=tool_input_error_message))
        builder.add_conditional_edges("agent", tools_condition, {"tools": "authorize", "__end__": END})
        builder.add_edge("authorize", "tools")
        builder.add_edge("tools", "agent")
    elif tools:
        builder.add_node("tools", ToolNode(tools, handle_tool_errors=tool_input_error_message))
        builder.add_conditional_edges("agent", tools_condition)
        builder.add_edge("tools", "agent")
    else:
        builder.add_edge("agent", END)

    return builder.compile(checkpointer=checkpointer)


def _resolve_supervisor_model(
    config: AgentConfig,
    *,
    model: BaseChatModel | None,
    reliability_tracker: ReliabilityTracker | None,
) -> Runnable:
    """Binds `SupervisorDecision` structured output to each candidate *before*
    `.with_fallbacks()` wraps them — never after. Confirmed by hand:
    `RunnableWithFallbacks`'s attribute-proxy for `with_structured_output`
    doesn't raise the way `bind_tools` does — it silently *drops the
    fallback*, returning only `primary.with_structured_output(...)`. Same bug
    class as §4's tools-binding-order rule, worse failure mode (silent, not
    loud), different method hitting it. `model_router` isn't supported here
    yet — combining per-turn dynamic routing with structured-output decision-
    making is real, unscoped complexity, not something to half-build."""
    if model is not None:
        return model.with_structured_output(SupervisorDecision)
    if config.model_router is not None:
        raise NotImplementedError(
            "graph: supervisor doesn't support model_router for its own "
            "decision model yet — set model/fallback_model instead"
        )

    # .with_retry(): confirmed by hand against a real local model (qwen3.8) —
    # a live run failed repeatedly with OutputParserException whose raw
    # llm_output was a literal empty string, not malformed JSON. Isolated
    # calls to the same model/prompt succeeded every time; only the full
    # graph path failed, non-deterministically (roughly 2 of 3 attempts) —
    # consistent with an occasional empty tool-call completion during
    # sampling, not a bug in this code. Five retried attempts in a row
    # succeeded; this is applied to each candidate individually, same
    # bind-before-wrap position as `with_structured_output` itself, before
    # `.with_fallbacks()` — never rely on retry composing correctly through
    # the fallback wrapper without checking, the same lesson as everything
    # else in this function.
    primary = (
        resolve_model(config.model)
        .with_structured_output(SupervisorDecision)
        .with_retry(stop_after_attempt=3)
    )
    if config.fallback_model is None:
        return primary

    fallback = (
        resolve_model(config.fallback_model)
        .with_structured_output(SupervisorDecision)
        .with_retry(stop_after_attempt=3)
    )
    if reliability_tracker is None:
        return primary.with_fallbacks([fallback])

    return wrap_with_tracked_fallback(
        primary,
        (config.model.provider, config.model.model),
        fallback,
        (config.fallback_model.provider, config.fallback_model.model),
        reliability_tracker,
    )


def _flatten_for_supervisor(messages: list) -> list:
    """Confirmed by hand, fully isolated from LangGraph (plain message lists,
    no graph involved): a real local model (`qwen3.8`, via Ollama) reliably
    breaks its own tool-calling-based structured output — a bare word or an
    empty completion instead of valid JSON — if **any** prior `AIMessage`
    appears in the history before the request, not just consecutive ones.
    Recasting every `AIMessage` as a `HumanMessage`-shaped progress note
    fixed it completely (6/6 failures -> 0/6 in direct, repeated testing).
    This is presentation-only: it's applied to what's *sent* to the
    supervisor's own decision call, never to what's stored in shared state —
    workers and everything else still see the real `AIMessage` history."""
    flattened = []
    for m in messages:
        if isinstance(m, AIMessage):
            flattened.append(HumanMessage(content=f"Progress so far: {m.content}"))
        else:
            flattened.append(m)
    return flattened


def _compile_supervisor_graph(
    config: AgentConfig,
    *,
    model: BaseChatModel | None,
    checkpointer: BaseCheckpointSaver | None,
    reliability_tracker: ReliabilityTracker | None,
    skill_registry: SkillRegistry | None = None,
    memory_store: BaseStore | None = None,
    mcp_policy: McpPolicy | None = None,
) -> CompiledStateGraph:
    """Reconciled with Decision 2 (docs/design.md §2): the idiomatic LangGraph
    supervisor pattern routes via `Command(goto=...)`, excluded from built-ins.
    The conditional-edge equivalent used here instead: the supervisor node
    writes a structured `{next, task}` decision into `scratch`, and one
    generic conditional-edge function reads `scratch["next"]` to pick the
    destination — no `Command` needed, worker list comes entirely from config.
    """
    from framework.agent_loader import load_and_compile_agent  # lazy: see that
    # module's own comment — breaks the graph_compiler <-> agent_loader cycle.

    worker_names = [w.name for w in config.workers]
    structured_model = _resolve_supervisor_model(
        config, model=model, reliability_tracker=reliability_tracker
    )
    # Confirmed by hand against a real local model (qwen3.8): without an
    # explicit system message naming the valid `next` values, a real model
    # will happily return syntactically-valid structured output that's
    # semantically wrong for this task — a full sentence, or the actual
    # computed answer, in the `next` field instead of a worker name. The
    # Pydantic field names alone (`next`, `task`) aren't enough guidance.
    #
    # A second, weaker failure mode confirmed by hand against a different
    # local model (Qwen3.5-9B-MLX-4bit, via oMLX): even with every valid
    # value named above, it still returned an abbreviation ('dns' for a
    # worker actually named 'dnswatch') — a shorter, plausible-sounding
    # guess instead of the exact required string. The quoted repetition
    # below and the explicit "no abbreviating" line are the fix for that
    # specific failure; they cost nothing for a model that was already
    # compliant, so this isn't a regression risk for qwen3.8.
    #
    # A third failure, found by tracing real runs of a local model (Qwen3.5-9B): on FINISH
    # the answer is written into `task`, the same field used to instruct workers, and the
    # model often put an instruction there ("List all files currently accessible...") or
    # echoed the question, discarding a correct worker answer already in the history; in
    # some runs it finished at step one without asking any worker. The FINISH rules in
    # the prompt below mostly fixed both (CLAUDE.md). The exact wording matters: this text,
    # appended to the original sentence, had 0 defect runs in 44; a reworded version of the
    # same rules had 3 in 44. A prompt fix, not a structural one: the answer still travels in `task`.
    decisions = [*worker_names, "FINISH", *(["OUT_OF_SCOPE"] if config.scope else [])]
    quoted_names = ", ".join(f'"{name}"' for name in decisions)
    # Appended after the validated text, and only when a worker has a description, so an agent without any gets
    # exactly the prompt that was validated. A worker name alone misrouted a real agent: questions about what
    # documents say went to the worker named "files", which cannot read inside documents (PROJECT.md, libby).
    roles = "".join(f' Worker "{w.name}": {w.description.strip()}' for w in config.workers if w.description)
    roles = f" What each worker is for.{roles} A question about what these workers cover needs one of them to answer it." if roles else ""
    system_prompt = SystemMessage(
        content=(
            f"You are a supervisor managing these workers: {', '.join(worker_names)}. "
            "Given the conversation so far, decide which worker should act next to "
            'make progress, or set next="FINISH" if the task is already answered. '
            f'`next` must be exactly one of these strings, character-for-character: '
            f"{quoted_names}. Copy one of them verbatim — do not abbreviate, "
            "shorten, or paraphrase a worker's name, and nothing else, not a "
            "sentence, not an answer. `task` is the specific instruction for that "
            "worker, or, only when next is FINISH, the final answer to give the "
            "user. "
            'When you set next="FINISH", `task` is the reply the user will read: '
            "write it as your own direct answer to the user, based on what the "
            "workers reported above. It must never be an instruction and never a "
            "repeat of the question. Do not choose FINISH before a worker has "
            "answered, unless the question needs no worker at all."
            + roles
            + (
                f" Scope: this agent is for {config.scope.covers.strip()} If the question is clearly not about any of that, set "
                'next="OUT_OF_SCOPE" and leave `task` empty: do not answer it and do not choose a worker. If it could plausibly be '
                "about it, even loosely or only by a name or a place, treat it as in scope and choose a worker as usual."
                if config.scope
                else ""
            )
        )
    )

    max_hops = config.max_hops
    default_depth = config.default_depth
    cap_message = SystemMessage(
        content=(
            "No more workers are available for this question. Set next=\"FINISH\" and write the final answer in `task` "
            "from what the workers have reported above; if they did not find what was asked, say so."
        )
    )

    routed_key = f"routed:{config.name}"

    def supervisor_node(state: AgentState) -> dict[str, Any]:
        scratch = state.get("scratch", {})
        # The count is per question: scratch outlives a question when the thread has a checkpointer, so it is keyed by
        # how many questions the thread has seen.
        turn = sum(isinstance(m, HumanMessage) for m in state["messages"])
        hops = scratch.get("hops", 0) if scratch.get("turn") == turn else 0
        capped = max_hops is not None and hops >= max_hops
        decision = structured_model.invoke(
            [system_prompt, *_flatten_for_supervisor(state["messages"]), *([cap_message] if capped else [])]
        )
        if capped and decision.next != "FINISH":
            # The model ignored the instruction. Its `task` is a worker instruction, not an answer, so the last worker
            # report is the answer; the run ends here either way, which is the point of the limit.
            reports = [m.content for m in state["messages"] if isinstance(m, AIMessage) and m.content]
            decision = SupervisorDecision(next="FINISH", task=reports[-1] if reports else decision.task)
        if decision.next not in decisions and decision.next != "OUT_OF_SCOPE":
            # A model that abbreviates or invents a name ("dns" for "dnswatch") used to fail the whole request. Ask once with the choices listed;
            # if the answer is still not one of them it raises below, as before.
            retry = structured_model.invoke(
                [system_prompt, *_flatten_for_supervisor(state["messages"]), SystemMessage(content=(
                    f'"{decision.next}" is not one of the choices. Set next to exactly one of: {", ".join(f"{n!r}" for n in decisions)}. Copy it verbatim.'))]
            )
            if retry.next in decisions:
                decision = retry
        if decision.next == "OUT_OF_SCOPE" and config.scope is not None:
            if hops == 0:
                # Declined before any worker ran: the answer is the configured reply, not model text. Routed as FINISH so everything
                # downstream (the event stream, /chat) treats it as the final answer.
                return {
                    "messages": [AIMessage(content=config.scope.reply)],
                    "scratch": {**scratch, "next": "FINISH", "turn": turn, "hops": hops, "out_of_scope": True},
                }
            # A worker has already answered this question, so declining now would throw its answer away: finish with its report.
            reports = [m.content for m in state["messages"] if isinstance(m, AIMessage) and m.content]
            decision = SupervisorDecision(next="FINISH", task=reports[-1] if reports else config.scope.reply)
        first_decision = scratch.get(routed_key) != turn  # this supervisor has not handed this question to a worker yet (a nested one sees its parent's counters, hence its own key)
        if config.require_worker and first_decision and decision.next == "FINISH" and not capped:
            retry = structured_model.invoke(
                [system_prompt, *_flatten_for_supervisor(state["messages"]), SystemMessage(content=(
                    "You may not finish yet. Every question for this agent needs a worker's tool or reference material, and an answer written without it "
                    f"would be made up. Set next to one of the workers: {', '.join(repr(n) for n in worker_names)}, and put the task for it in `task`."))]
            )
            if retry.next in worker_names:  # kept only if it complied; otherwise the original decision stands
                decision = retry
        if decision.next != "FINISH" and decision.next not in worker_names:
            raise ValueError(
                f"supervisor selected unknown worker {decision.next!r}; "
                f"valid values: {decisions}"
            )
        # `task` means "the instruction for the next worker" when routing, and
        # "the final answer" when next == FINISH — uniformly just the message
        # content, no routing-arrow prefix. A prefix would leak internal
        # plumbing into conversation content a worker itself reads as context,
        # and would make FINISH's "final answer" read as a routing note instead
        # of an answer.
        return {
            "messages": [AIMessage(content=decision.task)],
            "scratch": {
                **scratch, "next": decision.next, "turn": turn, "hops": hops + (decision.next != "FINISH"), "out_of_scope": False,
                **({routed_key: turn} if decision.next in worker_names else {}),
            },
        }

    def _route_from_supervisor(state: AgentState) -> str:
        next_worker = state.get("scratch", {}).get("next")
        return END if next_worker in (None, "FINISH") else next_worker

    def _route_from_worker(state: AgentState, config: RunnableConfig) -> str:
        """Fast depth: the worker's closing text is the answer, so the run ends here. Otherwise the supervisor reads it."""
        depth = (config.get("configurable") or {}).get("depth") or default_depth
        return END if depth == "fast" else "supervisor"

    builder = StateGraph(AgentState)
    builder.add_node("supervisor", supervisor_node)
    builder.add_edge(START, "supervisor")

    for worker in config.workers:
        worker_graph = load_and_compile_agent(
            Path(worker.config),
            checkpointer=checkpointer,
            reliability_tracker=reliability_tracker,
            skill_registry=skill_registry,
            memory_store=memory_store,
            mcp_policy=mcp_policy,
        )
        builder.add_node(worker.name, worker_graph)
        builder.add_conditional_edges(worker.name, _route_from_worker, [END, "supervisor"])

    builder.add_conditional_edges("supervisor", _route_from_supervisor)

    return builder.compile(checkpointer=checkpointer)
