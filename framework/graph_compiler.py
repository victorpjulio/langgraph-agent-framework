"""Graph compiler (§2): compiles an AgentConfig into a runnable LangGraph graph.

v0.1 scope: `graph: single` only — a one-node ReAct loop (agent -> tools -> agent,
routed by the prebuilt `tools_condition`, never `Command`, per Decision 2). The
`supervisor`/`pipeline` topologies and custom graph-builder references are v0.3+
(PROJECT.md §2) — requesting them raises NotImplementedError naming the gap rather
than silently falling back to `single`.

§14 (v0.3): when `config.model_router` is set, `call_model` resolves (and binds
tools to) a model *fresh on every visit* via `framework.model_router`, instead of
once at compile time — only there is there real conversation content to route on.
"""

from __future__ import annotations

from typing import Annotated, Any

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.graph.state import CompiledStateGraph
from langgraph.prebuilt import ToolNode, tools_condition
from langchain_core.language_models.chat_models import BaseChatModel
from typing_extensions import TypedDict

from framework.config_schema import AgentConfig
from framework.model_provider import resolve_agent_model
from framework.model_router import resolve_router_model
from framework.reliability import ReliabilityTracker
from framework.tool_registry import ToolRegistry

_SUPPORTED_GRAPHS = {"single"}


class AgentState(TypedDict):
    """Default state schema (§5): one shared schema for the whole graph — a
    per-node-namespaced `scratch` dict is the escape hatch for private working
    memory once a topology with more than one node exists (v0.3+)."""

    messages: Annotated[list, add_messages]
    scratch: dict[str, Any]


def compile_agent_graph(
    config: AgentConfig,
    tool_registry: ToolRegistry,
    *,
    model: BaseChatModel | None = None,
    checkpointer: BaseCheckpointSaver | None = None,
    reliability_tracker: ReliabilityTracker | None = None,
) -> CompiledStateGraph:
    if config.graph not in _SUPPORTED_GRAPHS:
        raise NotImplementedError(
            f"graph={config.graph!r} is not wired up yet — v0.1 only supports "
            "'single' (PROJECT.md §2: 'supervisor'/'pipeline' and custom "
            "graph-builder references land in v0.3+)"
        )

    tools = tool_registry.resolve(config.tools)

    if model is not None:
        # test-injection seam: the caller supplied a model directly, so there's
        # no fallback/routing to do — bind tools ourselves rather than going
        # through resolve_agent_model/model_router, neither of which apply here.
        bound_model = model.bind_tools(tools) if tools else model

        def call_model(state: AgentState) -> dict[str, Any]:
            return {"messages": [bound_model.invoke(state["messages"])]}

    elif config.model_router is not None:
        # §14: fresh resolution every time this node runs, not once here.
        def call_model(state: AgentState) -> dict[str, Any]:
            routed_model = resolve_router_model(
                config.model_router,
                state["messages"],
                tools=tools,
                tracker=reliability_tracker,
            )
            return {"messages": [routed_model.invoke(state["messages"])]}

    else:
        bound_model = resolve_agent_model(
            config, tools, reliability_tracker=reliability_tracker
        )

        def call_model(state: AgentState) -> dict[str, Any]:
            return {"messages": [bound_model.invoke(state["messages"])]}

    builder = StateGraph(AgentState)
    builder.add_node("agent", call_model)
    builder.add_edge(START, "agent")

    if tools:
        builder.add_node("tools", ToolNode(tools))
        builder.add_conditional_edges("agent", tools_condition)
        builder.add_edge("tools", "agent")
    else:
        builder.add_edge("agent", END)

    return builder.compile(checkpointer=checkpointer)
