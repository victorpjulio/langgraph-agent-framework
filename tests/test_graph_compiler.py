import sys
from pathlib import Path

import pytest
from langchain_core.embeddings import DeterministicFakeEmbedding
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.runnables import RunnableLambda
from langchain_core.tools import tool
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.store.memory import InMemoryStore
from langgraph.types import Command

from framework.config_schema import (
    AgentConfig,
    AuthorizationConfig,
    EmbeddingConfig,
    GuidebookConfig,
    KnowledgeBaseConfig,
    ModelCandidate,
    ModelConfig,
    ModelRouterConfig,
    SkillsConfig,
    ToolBinding,
    load_agent_config,
)
from framework.graph_compiler import compile_agent_graph, resolve_agent_tools
from framework.knowledge_base import ingest_texts
from framework.reliability import ReliabilityTracker
from framework.skill_registry import SkillRegistry
from framework.tool_access import McpPolicy, McpPolicyMatch, McpPolicyRule
from framework.tool_registry import ToolRegistry
from tests.fixtures import fake_authorizer

MCP_ECHO_SERVER = str(Path(__file__).parent / "fixtures" / "mcp_echo_server.py")
MCP_MULTI_TOOL_SERVER = str(Path(__file__).parent / "fixtures" / "mcp_multi_tool_server.py")
SUPERVISOR_FIXTURE = Path(__file__).parent / "fixtures" / "supervisor_agent.yaml"


@tool
def word_count(text: str) -> int:
    """Count words in text."""
    return len(text.split())


class FakeToolCallingChatModel(GenericFakeChatModel):
    """GenericFakeChatModel's `bind_tools` raises NotImplementedError (the base
    class's default) — this override makes it a no-op so canned tool-call
    messages can be replayed without a real provider validating the schema."""

    def bind_tools(self, tools, *, tool_choice=None, **kwargs):
        return self


class FakeStructuredOutputChatModel(GenericFakeChatModel):
    """`GenericFakeChatModel.with_structured_output` raises NotImplementedError
    (confirmed by hand) — this override parses each canned AIMessage's content
    as JSON into the requested schema, so the supervisor node's structured-
    output calls can be tested without a real provider's tool-calling-based
    structured-output implementation."""

    def bind_tools(self, tools, *, tool_choice=None, **kwargs):
        return self

    def with_structured_output(self, schema, **kwargs):
        model = self

        def _parse(input):
            message = model.invoke(input)
            return schema.model_validate_json(message.content)

        return RunnableLambda(_parse)


def _config(tools: list[str]) -> AgentConfig:
    return AgentConfig(
        name="test-agent",
        model=ModelConfig(provider="anthropic", model="claude-sonnet-4-6"),
        tools=tools,
    )


def _registry() -> ToolRegistry:
    registry = ToolRegistry()
    registry.register(word_count)
    return registry


def test_single_topology_no_tools_goes_straight_to_end():
    fake_model = GenericFakeChatModel(messages=iter([AIMessage(content="hi there")]))
    graph = compile_agent_graph(_config(tools=[]), ToolRegistry(), model=fake_model)

    result = graph.invoke({"messages": [HumanMessage("hello")], "scratch": {}})

    assert result["messages"][-1].content == "hi there"


def test_single_topology_loops_through_tool_call_then_ends():
    tool_call_msg = AIMessage(
        content="",
        tool_calls=[{"name": "word_count", "args": {"text": "hello world"}, "id": "1"}],
    )
    final_msg = AIMessage(content="there are 2 words")
    fake_model = FakeToolCallingChatModel(messages=iter([tool_call_msg, final_msg]))

    graph = compile_agent_graph(
        _config(tools=["word_count"]), _registry(), model=fake_model
    )
    result = graph.invoke(
        {"messages": [HumanMessage("count: hello world")], "scratch": {}}
    )

    messages = result["messages"]
    tool_messages = [m for m in messages if isinstance(m, ToolMessage)]
    assert len(tool_messages) == 1
    assert tool_messages[0].content == "2"
    assert messages[-1].content == "there are 2 words"
    assert not messages[-1].tool_calls


def test_unsupported_graph_type_raises_not_implemented():
    config = _config(tools=[])
    config.graph = "pipeline"  # still not built — "supervisor" is (v0.3)
    with pytest.raises(NotImplementedError, match="pipeline"):
        compile_agent_graph(config, ToolRegistry(), model=GenericFakeChatModel(messages=iter([])))


def test_configured_fallback_model_is_used_when_primary_fails(monkeypatch):
    primary = FakeToolCallingChatModel(messages=iter([]))  # empty -> raises on invoke
    fallback = FakeToolCallingChatModel(messages=iter([AIMessage(content="from fallback")]))

    def fake_resolve_model(model_config):
        return primary if model_config.provider == "anthropic" else fallback

    monkeypatch.setattr("framework.model_provider.resolve_model", fake_resolve_model)

    config = _config(tools=[])
    config.fallback_model = ModelConfig(provider="openai", model="gpt-4o-mini")

    graph = compile_agent_graph(config, ToolRegistry())  # no model override -> real resolution path
    result = graph.invoke({"messages": [HumanMessage("hi")], "scratch": {}})
    assert result["messages"][-1].content == "from fallback"


def test_mcp_tool_works_through_a_real_compiled_graph():
    """Not mocked: real MCP subprocess, real ToolNode dispatch to the sync-
    bridged tool, inside a real compiled graph — the fake piece is only the
    model's canned tool-call message."""
    binding = ToolBinding(
        type="mcp", name="echo-server", command=sys.executable, args=[MCP_ECHO_SERVER]
    )
    tool_call_msg = AIMessage(
        content="",
        tool_calls=[{"name": "echo_reverse", "args": {"text": "hello"}, "id": "1"}],
    )
    final_msg = AIMessage(content="reversed it for you")
    fake_model = FakeToolCallingChatModel(messages=iter([tool_call_msg, final_msg]))

    graph = compile_agent_graph(_config(tools=[binding]), ToolRegistry(), model=fake_model)
    result = graph.invoke({"messages": [HumanMessage("reverse hello")], "scratch": {}})

    tool_messages = [m for m in result["messages"] if isinstance(m, ToolMessage)]
    assert len(tool_messages) == 1
    assert tool_messages[0].content[0]["text"] == "olleh"
    assert result["messages"][-1].content == "reversed it for you"


def test_knowledge_base_tool_works_through_a_real_compiled_graph(tmp_path, monkeypatch):
    """§13: not mocked at the storage layer — a real `InMemoryVectorStore`
    persisted to a real file, loaded back inside a real compiled graph's real
    ToolNode dispatch. Only the embedding provider call is faked, same split
    as tests/test_knowledge_base.py."""
    monkeypatch.setattr(
        "framework.knowledge_base.init_embeddings",
        lambda model, provider, **kwargs: DeterministicFakeEmbedding(size=16),
    )
    kb_config = KnowledgeBaseConfig(
        name="facts_kb",
        backend="in_memory",
        embedding=EmbeddingConfig(provider="ollama", model="unused"),
        persist_path=str(tmp_path / "kb.json"),
        top_k=1,
    )
    ingest_texts(kb_config, ["widgets are small manufactured parts"])

    config = AgentConfig(
        name="kb-agent",
        model=ModelConfig(provider="anthropic", model="claude-sonnet-4-6"),
        knowledge_bases=[kb_config],
    )
    tool_call_msg = AIMessage(
        content="",
        tool_calls=[{"name": "facts_kb", "args": {"query": "widgets"}, "id": "1"}],
    )
    final_msg = AIMessage(content="widgets are small manufactured parts")
    fake_model = FakeToolCallingChatModel(messages=iter([tool_call_msg, final_msg]))

    graph = compile_agent_graph(config, ToolRegistry(), model=fake_model)
    result = graph.invoke({"messages": [HumanMessage("what are widgets?")], "scratch": {}})

    tool_messages = [m for m in result["messages"] if isinstance(m, ToolMessage)]
    assert len(tool_messages) == 1
    assert tool_messages[0].content[0]["text"] == "widgets are small manufactured parts"
    assert result["messages"][-1].content == "widgets are small manufactured parts"


def test_guidebook_reader_and_fallback_retriever_work_through_a_real_compiled_graph(
    tmp_path, monkeypatch
):
    """§10: not mocked at the storage layer — a real guidebook file, real
    section-splitting, real `InMemoryVectorStore` indexing, both tools
    dispatched through a real `ToolNode`. Only the embedding provider call is
    faked. Scenario: the model reads the guidebook first (as its own
    instructions tell it to), decides it isn't confident, then calls the
    fallback retriever the reader tool named — proving both tools are wired
    onto the same node and the reader's instructions correctly point at the
    retriever's real name."""
    monkeypatch.setattr(
        "framework.knowledge_base.init_embeddings",
        lambda model, provider, **kwargs: DeterministicFakeEmbedding(size=16),
    )
    guidebook_path = tmp_path / "widgets.md"
    guidebook_path.write_text(
        "### Case: widget won't spin\nCheck the motor bearing for debris.\n"
    )
    guidebook_config = GuidebookConfig(
        path=str(guidebook_path),
        retriever=KnowledgeBaseConfig(
            name="widgets_guidebook",
            backend="in_memory",
            embedding=EmbeddingConfig(provider="ollama", model="unused"),
            persist_path=str(tmp_path / "guidebook_kb.json"),
            top_k=1,
        ),
    )

    config = AgentConfig(
        name="guidebook-agent",
        model=ModelConfig(provider="anthropic", model="claude-sonnet-4-6"),
        guidebooks=[guidebook_config],
    )
    read_call = AIMessage(
        content="", tool_calls=[{"name": "read_widgets_guidebook", "args": {}, "id": "1"}]
    )
    retrieve_call = AIMessage(
        content="",
        tool_calls=[
            {"name": "widgets_guidebook", "args": {"query": "won't spin"}, "id": "2"}
        ],
    )
    final_msg = AIMessage(content="check the motor bearing")
    fake_model = FakeToolCallingChatModel(
        messages=iter([read_call, retrieve_call, final_msg])
    )

    graph = compile_agent_graph(config, ToolRegistry(), model=fake_model)
    result = graph.invoke({"messages": [HumanMessage("widget won't spin")], "scratch": {}})

    tool_messages = [m for m in result["messages"] if isinstance(m, ToolMessage)]
    assert len(tool_messages) == 2
    assert "### Case: widget won't spin" in tool_messages[0].content
    assert tool_messages[1].content[0]["text"] == "### Case: widget won't spin\nCheck the motor bearing for debris."
    assert result["messages"][-1].content == "check the motor bearing"


def test_guidebook_with_remote_retriever_falls_back_to_an_already_resolved_tool(tmp_path):
    """§10 (v0.7): closes the real, documented ops-triage gap — the
    below-threshold fallback names an already-resolved tool from
    config.tools (standing in for a real type: a2a knowledge_base skill;
    the mechanism is identical regardless of what resolved the tool) rather
    than building a local retriever. No embedding provider involved at all
    — if this path tried to index anything, the real (unfaked)
    init_embeddings call would fail this test."""

    @tool
    def knowledge_base(query: str) -> str:
        """Search the remote knowledge base."""
        return f"remote result for: {query}"

    guidebook_path = tmp_path / "widgets.md"
    guidebook_path.write_text(
        "### Case: widget won't spin\nCheck the motor bearing for debris.\n"
    )
    guidebook_config = GuidebookConfig(path=str(guidebook_path), remote_retriever="knowledge_base")

    registry = ToolRegistry()
    registry.register(knowledge_base)
    config = AgentConfig(
        name="remote-guidebook-agent",
        model=ModelConfig(provider="anthropic", model="claude-sonnet-4-6"),
        tools=["knowledge_base"],
        guidebooks=[guidebook_config],
    )
    read_call = AIMessage(
        content="", tool_calls=[{"name": "read_knowledge_base", "args": {}, "id": "1"}]
    )
    retrieve_call = AIMessage(
        content="",
        tool_calls=[{"name": "knowledge_base", "args": {"query": "won't spin"}, "id": "2"}],
    )
    final_msg = AIMessage(content="check the motor bearing")
    fake_model = FakeToolCallingChatModel(messages=iter([read_call, retrieve_call, final_msg]))

    graph = compile_agent_graph(config, registry, model=fake_model)
    result = graph.invoke({"messages": [HumanMessage("widget won't spin")], "scratch": {}})

    tool_messages = [m for m in result["messages"] if isinstance(m, ToolMessage)]
    assert len(tool_messages) == 2
    assert "### Case: widget won't spin" in tool_messages[0].content
    assert "knowledge_base" in tool_messages[0].content  # reader names the real remote tool
    assert tool_messages[1].content == "remote result for: won't spin"
    assert result["messages"][-1].content == "check the motor bearing"


def test_guidebook_remote_retriever_naming_an_unresolved_tool_raises_at_compile_time(tmp_path):
    guidebook_path = tmp_path / "widgets.md"
    guidebook_path.write_text("### Case: x\ny\n")
    guidebook_config = GuidebookConfig(path=str(guidebook_path), remote_retriever="nonexistent_tool")

    config = AgentConfig(
        name="broken-remote-guidebook-agent",
        model=ModelConfig(provider="anthropic", model="claude-sonnet-4-6"),
        guidebooks=[guidebook_config],
    )

    with pytest.raises(ValueError, match="nonexistent_tool"):
        resolve_agent_tools(config, ToolRegistry(), checkpointer=None)


def test_load_skill_tool_works_through_a_real_compiled_graph_and_prompt_lists_it(
    tmp_path, monkeypatch
):
    """§10 lazy tier: real SkillRegistry scanning a real skills/ directory,
    real load_skill dispatch through a real ToolNode, and — the actual new
    wiring here, not covered by tool-dispatch alone — a real check that the
    skill listing System Message is the first thing the model receives on
    every call, not just present somewhere in the graph."""
    skill_dir = tmp_path / "citation_style"
    skill_dir.mkdir()
    (skill_dir / "SKILL.md").write_text(
        "---\nname: citation_style\ndescription: How to cite sources\n---\n\n"
        "Always cite the URL in parentheses."
    )
    registry = SkillRegistry(tmp_path)

    class RecordingFakeChatModel(FakeToolCallingChatModel):
        received: list = []

        def _generate(self, messages, stop=None, run_manager=None, **kwargs):
            self.received.append(messages)
            return super()._generate(messages, stop=stop, run_manager=run_manager, **kwargs)

    load_call = AIMessage(
        content="", tool_calls=[{"name": "load_skill", "args": {"name": "citation_style"}, "id": "1"}]
    )
    final_msg = AIMessage(content="done, cited per the loaded skill")
    fake_model = RecordingFakeChatModel(messages=iter([load_call, final_msg]))

    config = AgentConfig(
        name="skill-agent",
        model=ModelConfig(provider="anthropic", model="claude-sonnet-4-6"),
        skills=SkillsConfig(agent=["citation_style"]),
    )

    graph = compile_agent_graph(
        config, ToolRegistry(), model=fake_model, skill_registry=registry
    )
    result = graph.invoke({"messages": [HumanMessage("cite example.com")], "scratch": {}})

    assert isinstance(fake_model.received[0][0], SystemMessage)
    assert "citation_style: How to cite sources" in fake_model.received[0][0].content

    tool_messages = [m for m in result["messages"] if isinstance(m, ToolMessage)]
    assert tool_messages[0].content == "Always cite the URL in parentheses."
    assert result["messages"][-1].content == "done, cited per the loaded skill"


def test_skills_not_in_registry_resolve_to_no_system_prompt_and_no_load_skill_tool():
    """§10: an unresolved name (e.g. citation_style's real inlined-tier
    location, not this lazy registry) is a no-op, not an error — confirmed
    the compiled graph behaves exactly as if skills: were never set."""
    config = AgentConfig(
        name="no-skills-agent",
        model=ModelConfig(provider="anthropic", model="claude-sonnet-4-6"),
        skills=SkillsConfig(agent=["citation_style"]),
    )
    fake_model = GenericFakeChatModel(messages=iter([AIMessage(content="hi")]))

    graph = compile_agent_graph(
        config, ToolRegistry(), model=fake_model, skill_registry=SkillRegistry("/nonexistent")
    )
    result = graph.invoke({"messages": [HumanMessage("hello")], "scratch": {}})

    assert result["messages"][-1].content == "hi"


def test_agent_local_inlined_skill_is_string_inlined_into_the_system_prompt(tmp_path):
    """§10 inlined tier: a real agent-local skills/citation_style.md file,
    resolved and concatenated into a real SystemMessage — no tool call
    involved at all, unlike the lazy tier."""
    agent_dir = tmp_path / "my-agent"
    (agent_dir / "skills").mkdir(parents=True)
    (agent_dir / "skills" / "citation_style.md").write_text(
        "---\nname: citation_style\ndescription: how to cite\n---\n\nAlways cite the URL."
    )

    class RecordingFakeChatModel(GenericFakeChatModel):
        received: list = []

        def _generate(self, messages, stop=None, run_manager=None, **kwargs):
            self.received.append(messages)
            return super()._generate(messages, stop=stop, run_manager=run_manager, **kwargs)

    fake_model = RecordingFakeChatModel(messages=iter([AIMessage(content="cited")]))
    config = AgentConfig(
        name="inlined-agent",
        model=ModelConfig(provider="anthropic", model="claude-sonnet-4-6"),
        skills=SkillsConfig(agent=["citation_style"]),
    )

    graph = compile_agent_graph(
        config,
        ToolRegistry(),
        model=fake_model,
        # empty registry (points at a real, but skill-less, directory) —
        # proves resolution comes from the inlined tier, not the lazy one.
        skill_registry=SkillRegistry(tmp_path / "skills"),
        agent_dir=agent_dir,
    )
    graph.invoke({"messages": [HumanMessage("cite example.com")], "scratch": {}})

    assert isinstance(fake_model.received[0][0], SystemMessage)
    assert "Always cite the URL." in fake_model.received[0][0].content


def test_lazy_tier_wins_over_inlined_when_the_same_name_exists_in_both(tmp_path):
    """§10 precedence, confirmed by a real compiled graph, not just the
    resolver unit tests: a name registered under the lazy tier's
    <name>/SKILL.md is tool-callable only — an agent-local inlined file
    with the same name must be ignored entirely, never concatenated in."""
    lazy_skills_dir = tmp_path / "skills"
    (lazy_skills_dir / "citation_style").mkdir(parents=True)
    (lazy_skills_dir / "citation_style" / "SKILL.md").write_text(
        "---\nname: citation_style\ndescription: lazy version\n---\n\nLAZY BODY"
    )
    agent_dir = tmp_path / "my-agent"
    (agent_dir / "skills").mkdir(parents=True)
    (agent_dir / "skills" / "citation_style.md").write_text(
        "---\nname: citation_style\ndescription: inlined version\n---\n\nINLINED BODY"
    )

    class RecordingFakeChatModel(FakeToolCallingChatModel):
        received: list = []

        def _generate(self, messages, stop=None, run_manager=None, **kwargs):
            self.received.append(messages)
            return super()._generate(messages, stop=stop, run_manager=run_manager, **kwargs)

    fake_model = RecordingFakeChatModel(messages=iter([AIMessage(content="ok")]))
    config = AgentConfig(
        name="precedence-agent",
        model=ModelConfig(provider="anthropic", model="claude-sonnet-4-6"),
        skills=SkillsConfig(agent=["citation_style"]),
    )

    graph = compile_agent_graph(
        config,
        ToolRegistry(),
        model=fake_model,
        skill_registry=SkillRegistry(lazy_skills_dir),
        agent_dir=agent_dir,
    )
    graph.invoke({"messages": [HumanMessage("hi")], "scratch": {}})

    prompt_content = fake_model.received[0][0].content
    assert "citation_style: lazy version" in prompt_content
    assert "INLINED BODY" not in prompt_content
    assert "LAZY BODY" not in prompt_content  # lazy body is fetched via load_skill, not inlined


def test_memory_tools_cross_thread_through_two_separate_compiled_graphs():
    """§13: the actual design goal — memory bypasses thread_id entirely, by
    design, so this test deliberately uses no checkpointer at all. One real
    InMemoryStore, two separate compile_agent_graph() calls (standing in for
    two independent conversations), a fact remembered in the first is
    recalled in the second."""
    store = InMemoryStore()
    config = AgentConfig(
        name="memory-agent",
        model=ModelConfig(provider="anthropic", model="claude-sonnet-4-6"),
        memory=True,
    )

    remember_call = AIMessage(
        content="",
        tool_calls=[{"name": "remember", "args": {"fact": "the sky is blue"}, "id": "1"}],
    )
    remember_done = AIMessage(content="got it")
    first_conversation_model = FakeToolCallingChatModel(
        messages=iter([remember_call, remember_done])
    )
    first_graph = compile_agent_graph(
        config, ToolRegistry(), model=first_conversation_model, memory_store=store
    )
    first_graph.invoke({"messages": [HumanMessage("remember: the sky is blue")], "scratch": {}})

    recall_call = AIMessage(
        content="", tool_calls=[{"name": "recall", "args": {"query": "sky"}, "id": "2"}]
    )
    recall_answer = AIMessage(content="the sky is blue")
    second_conversation_model = FakeToolCallingChatModel(
        messages=iter([recall_call, recall_answer])
    )
    second_graph = compile_agent_graph(
        config, ToolRegistry(), model=second_conversation_model, memory_store=store
    )
    result = second_graph.invoke(
        {"messages": [HumanMessage("what do you remember about the sky?")], "scratch": {}}
    )

    tool_messages = [m for m in result["messages"] if isinstance(m, ToolMessage)]
    assert tool_messages[0].content == [{"type": "text", "text": "the sky is blue"}]
    assert result["messages"][-1].content == "the sky is blue"


def test_memory_true_injects_a_system_message_nudging_recall():
    """Regression guard for a real, live finding (docs/design.md §13): a real
    local model (qwen3.8), asked a question in a brand-new conversation that
    depended on a fact remembered in a *different* one, answered "I don't
    have memory of past conversations" and never even tried calling recall
    — the tool's own description wasn't enough. Confirmed by hand that an
    explicit system message fixes this completely, live, twice. This test
    guards that the message is actually sent, the same way the skills one
    guards the skill listing."""

    class RecordingFakeChatModel(FakeToolCallingChatModel):
        received: list = []

        def _generate(self, messages, stop=None, run_manager=None, **kwargs):
            self.received.append(messages)
            return super()._generate(messages, stop=stop, run_manager=run_manager, **kwargs)

    fake_model = RecordingFakeChatModel(messages=iter([AIMessage(content="hi")]))
    config = AgentConfig(
        name="memory-agent",
        model=ModelConfig(provider="anthropic", model="claude-sonnet-4-6"),
        memory=True,
    )

    graph = compile_agent_graph(
        config, ToolRegistry(), model=fake_model, memory_store=InMemoryStore()
    )
    graph.invoke({"messages": [HumanMessage("hello")], "scratch": {}})

    assert isinstance(fake_model.received[0][0], SystemMessage)
    assert "recall" in fake_model.received[0][0].content


def test_memory_true_without_a_store_binds_no_memory_tools():
    """Same "opted in, no backing resource provided" shape as skill_
    registry=None — not an error, confirmed the graph behaves exactly as if
    memory: true were never set."""
    config = AgentConfig(
        name="memory-agent-no-store",
        model=ModelConfig(provider="anthropic", model="claude-sonnet-4-6"),
        memory=True,
    )
    fake_model = GenericFakeChatModel(messages=iter([AIMessage(content="hi")]))

    graph = compile_agent_graph(config, ToolRegistry(), model=fake_model, memory_store=None)
    result = graph.invoke({"messages": [HumanMessage("hello")], "scratch": {}})

    assert result["messages"][-1].content == "hi"


def test_requires_approval_gates_a_tool_through_a_real_compiled_graph(monkeypatch):
    """§6: config.requires_approval names a real, config.tools-resolved tool
    by name — the gate applies to whatever ToolRegistry actually resolves,
    not a separate mechanism. Real interrupt()/resume via a real
    InMemorySaver, not mocked."""

    @tool
    def send_email(to: str) -> str:
        """Sends an email."""
        return f"sent to {to}"

    registry = ToolRegistry()
    registry.register(send_email)
    config = AgentConfig(
        name="approval-agent",
        model=ModelConfig(provider="anthropic", model="claude-sonnet-4-6"),
        tools=["send_email"],
        requires_approval=["send_email"],
    )
    tool_call = AIMessage(
        content="", tool_calls=[{"name": "send_email", "args": {"to": "a@b.com"}, "id": "1"}]
    )
    final = AIMessage(content="sent it")
    fake_model = FakeToolCallingChatModel(messages=iter([tool_call, final]))
    checkpointer = InMemorySaver()

    graph = compile_agent_graph(
        config, registry, model=fake_model, checkpointer=checkpointer
    )
    invoke_config = {"configurable": {"thread_id": "approval-thread"}}

    result = graph.invoke({"messages": [HumanMessage("email a@b.com")]}, config=invoke_config)
    assert result["__interrupt__"][0].value == {"tool": "send_email", "args": {"to": "a@b.com"}}

    resumed = graph.invoke(Command(resume={"approved": True}), config=invoke_config)
    tool_messages = [m for m in resumed["messages"] if isinstance(m, ToolMessage)]
    assert tool_messages[0].content == "sent to a@b.com"
    assert resumed["messages"][-1].content == "sent it"


def test_requires_approval_without_a_checkpointer_raises_at_compile_time():
    """A checkpointer-less interrupt could pause but never resume — that's a
    conversation that can start and never finish, so this raises loudly at
    compile time rather than being discovered mid-conversation."""

    @tool
    def send_email(to: str) -> str:
        """Sends an email."""
        return f"sent to {to}"

    registry = ToolRegistry()
    registry.register(send_email)
    config = AgentConfig(
        name="approval-agent-no-checkpointer",
        model=ModelConfig(provider="anthropic", model="claude-sonnet-4-6"),
        tools=["send_email"],
        requires_approval=["send_email"],
    )

    with pytest.raises(ValueError, match="checkpointer"):
        compile_agent_graph(config, registry, checkpointer=None)


def test_authorize_node_allows_a_permitted_tool_call_through_a_real_compiled_graph():
    """§15: a real tool actually executes when the (real, module-level,
    dotted-ref-loaded) Authorizer allows it — not mocked at the node level,
    a genuine graph run through ToolNode dispatch."""
    fake_authorizer.CALLS.clear()

    @tool
    def read_notebook(notebook_id: str) -> str:
        """Read a notebook."""
        return f"contents of {notebook_id}"

    registry = ToolRegistry()
    registry.register(read_notebook)
    binding = ToolBinding(
        name="read_notebook",
        authorization=AuthorizationConfig(
            resource_type="notebook", action="viewer", resource_id_from="notebook_id"
        ),
    )
    config = AgentConfig(
        name="authz-agent-allow",
        model=ModelConfig(provider="anthropic", model="claude-sonnet-4-6"),
        tools=[binding],
        authorizer="tests.fixtures.fake_authorizer:ALWAYS_ALLOW",
    )
    tool_call_msg = AIMessage(
        content="",
        tool_calls=[{"name": "read_notebook", "args": {"notebook_id": "nb-1"}, "id": "1"}],
    )
    final_msg = AIMessage(content="here it is")
    fake_model = FakeToolCallingChatModel(messages=iter([tool_call_msg, final_msg]))

    graph = compile_agent_graph(config, registry, model=fake_model)
    result = graph.invoke(
        {"messages": [HumanMessage("read nb-1")], "scratch": {}},
        config={"configurable": {"identity": {"subject": "alice"}, "workspace": "ws-1"}},
    )

    tool_messages = [m for m in result["messages"] if isinstance(m, ToolMessage)]
    assert len(tool_messages) == 1
    assert tool_messages[0].content == "contents of nb-1"
    assert result["messages"][-1].content == "here it is"
    assert fake_authorizer.CALLS == [("alice", "ws-1", "notebook", "nb-1", "viewer")]


def test_authorize_node_denies_a_tool_call_without_running_the_real_tool():
    """§15: allow=False is an unconditional deny — the real tool function
    must never run at all, confirmed by a mutable counter the tool itself
    increments, not just by inspecting the returned message."""
    fake_authorizer.CALLS.clear()
    call_count = {"n": 0}

    @tool
    def delete_notebook(notebook_id: str) -> str:
        """Delete a notebook."""
        call_count["n"] += 1
        return f"deleted {notebook_id}"

    registry = ToolRegistry()
    registry.register(delete_notebook)
    binding = ToolBinding(
        name="delete_notebook",
        authorization=AuthorizationConfig(
            resource_type="notebook", action="owner", resource_id_from="notebook_id"
        ),
    )
    config = AgentConfig(
        name="authz-agent-deny",
        model=ModelConfig(provider="anthropic", model="claude-sonnet-4-6"),
        tools=[binding],
        authorizer="tests.fixtures.fake_authorizer:ALWAYS_DENY",
    )
    tool_call_msg = AIMessage(
        content="",
        tool_calls=[{"name": "delete_notebook", "args": {"notebook_id": "nb-1"}, "id": "1"}],
    )
    final_msg = AIMessage(content="sorry, couldn't do that")
    fake_model = FakeToolCallingChatModel(messages=iter([tool_call_msg, final_msg]))

    graph = compile_agent_graph(config, registry, model=fake_model)
    result = graph.invoke(
        {"messages": [HumanMessage("delete nb-1")], "scratch": {}},
        config={"configurable": {"identity": {"subject": "alice"}, "workspace": "ws-1"}},
    )

    assert call_count["n"] == 0  # the real tool never ran
    tool_messages = [m for m in result["messages"] if isinstance(m, ToolMessage)]
    assert len(tool_messages) == 1
    assert "Access denied" in tool_messages[0].content
    assert "not permitted" in tool_messages[0].content
    assert tool_messages[0].tool_call_id == "1"


def test_authorize_node_workspace_level_check_passes_resource_id_none():
    """§15: no resource_id_from -> a workspace-level check (list/create),
    passing resource_id=None to Authorizer.check()."""
    fake_authorizer.CALLS.clear()

    @tool
    def create_notebook(title: str) -> str:
        """Create a notebook."""
        return f"created {title}"

    registry = ToolRegistry()
    registry.register(create_notebook)
    binding = ToolBinding(
        name="create_notebook",
        authorization=AuthorizationConfig(resource_type="notebook", action="editor"),
    )
    config = AgentConfig(
        name="authz-agent-workspace-level",
        model=ModelConfig(provider="anthropic", model="claude-sonnet-4-6"),
        tools=[binding],
        authorizer="tests.fixtures.fake_authorizer:ALWAYS_ALLOW",
    )
    tool_call_msg = AIMessage(
        content="",
        tool_calls=[{"name": "create_notebook", "args": {"title": "My Notebook"}, "id": "1"}],
    )
    final_msg = AIMessage(content="done")
    fake_model = FakeToolCallingChatModel(messages=iter([tool_call_msg, final_msg]))

    graph = compile_agent_graph(config, registry, model=fake_model)
    graph.invoke(
        {"messages": [HumanMessage("create one")], "scratch": {}},
        config={"configurable": {"identity": {"subject": "alice"}, "workspace": "ws-1"}},
    )

    assert fake_authorizer.CALLS == [("alice", "ws-1", "notebook", None, "editor")]


def test_authorize_node_raises_when_identity_or_workspace_missing():
    """A pending call needing authorization with no identity/workspace
    supplied at invoke time raises loudly — the same "misconfigured safety-
    relevant field must not silently degrade" posture as requires_approval."""

    @tool
    def read_notebook(notebook_id: str) -> str:
        """Read a notebook."""
        return f"contents of {notebook_id}"

    registry = ToolRegistry()
    registry.register(read_notebook)
    binding = ToolBinding(
        name="read_notebook",
        authorization=AuthorizationConfig(
            resource_type="notebook", action="viewer", resource_id_from="notebook_id"
        ),
    )
    config = AgentConfig(
        name="authz-agent-missing-identity",
        model=ModelConfig(provider="anthropic", model="claude-sonnet-4-6"),
        tools=[binding],
        authorizer="tests.fixtures.fake_authorizer:ALWAYS_ALLOW",
    )
    tool_call_msg = AIMessage(
        content="",
        tool_calls=[{"name": "read_notebook", "args": {"notebook_id": "nb-1"}, "id": "1"}],
    )
    fake_model = FakeToolCallingChatModel(messages=iter([tool_call_msg]))

    graph = compile_agent_graph(config, registry, model=fake_model)
    with pytest.raises(ValueError, match="identity"):
        graph.invoke({"messages": [HumanMessage("read nb-1")], "scratch": {}})


def test_authorize_node_only_gates_tools_that_declare_authorization():
    """An ungated tool bound alongside a gated one still executes normally
    — authorization: is opt-in per tool, not agent-wide once any tool has it."""
    fake_authorizer.CALLS.clear()

    @tool
    def read_notebook(notebook_id: str) -> str:
        """Read a notebook."""
        return f"contents of {notebook_id}"

    @tool
    def web_fetch(url: str) -> str:
        """Fetch a URL."""
        return f"fetched {url}"

    registry = ToolRegistry()
    registry.register(read_notebook)
    registry.register(web_fetch)
    binding = ToolBinding(
        name="read_notebook",
        authorization=AuthorizationConfig(
            resource_type="notebook", action="viewer", resource_id_from="notebook_id"
        ),
    )
    config = AgentConfig(
        name="authz-agent-mixed",
        model=ModelConfig(provider="anthropic", model="claude-sonnet-4-6"),
        tools=[binding, "web_fetch"],
        authorizer="tests.fixtures.fake_authorizer:ALWAYS_ALLOW",
    )
    tool_call_msg = AIMessage(
        content="",
        tool_calls=[
            {"name": "read_notebook", "args": {"notebook_id": "nb-1"}, "id": "1"},
            {"name": "web_fetch", "args": {"url": "http://example.com"}, "id": "2"},
        ],
    )
    final_msg = AIMessage(content="got both")
    fake_model = FakeToolCallingChatModel(messages=iter([tool_call_msg, final_msg]))

    graph = compile_agent_graph(config, registry, model=fake_model)
    result = graph.invoke(
        {"messages": [HumanMessage("do both")], "scratch": {}},
        config={"configurable": {"identity": {"subject": "alice"}, "workspace": "ws-1"}},
    )

    tool_messages = {m.tool_call_id: m.content for m in result["messages"] if isinstance(m, ToolMessage)}
    assert tool_messages["1"] == "contents of nb-1"
    assert tool_messages["2"] == "fetched http://example.com"
    # only the gated call went through Authorizer.check() — web_fetch never did
    assert len(fake_authorizer.CALLS) == 1


def test_resolve_agent_tools_raises_when_authorization_declared_with_no_authorizer():
    @tool
    def read_notebook(notebook_id: str) -> str:
        """Read a notebook."""
        return f"contents of {notebook_id}"

    registry = ToolRegistry()
    registry.register(read_notebook)
    binding = ToolBinding(
        name="read_notebook",
        authorization=AuthorizationConfig(
            resource_type="notebook", action="viewer", resource_id_from="notebook_id"
        ),
    )
    config = AgentConfig(
        name="authz-agent-no-authorizer",
        model=ModelConfig(provider="anthropic", model="claude-sonnet-4-6"),
        tools=[binding],
    )

    with pytest.raises(ValueError, match="no authorizer is configured"):
        resolve_agent_tools(config, registry, checkpointer=None)


def test_agent_level_disallowed_tools_excludes_a_resolved_tool():
    """§16 agent level: a name in disallowed_tools is dropped from the
    compiled graph's own tool set entirely — not just gated, unavailable."""

    @tool
    def read_thing(name: str) -> str:
        """Read a thing."""
        return f"contents of {name}"

    @tool
    def delete_thing(name: str) -> str:
        """Delete a thing."""
        return f"deleted {name}"

    registry = ToolRegistry()
    registry.register(read_thing)
    registry.register(delete_thing)
    config = AgentConfig(
        name="curated-agent",
        model=ModelConfig(provider="anthropic", model="claude-sonnet-4-6"),
        tools=["read_thing", "delete_thing"],
        disallowed_tools=["delete_thing"],
    )

    tools, _, _, _ = resolve_agent_tools(config, registry, checkpointer=None)

    assert [t.name for t in tools] == ["check_self", "read_thing"]


def test_agent_level_allowed_tools_overrides_disallowed():
    """Explicit allow wins over deny — same precedence rule as every other
    curated-access layer and as an earlier framework's own convention."""

    @tool
    def read_thing(name: str) -> str:
        """Read a thing."""
        return f"contents of {name}"

    @tool
    def delete_thing(name: str) -> str:
        """Delete a thing."""
        return f"deleted {name}"

    registry = ToolRegistry()
    registry.register(read_thing)
    registry.register(delete_thing)
    config = AgentConfig(
        name="curated-agent-allow-override",
        model=ModelConfig(provider="anthropic", model="claude-sonnet-4-6"),
        tools=["read_thing", "delete_thing"],
        disallowed_tools=["delete_thing"],
        allowed_tools=["delete_thing"],
    )

    tools, _, _, _ = resolve_agent_tools(config, registry, checkpointer=None)

    assert {t.name for t in tools} == {"check_self", "read_thing", "delete_thing"}


def test_agent_level_allowed_tools_overrides_a_global_mcp_policy_deny():
    """Regression test for a real bug caught live: agent-level allowed_tools
    must override a *global* policy deny too, not just an agent-level deny —
    otherwise the tool is already dropped by _resolve_mcp_binding before
    resolve_agent_tools()'s own filtering stage ever sees it, and there's
    nothing left for the agent-level allow to override. Confirmed live
    against a real MCP subprocess + a real local model (qwen3.8/Ollama)
    before this fix: the model reported it had no delete capability even
    with allowed_tools: [delete_thing] set, because the tool was gone
    already. Real MCP round trip here too, not mocked."""
    policy = McpPolicy(
        policies=[
            McpPolicyRule(
                match=McpPolicyMatch(command=sys.executable, args=[MCP_MULTI_TOOL_SERVER]),
                disallowed_tools=["delete_thing"],
            )
        ]
    )
    registry = ToolRegistry(mcp_policy=policy)
    binding = ToolBinding(
        type="mcp", name="multi-tool-server", command=sys.executable, args=[MCP_MULTI_TOOL_SERVER]
    )
    config = AgentConfig(
        name="curated-agent-global-allow-override",
        model=ModelConfig(provider="anthropic", model="claude-sonnet-4-6"),
        tools=[binding],
        allowed_tools=["delete_thing"],
    )

    tools, _, _, _ = resolve_agent_tools(config, registry, checkpointer=None)

    assert {t.name for t in tools} == {"check_self", "read_thing", "delete_thing"}


def test_model_router_picks_candidate_per_call_through_real_compiled_graph(monkeypatch):
    """§14: no model= override this time — the graph's own call_model closure
    must call into framework.model_router fresh, not resolve once at compile
    time. Two separate invocations of the SAME compiled graph route to two
    different fake models based on each prompt's content."""
    debug_model = GenericFakeChatModel(messages=iter([AIMessage(content="from debugger")]))
    summarize_model = GenericFakeChatModel(messages=iter([AIMessage(content="from summarizer")]))

    def fake_resolve_model(model_config):
        return debug_model if model_config.provider == "anthropic" else summarize_model

    monkeypatch.setattr("framework.model_router.resolve_model", fake_resolve_model)

    config = AgentConfig(
        name="routed-agent",
        model_router=ModelRouterConfig(
            candidates=[
                ModelCandidate(
                    provider="anthropic", model="claude-sonnet-4-6",
                    context_window=200000, speed_tier="medium", handles=["debug"],
                    supports_tools=True,
                ),
                ModelCandidate(
                    provider="ollama", model="qwen3.8",
                    context_window=32000, speed_tier="fast", handles=["summarize"],
                    default=True,
                    supports_tools=True,
                ),
            ]
        ),
    )
    graph = compile_agent_graph(config, ToolRegistry())

    result1 = graph.invoke({"messages": [HumanMessage("please debug this code")]})
    assert result1["messages"][-1].content == "from debugger"

    result2 = graph.invoke({"messages": [HumanMessage("please summarize this")]})
    assert result2["messages"][-1].content == "from summarizer"


def test_reliability_tracker_shared_via_store_lets_a_router_agent_avoid_a_candidate_a_different_agents_fallback_observed_failing(
    monkeypatch,
):
    """§14 (v0.7): the actual, by-design cross-agent signal this feature was
    always meant to carry — "fed by fallback's error-observation point, read
    by the router" (this module's own docstring) — now happens for real once
    a Store-backed tracker is shared across every agent a process serves
    (server.py's new wiring), not just within one agent's own compile. Two
    *separate* `ReliabilityTracker` instances sharing one real `Store`, not
    the same Python object passed twice — the actual thing "Store-backed"
    has to prove, mirroring memory.py's own "two independent compiles share
    one Store" test shape."""
    from langgraph.store.memory import InMemoryStore

    store = InMemoryStore()

    # Agent A: a real fallback_model agent — its primary fails, its fallback
    # succeeds, and wrap_with_tracked_fallback records that failure into the
    # shared tracker/store.
    failing_primary = FakeToolCallingChatModel(messages=iter([]))  # empty -> raises
    working_fallback = FakeToolCallingChatModel(messages=iter([AIMessage(content="from fallback")]))

    def fake_resolve_model_for_fallback(model_config):
        return failing_primary if model_config.provider == "ollama" else working_fallback

    monkeypatch.setattr("framework.model_provider.resolve_model", fake_resolve_model_for_fallback)

    fallback_config = AgentConfig(
        name="flaky-agent",
        model=ModelConfig(provider="ollama", model="flaky-model"),
        fallback_model=ModelConfig(provider="anthropic", model="claude-fallback"),
    )
    tracker_a = ReliabilityTracker(store=store, min_samples=1, open_threshold=0.5)
    fallback_graph = compile_agent_graph(
        fallback_config, ToolRegistry(), reliability_tracker=tracker_a
    )
    result1 = fallback_graph.invoke({"messages": [HumanMessage("hi")], "scratch": {}})
    assert result1["messages"][-1].content == "from fallback"  # primary really failed

    # Agent B: an unrelated model_router agent, compiled separately, with its
    # own independent ReliabilityTracker instance — sharing only the Store.
    # One candidate is the exact (provider, model) pair that just failed
    # above; without the shared history it would win on tag match alone.
    debug_candidate_model = FakeToolCallingChatModel(
        messages=iter([AIMessage(content="from flaky candidate")])
    )
    reliable_candidate_model = FakeToolCallingChatModel(
        messages=iter([AIMessage(content="from reliable candidate")])
    )

    def fake_resolve_model_for_router(model_config):
        return debug_candidate_model if model_config.provider == "ollama" else reliable_candidate_model

    monkeypatch.setattr("framework.model_router.resolve_model", fake_resolve_model_for_router)

    router_config = AgentConfig(
        name="router-agent",
        model_router=ModelRouterConfig(
            candidates=[
                ModelCandidate(
                    provider="ollama", model="flaky-model",  # the exact pair that just failed
                    context_window=200000, speed_tier="fast", handles=["debug"],
                    supports_tools=True,
                ),
                ModelCandidate(
                    provider="anthropic", model="reliable-model",
                    context_window=200000, speed_tier="medium", default=True,
                    supports_tools=True,
                ),
            ]
        ),
    )
    tracker_b = ReliabilityTracker(store=store, min_samples=1, open_threshold=0.5)
    router_graph = compile_agent_graph(router_config, ToolRegistry(), reliability_tracker=tracker_b)

    result2 = router_graph.invoke({"messages": [HumanMessage("please debug this")], "scratch": {}})
    assert result2["messages"][-1].content == "from reliable candidate"


def test_supervisor_routes_to_worker_then_finishes(monkeypatch):
    """§2/v0.3: real compiled worker subgraphs (loaded from their own
    config.yaml via framework.agent_loader, exactly as a supervisor built from
    a real config file would), a real StateGraph with a real conditional edge
    reading scratch["next"] — the only fake pieces are the three models
    (supervisor + two workers), resolved via one monkeypatch covering both
    resolve_agent_model's and _resolve_supervisor_model's calls into
    framework.model_provider.resolve_model."""
    supervisor_decision_1 = AIMessage(
        content='{"next": "research", "task": "Look up information about widgets"}'
    )
    supervisor_decision_2 = AIMessage(
        content='{"next": "FINISH", "task": "Widgets are small manufactured parts."}'
    )
    supervisor_fake = FakeStructuredOutputChatModel(
        messages=iter([supervisor_decision_1, supervisor_decision_2])
    )
    research_fake = GenericFakeChatModel(
        messages=iter([AIMessage(content="Widgets are small manufactured parts.")])
    )
    billing_fake = GenericFakeChatModel(messages=iter([]))  # never called in this scenario

    def fake_resolve_model(model_config):
        return {
            "supervisor-fake": supervisor_fake,
            "worker-research-fake": research_fake,
            "worker-billing-fake": billing_fake,
        }[model_config.model]

    monkeypatch.setattr("framework.model_provider.resolve_model", fake_resolve_model)
    monkeypatch.setattr("framework.graph_compiler.resolve_model", fake_resolve_model)

    config = load_agent_config(SUPERVISOR_FIXTURE)
    graph = compile_agent_graph(config, ToolRegistry())

    result = graph.invoke({"messages": [HumanMessage("what are widgets?")], "scratch": {}})

    assert result["messages"][-1].content == "Widgets are small manufactured parts."
    assert result["scratch"]["next"] == "FINISH"
    # supervisor's routing instruction, the worker's real answer, and the
    # supervisor's final relay all landed in shared message history:
    contents = [m.content for m in result["messages"]]
    assert "Look up information about widgets" in contents


NESTED_SUPERVISOR_FIXTURE = Path(__file__).parent / "fixtures" / "nested_supervisor" / "top.yaml"


def test_checkpointer_and_reliability_tracker_thread_through_nested_supervisors(monkeypatch):
    """§2: a worker can itself be `graph: supervisor` (a cluster of leaf
    workers) — `_compile_supervisor_graph`'s recursive `load_and_compile_agent`
    call previously passed neither `checkpointer` nor `reliability_tracker`
    down to nested workers. Harmless for a plain worker, but a real compile-time
    failure for one with `requires_approval`: `resolve_agent_tools` raises
    "needs a checkpointer to resume from" whenever it sees `checkpointer=None`,
    regardless of whether an ancestor supervisor was compiled with a real one —
    so any leaf nested inside a supervisor (one level or two) could never use
    `requires_approval` at all. Real `InMemorySaver`, real interrupt()/resume,
    real two levels of nesting (`top` -> `mid` -> `leaf`) — no mocking beyond
    the three fake models."""
    top_fake = FakeStructuredOutputChatModel(
        messages=iter(
            [
                AIMessage(content='{"next": "mid", "task": "run the check"}'),
                AIMessage(content='{"next": "FINISH", "task": "done"}'),
            ]
        )
    )
    mid_fake = FakeStructuredOutputChatModel(
        messages=iter(
            [
                AIMessage(content='{"next": "leaf", "task": "invoke the gated tool"}'),
                AIMessage(content='{"next": "FINISH", "task": "gated tool ran"}'),
            ]
        )
    )
    leaf_fake = FakeToolCallingChatModel(
        messages=iter(
            [
                AIMessage(
                    content="",
                    tool_calls=[{"name": "gated_tool", "args": {"value": "x"}, "id": "1"}],
                ),
                AIMessage(content="gated tool result relayed"),
            ]
        )
    )

    def fake_resolve_model(model_config):
        return {"top-fake": top_fake, "mid-fake": mid_fake, "leaf-fake": leaf_fake}[
            model_config.model
        ]

    monkeypatch.setattr("framework.model_provider.resolve_model", fake_resolve_model)
    monkeypatch.setattr("framework.graph_compiler.resolve_model", fake_resolve_model)

    config = load_agent_config(NESTED_SUPERVISOR_FIXTURE)
    checkpointer = InMemorySaver()
    # Compiling at all used to raise here — resolve_agent_tools() saw the leaf
    # worker get checkpointer=None despite a real one existing on this call.
    graph = compile_agent_graph(config, ToolRegistry(), checkpointer=checkpointer)

    invoke_config = {"configurable": {"thread_id": "nested-approval-thread"}}
    result = graph.invoke(
        {"messages": [HumanMessage("please run the check")], "scratch": {}}, config=invoke_config
    )
    assert result["__interrupt__"][0].value == {"tool": "gated_tool", "args": {"value": "x"}}

    resumed = graph.invoke(Command(resume={"approved": True}), config=invoke_config)
    contents = [m.content for m in resumed["messages"]]
    assert "executed with x" in contents  # the gated tool actually ran post-resume
    assert resumed["scratch"]["next"] == "FINISH"


def test_supervisor_raises_on_unknown_worker_name(monkeypatch):
    # Two wrong names: the supervisor asks once more with the choices listed (tests/test_supervisor_require_worker.py), and raises when that is wrong too.
    bad_decision = AIMessage(content='{"next": "nonexistent", "task": "x"}')
    supervisor_fake = FakeStructuredOutputChatModel(messages=iter([bad_decision, bad_decision]))

    def fake_resolve_model(model_config):
        return supervisor_fake

    monkeypatch.setattr("framework.model_provider.resolve_model", fake_resolve_model)
    monkeypatch.setattr("framework.graph_compiler.resolve_model", fake_resolve_model)

    config = load_agent_config(SUPERVISOR_FIXTURE)
    graph = compile_agent_graph(config, ToolRegistry())

    with pytest.raises(ValueError, match="unknown worker"):
        graph.invoke({"messages": [HumanMessage("hi")], "scratch": {}})


def test_supervisor_uses_fallback_model_for_its_own_decision(monkeypatch):
    """The supervisor's own model resolution goes through
    _resolve_supervisor_model, not resolve_agent_model — this proves
    with_structured_output is bound to each candidate before .with_fallbacks()
    wraps them (confirmed by hand elsewhere that the reverse order silently
    drops the fallback), for the supervisor path specifically."""
    primary = FakeStructuredOutputChatModel(messages=iter([]))  # empty -> raises
    fallback_decision = AIMessage(content='{"next": "FINISH", "task": "done via fallback"}')
    fallback = FakeStructuredOutputChatModel(messages=iter([fallback_decision]))

    def fake_resolve_model(model_config):
        return primary if model_config.model == "supervisor-fake" else fallback

    monkeypatch.setattr("framework.model_provider.resolve_model", fake_resolve_model)
    monkeypatch.setattr("framework.graph_compiler.resolve_model", fake_resolve_model)

    config = load_agent_config(SUPERVISOR_FIXTURE)
    config.fallback_model = ModelConfig(provider="openai", model="supervisor-fallback-fake")

    graph = compile_agent_graph(config, ToolRegistry())
    result = graph.invoke({"messages": [HumanMessage("hi")], "scratch": {}})

    assert result["messages"][-1].content == "done via fallback"


def test_flatten_for_supervisor_recasts_ai_messages_as_human():
    """Regression guard for a real, live finding (docs/design.md §2): even one
    prior AIMessage in history reliably breaks a real local model's
    tool-calling-based structured output — confirmed fully isolated from any
    graph. Don't let this get "simplified away" without re-reading why it's
    here."""
    from framework.graph_compiler import _flatten_for_supervisor

    original = [
        HumanMessage("what is 15% of 40?"),
        AIMessage(content="Calculate 15% of 40."),
        AIMessage(content="15% of 40 is 6."),
    ]
    flattened = _flatten_for_supervisor(original)

    assert flattened[0] is original[0]  # HumanMessage untouched
    assert isinstance(flattened[1], HumanMessage)
    assert flattened[1].content == "Progress so far: Calculate 15% of 40."
    assert isinstance(flattened[2], HumanMessage)
    assert flattened[2].content == "Progress so far: 15% of 40 is 6."



def test_supervisor_prompt_names_the_workers_exactly_and_states_the_finish_rules(monkeypatch):
    """Regression guard for findings from tracing real runs of a local model, none of which a fake model can
    reproduce but all of which live only in this prompt. (1) It abbreviated a worker name ('dns' for
    'dnswatch'), so every valid value is quoted and abbreviating is forbidden. (2) On FINISH it wrote an
    instruction or an echo of the question into `task` (the field that becomes the final answer), discarding a
    correct worker answer, or finished at step one without asking any worker; runs with either defect went from
    11 of 44 to 0 of 44 once the prompt said what FINISH's `task` must be. This checks the real prompt text the
    supervisor sends, since the failure is the model's reading of it."""
    seen: list = []

    class RecordingSupervisor(FakeStructuredOutputChatModel):
        def invoke(self, input, *args, **kwargs):
            seen.append(input)
            return super().invoke(input, *args, **kwargs)

    supervisor_fake = RecordingSupervisor(
        messages=iter([AIMessage(content='{"next": "FINISH", "task": "done"}')])
    )
    never_called = GenericFakeChatModel(messages=iter([]))

    def fake_resolve_model(model_config):
        return {
            "supervisor-fake": supervisor_fake,
            "worker-research-fake": never_called,
            "worker-billing-fake": never_called,
        }[model_config.model]

    monkeypatch.setattr("framework.model_provider.resolve_model", fake_resolve_model)
    monkeypatch.setattr("framework.graph_compiler.resolve_model", fake_resolve_model)

    graph = compile_agent_graph(load_agent_config(SUPERVISOR_FIXTURE), ToolRegistry())
    graph.invoke({"messages": [HumanMessage("hello")], "scratch": {}})

    prompt = seen[0][0].content
    assert '"research"' in prompt and '"billing"' in prompt and '"FINISH"' in prompt
    assert "do not abbreviate" in prompt
    assert "reply the user will read" in prompt
    assert "never be an instruction" in prompt
    assert "never a repeat of the question" in prompt
    assert "Do not choose FINISH before a worker has answered" in prompt


def _supervisor_prompt_for(monkeypatch, config) -> str:
    seen: list = []

    class RecordingSupervisor(FakeStructuredOutputChatModel):
        def invoke(self, input, *args, **kwargs):
            seen.append(input)
            return super().invoke(input, *args, **kwargs)

    supervisor_fake = RecordingSupervisor(messages=iter([AIMessage(content='{"next": "FINISH", "task": "done"}')]))
    never_called = GenericFakeChatModel(messages=iter([]))
    models = {"supervisor-fake": supervisor_fake, "worker-research-fake": never_called, "worker-billing-fake": never_called}
    monkeypatch.setattr("framework.model_provider.resolve_model", lambda mc: models[mc.model])
    monkeypatch.setattr("framework.graph_compiler.resolve_model", lambda mc: models[mc.model])
    compile_agent_graph(config, ToolRegistry()).invoke({"messages": [HumanMessage("hello")], "scratch": {}})
    return seen[0][0].content


def test_worker_descriptions_reach_the_supervisor_and_leave_the_validated_text_untouched(monkeypatch):
    """A worker name alone misrouted a real agent (document questions went to the worker named "files"). With
    descriptions the supervisor sees what each worker is for; without them its prompt must be byte-identical to
    the validated one, so an agent that sets none (opie) is unaffected."""
    plain = _supervisor_prompt_for(monkeypatch, load_agent_config(SUPERVISOR_FIXTURE))
    assert "What each worker is for" not in plain

    config = load_agent_config(SUPERVISOR_FIXTURE)
    config.workers[0].description = "  Answers questions about research papers.  "
    described = _supervisor_prompt_for(monkeypatch, config)

    assert described.startswith(plain)  # the validated text is a prefix, not rewritten
    assert described[len(plain):] == (
        f' What each worker is for. Worker "{config.workers[0].name}": Answers questions about research papers.'
        " A question about what these workers cover needs one of them to answer it."
    )


def _lookup_tool(raised: Exception):
    @tool
    def lookup(path: str) -> str:
        """Looks up a path."""
        raise raised

    return lookup


def test_a_tool_input_error_becomes_the_tool_result_and_the_model_gets_another_turn():
    """A model that passes a bad argument should be told what was wrong and allowed to try again, not have the
    whole run end. The message is the tool's result, verbatim, so the model can act on it."""
    from framework.tool_errors import ToolInputError

    registry = ToolRegistry()
    registry.register(_lookup_tool(ToolInputError("'Artists' is not a folder. Valid entries: Documents, Photos.")))
    call = AIMessage(content="", tool_calls=[{"name": "lookup", "args": {"path": "Artists"}, "id": "1"}])
    seen_by_model: list = []

    class Recording(FakeToolCallingChatModel):
        def _generate(self, messages, *args, **kwargs):
            seen_by_model.append(list(messages))
            return super()._generate(messages, *args, **kwargs)

    model = Recording(messages=iter([call, AIMessage(content="There is no Artists folder; try Documents.")]))
    graph = compile_agent_graph(_config(tools=["lookup"]), registry, model=model)

    result = graph.invoke({"messages": [HumanMessage("show Artists")], "scratch": {}})

    tool_messages = [m for m in result["messages"] if isinstance(m, ToolMessage)]
    assert len(tool_messages) == 1
    assert tool_messages[0].content == "'Artists' is not a folder. Valid entries: Documents, Photos."
    assert tool_messages[0].status == "error"
    assert result["messages"][-1].content == "There is no Artists folder; try Documents."
    # the second model call really did see the error text, which is what lets it correct itself
    assert any(isinstance(m, ToolMessage) and "Valid entries" in m.content for m in seen_by_model[1])


def test_any_other_tool_exception_still_ends_the_run():
    """Only ToolInputError is recoverable. A plain ValueError (or any bug in a tool) must stay loud, or real
    defects would be reported to the model as if its arguments had been wrong."""
    registry = ToolRegistry()
    registry.register(_lookup_tool(ValueError("kaboom")))
    call = AIMessage(content="", tool_calls=[{"name": "lookup", "args": {"path": "x"}, "id": "1"}])
    graph = compile_agent_graph(
        _config(tools=["lookup"]), registry, model=FakeToolCallingChatModel(messages=iter([call]))
    )

    with pytest.raises(ValueError, match="kaboom"):
        graph.invoke({"messages": [HumanMessage("go")], "scratch": {}})
