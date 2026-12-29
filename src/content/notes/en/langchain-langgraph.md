---
title: A Practical Guide to LangChain and LangGraph
description: Skip memorizing every API. Follow one Agentic RAG research assistant to learn the essential LangChain v1.0 subset, LangGraph state machines, persistence and human approval, and when multi-agent actually pays off.
date: 2026-12-29
lang: en
translationKey: langchain-langgraph
series: Large language models
study: true
---

Opening the LangChain documentation for the first time can feel overwhelming: Chains, AgentExecutors, LCEL, Runnables, StateGraphs, Checkpointers, Stores. In practice, building reliable agents requires only a small, well-chosen slice of the stack.

Splitting the ecosystem into two layers makes the roles immediately clear: **LangChain gives you clean primitives for models, tools, and structured output; LangGraph gives you a state-machine runtime for loops, persistence, and human-in-the-loop control.**

![How LangChain and LangGraph divide model/tool adaptation, state-machine orchestration, and production runtime features alongside MCP and low-code platforms.](/images/notes/langchain-langgraph/en/ecosystem-layers.svg)

*Fig. 1 Model and tool adaptation below, graph orchestration in the middle, production runtime on top—and how MCP and low-code tools sit beside them.*

Rather than walking through an exhaustive API reference, we will follow one realistic running example—an **Agentic RAG research assistant** that retrieves documents, grades relevance, rewrites queries in a bounded loop when evidence falls short, falls back honestly if retries run out, and pauses for human approval before high-impact actions.

## 1 LangChain v1.0: The 20% That Covers 80% of Agent Work

For a single chat completion, calling an OpenAI-compatible SDK directly is hard to beat. Once your project switches across Qwen, DeepSeek, and OpenAI, registers a dozen tools, and relies on validated JSON for routing decisions, hand-rolled glue code quickly gets brittle.

Between v0.x and **v1.0**, LangChain retired much of its older `LLMChain` and `AgentExecutor` ceremony. Four building blocks cover almost everything you need day to day:

1. **Unified model factory (`init_chat_model`)**: instantiate providers through one interface (for OpenAI-compatible endpoints such as DashScope/Qwen or DeepSeek, pass `model_provider="openai"` explicitly).
2. **Tool definitions (`@tool`)**: decorate plain Python functions with type hints and docstrings to generate tool schemas automatically.
3. **Structured output (`with_structured_output`)**: bind a Pydantic schema so routing and grading steps return validated objects instead of fragile free-form text.
4. **High-level `create_agent` (and optional LCEL)**: use `create_agent` for a standard single-agent tool loop, or LCEL (`prompt | model | parser`) for straight-line pipes—then switch to LangGraph as soon as you need **conditional loops, checkpoints, or human approval**.

Setting up the model, relevance grader, and retrieval tool for our research assistant takes under thirty lines:

```python
from pydantic import BaseModel, Field
from langchain.chat_models import (
    init_chat_model,
)
from langchain_core.tools import tool

llm = init_chat_model(
    model="qwen-plus",
    model_provider="openai",
    base_url="https://dashscope.aliyuncs.com"
             "/compatible-mode/v1",
)

class GradeResult(BaseModel):
    relevant: bool = Field(
        description="Docs answer the query?"
    )
    reason: str = Field(
        description="Brief rationale"
    )

grader = llm.with_structured_output(
    GradeResult
)

@tool
def search_docs(query: str) -> list[str]:
    """Search internal knowledge-base chunks."""
    return vector_store.search(query, k=4)
```

With those three pieces ready, LangChain has already done its heavy lifting. From here on, LangGraph takes over the control flow.

## 2 LangGraph Core: Turning Straight-Line RAG Into a Self-Correcting Loop

Plain RAG is a straight line: query → retrieve → generate. If the first retrieval misses the mark, the model has little choice but to guess.

**LangGraph** models execution as a **cyclic directed state graph** inspired by Pregel super-steps: in each step, active nodes read from a shared `State`, return a partial dictionary of updates, and the runtime merges those updates via per-field reducers before following edges to the next node.

![State graph of an Agentic RAG assistant showing retrieve, grade, conditional rewrite loop, generate, fallback, and shared state reducers.](/images/notes/langchain-langgraph/en/agentic-rag-graph.svg)

*Fig. 2 Conditional routing after `grade`: synthesize when evidence fits, rewrite and loop while under the retry cap, or fall back honestly.*

Four primitives are enough to read and write almost any LangGraph codebase:

### State and Reducers: How Data Flows and Merges

`State` is the shared blackboard (defined via `TypedDict` or the built-in `MessagesState`). The single most common beginner bug is forgetting how updates merge:

- **Default overwrite**: plain fields such as `query: str` or `docs: list[str]` are replaced wholesale whenever a node returns them.
- **Reducers (`Annotated`)**: conversation history needs `Annotated[list, add_messages]` so nodes return only newly produced messages and the runtime appends or updates them by ID; counters such as `retries` use `Annotated[int, operator.add]` to accumulate across loop iterations.

### Nodes and Edges: Who Acts, and Where Control Goes Next

- A **Node** is a plain Python function taking `state` and returning a partial update dict (built-in `ToolNode` executes pending tool calls automatically).
- **Edges** connect nodes: `add_edge(A, B)` is fixed, while `add_conditional_edges` branches dynamically—and pointing back to an earlier node forms a **bounded loop**. Always pair every loop with an explicit budget (such as `retries < 2`) so a stubborn prompt cannot burn tokens forever.

Putting those pieces together yields a clean, adaptable Agentic RAG skeleton:

```python
import operator
from typing import Annotated, Literal
from typing_extensions import TypedDict
from langgraph.graph import (
    START, END, StateGraph,
)
from langgraph.graph.message import (
    add_messages,
)

class RagState(TypedDict):
    messages: Annotated[list, add_messages]
    query: str
    docs: list[str]
    relevant: bool
    retries: Annotated[int, operator.add]

def retrieve(state: RagState):
    docs = search_docs.invoke(state["query"])
    return {"docs": docs}

def grade(state: RagState):
    prompt = (
        f"Query: {state['query']}\n"
        f"Docs: {state['docs']}"
    )
    res = grader.invoke(prompt)
    return {"relevant": res.relevant}

def rewrite(state: RagState):
    msg = llm.invoke(
        f"Rewrite query: {state['query']}"
    )
    return {"query": msg.content, "retries": 1}

def generate(state: RagState):
    msg = llm.invoke(
        f"Answer from docs: {state['docs']}\n"
        f"Query: {state['query']}"
    )
    return {"messages": [msg]}

def fallback(state: RagState):
    tip = "Not enough evidence to answer yet."
    return {"messages": [("assistant", tip)]}
```

Next, wire those five nodes with a bounded conditional loop and compile the graph:

```python
def route(
    state: RagState,
) -> Literal["generate", "rewrite", "fallback"]:
    if state["relevant"]:
        return "generate"
    if state["retries"] < 2:
        return "rewrite"
    return "fallback"

g = StateGraph(RagState)
for fn in (
    retrieve, grade, rewrite, generate, fallback
):
    g.add_node(fn.__name__, fn)

g.add_edge(START, "retrieve")
g.add_edge("retrieve", "grade")
g.add_conditional_edges("grade", route)
g.add_edge("rewrite", "retrieve")
g.add_edge("generate", END)
g.add_edge("fallback", END)

app = g.compile()
```

### Two High-Leverage Control Primitives: `Command` and `Send`

Once the basic graph clicks, two additional primitives show up everywhere in real projects:

- **`Command(update=..., goto=...)`**: lets a single node update state and declare the next hop in one return value without splitting routing into an external edge function—especially clean for handoffs and approval flows.
- **`Send(node, payload)`**: dynamically fans out parallel tasks from a conditional edge (for example, decomposing one complex prompt into three sub-queries and running the retrieval subgraph in parallel, just like [agentic-rag-for-dummies](https://github.com/GiovanniPasq/agentic-rag-for-dummies)).

## 3 Three Production Essentials That Turn a Demo Into a Service

Running `app.invoke(...)` locally is easy; shipping an agent raises three immediate engineering questions: **how does multi-turn memory survive across requests, how do humans approve risky actions without tying up workers, and how do users see progress during a 15-second run?**

![Checkpointer persistence, interrupt() pause-and-resume approval flow, and the separation between thread-scoped Checkpointer and cross-thread Store.](/images/notes/langchain-langgraph/en/checkpointer-and-hitl.svg)

*Fig. 3 `Checkpointer` saves snapshots per `thread_id` for resume, HITL, and Time-Travel; `Store` holds cross-thread long-term memory.*

### 3.1 Memory & Persistence: `Checkpointer` vs. `Store`

LangGraph cleanly separates short-term thread state from long-term user knowledge:

- **`Checkpointer` (short-term thread memory)**: pass a checkpointer when compiling (`InMemorySaver` for dev, `SqliteSaver` for local persistence, `PostgresSaver` for production) and supply a `thread_id` in `config`. Every super-step writes a state snapshot automatically, enabling seamless multi-turn continuity, crash recovery, and **Time-Travel** debugging (forking execution from any past checkpoint).
- **`Store` (cross-thread long-term memory)**: for facts or preferences that outlive a single session (such as *"always open reports with a 3-bullet summary"*), store structured records keyed by `user_id` or namespace and fetch them across threads.

### 3.2 Human-in-the-Loop (HITL) With `interrupt()`

When our assistant drafts a report and wants to publish it or send an email, it should pause for confirmation rather than acting unilaterally.

Calling `interrupt(payload)` inside a node checkpoints the graph, yields the approval payload cleanly, and **frees the worker process**. Once the user approves or edits the draft, calling `invoke` with the same `thread_id` and `Command(resume=...)` picks up right where it paused:

```python
from langgraph.checkpoint.memory import (
    InMemorySaver,
)
from langgraph.types import Command, interrupt

def approve_publish(state: RagState):
    draft = state["messages"][-1].content
    decision = interrupt({
        "action": "publish_report",
        "draft": draft,
    })
    if not decision.get("approved"):
        return {"messages": [
            ("assistant", "Publish canceled.")
        ]}
    publish_to_wiki(decision.get("text", draft))
    return {"messages": [
        ("assistant", "Report published.")
    ]}

# Persistence is required for interrupt/resume
app = g.compile(checkpointer=InMemorySaver())
cfg = {"configurable": {"thread_id": "t-01"}}

# 1. Run until interrupt() pauses the graph
paused = app.invoke(init_state, config=cfg)

# 2. Resume later on the same thread_id
done = app.invoke(
    Command(resume={"approved": True}),
    config=cfg,
)
```

### 3.3 Streaming: `stream()` and `stream_mode`

Standard LLM streaming only emits tokens; in a multi-step graph, users also want to know whether the agent is currently retrieving, grading, or rewriting. Choosing `stream_mode` controls what flows out:

- **`updates`**: emits only the diff returned by each node—ideal for step progress indicators.
- **`values`**: emits the full state snapshot after every step—handy for debugging state transitions.
- **`messages`**: streams token chunks and metadata directly from LLM calls for typewriter UIs.
- **`custom`**: emits arbitrary progress updates written inside your nodes.

You can subscribe to multiple streams at once:

```python
for mode, chunk in app.stream(
    init_state,
    config=cfg,
    stream_mode=["updates", "messages"],
):
    handle_stream(mode, chunk)
```

## 4 Multi-Agent Patterns and Framework Boundaries

One of the easiest traps in agent engineering is splitting a simple problem into five communicating agents before a single agent even works reliably.

A solid default rule: **start with one agent, crisp tools, and reusable Skills.** Every extra agent introduces context-handoff loss, extra token latency, and harder debugging.

![Comparison of Single Agent + Skills, Supervisor hub orchestration, and Handoff control transfer via Command.](/images/notes/langchain-langgraph/en/multi-agent-patterns.svg)

*Fig. 4 Three orchestration topologies. Start on the left; move right only when context, permission, or ownership boundaries genuinely require isolation.*

### Supervisor vs. Handoff

Once context bloat, permission boundaries (e.g., read-only researcher vs. write-enabled executor), or separate team ownership justify multiple agents, two patterns cover most production designs:

- **Supervisor**: a central coordinator stays in charge, invoking specialist sub-agents (which can be plain `create_agent` instances or subgraphs) like tools and synthesizing their results.
- **Handoff**: the current agent explicitly transfers conversational control to a specialist via `Command(goto="expert_agent", update=...)`, letting that specialist interact with the user directly.

Also keep one distinction clear: **a Skill is not a separate agent.** A skill is a reusable bundle of instructions, templates, and scripts that sharpens a single agent on a specific workflow—often solving tasks people mistakenly over-engineer as multi-agent systems.

### Boundaries With MCP and Dify / Coze

- **MCP (Model Context Protocol)**: MCP standardizes how models connect to external tools and data sources, whereas LangGraph orchestrates stateful multi-step execution. They complement each other—LangGraph nodes can invoke tools exposed by MCP servers directly.
- **Dify / Coze**: visual low-code builders shine for fast prototyping and non-engineering workflows; when you need cyclic retries, fine-grained state reducers, unit-testable Python, custom `interrupt()` approvals, and versioned production deployments, code-first LangGraph is the stronger fit.

## 5 High-Frequency Interview Checks

Seven focused questions distilled from your starred agent interview banks (click any question to reveal the concise engineering answer):

> **Interview 01** If calling the OpenAI SDK directly works fine, what value does LangChain still provide?
>
> For single-turn calls, a raw SDK is simpler and preferable. LangChain v1.0 earns its keep by standardizing recurring infrastructure: `init_chat_model` abstracts multi-provider APIs, `@tool` and `with_structured_output` standardize tool schemas and validated parsing, and shared streaming/callback/integration interfaces prevent every team from rewriting brittle glue code.
>
> [Reference bank · ai-agents-from-zero Q6-3](https://github.com/didilili/ai-agents-from-zero/blob/main/AI%E6%99%BA%E8%83%BD%E4%BD%93%E4%B8%8E%E5%A4%A7%E6%A8%A1%E5%9E%8B%E5%BA%94%E7%94%A8%E5%BC%80%E5%8F%91%E9%9D%A2%E8%AF%95%E9%A2%98%E5%BA%93.md)

> **Interview 02** What does LangGraph add over ordinary DAG workflows or LCEL chains?
>
> LCEL and classic workflows are acyclic pipelines suited to fixed sequences, whereas real agents require cycles—rewriting poor retrievals, looping after failed tests, or pausing for approval. LangGraph provides an explicit **cyclic state machine** with built-in state reducers, checkpoint persistence, `interrupt()` pause/resume, and granular streaming—removing the ugliest error-handling and state-recovery code from hand-written `while` loops.
>
> [Reference bank · ai-agents-from-zero Q6-1](https://github.com/didilili/ai-agents-from-zero/blob/main/AI%E6%99%BA%E8%83%BD%E4%BD%93%E4%B8%8E%E5%A4%A7%E6%A8%A1%E5%9E%8B%E5%BA%94%E7%94%A8%E5%BC%80%E5%8F%91%E9%9D%A2%E8%AF%95%E9%A2%98%E5%BA%93.md)

> **Interview 03** What are the roles of State, Reducer, Node, and Edge? What breaks if you omit a Reducer?
>
> `State` defines the shared schema, `Node` functions compute partial updates, `Edge`s (or `Command`) route execution, and `Reducer`s control how returned values merge into existing fields. Without a reducer like `add_messages` or `operator.add`, LangGraph **overwrites** the field by default—wiping prior chat turns or pinning a retry counter at 1 so loops never terminate.
>
> [Reference bank · ai-agents-from-zero Q6-2](https://github.com/didilili/ai-agents-from-zero/blob/main/AI%E6%99%BA%E8%83%BD%E4%BD%93%E4%B8%8E%E5%A4%A7%E6%A8%A1%E5%9E%8B%E5%BA%94%E7%94%A8%E5%BC%80%E5%8F%91%E9%9D%A2%E8%AF%95%E9%A2%98%E5%BA%93.md)

> **Interview 04** How do Checkpoint, HITL, and Time-Travel fit together in production?
>
> Frame all three as one snapshot runtime: Checkpointer persists every super-step under `thread_id` for fault recovery and multi-turn state; HITL builds on it via `interrupt()`, releasing worker resources until a human resumes the same thread with `Command(resume=...)`; Time-Travel replays or forks from any stored checkpoint to reproduce production bugs and run targeted regressions without redoing earlier steps.
>
> [Reference bank · ai-agents-from-zero Q6-7](https://github.com/didilili/ai-agents-from-zero/blob/main/AI%E6%99%BA%E8%83%BD%E4%BD%93%E4%B8%8E%E5%A4%A7%E6%A8%A1%E5%9E%8B%E5%BA%94%E7%94%A8%E5%BC%80%E5%8F%91%E9%9D%A2%E8%AF%95%E9%A2%98%E5%BA%93.md)

> **Interview 05** How do context window, short-term memory, and long-term memory differ in LangGraph?
>
> The context window is the model's hard per-call token limit. Short-term memory holds messages and working state inside one session—persisted by `Checkpointer` per `thread_id` and trimmed or summarized before hitting the token cap. Long-term memory holds cross-session user preferences and facts in `Store`, retrieved selectively and injected into future threads.
>
> [Reference bank · ai-agents-from-zero Q7-1 & Q7-2](https://github.com/didilili/ai-agents-from-zero/blob/main/AI%E6%99%BA%E8%83%BD%E4%BD%93%E4%B8%8E%E5%A4%A7%E6%A8%A1%E5%9E%8B%E5%BA%94%E7%94%A8%E5%BC%80%E5%8F%91%E9%9D%A2%E8%AF%95%E9%A2%98%E5%BA%93.md)

> **Interview 06** When should you choose Supervisor vs. Handoff, and when should you avoid multi-agent altogether?
>
> Choose Supervisor when a central coordinator must delegate subtasks and synthesize results; choose Handoff (`Command(goto=...)`) when conversation control should transfer cleanly to a specialist who talks to the user next. If a single goal, manageable tool set, and shared context suffice, stay with a single agent plus Skills until a concrete isolation bottleneck proves splitting is worth the overhead.
>
> [Reference bank · ai-agents-from-zero Ch. 26](https://github.com/didilili/ai-agents-from-zero/blob/main/26-LangGraph%E5%A4%9A%E6%99%BA%E8%83%BD%E4%BD%93%E4%B8%8EA2A.md)

> **Interview 07** How do you justify choosing LangGraph over Dify/Coze or a raw SDK?
>
> Match the tool to complexity: Dify/Coze wins for rapid visual prototyping and lightweight workflows; raw SDKs win for tiny stateless calls with no loop or persistence needs; LangGraph wins for production multi-step agents needing cyclic error recovery, durable checkpoints, human approval, granular streaming, and testable, version-controlled code.
>
> [Reference bank · ai-agent-interview-guide Core Frameworks](https://github.com/bcefghj/ai-agent-interview-guide/blob/main/docs/01-%E9%9D%A2%E8%AF%95%E5%85%AB%E8%82%A1%E6%96%87/02-%E6%A0%B8%E5%BF%83%E6%A1%86%E6%9E%B6.md)

## References and Further Reading

- [didilili/ai-agents-from-zero](https://github.com/didilili/ai-agents-from-zero): full LangChain v1.0, LangGraph API, advanced runtime features, and interview question bank.
- [GiovanniPasq/agentic-rag-for-dummies](https://github.com/GiovanniPasq/agentic-rag-for-dummies): clean modular LangGraph Agentic RAG implementation using `Send` fan-out and iteration budgets.
- [zed123214/kitagent](https://github.com/zed123214/kitagent): production-style LangGraph coding agent with human approval, session recovery, and MCP/Skills integration.
- [bcefghj/ai-agent-interview-guide](https://github.com/bcefghj/ai-agent-interview-guide): structured comparison of ReAct, Plan-and-Execute, Reflexion, and mainstream agent frameworks.
- To dive deeper into training the models underneath these agents, read [LLM Post-Training: From Instruction Tuning to Agents](/en/notes/post-training/) and [When should a shopping agent walk away?](/en/notes/shopping-rl/).
