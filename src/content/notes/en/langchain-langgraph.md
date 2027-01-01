---
title: "Bending a Pipeline Into a Loop: LangChain and LangGraph"
description: Skip memorizing the whole API. Follow one Q3 return-rate research request through the small LangChain v1.0 subset, LangGraph state machines, durable approvals, and multi-agent boundaries.
date: 2026-12-29
lang: en
translationKey: langchain-langgraph
series: Large language models
study: true
---

Opening the LangChain documentation for the first time drops a crowd of names on the desk: Chain, AgentExecutor, LCEL, Runnable, StateGraph, Checkpointer, Store. Building a working agent that searches, retries, and pauses before publishing takes far fewer pieces than that.

Split the stack in two and the boundary settles quickly: **LangChain handles models, tools, and structured output; LangGraph handles loops, checkpoints, and human pauses.**

![Three-layer view of LangChain model/tool primitives, LangGraph cyclic state machine, and production runtime, with MCP and Dify/Coze placed along the right margin.](/images/notes/langchain-langgraph/en/ecosystem-layers.svg)

*Fig. 1 Three layers from bottom to top: model and tool interfaces, cyclic state graph, and durable streaming runtime—with MCP and low-code builders beside them.*

Instead of touring an API manual, follow one concrete request from start to finish. An analyst asks our research assistant: **"Find why East China return rates rose in Q3, then publish a summary to the team wiki."** Pass 1 pulls an irrelevant Q2 sales note, so the graph rewrites the query and searches again; pass 2 finds the Q3 packaging-defect postmortem, drafts the summary, and stops short of publishing until a person approves it.

## 1 LangChain v1.0: Four Building Blocks You Actually Use

For one plain chat completion, calling an OpenAI-compatible SDK is simpler than adding a framework. Once a project switches across Qwen, DeepSeek, and OpenAI, wires up a dozen tools, and depends on validated JSON for branching, hand-rolled glue grows long and brittle.

Between v0.x and **v1.0**, LangChain trimmed back most of the old `LLMChain` and `AgentExecutor` boilerplate. Four primitives cover day-to-day work:

1. **Unified model entry (`init_chat_model`)**: swap providers with one call (pass `model_provider="openai"` for compatible endpoints like DashScope or DeepSeek).
2. **Tool definitions (`@tool`)**: decorate plain Python functions with type hints and docstrings to generate tool schemas.
3. **Structured output (`with_structured_output`)**: bind a Pydantic model so relevance checks and routing steps return validated fields instead of fragile text.
4. **High-level `create_agent` (and optional LCEL)**: use `create_agent` for a standard single-agent tool loop, or LCEL (`prompt | model | parser`) for fixed straight-line pipes—then move to LangGraph whenever you need **conditional loops, checkpoints, or human approval**.

Setting up the model, grader, and search tool for our research assistant takes under thirty lines:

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

With those three pieces in place, LangChain's part is done—model calls, tool schemas, and typed parsing are settled. From here on, LangGraph owns the control flow.

## 2 LangGraph Core: Turning Straight-Line RAG Into a Bounded Loop

Plain RAG runs in a straight line: query → retrieve → generate. If the first search for `"East China returns"` pulls last quarter's sales brief, a straight pipe has no choice but to write a plausible-sounding guess.

LangGraph treats execution as a **cyclic directed state graph** modeled on Pregel super-steps. On each step, active nodes read from a shared `State` and return only a partial dict of changes; the engine merges those updates using per-field reducers and follows edges to decide what runs next.

![Minimal state graph for the research assistant above a three-row notebook strip showing messages appending, query overwriting, and retries tallying up.](/images/notes/langchain-langgraph/en/agentic-rag-graph.svg)

*Fig. 2 Branching at `grade`: generate when evidence holds, follow the terracotta return arc through `rewrite` while under the retry cap, or fall back honestly.*

Four primitives are enough to read and write most LangGraph code:

### State and Reducers: Overwrite vs. Accumulate

`State` is the shared blackboard (`TypedDict` or the built-in `MessagesState`). The easiest mistake is leaving out a field's **reducer**:

- **Default overwrite**: unannotated fields like `query: str` or `docs: list[str]` replace the old value wholesale—exact behavior you want when a rewritten query replaces an earlier one.
- **Append and sum**: chat history needs `Annotated[list, add_messages]` so nodes return only new messages while the runtime appends and deduplicates by ID; loop counters like `retries` use `Annotated[int, operator.add]`.

### Nodes and Edges: Who Acts, and Where Control Moves

- A **Node** is a plain Python function taking `state` and returning a partial update dict (built-in `ToolNode` executes pending tool calls).
- **Edges** wire control: `add_edge(A, B)` is fixed; `add_conditional_edges(A, route_fn, mapping)` picks the next node from current state, and pointing upstream creates a **bounded loop**. When `route_fn` declares a `Literal[...]` return type as below, the third `mapping` argument can be omitted. Pair every cycle with a hard budget (`retries < 2`) so a stubborn prompt never loops forever.

Together, they form a runnable minimal research skeleton:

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

Wire the five nodes into a bounded loop and compile:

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

Send our Q3 return-rate question into this graph: pass 1 retrieves Q2 sales notes, `grade` sets `relevant=False`, `rewrite` narrows the query to `"Q3 East China return rate packaging"` and bumps `retries` to `1`, and pass 2 pulls the packaging-defect postmortem before `generate` writes the draft.

### Two Extra Control Primitives: `Command` and `Send`

Once the base graph feels familiar, two more primitives earn frequent use:

- **`Command(update=..., goto=...)`**: lets a node update state and choose the next hop in one return value without a separate `route` function—useful in handoffs and approval resumes.
- **`Send(node, payload)`**: fans out parallel work dynamically from a conditional edge (for example, splitting one broad question into three sub-queries and retrieving them in parallel, as in [agentic-rag-for-dummies](https://github.com/GiovanniPasq/agentic-rag-for-dummies)).

## 3 Three Runtime Pieces That Make a Demo Shippable

Getting `app.invoke(...)` to pass locally is the easy part. Putting an agent in front of users raises three practical questions: how does multi-turn memory survive across requests, how does a person approve risky writes without holding a worker open, and how does the UI show progress during a 15-second run?

![Thread timeline showing Checkpointer snapshots cp_1 to cp_3, an interrupt() pause and Command(resume) continuation, a dashed Time-Travel branch, and a shared cross-thread Store bar underneath.](/images/notes/langchain-langgraph/en/checkpointer-and-hitl.svg)

*Fig. 3 `Checkpointer` snapshots a single `thread_id` for pause/resume and Time-Travel; `Store` sits underneath as cross-thread memory.*

### 3.1 Memory & Persistence: `Checkpointer` vs. `Store`

LangGraph keeps short-term thread state separate from long-term user memory:

- **`Checkpointer` (thread-scoped snapshots)**: pass a saver at compile time (`InMemorySaver` for dev, `SqliteSaver` for local files, `PostgresSaver` in production) and attach a `thread_id` in `config`. Every super-step persists a snapshot, supporting multi-turn continuity, crash recovery, and **Time-Travel** debugging (forking a run from any past checkpoint).
- **`Store` (cross-thread memory)**: if the analyst said yesterday *"always open memos with three bullet takeaways,"* that preference belongs in `Store`, keyed by `user_id` or namespace and read inside future threads.

### 3.2 Human-in-the-Loop (HITL) With `interrupt()`

Once the Q3 draft is written, publishing it to the team wiki is an external side effect that should wait for a person.

Insert an `approve_publish` node after `generate` and call `interrupt(payload)`. LangGraph checkpoints the state, hands the draft back to the caller, and releases the worker process. When the analyst approves or edits the text later, invoking the graph on the same `thread_id` with `Command(resume=...)` continues from the exact pause point:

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

# Wire approve_publish between generate and END
g_hitl = StateGraph(RagState)
for fn in (
    retrieve, grade, rewrite,
    generate, approve_publish, fallback,
):
    g_hitl.add_node(fn.__name__, fn)

g_hitl.add_edge(START, "retrieve")
g_hitl.add_edge("retrieve", "grade")
g_hitl.add_conditional_edges("grade", route)
g_hitl.add_edge("rewrite", "retrieve")
g_hitl.add_edge("generate", "approve_publish")
g_hitl.add_edge("approve_publish", END)
g_hitl.add_edge("fallback", END)

# Persistence is required for interrupt/resume
app = g_hitl.compile(
    checkpointer=InMemorySaver()
)
cfg = {"configurable": {"thread_id": "t-01"}}

# 1. Run until approve_publish pauses
paused = app.invoke(init_state, config=cfg)

# 2. Resume later on the same thread_id
done = app.invoke(
    Command(resume={"approved": True}),
    config=cfg,
)
```

### 3.3 Streaming: `stream()` and `stream_mode`

Plain token streaming shows words arriving; in a multi-step graph, users also want to see whether the agent is searching, grading, or rewriting. `stream_mode` splits the output into four levels:

- **`updates`**: emits only the partial diff returned by each completed node—good for step progress bars.
- **`values`**: emits the full state snapshot after each step—useful when inspecting state transitions.
- **`messages`**: streams token chunks and metadata from model calls for typewriter UIs.
- **`custom`**: emits arbitrary progress notes written inside nodes.

Pass a list when you want both step indicators and token streaming together:

```python
for mode, chunk in app.stream(
    init_state,
    config=cfg,
    stream_mode=["updates", "messages"],
):
    handle_stream(mode, chunk)
```

## 4 Multi-Agent Patterns and Framework Boundaries

An easy mistake in agent design is splitting a two-line requirement into five talking agents before a single loop works reliably.

A useful default: **start with one agent, focused tools, and reusable Skills.** Every extra agent adds handoff loss, token cost, and another seam to debug.

![Open-canvas comparison of three topologies with the User on the left: Single Agent plus Skills, Supervisor hub over masked specialists, and Handoff switching the user wire via Command(goto).](/images/notes/langchain-langgraph/en/multi-agent-patterns.svg)

*Fig. 4 Three orchestration topologies. Start on the left; move right only when context size, write permissions, or ownership genuinely demand separation.*

### Supervisor vs. Handoff

When context bloat, strict permission splits (such as a read-only researcher and a write-enabled publisher), or separate team ownership justify more than one agent, two patterns cover most production needs:

- **Supervisor**: one coordinator stays facing the user, calls specialist sub-agents (`create_agent` instances or subgraphs) like tools, and synthesizes their work.
- **Handoff**: a front-line agent triages the request and passes conversation control to a specialist via `Command(goto="expert_agent", update=...)`, letting the specialist talk to the user next.

Keep one boundary straight: **a Skill is not a separate agent.** A skill is a reusable bundle of instructions, scripts, and references that sharpens one agent on a specific task—often avoiding multi-agent machinery altogether.

### Boundaries With MCP and Dify / Coze

- **MCP (Model Context Protocol)**: MCP standardizes how models connect to external tools and data sources, whereas LangGraph orchestrates stateful multi-step execution. They pair naturally—LangGraph nodes can call tools exposed by MCP servers.
- **Dify / Coze**: visual low-code builders work well for quick prototypes and non-engineering workflows; when you need bounded retry loops, field-level state reducers, unit-testable Python, `interrupt()` approvals, and versioned deployments, a code-first state graph fits better.

---

At nine the next morning, the analyst opens the approval queue, trims two filler sentences from the Q3 return-rate draft, and clicks Approve. Thread `t-01` wakes up from last night's checkpoint, writes the revised note to the team wiki, and comes to rest at `END`.

## 5 High-Frequency Interview Checks

Seven recurring checks to revisit later—click any prompt to reveal the notes after talking through it yourself:

> **Interview 01** If calling the OpenAI SDK works fine, what value does LangChain still provide?
>
> For single-turn calls, a raw SDK is lighter and preferable. LangChain v1.0 earns its place by standardizing recurring infrastructure: `init_chat_model` abstracts multi-provider APIs, `@tool` and `with_structured_output` standardize tool schemas and validated parsing, and shared streaming, callback, and integration interfaces keep teams from rewriting brittle glue code.
>
> [Reference bank · ai-agents-from-zero Q6-3](https://github.com/didilili/ai-agents-from-zero/blob/main/AI%E6%99%BA%E8%83%BD%E4%BD%93%E4%B8%8E%E5%A4%A7%E6%A8%A1%E5%9E%8B%E5%BA%94%E7%94%A8%E5%BC%80%E5%8F%91%E9%9D%A2%E8%AF%95%E9%A2%98%E5%BA%93.md)

> **Interview 02** What does LangGraph add over ordinary DAG workflows or LCEL chains?
>
> LCEL and classic workflows are acyclic pipelines suited to fixed sequences, whereas real agents require cycles—rewriting poor retrievals, looping after failed tests, or pausing for approval. LangGraph provides an explicit **cyclic state machine** with built-in state reducers, checkpoint persistence, `interrupt()` pause/resume, and granular streaming—removing the hardest state-recovery and error-handling boilerplate from hand-written `while` loops.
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
> Choose Supervisor when a central coordinator must delegate subtasks and synthesize results; choose Handoff (`Command(goto=...)`) when conversation control should pass to a specialist who talks to the user next. If a single goal, manageable tool set, and shared context suffice, stay with a single agent plus Skills until a concrete isolation bottleneck proves splitting is worth the overhead.
>
> [Reference bank · ai-agents-from-zero Ch. 26](https://github.com/didilili/ai-agents-from-zero/blob/main/26-LangGraph%E5%A4%9A%E6%99%BA%E8%83%BD%E4%BD%93%E4%B8%8EA2A.md)

> **Interview 07** How do you justify choosing LangGraph over Dify/Coze or a raw SDK?
>
> Match the tool to complexity: Dify/Coze fits rapid visual prototyping and lightweight workflows; raw SDKs fit tiny stateless calls with no loop or persistence needs; LangGraph fits production multi-step agents needing cyclic error recovery, durable checkpoints, human approval, granular streaming, and testable, version-controlled code.
>
> [Reference bank · ai-agent-interview-guide Core Frameworks](https://github.com/bcefghj/ai-agent-interview-guide/blob/main/docs/01-%E9%9D%A2%E8%AF%95%E5%85%AB%E8%82%A1%E6%96%87/02-%E6%A0%B8%E5%BF%83%E6%A1%86%E6%9E%B6.md)

## References and Further Reading

- [didilili/ai-agents-from-zero](https://github.com/didilili/ai-agents-from-zero): full LangChain v1.0, LangGraph API, advanced runtime features, and interview question bank.
- [GiovanniPasq/agentic-rag-for-dummies](https://github.com/GiovanniPasq/agentic-rag-for-dummies): modular LangGraph Agentic RAG implementation using `Send` fan-out and iteration budgets.
- [zed123214/kitagent](https://github.com/zed123214/kitagent): production-style LangGraph coding agent with human approval, session recovery, and MCP/Skills integration.
- [bcefghj/ai-agent-interview-guide](https://github.com/bcefghj/ai-agent-interview-guide): structured comparison of ReAct, Plan-and-Execute, Reflexion, and mainstream agent frameworks.
- To dive deeper into training the models underneath these agents, read [From Completing a Worksheet to Taking Action: LLM Post-Training](/en/notes/post-training/) and [When should a shopping agent walk away?](/en/notes/shopping-rl/).
