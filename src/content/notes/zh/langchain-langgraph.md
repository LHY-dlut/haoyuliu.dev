---
title: LangChain 与 LangGraph 实用上手指南
description: 不背全套 API，用一条「Agentic RAG 研搜助手」主线，看懂 LangChain v1.0 够用子集、LangGraph 状态机编排、持久化与人工审批，以及多智能体的选型边界。
date: 2026-12-29
lang: zh
translationKey: langchain-langgraph
series: 大模型
study: true
---

刚开始写 Agent 时，很多人打开 LangChain 文档容易被满屏的抽象概念劝退：Chain、AgentExecutor、LCEL、Runnable、StateGraph、Checkpointer、Store……其实做日常 Agent 开发，根本不需要把整座生态背下来。

把整套工具拆成两层来看，立刻就能清爽很多：**LangChain 负责把模型、工具和结构化输出封装顺手，LangGraph 负责把多步循环、状态存盘和人工介入编排稳当。**

![LangChain 与 LangGraph 的分层分工，以及与 MCP、Dify 和 Coze 的外部边界。](/images/notes/langchain-langgraph/ecosystem-layers.svg)

*图 1　底层做模型与工具适配，中层做状态机编排，顶层提供生产运行时；右侧标出 MCP 与低代码平台的边界。*

下面不铺陈全套 API 手册，而是用一条真实项目里最常见的业务主线——**Agentic RAG 研搜助手**（先检索文档，再用模型判断证据够不够；不够就改写查询词循环重搜，超过重试上限则诚实兜底，涉及高风险外发动作时暂停等人工审批）——按 80/20 原则，把够你写 Agent 的核心知识一口气串起来。

## 1　LangChain v1.0：先学会「够用子集」

如果只是发一次对话请求，直接调用 OpenAI SDK 确实最轻快。但只要项目里要同时切 Qwen、DeepSeek 和 OpenAI，还要挂十几个外部工具、让模型稳定吐出 JSON 给路由逻辑做判断，手写胶水代码很快就会变得又长又脆。

好在经过 0.x 到 **v1.0** 的演进，LangChain 已经把早期繁杂的 `LLMChain` 和 `AgentExecutor` 做了大幅收敛。真正在开发里高频用到、值得先掌握的只有四件套：

1. **统一模型入口 `init_chat_model`**：一套写法切换不同厂商和 OpenAI 兼容接口（接百炼、DeepSeek 等国内兼容服务时，显式写 `model_provider="openai"` 即可）。
2. **工具定义 `@tool`**：在普通 Python 函数上加一个装饰器，配合类型注解和 docstring，自动生成给大模型看的工具 Schema。
3. **结构化输出 `with_structured_output`**：传入 Pydantic 模型，强制模型输出可校验的对象，用来做「文档是否相关」「该走哪条分支」的路由判断极其顺手。
4. **高层入口 `create_agent`（与可选 LCEL）**：需要一个标准工具循环时可以直接起一个单 Agent；简单的固定线性拼接（`prompt | model | parser`）可以用 LCEL 管道，但一旦出现**条件分支、失败重试循环或人工审批**，就该果断交给 LangGraph。

先把研搜助手要用到的模型、检索工具和相关性打分器写出来，总共不到三十行：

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
        description="文档是否足以回答问题"
    )
    reason: str = Field(
        description="简短判断理由"
    )

grader = llm.with_structured_output(
    GradeResult
)

@tool
def search_docs(query: str) -> list[str]:
    """按关键词检索内部知识库文档片段。"""
    return vector_store.search(query, k=4)
```

把这三块准备好，LangChain 这一层的任务其实就已经完成大半了——它帮你把「模型调用、工具协议、结构化校验」抹平，接下来真正的编排主角是 LangGraph。

## 2　LangGraph 核心：把直线 RAG 变成会自检的状态机

普通 RAG 是一条直线：用户提问 → 向量检索 → 塞进 Prompt 生成。一旦第一次检索偏题，模型只能硬着头皮胡编。

**LangGraph** 的本质是一个**支持循环的有向状态图**（底层借鉴 Pregel 模型的超步推进机制）：每一轮执行里，活跃节点从一份共享状态 `State` 中读取所需字段，干完活只返回一个局部更新字典，图引擎再按字段规则把更新合并进下一轮的状态，顺着边决定下一步该跑谁。

![Agentic RAG 研搜助手的状态机拓扑，以及贯穿全图的共享 State 与 Reducer 合并策略。](/images/notes/langchain-langgraph/agentic-rag-graph.svg)

*图 2　在 `grade` 节点通过条件边分流：相关就生成，不相关且未超限就改写查询循环重搜，触达上限则诚实兜底。*

上手 LangGraph，只需盯住四个核心部件：

### State 与 Reducer：状态怎么流，字段怎么合

`State` 是整张图的共享黑板（通常用 `TypedDict` 或继承内置的 `MessagesState` 定义）。写状态时最容易踩的坑是**忘记指定合并规则（Reducer）**：

- **默认覆盖**：像 `query: str`、`docs: list[str]` 这种没有加注的字段，节点每次返回新值都会直接覆盖旧值。
- **追加合并**：像对话历史 `messages` 必须挂上 `Annotated[list, add_messages]`，每次节点只返回新增的一两条消息，框架会自动追加并按消息 ID 去重更新；像重试次数 `retries` 或工具调用计数则常用 `Annotated[int, operator.add]` 做累加。

### Node 与 Edge：谁干活，往哪跳

- **Node（节点）** 就是一个接收 `state`、返回局部字典的普通 Python 函数（例如 `retrieve`、`grade`、`rewrite`、`generate`、`fallback`），也可以直接用内置的 `ToolNode` 自动执行模型发出的工具调用。
- **Edge（边）** 决定流转：普通边 `add_edge(A, B)` 固定衔接；条件边 `add_conditional_edges(A, route_fn, mapping)` 根据最新状态动态路由，指向前面的节点就构成了**可控循环**。写循环时务必带上一个硬上限（例如 `retries < 2`），防止死循环烧干 Token。

把上面几块拼在一起，就是一个干净、可直接改造成业务的 Agentic RAG 最小骨架：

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
        f"问题：{state['query']}\n"
        f"文档：{state['docs']}"
    )
    res = grader.invoke(prompt)
    return {"relevant": res.relevant}

def rewrite(state: RagState):
    msg = llm.invoke(
        f"换个关键词重写：{state['query']}"
    )
    return {"query": msg.content, "retries": 1}

def generate(state: RagState):
    msg = llm.invoke(
        f"依据文档回答：{state['docs']}\n"
        f"问题：{state['query']}"
    )
    return {"messages": [msg]}

def fallback(state: RagState):
    tip = "现有资料不足，请补充细节或范围。"
    return {"messages": [("assistant", tip)]}
```

接着用条件路由函数和边把这五个节点连成带重试上限的循环并编译：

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

### 进阶两个控制原语：`Command` 与 `Send`

看懂上面的最小图后，真实项目里还会频繁遇到两个特别顺手的原语：

- **`Command(update=..., goto=...)`**：当你希望一个节点**一边修改状态、一边直接决定下一跳去哪**，不必再把路由逻辑拆到外部的 `route` 函数里时，直接返回 `Command` 即可；它在多智能体交接和人工审批恢复里也会再次登场。
- **`Send(node, payload)`**：当你把一个复杂问题拆成 3 个子查询，希望**动态并发**派发给同一个检索节点各自执行、最后汇总结果（Map-Reduce 模式，正是 [agentic-rag-for-dummies](https://github.com/GiovanniPasq/agentic-rag-for-dummies) 里采用的做法），在条件边里返回一组 `Send` 列表就行。

## 3　把 Demo 变成生产 Agent 的三件套

很多教程写到 `app.invoke(...)` 跑通就结束了，但真把 Agent 搬上业务线，马上会撞上三个工程问题：**多轮对话怎么接着聊、高风险操作怎么让人点确认、长流程跑十几秒用户盯着白屏怎么办？** LangGraph 最值钱的其实正是这三件运行时设施。

![Checkpointer 断点持久化、interrupt() 人工审批与恢复流程，以及短期状态与长期记忆 Store 的分工。](/images/notes/langchain-langgraph/checkpointer-and-hitl.svg)

*图 3　`Checkpointer` 按 `thread_id` 保存会话快照，支撑多轮记忆、人工审批和 Time-Travel；`Store` 则跨会话沉淀长期记忆。*

### 3.1 记忆与持久化：`Checkpointer` vs. `Store`

在 LangGraph 里，短期记忆和长期记忆是两套完全解耦的机制：

- **`Checkpointer`（线程内短期记忆与断点）**：编译图时传入一个检查点存储器（本地开发用 `InMemorySaver`，轻量落盘用 `SqliteSaver`，线上用 `PostgresSaver`），调用时在 `config` 里带上 `thread_id`。每跑完一个超步，框架自动把完整状态快照存盘——下次用户发第二句话，传入同一个 `thread_id` 就能无缝接上上下文；如果半路报错，也能从断点恢复。甚至可以从任意历史快照分叉重跑，也就是常说的 **Time-Travel** 调试。
- **`Store`（跨线程长期记忆）**：如果你希望用户昨天说过「研报结论一律先给三点摘要」，今天新开一个 `thread_id` 时 Agent 依然记得，就该放进按 `user_id` 或命名空间组织的 `Store` 里，在节点中按需读写。

### 3.2 人工审批（HITL）：用 `interrupt()` 安全挂起

假如我们的研搜助手写完一份报告，准备调用工具发邮件或写入知识库——这种不可撤销的动作不能让模型自作主张。

在对应节点里调用 `interrupt(payload)`，LangGraph 会立刻把当前状态写入 Checkpointer，安全暂停并把审批内容返回给前端，**进程不会卡死干等**。等人类在页面上点完「同意」或改完草稿，后端带上同一个 `thread_id` 传入 `Command(resume=...)` 就能原位续跑：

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
            ("assistant", "已取消发布。")
        ]}
    publish_to_wiki(decision.get("text", draft))
    return {"messages": [
        ("assistant", "研报已发布。")
    ]}

# 编译时必须挂上 checkpointer
app = g.compile(checkpointer=InMemorySaver())
cfg = {"configurable": {"thread_id": "t-01"}}

# 1. 首次运行，命中 interrupt 暂停
paused = app.invoke(init_state, config=cfg)

# 2. 人工确认后，带同一 thread_id 续跑
done = app.invoke(
    Command(resume={"approved": True}),
    config=cfg,
)
```

### 3.3 流式输出：`stream()` 与 `stream_mode`

大模型普通流式只管「字一个个往外吐」，而在多步状态图里，用户更关心「现在是在检索、判相关性，还是在改写重写？」。LangGraph 的 `stream()` / `astream()` 通过 `stream_mode` 拆出了几种常用粒度：

- **`updates`**：每完成一个节点，只吐出这一步刚修改的增量字段——最适合前端展示节点进度条。
- **`values`**：每一步结束后吐出完整状态快照——最适合联调时核对全量状态变化。
- **`messages`**：实时吐出 LLM 生成的 token 片段与元信息——用来做最终回复的打字机效果。
- **`custom`**：节点内部主动往外写自定义进度日志（例如「已检索到 12 篇，正在精排」）。

需要同时驱动「进度条 + 打字机」时，直接传列表即可：

```python
for mode, chunk in app.stream(
    init_state,
    config=cfg,
    stream_mode=["updates", "messages"],
):
    handle_stream(mode, chunk)
```

## 4　多智能体编排与框架边界

很多新手做 Agent 时，最容易掉进一个架构陷阱：**需求才刚写两行，就急着拆出五个智能体互相开会。**

在动手拆架构之前，先记住一条被无数生产项目验证过的铁律：**能用「单 Agent + 清晰工具 + Skills」跑通的任务，不要默认上多智能体。** 多拆一个 Agent，就多一层上下文传递损耗、多一倍 Token 消耗和更隐蔽的排错链路。

![从单 Agent + Skills 到 Supervisor 主管模式与 Handoff 交接模式的对比。](/images/notes/langchain-langgraph/multi-agent-patterns.svg)

*图 4　三种常见编排形态。先从左边的单 Agent 起步，只有角色、权限或上下文必须强隔离时，再向右侧演进。*

### Supervisor vs. Handoff：两种最常用的多智能体模式

当你的系统确实遇到上下文过载、权限必须隔离（比如只读检索员 vs. 有写库权限的执行员）或需要按领域独立维护时，LangGraph 里最稳妥的是两种模式：

- **Supervisor（主管模式）**：中央主管始终在线统筹，把各个子 Agent（完全可以用 `create_agent` 或独立子图封装）当成工具派活、收集结果并汇总回复。适合「先检索、再分析、最后写报告」这种需要统一把关的多步骤协作。
- **Handoff（交接模式）**：当前角色完成前置分诊后，通过 `Command(goto="expert_agent", update=...)` 把整段会话的控制权正式移交给下一位专家，由专家直接和用户继续交互。适合客服分诊、通用顾问转专业排障等需要真正切换对话角色的场景。

顺便澄清一个常被混淆的概念：**Skill 不是独立 Agent。** Skill 本质上是可复用的提示词流程、脚本和参考资料包，用来增强单个 Agent 在特定任务上的稳定性；很多看似需要「多角色切换」的场景，单 Agent 挂载不同 Skills 配合状态机就能漂亮解决。

### 和 MCP、Dify / Coze 怎么分工

- **与 MCP（Model Context Protocol）的关系**：MCP 是统一「模型如何接外部工具与数据源」的通信协议，LangGraph 是负责「编排多步状态流转」的运行时框架——两者是上下游搭档，LangGraph 节点里完全可以直接挂载 MCP Server 提供的工具。
- **与 Dify / Coze 的关系**：低代码可视化平台适合业务方快速搭原型、做轻量工作流验证；而当你需要复杂循环重试、精细的字段级状态管理、代码级单元测试、自定义人工审批与高并发可控部署时，LangGraph 这种代码级状态机框架才是主力。

## 5　高频面试追问

下面 7 道题整理自你 Star 仓库里的 Agent 面试题库（点击可展开核对要点，复习时可以先自己口述一遍）：

> **面试追问 01** 既然直接调 OpenAI SDK 就能请求大模型，今天 LangChain 的价值在哪里？
>
> 单次对话确实没必要上框架，直接调 SDK 最干净。LangChain v1.0 真正的工程价值在于把高频基础设施标准化：用 `init_chat_model` 屏蔽多厂商接口差异，用 `@tool` 和 `with_structured_output` 规范工具协议与结构化解析，并为流式、回调追踪和生态集成（文档加载、向量库、MCP 适配）提供统一约定，避免每个团队反复造脆弱的胶水层。
>
> [参考题库 · ai-agents-from-zero Q6-3](https://github.com/didilili/ai-agents-from-zero/blob/main/AI%E6%99%BA%E8%83%BD%E4%BD%93%E4%B8%8E%E5%A4%A7%E6%A8%A1%E5%9E%8B%E5%BA%94%E7%94%A8%E5%BC%80%E5%8F%91%E9%9D%A2%E8%AF%95%E9%A2%98%E5%BA%93.md)

> **面试追问 02** LangGraph 相比普通 DAG 工作流或 LCEL 链式调用，最大的价值是什么？
>
> LCEL 和普通工作流本质是有向无环图（DAG），擅长线性拼接；但真实 Agent 充满不确定性——检索不相关要改写重搜、代码单测失败要回头修、高危动作要暂停等人工确认。LangGraph 把执行抽象成**支持循环的状态机**，同时原生把共享状态合并、Checkpointer 断点续跑、HITL 中断恢复和细粒度流式监控融进了运行时，省去了手写 `while` 循环时最头疼的状态恢复与异常治理。
>
> [参考题库 · ai-agents-from-zero Q6-1](https://github.com/didilili/ai-agents-from-zero/blob/main/AI%E6%99%BA%E8%83%BD%E4%BD%93%E4%B8%8E%E5%A4%A7%E6%A8%A1%E5%9E%8B%E5%BA%94%E7%94%A8%E5%BC%80%E5%8F%91%E9%9D%A2%E8%AF%95%E9%A2%98%E5%BA%93.md)

> **面试追问 03** 在 LangGraph 里，State、Reducer、Node、Edge 各自管什么？不写 Reducer 会出什么问题？
>
> `State` 是全局共享状态 Schema；`Node` 读取状态并只返回局部更新字典；`Edge`（含条件边和 `Command`）决定下一步流向；`Reducer` 定义节点返回的新值和旧值如何合并。如果不给消息列表或计数器配置 Reducer（例如 `add_messages`、`operator.add`），LangGraph 默认执行**整字段覆盖**——前几轮对话历史会被下一轮直接冲掉，重试计数器也永远停在 1，极易引发死循环。
>
> [参考题库 · ai-agents-from-zero Q6-2](https://github.com/didilili/ai-agents-from-zero/blob/main/AI%E6%99%BA%E8%83%BD%E4%BD%93%E4%B8%8E%E5%A4%A7%E6%A8%A1%E5%9E%8B%E5%BA%94%E7%94%A8%E5%BC%80%E5%8F%91%E9%9D%A2%E8%AF%95%E9%A2%98%E5%BA%93.md)

> **面试追问 04** Checkpoint、HITL 和 Time-Travel 在面试里怎么讲得更工程化？
>
> 把三者串成同一套「状态快照基础设施」来讲最稳：Checkpoint 是底座，每个超步按 `thread_id` 把状态落盘，解决服务重启断线重连和长任务续跑；HITL 建立在 Checkpoint 之上，用 `interrupt()` 挂起并释放 Worker 进程，等审批返回后带 `Command(resume=...)` 原位恢复，避免线程死等超时；Time-Travel 则是读取历史快照列表，在出错的节点前修改状态并分叉重放，用于线上故障复盘和低成本回归测试。
>
> [参考题库 · ai-agents-from-zero Q6-7](https://github.com/didilili/ai-agents-from-zero/blob/main/AI%E6%99%BA%E8%83%BD%E4%BD%93%E4%B8%8E%E5%A4%A7%E6%A8%A1%E5%9E%8B%E5%BA%94%E7%94%A8%E5%BC%80%E5%8F%91%E9%9D%A2%E8%AF%95%E9%A2%98%E5%BA%93.md)

> **面试追问 05** 上下文窗口、短期记忆和长期记忆有什么区别？在 LangGraph 里怎么落地？
>
> 上下文窗口是模型单次前向推理能读到的 Token 上限，属于硬物理约束；短期记忆是单次会话内的消息和中间状态，在 LangGraph 里由 `Checkpointer` 按 `thread_id` 持久化，超过窗口前需要通过截断、摘要或状态压缩控制体积；长期记忆是跨会话复用的用户偏好与事实知识，由 `Store` 按用户或命名空间存储，再在需要时按语义或键值检索注入当轮上下文。
>
> [参考题库 · ai-agents-from-zero Q7-1 & Q7-2](https://github.com/didilili/ai-agents-from-zero/blob/main/AI%E6%99%BA%E8%83%BD%E4%BD%93%E4%B8%8E%E5%A4%A7%E6%A8%A1%E5%9E%8B%E5%BA%94%E7%94%A8%E5%BC%80%E5%8F%91%E9%9D%A2%E8%AF%95%E9%A2%98%E5%BA%93.md)

> **面试追问 06** Supervisor 和 Handoff 怎么选？什么时候根本没必要上多智能体？
>
> 需要中央统筹、把子任务拆给不同专家再统一验收汇总时用 Supervisor；需要前台完成分诊后把对话控制权正式移交给下一位专家直接面向用户时用 Handoff（底层常用 `Command(goto=...)`）。但如果任务目标单一、工具数量可控、不需要上下文或权限强隔离，优先用「单 Agent + Skills + 清晰状态机」——先跑出稳定基线，确有瓶颈再拆多智能体。
>
> [参考题库 · ai-agents-from-zero 第 26 章](https://github.com/didilili/ai-agents-from-zero/blob/main/26-LangGraph%E5%A4%9A%E6%99%BA%E8%83%BD%E4%BD%93%E4%B8%8EA2A.md)

> **面试追问 07** 面试官问框架选型：为什么选 LangGraph 而不是 Dify / Coze 或纯手写？
>
> 按业务复杂度和团队形态分层回答：快速验证轻量流程、偏非研发维护时，Dify / Coze 交付最快；链路极短、几乎没有循环和状态恢复需求时，直接用原生 SDK 最轻可控；而一旦进入生产级多步 Agent——需要显式循环纠偏、断点持久化、人工审批、细粒度流式推送以及代码级单测与版本管理——LangGraph 的状态机抽象在可控性和开发效率之间平衡得最好。
>
> [参考题库 · ai-agent-interview-guide 核心框架](https://github.com/bcefghj/ai-agent-interview-guide/blob/main/docs/01-%E9%9D%A2%E8%AF%95%E5%85%AB%E8%82%A1%E6%96%87/02-%E6%A0%B8%E5%BF%83%E6%A1%86%E6%9E%B6.md)

## 参考与延伸

- [didilili/ai-agents-from-zero](https://github.com/didilili/ai-agents-from-zero)：覆盖 LangChain v1.0、LangGraph 全套 API、高级特性与面试题库的中文教程。
- [GiovanniPasq/agentic-rag-for-dummies](https://github.com/GiovanniPasq/agentic-rag-for-dummies)：结构非常清爽的模块化 LangGraph Agentic RAG 示例（含 `Send` 并发子查询与迭代上限护栏）。
- [zed123214/kitagent](https://github.com/zed123214/kitagent)：带状态机编排、人工审批、会话恢复与 MCP/Skills 扩展的 LangGraph Coding Agent 实战项目。
- [bcefghj/ai-agent-interview-guide](https://github.com/bcefghj/ai-agent-interview-guide)：系统梳理了 ReAct、Plan-and-Execute、Reflexion 与主流 Agent 框架的面试对比。
- 想往模型底层延伸，可以接着读本站的[大语言模型后训练：从指令微调到智能体](/zh/notes/post-training/)和[购物 Agent 何时该放弃下单？](/zh/notes/shopping-rl/)。
