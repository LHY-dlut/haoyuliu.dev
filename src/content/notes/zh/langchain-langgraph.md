---
title: 把直线弯成闭环：LangChain 与 LangGraph 上手笔记
description: 不背整本 API 手册，沿着一个「Q3 退货研搜助手」的完整请求，看懂 LangChain v1.0 的最小子集、LangGraph 状态机、断点审批与多智能体边界。
date: 2026-12-29
lang: zh
translationKey: langchain-langgraph
series: 大模型
study: true
---

第一次翻开 LangChain 文档，很容易被满屏的名词绕晕：Chain、AgentExecutor、LCEL、Runnable、StateGraph、Checkpointer、Store。真动手写一个能查资料、会重搜、敢在发出去前停下来问一句的助手，用得上的没那么多。

把整套工具拆成两层就够：**LangChain 管模型、工具和结构化输出；LangGraph 管循环、存盘和人工停顿。**

![LangChain 底层适配、LangGraph 状态机循环与顶层运行时三层结构，以及 MCP 与低代码平台的外部边界。](/images/notes/langchain-langgraph/ecosystem-layers.svg)

*图 1　自下而上的三层分工：模型与工具接口、有环状态机、持久化与流式运行时；右侧标出 MCP 与 Dify / Coze 各自的位置。*

下面不铺陈全套手册，只跟着一条具体请求往前走：分析员向研搜助手发出一句**「查一下 Q3 华东区退货率上升的原因，写完发到团队 Wiki」**。助手先去库里找文档，发现第一轮翻出的是 Q2 销售简报，于是改写查询再搜一次；拿到真正的 Q3 包装破损事故报告后起草摘要，临发布前停下来等人工确认。

顺着这笔请求，把够日常开发用的核心部件走一遍。

## 1　LangChain v1.0：只取最常动手的四件套

如果只需要发一次普通对话，调用 OpenAI SDK 最省事。可一旦项目里要同时切 Qwen、DeepSeek 与 OpenAI，还要挂十几个外部工具、让模型稳定吐出 JSON 给路由逻辑判断，手写胶水代码很快就会变得又长又脆。

从 0.x 走到 **v1.0**，LangChain 已经收起了早期繁复的 `LLMChain` 和 `AgentExecutor`。日常开发高频用到的只有四件套：

1. **统一模型入口 `init_chat_model`**：一套写法切换不同厂商和 OpenAI 兼容接口（接百炼、DeepSeek 等国内兼容服务时，显式写 `model_provider="openai"`）。
2. **工具定义 `@tool`**：在普通 Python 函数上加装饰器，配合类型注解和 docstring 自动生成工具 Schema。
3. **结构化输出 `with_structured_output`**：传入 Pydantic 模型，强制模型输出可校验对象，用来判断「搜到的文档够不够回答问题」很稳。
4. **高层入口 `create_agent`（与可选 LCEL）**：标准单 Agent 工具循环用 `create_agent`，固定直线拼接（`prompt | model | parser`）用 LCEL；只要出现**条件分支、失败重试循环或人工审批**，就交给 LangGraph。

先把研搜助手需要的模型、相关性打分器和检索工具写出来，不到三十行：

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

这三块备好，LangChain 这一层的活就差不多了——模型调用、工具协议与结构化校验已经抹平，接下来轮到 LangGraph 接管流转。

## 2　LangGraph 核心：把直线 RAG 弯成会自检的环

普通 RAG 是一条直线：提问 → 向量检索 → 塞进 Prompt 生成。第一轮如果用「华东退货」搜出几篇无关的 Q2 销售纪要，直线流程只能照着跑下去，最后生编一份结论。

LangGraph 用一张**支持循环的有向状态图**来接住这种不确定性（底层沿用 Pregel 的超步推进）。每一轮里，当前活跃的节点从共享状态 `State` 读出需要的字段，算完只返回一个局部更新字典；图引擎按字段上的合并规则把更新写进下一轮状态，再顺着边决定下一步跑谁。

![研搜助手的状态机拓扑与下方三行状态变化记录：messages 不断追加，query 被覆盖改写，retries 按次累加。](/images/notes/langchain-langgraph/agentic-rag-graph.svg)

*图 2　在 `grade` 处分流：证据够就生成，不够且未超重试上限就沿红弧回到 `rewrite` 改写再搜，触达上限则如实兜底。*

上手只需要看清四个部件：

### State 与 Reducer：字段是覆盖还是累加

`State` 是整张图的共享黑板（常用 `TypedDict` 或内置 `MessagesState`）。写状态时最容易漏掉的是**合并规则（Reducer）**：

- **默认覆盖**：`query: str`、`docs: list[str]` 这类普通字段没有额外标注，节点返回新值时会覆盖旧值——正好适合改写后的查询词替换旧查询。
- **追加与累加**：对话历史 `messages` 需要 `Annotated[list, add_messages]`，节点只返回新增消息，引擎会自动追加并按消息 ID 去重；重试计数 `retries` 用 `Annotated[int, operator.add]` 逐轮累加。

### Node 与 Edge：谁干活，往哪跳

- **Node（节点）** 是接收 `state`、返回局部字典的普通 Python 函数（例如 `retrieve`、`grade`、`rewrite`、`generate`、`fallback`）；执行模型发出的工具调用时，也可以用内置的 `ToolNode`。
- **Edge（边）** 负责连线：`add_edge(A, B)` 固定衔接；`add_conditional_edges(A, route_fn, mapping)` 按最新状态动态选路，指回上游节点就构成了**有界循环**。如果路由函数像下文那样标明了 `Literal["generate", "rewrite", "fallback"]` 返回类型，第三个 `mapping` 参数可以省略。写循环务必带上硬上限（如 `retries < 2`），避免死循环耗尽配额。

拼起来就是一个可运行的最小研搜骨架：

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

接着把五个节点连成带上限的环并编译：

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

刚才那笔退货请求跑进这张图时，第一轮 `retrieve` 拿到 Q2 销售简报，`grade` 判定 `relevant=False`；随后 `rewrite` 把查询改成「Q3 华东 退货原因 包装」并将 `retries` 加 1，第二轮检索命中包装破损复盘，这才进入 `generate`。

### 进阶两个控制原语：`Command` 与 `Send`

写熟上面这张图后，实际项目里还会常碰到两个原语：

- **`Command(update=..., goto=...)`**：一个节点既要改状态、又要决定下一跳去哪，不想把路由逻辑拆到外部 `route` 函数时，可以返回 `Command`。它在多智能体交接和审批恢复里同样好用。
- **`Send(node, payload)`**：把一个复杂问题拆成 3 个子查询，动态并发派发给同一个检索节点各自执行再汇总（Map-Reduce 模式，[agentic-rag-for-dummies](https://github.com/GiovanniPasq/agentic-rag-for-dummies) 就是这么写的），在条件边里返回一组 `Send` 列表即可。

## 3　从 Demo 到线上：三件运行时设施

本地跑通 `app.invoke(...)` 容易，真正上线马上会撞上三个问题：多轮对话怎么接上上下文？往 Wiki 发布报告前怎么停下来等人点确认？十几秒的多步流程里怎么让前端看到进度？LangGraph 真正省心的正是这三件运行时设施。

![按 thread_id 记录的 Checkpointer 快照时间线、interrupt() 暂停与 Command(resume) 恢复、Time-Travel 分叉，以及跨会话共享的 Store。](/images/notes/langchain-langgraph/checkpointer-and-hitl.svg)

*图 3　`Checkpointer` 沿单条 `thread_id` 时间线存盘，支撑暂停恢复与分叉回放；下方的 `Store` 跨会话保存长期偏好。*

### 3.1 记忆与持久化：`Checkpointer` 与 `Store`

LangGraph 把短期记忆和长期记忆拆成两套独立机制：

- **`Checkpointer`（线程内短期记忆与断点）**：编译图时传入存储器——本地调试用 `InMemorySaver`，单机落盘用 `SqliteSaver`，线上用 `PostgresSaver`——调用时在 `config` 里带上 `thread_id`。每跑完一个超步，引擎自动把状态快照落盘。下次带同一个 `thread_id` 就能接上对话；半路报错能从断点续跑；还能从任意历史快照分叉重放，也就是 **Time-Travel** 调试。
- **`Store`（跨线程长期记忆）**：如果分析员昨天叮嘱过「研报开头一律先给三点结论」，今天新开一个 `thread_id` 时助手依然要记得，这类偏好就放进按 `user_id` 或命名空间组织的 `Store` 里，在节点中按需读写。

### 3.2 人工审批（HITL）：用 `interrupt()` 挂起

草稿写好了，下一步是调用工具写进团队 Wiki。这种对外生效的动作不该让模型自作主张。

我们在 `generate` 之后接上一个 `approve_publish` 节点，在里面调用 `interrupt(payload)`。LangGraph 会把此刻的状态写入 Checkpointer，暂停图并把待审批草稿交回前端，Worker 进程随之释放，不会占着线程干等。等分析员点完「同意」或顺手改了两个数字，后端带同一个 `thread_id` 传入 `Command(resume=...)` 就能原位续跑：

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

# 把审批节点接在 generate 与 END 之间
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

# 编译时必须挂上 checkpointer
app = g_hitl.compile(
    checkpointer=InMemorySaver()
)
cfg = {"configurable": {"thread_id": "t-01"}}

# 1. 首次运行，在 approve_publish 处暂停
paused = app.invoke(init_state, config=cfg)

# 2. 人工确认后，带同一 thread_id 续跑
done = app.invoke(
    Command(resume={"approved": True}),
    config=cfg,
)
```

### 3.3 流式输出：`stream()` 与 `stream_mode`

普通大模型流式只管逐字往外吐，而在多步图里，用户还想知道「现在在检索、在判相关性，还是在改写重写」。`stream()` / `astream()` 通过 `stream_mode` 提供了四种粒度：

- **`updates`**：每个节点跑完后吐出这一步的增量更新，适合驱动进度条。
- **`values`**：每步结束后吐出完整状态快照，适合联调核对全量状态。
- **`messages`**：实时吐出模型生成的 token 片段与元信息，用来做打字机效果。
- **`custom`**：节点主动发出的自定义进度日志（例如「已检索到 12 篇，正在筛选」）。

同时需要进度条和打字机时，传入列表即可：

```python
for mode, chunk in app.stream(
    init_state,
    config=cfg,
    stream_mode=["updates", "messages"],
):
    handle_stream(mode, chunk)
```

## 4　多智能体编排与框架边界

写 Agent 最容易掉进的陷阱，是需求才写了两行，就急着拆出五个智能体分角色对话。

一条经过反复验证的经验：**能用「单 Agent + 清晰工具 + Skills」跑稳的任务，不要默认拆成多智能体。** 每多拆一个角色，就多一层上下文传递损耗、多一笔 Token 开销和更隐蔽的排错链路。

![三种编排形态的简洁拓扑：左侧单 Agent 配 Skills，中间 Supervisor 居中调度，右侧 Handoff 通过交接箭头把用户对话转给专家。](/images/notes/langchain-langgraph/multi-agent-patterns.svg)

*图 4　三种常见编排形态。先从左边的单 Agent 起步；只有权限、上下文或领域边界必须隔离时，再往右走。*

### Supervisor 与 Handoff

确实遇到上下文过载、读写权限必须隔离（比如只读检索员与有写库权限的执行员）或需要按领域独立维护时，LangGraph 里最常用的是两种模式：

- **Supervisor（主管模式）**：中央主管始终面对用户，把各子 Agent（可以用 `create_agent` 或独立子图封装）当作工具派活，收齐结果再统一整理回复。适合「先查数、再分析、最后起草」这类需要统一把关的协作。
- **Handoff（交接模式）**：前台完成分诊后，通过 `Command(goto="expert_agent", update=...)` 把整段会话的控制权交给下一位专家，由专家接着面对用户。适合客服分诊、通用顾问转专业排障等需要切换对话角色的场景。

顺带区分一个常被混用的词：**Skill 不是独立 Agent。** Skill 是可复用的提示词流程、脚本与参考资料包，用来提高单个 Agent 在特定任务上的稳定性。很多看似需要多角色切换的需求，单 Agent 挂不同 Skills 再配一张状态机就能解决。

### 与 MCP、Dify / Coze 怎么分工

- **与 MCP（Model Context Protocol）**：MCP 统一「模型如何接外部工具与数据源」，LangGraph 负责「编排多步状态流转」。两者是上下游搭档，LangGraph 节点里可以挂载 MCP Server 暴露的工具。
- **与 Dify / Coze**：可视化低代码平台适合业务方快速搭原型、验证轻量流程；当项目需要有界循环重试、字段级状态合并、代码级单元测试、自定义 `interrupt()` 审批与可控部署时，代码级状态机框架更合适。

---

第二天早上九点，分析员打开审批页，看了一眼 Q3 华东退货复盘的草稿，删掉两句多余的过渡，点下「同意」。`t-01` 从昨晚停下的断点醒过来，把修订后的文本写进团队 Wiki，然后安静地停在 `END`。

## 5　高频面试追问

下面留了 7 道常考追问，点击可展开核对要点，复习时可以先自己口述半分钟：

> **面试追问 01** 既然调 OpenAI SDK 就能请求大模型，今天 LangChain 的价值在哪里？
>
> 单次对话没必要上框架，原生 SDK 最轻快。LangChain v1.0 的工程价值在于把高频基础设施标准化：`init_chat_model` 屏蔽多厂商接口差异，`@tool` 与 `with_structured_output` 规范工具协议和结构化解析，并为流式、回调追踪与生态集成（文档加载、向量库、MCP 适配）提供统一约定，省去每个团队反复造胶水层。
>
> [参考题库 · ai-agents-from-zero Q6-3](https://github.com/didilili/ai-agents-from-zero/blob/main/AI%E6%99%BA%E8%83%BD%E4%BD%93%E4%B8%8E%E5%A4%A7%E6%A8%A1%E5%9E%8B%E5%BA%94%E7%94%A8%E5%BC%80%E5%8F%91%E9%9D%A2%E8%AF%95%E9%A2%98%E5%BA%93.md)

> **面试追问 02** LangGraph 相比普通 DAG 工作流或 LCEL 链式调用，最大的价值是什么？
>
> LCEL 和普通工作流是有向无环图（DAG），擅长固定线性拼接；但实际 Agent 充满不确定性——检索偏题要改写重搜、单测挂了要回头修、高危动作要停下来等确认。LangGraph 把执行抽象成**支持循环的状态机**，同时把共享状态合并、Checkpointer 断点续跑、HITL 中断恢复和细粒度流式融进运行时，省去了手写 `while` 循环里最头疼的状态恢复与异常治理。
>
> [参考题库 · ai-agents-from-zero Q6-1](https://github.com/didilili/ai-agents-from-zero/blob/main/AI%E6%99%BA%E8%83%BD%E4%BD%93%E4%B8%8E%E5%A4%A7%E6%A8%A1%E5%9E%8B%E5%BA%94%E7%94%A8%E5%BC%80%E5%8F%91%E9%9D%A2%E8%AF%95%E9%A2%98%E5%BA%93.md)

> **面试追问 03** 在 LangGraph 里，State、Reducer、Node、Edge 各自管什么？不写 Reducer 会出什么问题？
>
> `State` 是共享状态 Schema；`Node` 读取状态并只返回局部更新字典；`Edge`（含条件边和 `Command`）决定下一步流向；`Reducer` 定义新旧值如何合并。如果不给消息列表或计数器配置 Reducer（如 `add_messages`、`operator.add`），LangGraph 默认整字段覆盖——前几轮对话会被下一轮冲掉，重试计数器也永远停在 1，容易酿成死循环。
>
> [参考题库 · ai-agents-from-zero Q6-2](https://github.com/didilili/ai-agents-from-zero/blob/main/AI%E6%99%BA%E8%83%BD%E4%BD%93%E4%B8%8E%E5%A4%A7%E6%A8%A1%E5%9E%8B%E5%BA%94%E7%94%A8%E5%BC%80%E5%8F%91%E9%9D%A2%E8%AF%95%E9%A2%98%E5%BA%93.md)

> **面试追问 04** Checkpoint、HITL 和 Time-Travel 在面试里怎么讲得更工程化？
>
> 把三者串成同一套「状态快照基础设施」最稳：Checkpoint 是底座，每个超步按 `thread_id` 把状态落盘，解决服务重启断线重连和长任务续跑；HITL 建在 Checkpoint 之上，用 `interrupt()` 挂起并释放 Worker，等审批回来带 `Command(resume=...)` 原位恢复，不占线程干等；Time-Travel 则是读取历史快照，在出错节点前改状态并分叉重放，用于故障复盘和低成本回归。
>
> [参考题库 · ai-agents-from-zero Q6-7](https://github.com/didilili/ai-agents-from-zero/blob/main/AI%E6%99%BA%E8%83%BD%E4%BD%93%E4%B8%8E%E5%A4%A7%E6%A8%A1%E5%9E%8B%E5%BA%94%E7%94%A8%E5%BC%80%E5%8F%91%E9%9D%A2%E8%AF%95%E9%A2%98%E5%BA%93.md)

> **面试追问 05** 上下文窗口、短期记忆和长期记忆有什么区别？在 LangGraph 里怎么落地？
>
> 上下文窗口是模型单次前向推理能读到的 Token 上限，是硬物理约束；短期记忆是单次会话里的消息和中间状态，在 LangGraph 里由 `Checkpointer` 按 `thread_id` 持久化，逼近窗口前需截断、摘要或压缩；长期记忆是跨会话复用的用户偏好与事实知识，由 `Store` 按用户或命名空间保存，需要时再按键值或语义检索注入当轮上下文。
>
> [参考题库 · ai-agents-from-zero Q7-1 & Q7-2](https://github.com/didilili/ai-agents-from-zero/blob/main/AI%E6%99%BA%E8%83%BD%E4%BD%93%E4%B8%8E%E5%A4%A7%E6%A8%A1%E5%9E%8B%E5%BA%94%E7%94%A8%E5%BC%80%E5%8F%91%E9%9D%A2%E8%AF%95%E9%A2%98%E5%BA%93.md)

> **面试追问 06** Supervisor 和 Handoff 怎么选？什么时候没必要上多智能体？
>
> 需要中央统筹、把子任务拆给专家再统一汇总验收时用 Supervisor；需要前台分诊后把对话控制权移交给下一位专家面对用户时用 Handoff（常用 `Command(goto=...)`）。如果目标单一、工具数量可控、不需要上下文或权限隔离，先用「单 Agent + Skills + 清晰状态机」跑出基线，真出现瓶颈再拆。
>
> [参考题库 · ai-agents-from-zero 第 26 章](https://github.com/didilili/ai-agents-from-zero/blob/main/26-LangGraph%E5%A4%9A%E6%99%BA%E8%83%BD%E4%BD%93%E4%B8%8EA2A.md)

> **面试追问 07** 面试官问框架选型：为什么选 LangGraph 而不是 Dify / Coze 或纯手写？
>
> 按复杂度和团队形态分层答：快速验证轻量流程、偏非研发维护时，Dify / Coze 交付最快；链路极短、没有循环和状态恢复需求时，原生 SDK 最轻可控；进入生产级多步 Agent——需要有界循环纠偏、断点持久化、人工审批、细粒度流式以及代码级单测与版本管理——LangGraph 的状态机抽象在可控性和效率之间平衡得最好。
>
> [参考题库 · ai-agent-interview-guide 核心框架](https://github.com/bcefghj/ai-agent-interview-guide/blob/main/docs/01-%E9%9D%A2%E8%AF%95%E5%85%AB%E8%82%A1%E6%96%87/02-%E6%A0%B8%E5%BF%83%E6%A1%86%E6%9E%B6.md)

## 参考与延伸

- [didilili/ai-agents-from-zero](https://github.com/didilili/ai-agents-from-zero)：覆盖 LangChain v1.0、LangGraph 全套 API、高级特性与面试题库的中文教程。
- [GiovanniPasq/agentic-rag-for-dummies](https://github.com/GiovanniPasq/agentic-rag-for-dummies)：结构清爽的模块化 LangGraph Agentic RAG 示例（含 `Send` 并发子查询与迭代上限护栏）。
- [zed123214/kitagent](https://github.com/zed123214/kitagent)：带状态机编排、人工审批、会话恢复与 MCP/Skills 扩展的 LangGraph Coding Agent 实战项目。
- [bcefghj/ai-agent-interview-guide](https://github.com/bcefghj/ai-agent-interview-guide)：梳理了 ReAct、Plan-and-Execute、Reflexion 与主流 Agent 框架的面试对比。
- 想往模型训练层延伸，可以接着读本站的[从续写习题到动手做事：大语言模型后训练](/zh/notes/post-training/)和[购物 Agent 何时该放弃下单？](/zh/notes/shopping-rl/)。
