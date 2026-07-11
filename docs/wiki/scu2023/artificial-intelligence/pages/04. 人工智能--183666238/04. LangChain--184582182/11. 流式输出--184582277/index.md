---
title: "11. 流式输出"
confluence_page_id: 184582277
confluence_url: https://wiki.suncaper.net/pages/viewpage.action?pageId=184582277
version: 4
updated_at: 2026-07-09T05:33:11.224Z
---
# 11. 流式输出 (Streaming)

## 一、为什么需要流式输出

大模型生成回答的过程本质上是**逐 token 输出**的：它一次算出一个 token（大致对应一个字或半个字），然后再算下一个。如果我们等所有 token 都生成完再一次性返回，用户就得盯着屏幕干等好几秒甚至十几秒，体验非常差。

流式输出（Streaming）的核心思路就是：**模型每生成一小段，就立刻传给下游（终端 / 前端 / 客户端）**，形成打字机效果，让用户第一时间看到内容在往外冒。

典型受益场景：

-

命令行 / 桌面客户端的对话交互


-

Web 前端 SSE / WebSocket 实时推送


-

长文本生成（写文章、写代码、写报告）


-

Agent 场景中，让用户看到工具调用等中间过程


## 二、开启流式的关键参数：`streaming=True`

在初始化模型时需要显式打开 `streaming=True`，才能让底层调用走 SSE 模式，真正做到边算边推：


```text
chatLLM = ChatOpenAI(
    api_key=API_KEY,
    base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
    model="qwen-plus",
    temperature=0,
    streaming=True,  # ⚠️ 必须开启，否则底层仍是一次性拿完整响应
)
```


>

💡 说明：即便不开这个参数，`.stream()` 方法也能调用成功，但底层是"等模型生成完再切成一段段返回"，无法实现真正的实时打字机效果。

## 三、基础用法

### 3.1 同步流式：`stream()`

最简单直接的方式，适合控制台脚本、演示 demo：


```text
import os
from langchain_openai import ChatOpenAI

# 从环境变量中读取 API 密钥，避免硬编码敏感信息
API_KEY = os.environ.get('API_KEY')

# 初始化模型（记得开启 streaming）
chatLLM = ChatOpenAI(
    api_key=API_KEY,
    base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
    model="qwen-plus",
    temperature=0,
    streaming=True,
)

question = "你好啊，能简单介绍一下通义千问吗？"

# 遍历流式返回的 chunk（每个 chunk 是一个 AIMessageChunk 对象）
for chunk in chatLLM.stream(question):
    # chunk.content 是本次返回的文本片段（可能是 1 个字，也可能是几个字）
    # end="" 表示不换行，flush=True 表示不进入缓冲区、立即刷到终端
    print(chunk.content, end="", flush=True)
```


**关键点解释：**


| 要点 | 说明 |
| --- | --- |
| `for chunk in ...stream(...)` | 是一个**生成器**，每拿到一小段就 yield 一次 |
| `chunk.content` | 当前这一小段的文本内容，偶尔可能为空字符串 |
| `end="", flush=True` | 关键的两件事，缺一个都会破坏打字机效果 |

### 3.2 异步流式：`astream()`

适合 Web 后端（FastAPI / Starlette）、异步爬虫、需要并发处理多个请求的场景：


```text
import asyncio
import os
from langchain_openai import ChatOpenAI

API_KEY = os.environ.get('API_KEY')

chatLLM = ChatOpenAI(
    api_key=API_KEY,
    base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
    model="qwen-plus",
    temperature=0,
    streaming=True,
)


async def stream_chat_async():
    """异步流式调用大模型，逐段打印响应"""
    question = "你好啊，能简单介绍一下通义千问吗？"

    print("\n【异步流式输出】")
    print("-" * 50)

    # 注意用 async for，且方法是 astream（而不是 stream）
    async for chunk in chatLLM.astream(question):
        print(chunk.content, end="", flush=True)

    print("\n" + "-" * 50)


# 运行异步入口
asyncio.run(stream_chat_async())
```


**同步 vs 异步怎么选？**


| 场景 | 推荐 |
| --- | --- |
| 写脚本 / 跑 demo / 命令行工具 | `stream()` |
| FastAPI / Starlette / 需要并发处理多个请求 | `astream()` |
| Jupyter Notebook | 两个都行，异步需 `await` |

## 四、在 Chain（LCEL）中使用流式输出

LCEL 组合出来的链天然支持流式，只要**链上每个组件都支持流式**，就能一路"流"到底：


```text
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

# Prompt + LLM + 输出解析器，用 | 组合成链
prompt = ChatPromptTemplate.from_messages([
    ("system", "你是一位耐心细致的技术讲师。"),
    ("user", "{question}"),
])

chain = prompt | chatLLM | StrOutputParser()

# 链也有 stream / astream 方法
for chunk in chain.stream({"question": "请解释什么是流式输出,越详细越好"}):
    # 注意：经过 StrOutputParser 后 chunk 直接是 str，不再是 AIMessageChunk
    print(chunk, end="", flush=True)
```


>

💡 经过 `StrOutputParser` 后，每个 chunk 直接就是字符串，不需要 `.content`。这也是 LCEL 的优势之一：类型在链上自动流转。

# 五、更精细的控制:Agent 场景下的流式事件

![](https://wiki.suncaper.net/download/attachments/184582277/Gemini_Generated_Image_u9tyzku9tyzku9ty.png?version=1&modificationDate=1783575184348&api=v2)

普通的 `stream()` 只能拿到"模型最终生成的文本片段"。但在 **Agent、复杂 Chain** 等场景下,我们还想知道:

-

什么时候开始调工具了?


-

调的是哪个工具?入参是什么?


-

工具返回了什么?


-

什么时候链结束了?


这些"事件"是 Day2 作业中"中间过程实时透出"(例如 `[🔍 正在为您查询订单信息...]`)的关键。

## 5.1 两种流式接口对比

LangChain / LangGraph 提供了两套流式接口,不同场景选择不同:


| 接口 | 适用场景 | 事件粒度 |
| --- | --- | --- |
| `astream_events(version="v2")` | 普通 LCEL Chain(`prompt \\| llm \\| parser`) | token 级,能拿到 `on_chat_model_stream` |
| `astream(stream_mode=[...])` | LangGraph Agent(`create_agent` 构建的) | 节点级 + message 级 |

**⚠️ 关键陷阱**:`create_agent` 内部对 LLM 使用的是 `invoke` 语义而非 `stream` 语义,所以用 `astream_events` **拿不到 `on_chat_model_stream` 事件**。这类 Agent 必须用 `astream(stream_mode=...)`。

一句话总结: **纯 Chain 用 `astream_events`,Agent 用 `astream(stream_mode)`**。

## 5.2 Agent 的内部执行流程

先搞清楚一次 Agent 调用**在图内部到底发生了什么**。以"查询北京天气"为例:

```text
┌─────────┐     ┌──────────┐          ┌──────────┐          ┌─────────┐
│  用户   │────▶│  model   │─tool_call─▶│  tools   │─tool_result─▶│  model   │───▶ 最终回复
│  提问   │     │  节点    │          │  节点    │          │  节点   │
└─────────┘     └──────────┘          └──────────┘          └─────────┘
                  step 1                step 2                step 3
                决定调工具            执行工具函数           把工具结果转成人话
```

**关键观察:**

-

图里有两类节点:`model`(调 LLM)和 `tools`(执行工具函数)


-

`model` 节点**至少被访问两次**——一次决定调什么工具,一次生成最终回复


-

图是**有状态**的,每一步都会往 state 里追加新的 message


我们想要的"实时反馈"其实就是给这个流程装几个观察点:

-

`model` 决定调工具 → 打印 `[🔍 正在查询...]`


-

`tools` 返回结果 → 打印工具返回值


-

`model` 生成最终回复 → 逐字/整段打印给用户


## 5.3 `astream` 的常用 `stream_mode`

LangGraph 的 `astream` 支持多种 `stream_mode`,常用的有:


| stream_mode | 抛出内容 | 用途 |
| --- | --- | --- |
| `"values"` | 每步后**完整的 state 快照** | 调试全局状态 |
| `"updates"` | 每个节点执行后的**状态更新差异** | 识别"哪个节点做了什么" |
| `"messages"` | LLM 产生的 message(chunk 或整段) | 拿到模型输出的文本 |
| `"custom"` | 用户在节点里自定义的流式内容 | 高级用法 |

`stream_mode` 可以传单个字符串,也可以传**列表同时开多个**。传列表时,每次迭代返回 `(mode_name, chunk)` 二元组:


```text
async for stream_mode, chunk in agent.astream(
    input_data,
    stream_mode=["messages", "updates"],
):
    if stream_mode == "messages":
        ...  # 处理模型文本
    elif stream_mode == "updates":
        ...  # 处理节点更新(工具调用/工具返回)
```


## 5.4 Agent 场景的推荐组合:`messages` + `updates`

对于"实时打印工具调用信息 + 输出最终回复"这个典型需求,推荐同时开启这两个 mode:

**用 `"messages"` 拿模型的文字输出**

模型节点每次调用 LLM 都会往这条流里推消息:

-

底层模型支持真流式时,推的是一堆 `AIMessageChunk`(每个只有几个字)


-

不支持流式时,推的是一整个完整的 `AIMessage`


所以要**同时兼容两种类型**:


```text
if stream_mode == "messages":
    msg, metadata = chunk
    if isinstance(msg, (AIMessage, AIMessageChunk)) and msg.content:
        print(msg.content, end="", flush=True)
```


**用 `"updates"` 识别工具调用和工具返回**

`updates` 抛出的是 `{node_name: state_update}` 字典。我们关心两种情况:

-

`node_name == "model"` 且返回的 `AIMessage` 里有 `tool_calls` → 模型决定调工具


-

`node_name == "tools"` 且返回的是 `ToolMessage` → 工具已经执行完


```text
elif stream_mode == "updates":
    for node_name, node_update in chunk.items():
        messages = node_update.get("messages", [])

        if node_name == "model":
            for m in messages:
                if isinstance(m, AIMessage) and m.tool_calls:
                    for tc in m.tool_calls:
                        print(f"[🔧 正在调用工具: {tc['name']}]")
                        print(f"   ↳ 入参: {tc['args']}")

        elif node_name == "tools":
            for m in messages:
                if isinstance(m, ToolMessage):
                    print(f"   ↳ 返回: {m.content}")
```


## 5.5 完整示例

下面这个示例把上面所有要点串起来:一个能查询天气的 Agent,用户能实时看到工具调用信息 + 模型的文字回复。


```text
import asyncio
import os

from langchain_openai import ChatOpenAI
from langchain_core.tools import tool
from langchain_core.messages import AIMessage, AIMessageChunk, ToolMessage
from langchain.agents import create_agent


API_KEY = os.environ.get('API_KEY')


# ============================================================
# 1. 定义工具
# ============================================================

@tool
def query_weather(city: str) -> str:
    """根据城市名查询当前天气。

    Args:
        city: 城市名称,例如 "北京"、"上海"
    """
    print(f"\n[BACKEND] 查询天气 city={city}")
    mock_data = {
        "北京": "晴,25°C,微风",
        "上海": "多云,22°C,东南风3级",
    }
    return mock_data.get(city, f"未查询到 {city} 的天气信息")


# ============================================================
# 2. 构建 Agent
# ============================================================

llm = ChatOpenAI(
    api_key=API_KEY,
    base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
    model="qwen-plus",
    temperature=0,
    streaming=True,
)

agent = create_agent(
    model=llm,
    tools=[query_weather],
    system_prompt="你是一位友好的助手。用户询问天气时,必须调用工具查询,不能编造。",
)


# ============================================================
# 3. 事件处理:messages + updates
# ============================================================

async def stream_agent():
    user_input = "北京今天天气怎么样?"
    print(f"👤 用户: {user_input}")
    print(f"🤖 助手: ", end="", flush=True)

    async for stream_mode, chunk in agent.astream(
        {"messages": [{"role": "user", "content": user_input}]},
        stream_mode=["messages", "updates"],
    ):
        # === 模型输出的文本(兼容 AIMessage 和 AIMessageChunk) ===
        if stream_mode == "messages":
            msg, _metadata = chunk
            # 同时兼容整段的 AIMessage 和流式的 AIMessageChunk
            # ToolMessage 也会走 messages 流,过滤掉(它由 updates 流负责展示)
            if isinstance(msg, (AIMessage, AIMessageChunk)) and msg.content:
                print(msg.content, end="", flush=True)

        # === 节点级更新:工具调用意图 & 工具返回 ===
        elif stream_mode == "updates":
            for node_name, node_update in chunk.items():
                messages = node_update.get("messages", [])

                if node_name == "model":
                    # 模型节点:有 tool_calls 说明模型决定调工具
                    for m in messages:
                        if isinstance(m, AIMessage) and m.tool_calls:
                            for tc in m.tool_calls:
                                print(f"\n[🔧 正在调用工具: {tc['name']}]")
                                print(f"   ↳ 入参: {tc['args']}")

                elif node_name == "tools":
                    # 工具节点:打印工具返回
                    for m in messages:
                        if isinstance(m, ToolMessage):
                            print(f"   ↳ 返回: {m.content}")
                            print(f"[✅ 工具 {m.name} 调用完成]")
                            print(f"🤖 助手: ", end="", flush=True)

    print()


asyncio.run(stream_agent())
```


**预期终端输出:**


```text
👤 用户: 北京今天天气怎么样?
🤖 助手: 我来帮你查询一下北京的天气情况。
[🔧 正在调用工具: query_weather]
   ↳ 入参: {'city': '北京'}

[BACKEND] 查询天气 city=北京
   ↳ 返回: 晴,25°C,微风
[✅ 工具 query_weather 调用完成]
🤖 助手: 北京今天天气不错哦！☀️

- **天气状况**:晴
- **气温**:25°C
- **风力**:微风

天气晴朗,温度适宜,非常适合外出活动。
```


## 5.6 常见问题

**Q1: 用 `astream_events` 观察 `create_agent`,为什么拿不到 `on_chat_model_stream`?** `create_agent` 内部对 LLM 使用的是 `invoke` 语义,不是 `stream` 语义。这是 LangGraph 的架构决定的,不是 bug。想拿到 LLM 输出必须用 `astream(stream_mode=["messages", ...])`。

**Q2: `stream_mode="messages"` 有时候是 `AIMessageChunk`,有时候是 `AIMessage`,为什么?** 取决于**底层模型服务端**是否支持真流式:

-

OpenAI 官方、DeepSeek 等 → 逐 token 推 `AIMessageChunk`


-

部分 qwen / 兼容代理在工具调用后的回复 → 一次性抛完整 `AIMessage`


所以判断类型时**两种都要包**:`isinstance(msg, (AIMessage, AIMessageChunk))`。

**Q3: `ToolMessage` 会不会也从 `stream_mode="messages"` 流里出来?** 会。工具节点执行完后,`ToolMessage` 也会走 messages 流。示例代码用 `isinstance(msg, (AIMessage, AIMessageChunk))` 已经过滤掉了,`ToolMessage` 交给 updates 流统一展示。

**Q4: 想同时看到中间 state 快照,怎么办?** 在 `stream_mode` 列表里再加一个 `"values"`,就能同时收到完整的 state。调试时特别有用。

### 小结


| 需求 | 用哪个 |
| --- | --- |
| 普通 LCEL Chain 的流式(prompt + llm + parser) | `chain.astream()` 或 `chain.astream_events(version="v2")` |
| LangGraph Agent 的流式(create_agent 构建) | `agent.astream(stream_mode=["messages", "updates"])` |
| Agent 的最终回复文字 | 监听 `stream_mode="messages"` |
| Agent 的工具调用/工具返回 | 监听 `stream_mode="updates"` |

## 六、常见问题与最佳实践

**1. 明明用了 `stream()`，还是一次性出全部内容？**

-

检查是否漏了 `streaming=True`


-

检查 `print` 是否加了 `flush=True`


-

部分终端（如 Jupyter 的某些渲染器）会自己缓冲，可以换命令行试


**2. 有些 chunk 的 `content` 是空字符串**

-

正常现象。首/尾包可能只带元数据（如 role、finish_reason），没有正文


-

建议判空：`if chunk.content: print(...)`


**3. 流式输出下如何拿到完整回复？**

-

边流边拼：`full_text = ""`，然后 `full_text += chunk.content`


-

流结束后 `full_text` 就是完整回复


**4. 在 Web API 中如何返回流式响应？**

-

FastAPI 用 `StreamingResponse`，配合 SSE（`text/event-stream`）


-

前端用 `EventSource` 或 `fetch` + `ReadableStream` 消费


**5. 异常处理**

-

流式过程中网络断了会抛异常，记得 `try / except` 包裹迭代循环


-

建议记录已经流出的字符数，以便断点续传或告知用户"生成中断"
