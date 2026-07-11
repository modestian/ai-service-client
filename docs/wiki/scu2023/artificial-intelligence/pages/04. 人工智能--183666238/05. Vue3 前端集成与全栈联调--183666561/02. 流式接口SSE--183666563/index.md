---
title: "02. 流式接口SSE"
confluence_page_id: 183666563
confluence_url: https://wiki.suncaper.net/pages/viewpage.action?pageId=183666563
version: 3
updated_at: 2026-07-09T15:11:17.313Z
---
# 02. 流式接口（SSE）

上一章的同步接口有个致命体验问题：模型要憋十几秒才能返回一整段，用户对着 loading 转圈干等。**流式（Streaming）** 就是把生成过程边生成边推给前端，做出"打字机"效果 —— 这才是 ChatGPT 那种体验的关键。

本章目标：给对话接口加上 SSE 流式输出，同时保留天气工具的 Agent 能力，让前端能实时看到"文本 + 工具调用"整个过程。

## SSE 是什么

**SSE（Server-Sent Events）** 是 HTML5 标准里定义的服务端向客户端**单向推送**的协议：

-

走的还是 HTTP，不像 WebSocket 那样要升级协议，前端一个 `fetch` 就能读


-

报文格式极其简单：每条消息以 `data: 内容\n\n` 结尾


-

天然适配 LLM 场景 —— LLM 就是单向不断吐 token，正好用 SSE 推


![](https://wiki.suncaper.net/download/attachments/183666563/Gemini_Generated_Image_7bd76t7bd76t7bd7.png?version=1&modificationDate=1783605677820&api=v2)

**为什么不用 WebSocket？** WebSocket 是双工，前后端都能主动发消息，适合聊天室、协同编辑；LLM 输出是**单向**的，SSE 更轻、更简单、还能复用现有 HTTP 中间件（跨域、认证、限流）。

### SSE 报文格式


```text
data: 你好\n\n
data: ，我是\n\n
data: AI 助手\n\n
```


-

`data:` 是固定前缀


-

每条消息以 `\n\n`（两个换行）结束，这是**协议要求**，少一个换行前端就解析不到


-

可选字段：`event: xxx`（事件类型）、`id: xxx`（消息 ID）、`retry: 3000`（重连时间）


我们后面会用 `event:` 来区分"文本片段"和"工具调用"两种消息。

## FastAPI 实现流式接口

FastAPI 通过 `StreamingResponse` + **异步生成器** 实现 SSE。核心就三步：写异步生成器 → 包成 `StreamingResponse` → 指定 `media_type="text/event-stream"`。

### 跨域配置

前端要在浏览器里访问后端，必须先解决跨域，否则 fetch 会被拦。


```text
main.py 加上 CORS 中间件：

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from api.chat_router import chat_router
from api.weather_router import weather_router

app = FastAPI(
    title="流式对话接口",
    description="基于 FastAPI + LangChain + Qwen 的流式对话服务",
    version="1.0.0",
)

# 跨域配置
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],              # 允许所有来源；生产环境改成前端域名列表
    allow_credentials=True,
    allow_methods=["*"],              # 允许所有请求方法
    allow_headers=["*"],              # 允许所有请求头
    expose_headers=["Content-Type"],  # 暴露必要的响应头
    max_age=3600,                     # 预检请求缓存，减少 OPTIONS 请求
)

# 注册路由
app.include_router(chat_router)
app.include_router(weather_router)


@app.get("/health")
def health_check():
    return {"status": "success", "msg": "服务正常运行"}
```


### 场景一：LLM 纯文本流式输出

先看最简单的场景 —— 用户提问，LLM 一个字一个字地吐。在 `api/chat_router.py` 里加流式接口：


```text
import sys

from fastapi import APIRouter
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from core.llm import chat_llm

chat_router = APIRouter(prefix="/api/chat", tags=["对话模块"])


class ChatRequest(BaseModel):
    question: str


class ChatResponse(BaseModel):
    code: int = 200
    msg: str = "success"
    data: str

class ChatStreamRequest(BaseModel):
    question: str


@chat_router.post("/post", response_model=ChatResponse)
def chat_post(request: ChatRequest):
    result = chat_llm.invoke(request.question)
    return ChatResponse(data=result.content)


async def generate_llm_stream(question: str):
    """
    异步生成器：把 LLM 的每一片输出，包成标准 SSE 格式 yield 出去
    """
    try:
        # LangChain 的 astream 会异步吐出一系列 chunk
        async for chunk in chat_llm.astream(question):
            if chunk.content:  # 过滤空内容
                # 标准 SSE 格式：data: 内容\n\n（两个换行不能少）
                yield f"data: {chunk.content}\n\n"
                # 强制刷新缓冲区，避免内容积压
                sys.stdout.flush()
        # 结束标记（前端可据此关闭连接）
        yield "event: done\ndata: [DONE]\n\n"
    except Exception as e:
        # 异常也用标准 SSE 格式返回，前端才收得到
        yield f"event: error\ndata: 对话出错：{str(e)}\n\n"


@chat_router.get("/stream")
async def chat_stream(question: str = "你好啊"):
    """
    流式对话接口（纯 LLM，无工具调用）
    :param question: 用户问题（URL 参数）
    :return: 标准 SSE 流式响应
    """
    return StreamingResponse(
        generate_llm_stream(question),
        media_type="text/event-stream",
    )

@chat_router.post("/stream/agent")
async def chat_stream_agent_post(request: ChatStreamRequest):
    return StreamingResponse(
        agent_astream(request.question),
        media_type="text/event-stream",
    )
```


### 关键点拆解

**1. 为什么用 `async def` + `async for`？**

`chat_llm.astream()` 是 LangChain 的异步接口，一次返回一个 `chunk`，每 chunk 就是模型吐出的一小段文本。`async for` 能让主线程在等待模型输出时释放出去处理别的请求，这就是 FastAPI 高并发的秘诀。

**2. 为什么用 GET 而不是 POST？**

流式接口一般用 GET，问题放 URL 参数里，前端用原生 `EventSource` 也能直连。如果问题特别长或需要复杂请求体，改成 POST 也行，前端就得用 `fetch` + 手动读 stream（第三章会讲）。

**3. `sys.stdout.flush()` 是必须的吗？**

不是所有环境都需要，但加上更保险 —— 有些反向代理（Nginx、云函数网关）会做缓冲，一次积攒一大块才转发，"打字机"就变成了"分段大放送"。生产环境还要在 Nginx 层配 `proxy_buffering off`。

**4. `media_type="text/event-stream"` 少不了**

这个响应头是 SSE 协议的标识，浏览器和 EventSource 靠它识别流式响应。写成 `application/json` 就没有流式效果了。

### 用 curl 验证


```text
curl -N "http://localhost:8000/api/chat/stream?question=用一句话介绍你自己"
```


`-N` 表示禁用 curl 自己的缓冲，能看到内容一段一段地出来：


```text
data: 上海的

data: 天气

data: 属于

data: **

data: 亚

data: 热带

data: 季

data: 风

data: 气候
```


## 场景二：Agent 流式输出（文本 + 工具调用）

真实场景往往不是纯聊天，而是**用户问天气 → Agent 决定调工具 → 工具返回结果 → LLM 综合回复**。前端应该能实时看到"正在调用工具 query_weather..."这样的过程提示，而不是干等。

这里就要用到 **SSE 的 `event:` 字段** —— 一个连接推多种事件类型，前端按类型分别处理。

### Agent 初始化


```text
import asyncio
import json
import os
from typing import AsyncGenerator

from dotenv import load_dotenv
from langchain_core.messages import AIMessage, AIMessageChunk, ToolMessage
from langchain_openai import ChatOpenAI
from langchain.agents import create_agent

from core.tools import query_weather

# 加载 .env 文件到环境变量里面
load_dotenv()

# 从环境变量里面获取 key 和 url
api_key = os.getenv("API_KEY")
base_url = os.getenv("BASE_URL")

# 初始化 LLM（进程内单例）
llm = ChatOpenAI(
    api_key=api_key,  # 身份凭证
    base_url=base_url,  # 模型服务地址（走 OpenAI 兼容协议）
    model="deepseek-chat",  # 指定使用的模型名称
    temperature=0,  # 采样温度，0 更稳定，越大越发散
    streaming=True,  # 开启底层流式，为后续 SSE 章节做准备
)

# 构建 Agent
agent = create_agent(
    model=llm,
    tools=[query_weather],
    system_prompt="你是一位友好的助手。用户询问天气时,必须调用工具查询,不能编造。",
)

def _sse(event: str, text: str) -> str:
    """统一构造 SSE 消息，JSON 编码自动处理换行和转义"""
    return f"event: {event}\ndata: {json.dumps({'text': text}, ensure_ascii=False)}\n\n"

def agent_invoke(query: str) -> str:
    """
    同步调用 Agent，返回最终文本回复
    :param query: 用户输入
    :return: Agent 最终回复内容
    """
    result = agent.invoke({"messages": [{"role": "user", "content": query}]})
    return result["messages"][-1].content


async def agent_astream(question: str):
    try:
        async for mode, chunk in agent.astream(
            {"messages": [{"role": "user", "content": question}]},
            stream_mode=["messages", "updates"],
        ):
            if mode == "messages":
                msg, _ = chunk
                if isinstance(msg, AIMessage) and msg.content:
                    # 整段来的，切片模拟打字机
                    for i in range(0, len(msg.content), 2):
                        yield _sse("message", msg.content[i:i+2])
                        await asyncio.sleep(0.02)

            elif mode == "updates":
                for node, update in chunk.items():
                    for m in update.get("messages", []):
                        if node == "model" and isinstance(m, AIMessage) and m.tool_calls:
                            for tc in m.tool_calls:
                                yield _sse("tool_call", f"调用 {tc['name']}，入参 {tc['args']}")
                        elif node == "tools" and isinstance(m, ToolMessage):
                            yield _sse("tool_result", f"{m.name} 返回 {m.content}")

        yield _sse("done", "")

    except Exception as e:
        yield _sse("error", str(e))


```


### Agent 流式接口

在 `chat_router.py` 里加一个 `/stream/agent` 接口：


```text
from core.agent_core import agent_astream


@chat_router.get("/stream/agent")
async def chat_stream_agent(question: str = "北京天气怎么样？"):
    """
    Agent 流式接口（带工具调用可视化）
    """
    return StreamingResponse(
        agent_astream(question),
        media_type="text/event-stream",
    )
```


```text


```

### 用 curl 验证 Agent 流式


```text
curl -N "http://localhost:8000/api/chat/stream/agent?question=北京今天天气怎么样"
```


预期输出：


```text
event: message
data: {"text": "好的"}

event: message
data: {"text": "，我"}

event: message
data: {"text": "来查"}

event: message
data: {"text": "询一"}

event: message
data: {"text": "下北"}

event: message
data: {"text": "京的"}

event: message
data: {"text": "天气"}

event: message
data: {"text": "情况"}

event: message
data: {"text": "。"}

event: tool_call
data: {"text": "调用 query_weather，入参 {'city': '北京'}"}

event: tool_result
data: {"text": "query_weather 返回 晴,25°C,微风"}
```


前端就能拿到这一整条"思考 → 调用 → 返回 → 综合回复"的过程，用户不再是干等黑盒。

## SSE 消息类型总结

我们这次用到了三种 SSE 消息形态：


| 消息形态 | 报文格式 | 用途 |
| --- | --- | --- |
| 默认数据 | `data: 内容\n\n` | LLM 文本片段 |
| 命名事件 | `event: tool_call\ndata: 内容\n\n` | 工具调用意图、工具返回 |
| 结束事件 | `event: done\ndata: [DONE]\n\n` | 通知前端流已结束 |

前端解析时：

-

没有 `event:` 的按默认数据处理，直接追加到答案区


-

有 `event: xxx` 的按事件类型走对应逻辑（第三章前端会展开）


## 常见坑点

**1. 忘了两个换行 `\n\n`**

只写一个 `\n` 前端解析器会一直等第二个换行，看起来像"不推数据"。

**2. 反向代理缓冲**

线上部署 Nginx 时必须加：

```text
location /api/chat/stream {
    proxy_pass http://backend;
    proxy_buffering off;      # 关键：关闭响应缓冲
    proxy_cache off;
    proxy_http_version 1.1;
    proxy_set_header Connection '';
}
```

不然一切"打字机"效果都会变成"整段吐出"。

**3. `event: xxx` 和 `data: xxx` 必须都在同一条消息里，用单换行分隔**

正确：

```text
event: tool_call\n
data: xxx\n
\n
```

错误（多空行会被识别成两条消息）：

```text
event: tool_call\n
\n
data: xxx\n
\n
```

**4. 异常也要用 SSE 格式返回**

如果 Agent 中途报错，直接 `raise` 前端拿不到任何东西，一定要 yield 一条 `event: error\ndata: ...\n\n`。

## 核心知识点小结


| 概念 | 作用 |
| --- | --- |
| `StreamingResponse` | FastAPI 流式响应类，包住异步生成器 |
| `media_type="text/event-stream"` | 标识 SSE 协议 |
| `async def` + `async for` | 异步生成器，边生成边推送 |
| `chat_llm.astream()` | LangChain 的异步流式接口 |
| `agent.astream(stream_mode=["messages","updates"])` | Agent 同时推文本流 + 节点更新 |
| SSE 格式：`data:` / `event:` | 区分不同类型的推送消息 |
| `CORSMiddleware` | 解决前端跨域访问 |
| Nginx `proxy_buffering off` | 关闭反向代理缓冲，避免"分段大放送" |
