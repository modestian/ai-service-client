---
title: "01. FastAPI 后端架构"
confluence_page_id: 183666562
confluence_url: https://wiki.suncaper.net/pages/viewpage.action?pageId=183666562
version: 4
updated_at: 2026-07-10T02:05:57.689Z
---
# 01. FastAPI 后端架构

当 Agent 项目从"能跑"走向"能上线"，接口会越来越多：对话、工具管理、会话历史、流式输出……单文件 `main.py` 很快就会失控。

本章目标：搭一个**规范、可扩展的 FastAPI 后端骨架**，把 LangChain Agent 作为核心逻辑接入，并用 **Router 模块化** 把接口按业务拆开。

## 什么是 FastAPI

**FastAPI** 是一个基于 Python 3.8+ 的现代 Web 框架，由 Sebastián Ramírez 于 2018 年开源，目前已经是 Python 后端生态里增长最快的框架之一，Netflix、Uber、Microsoft 等公司都在生产环境使用它。

它的定位很清晰：**做 API 服务**。所以从设计之初，就把 Python 后端最痛的几个点都优化掉了。

### 核心特性


| 特性 | 说明 |
| --- | --- |
| **高性能** | 底层基于 [Starlette](https://www.starlette.io/)（ASGI 框架）+ [Uvicorn](https://www.uvicorn.org/)（ASGI 服务器），性能对标 Node.js 和 Go，是目前最快的 Python 框架之一 |
| **原生异步** | 关键字 `async / await` 一等公民，天然适配 LLM 长连接、流式输出、并发工具调用等 IO 密集场景 |
| **类型即校验** | 基于 [Pydantic](https://docs.pydantic.dev/) 用 Python 类型注解自动完成请求 / 响应校验，写代码 = 写文档 = 写校验 |
| **自动交互式文档** | 启动即免费获得 Swagger UI（`/docs`）和 ReDoc（`/redoc`），可直接在浏览器调试接口 |
| **依赖注入系统** | 内置 `Depends()`，鉴权、数据库连接、公共参数等横切逻辑可以优雅复用 |
| **标准兼容** | 完全遵循 [OpenAPI](https://www.openapis.org/) 和 [JSON Schema](https://json-schema.org/) 规范，方便前端、其他语言客户端自动生成 SDK |

### 为什么 Agent 后端特别适合用 FastAPI

在 LLM / Agent 场景，选 FastAPI 的理由比传统 Web 场景更充分：

1.

**异步是刚需**：Agent 一次请求要经历"调 LLM → 调工具 → 再调 LLM → 返回"，动辄十几秒，同步框架（如 Flask）会把 worker 全部堵死；FastAPI 的 async 天生适合这种长耗时 IO。


1.

**流式输出是标配**：`StreamingResponse` 原生支持 SSE，配合 LangChain 的 `astream()` 就是"打字机"效果，不用引额外的库。


1.

**数据校验强绑定**：Agent 的请求体经常是嵌套结构（messages 数组、tools 定义、参数字典），Pydantic 直接把校验成本降到零。


1.

**文档即调试台**：改完接口刷新 `/docs` 就能试，不用写 Postman collection，也不用打 curl。


### 和其他 Python 框架的快速对比


| 框架 | 定位 | 异步 | 数据校验 | 自动文档 | 适合场景 |
| --- | --- | --- | --- | --- | --- |
| **FastAPI** | 现代 API 框架 | ✅ 原生 | ✅ 内置 Pydantic | ✅ 内置 Swagger | API、微服务、Agent 后端 |
| **Flask** | 轻量级 Web 框架 | ⚠️ 需插件 | ❌ 需自己接 | ❌ 需插件 | 传统 Web、小型服务 |
| **Django** | 全栈 Web 框架 | ⚠️ 部分支持 | ⚠️ Form / DRF | ⚠️ 需 DRF | ORM 重、后台管理系统 |
| **Tornado** | 早期异步框架 | ✅ | ❌ | ❌ | 长连接、老项目维护 |

一句话：**做 LLM / Agent 的 HTTP 后端，FastAPI 目前是默认答案。**

## 环境安装


```text
pip install fastapi uvicorn langchain langchain-openai python-dotenv
```


-

`fastapi`：框架本体


-

`uvicorn`：ASGI 服务器（跑 FastAPI 应用的进程）


-

`langchain` / `langchain-openai`：Agent 与 LLM 客户端


-

`python-dotenv`：读取 `.env` 文件到环境变量，避免密钥硬编码进代码


## 项目结构（规范的模块化结构）


```text
agent_api/                     # 项目根目录
│
├── .env                       # 密钥与环境变量（不进 git）
├── main.py                    # 主入口（初始化 FastAPI + 注册 Router）
│
├── api/                       # 所有接口模块（路由层）
│   ├── __init__.py
│   ├── chat_router.py         # 对话相关路由
│   └── weather_router.py      # 天气工具直接调用路由
│
└── core/                      # 核心逻辑层（Agent、工具）
    ├── __init__.py
    ├── tools.py               # 工具定义
    └── agent_core.py          # Agent 构建与调用逻辑
```


**分层设计的核心思想**：`api/` 只负责收发 HTTP，`core/` 只负责业务逻辑，两层解耦。后续要接 CLI、MCP、定时任务，`core/` 里的函数都能直接复用。

## 步骤 0：准备 `.env` 文件

在项目根目录新建 `.env`，把密钥和第三方地址都放进来。**记得把 `.env` 加进 `.gitignore`**，避免把 key 推到远端。


```text
# .env
API_KEY=你的_dashscope_key
BASE_URL=https://dashscope.aliyuncs.com/compatible-mode/v1
```


## 步骤 1：定义工具（`core/tools.py`）

工具集中在一处定义，Agent 和纯工具接口都能复用。


```text
from langchain_core.tools import tool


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


def get_weather_sync(city: str) -> str:
    """不经过 Agent，直接查询天气（供纯工具接口使用）"""
    mock_data = {
        "北京": "晴,25°C,微风",
        "上海": "多云,22°C,东南风3级",
    }
    return mock_data.get(city, f"未查询到 {city} 的天气信息")
```


## 步骤 2：构建 Agent 核心逻辑（`core/agent_core.py`）

Agent 只初始化一次，进程内单例，避免每次请求重复建 LLM 客户端。

配置通过 `.env` 加载，方便在不同环境（本地 / 测试 / 生产）切换模型和地址，不用改代码。


```text
import os

from dotenv import load_dotenv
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
    api_key=api_key,           # 身份凭证
    base_url=base_url,         # 模型服务地址（走 OpenAI 兼容协议）
    model="deepseek-chat",         # 指定使用的模型名称
    temperature=0,             # 采样温度，0 更稳定，越大越发散
    streaming=True,            # 开启底层流式，为后续 SSE 章节做准备
)

# 构建 Agent
agent = create_agent(
    model=llm,
    tools=[query_weather],
    system_prompt="你是一位友好的助手。用户询问天气时,必须调用工具查询,不能编造。",
)


def agent_invoke(query: str) -> str:
    """
    同步调用 Agent，返回最终文本回复
    :param query: 用户输入
    :return: Agent 最终回复内容
    """
    result = agent.invoke({"messages": [{"role": "user", "content": query}]})
    return result["messages"][-1].content
```


## 步骤 3：编写对话路由模块（`api/chat_router.py`）


```text
from fastapi import APIRouter
from pydantic import BaseModel

from core.agent_core import agent_invoke

# 1. 初始化 Router 实例（指定前缀和标签，方便文档分类）
chat_router = APIRouter(
    prefix="/api/chat",       # 该模块所有路由的前缀
    tags=["对话模块"],         # 接口文档中的分类标签
    responses={404: {"description": "Not found"}},
)

# 2. 定义请求 / 响应模型
class ChatRequest(BaseModel):
    query: str
    session_id: str = "default"

class ChatResponse(BaseModel):
    code: int = 200
    msg: str = "success"
    data: str

# 3. 同步对话接口（GET 快速测试）
@chat_router.get("/", response_model=ChatResponse)
def chat_get(query: str):
    """GET 方式对话（用于浏览器地址栏快速测试）"""
    reply = agent_invoke(query)
    return ChatResponse(data=reply)

# 4. 同步对话接口（POST 推荐）
@chat_router.post("/post", response_model=ChatResponse)
def chat_post(request: ChatRequest):
    """POST 方式对话（推荐，带数据校验）"""
    reply = agent_invoke(request.query)
    return ChatResponse(data=reply)
```


## 步骤 4：编写天气路由模块（`api/weather_router.py`）


```text
from fastapi import APIRouter
from pydantic import BaseModel

from core.tools import get_weather_sync

# 初始化 Router
weather_router = APIRouter(
    prefix="/api/weather",
    tags=["天气工具模块"],
    responses={404: {"description": "Not found"}},
)

# 定义响应模型
class WeatherResponse(BaseModel):
    code: int = 200
    msg: str = "success"
    data: str

# 直接查询天气（不经过 Agent，供其他系统直接调用）
@weather_router.get("/query", response_model=WeatherResponse)
def weather_query(city: str):
    """
    直接查询指定城市天气（跳过 Agent，纯工具调用）
    :param city: 城市名称
    """
    result = get_weather_sync(city)
    return WeatherResponse(data=result)

# 支持的城市列表
@weather_router.get("/cities", response_model=WeatherResponse)
def supported_cities():
    """获取当前支持查询天气的城市列表"""
    cities = "北京, 上海"
    return WeatherResponse(data=cities, msg="城市列表获取成功")
```


## 步骤 5：主入口文件（`main.py`）

主入口只做三件事：**初始化应用、注册 Router、暴露健康检查**。业务代码一行都不写在这里。


```text
from fastapi import FastAPI

from api.chat_router import chat_router
from api.weather_router import weather_router

# 初始化应用
app = FastAPI(
    title="天气 Agent 接口服务",
    description="基于 FastAPI + LangChain + Qwen 的天气查询 Agent 接口",
    version="1.0.0",
)

# 核心：注册模块化路由
app.include_router(chat_router)     # 注册对话模块
app.include_router(weather_router)  # 注册天气工具模块

# 根路由（健康检查）
@app.get("/")
def root():
    return {"message": "天气 Agent 接口服务启动成功"}

# 开发使用
if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
```


## 启动与验证


```text
cd agent_api
uvicorn main:app --reload --host 0.0.0.0 --port 8000
```


打开接口文档 `[http://localhost:8000/docs](http://localhost:8000/docs)`，会看到接口按模块清晰分组：

-

**对话模块**

  -

`GET /api/chat/` 快速测试


  -

`POST /api/chat/post` 推荐用法


-

**天气工具模块**

  -

`GET /api/weather/query` 直接查天气


  -

`GET /api/weather/cities` 支持的城市


### 快速测试命令


```text
# 1. 同步对话（走 Agent）
curl -X POST http://localhost:8000/api/chat/post \
     -H "Content-Type: application/json" \
     -d '{"query": "北京今天天气怎么样?"}'

# 2. 直接调用天气工具（不走 Agent）
curl "http://localhost:8000/api/weather/query?city=北京"
```
