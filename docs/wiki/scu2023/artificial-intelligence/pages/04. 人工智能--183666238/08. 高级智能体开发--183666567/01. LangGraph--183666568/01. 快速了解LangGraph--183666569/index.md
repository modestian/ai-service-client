---
title: "01. 快速了解LangGraph"
confluence_page_id: 183666569
confluence_url: https://wiki.suncaper.net/pages/viewpage.action?pageId=183666569
version: 1
updated_at: 2026-07-05T14:33:26.673Z
---
LangGraph是⼀个功能⾮常强⼤的⼤语⾔模型本地应⽤构建框架。不只是包含了各种基于⼤语⾔模型构建本地应⽤的⼯具，更重要的是，他积累了⾮常多使⽤⼤语⾔模型构建本地应⽤的经验，并且将这些经验总结成了⾮常多的案

例，让⼤家可以直接使⽤。但是，LangGraph并不是⼀个独⽴的框架，他是LangChain框架的⼀个⽣态组件。所以，如果脱离LangChain来介绍LangGraph，那纯粹是耍流氓。

**⼀、****LangGraph****到底是⼲什么的？**

LangGraph
??️LangGraph ⚡ 以图的方式构建语言代理 ⚡

官方文档地址：[https://langchain-ai.github.io/langgraph/](https://langchain-ai.github.io/langgraph/)

LangGraph 是一个用于构建具有 LLMs 的有状态、多角色应用程序的库，用于创建代理和多代理工作流。与其他 LLM 框架相比，它提供了以下核心优势：循环、可控性和持久性。

LangGraph 允许您定义涉及循环的流程，这对于大多数代理架构至关重要。作为一种非常底层的框架，它提供了对应用程序的流程和状态的精细控制，这对创建可靠的代理至关重要。此外，LangGraph 包含内置的持久性，可以实现高级的“人机交互”和内存功能。

在LangChain中，除了LangChain外，还有LangGraph、LangSmith等⼀系列的⽣态组件。

![](https://wiki.suncaper.net/download/attachments/183666569/image-2026-2-28_17-6-48.png?version=1&modificationDate=1783262006689&api=v2)

其中，LangChain是整个⽣态的基础。LangSmith主要是针对LangChain的应⽤进⾏测试、监控和分析的平台。

LangGraph则是基于LangChain的应⽤程序开发框架，它可以帮助开发者更⽅便地构建和管理复杂的应⽤程序。

LangGraph的官⽹地址：[https://langchain-ai.github.io/langgraph/](https://langchain-ai.github.io/langgraph/) 。 从⻚⾯左侧的菜单可以看到，使⽤LangGraph构建应⽤的标准流程是这样：

- Prebuilt agents：第⼀步，构建Agent智能体。这是LangGraph应⽤的基础
- LangGraph framework：第⼆步，构建LangGraph应⽤。主要是以Graph图的⽅式将多个Agent智能体整合成⼀个整体。这也是LangGraph最核⼼的部分
- LangGraph Platform：第三步，通过LangGraph Platform平台部署应⽤。这是⼀个商业化的平台，可以以标准化的形式部署LangGraph应⽤，并提供测试、监控、分析等功能。

**⼆、快速体验****LangChain****与****LangGraph**

LangGraph和LangChain都是⽤于构建和管理⼤型语⾔模型应⽤的⼯具，它们都提供了⼀种简单易⽤的⽅式来构建和管理复杂的应⽤程序。只不过，LangChain更关注于应⽤程序的整体流程，⽽LangGraph更关注于如何处理特定

的任务。

要使⽤LangGraph，⾸先需要安装LangGraph的依赖库

pip install langgraph

使⽤LangChain访问⼤模型最基础的⽅式是使⽤init_chat_model创建⼀个ChatModel，⼤模型对象。通过这个⼤模型对象完成与⼤模型的交互

案例


```text
from typing import TypedDict

from langgraph.constants import START
from langgraph.graph import StateGraph, END
from langchain_openai import ChatOpenAI
import os

# 定义状态结构
class State(TypedDict):
    user_input: str
    ai_response: str

# 节点1：处理用户输入
def process_input(state: State) -> State:
    return {"user_input": state["user_input"]}

# 节点2：调用通义千问生成回答
def generate_response(state: State) -> State:
    # 初始化通义千问模型
    chatLLM = ChatOpenAI(
        api_key=os.environ.get('API_KEY'),
        base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
        model="qwen-plus",
        temperature=0.0
    )
    # 调用模型生成回答
    response = chatLLM.invoke(state["user_input"])
    return {"ai_response": response.content}

# 构建工作流
graph = StateGraph(State)
graph.add_node("process_input", process_input)
graph.add_node("generate_response", generate_response)
graph.add_edge(START,"process_input")
graph.add_edge("process_input", "generate_response")
graph.add_edge("generate_response", END)

# 编译并运行
app = graph.compile()
result = app.invoke({"user_input": "如何使用LangGraph？"})
print("AI回答：", result["ai_response"])


```
