---
title: "08. 工具&智能体-Tools & Agents"
confluence_page_id: 184582227
confluence_url: https://wiki.suncaper.net/pages/viewpage.action?pageId=184582227
version: 1
updated_at: 2026-07-07T16:26:53.462Z
---
# Tools 与智能体（Agent）

## 一、Tool 是什么

Tools 是扩展大语言模型（LLM）能力的接口，让模型能够与外部系统、API 或自定义函数交互，从而完成仅靠文本生成无法实现的任务（如搜索、计算、数据库查询等）。

它的核心价值：

-

**突破纯文本生成的限制**——LLM 通过调用工具真正"做事"，而不只是"说话"；


-

**支持智能决策**——在 Agent 工作流中，LLM 根据用户输入动态选择合适的 Tool；


-

**模块化**——每个 Tool 专注一个功能，便于复用和组合（搜索 + 计算 + 天气查询）。


LangChain 生态内置了大量第三方工具，可访问 [https://docs.langchain.com/oss/python/integrations/tools](https://docs.langchain.com/oss/python/integrations/tools) 查看完整列表。

## 二、Tool 的四要素

一个 Tool 本质上是"带有元数据的可调用对象"，包含四个要素：

-

**name**：工具的唯一名称，模型据此识别；


-

**description**：功能描述，模型判断"是否调用/调用哪个"的关键依据；


-

**args schema**：输入参数的 JSON Schema，用于参数校验和向模型描述参数含义；


-

**callable**：真正执行的函数。


Agent 的执行流程：

1.

将所有工具的 name、description、schema 作为上下文提供给 LLM；


1.

LLM 根据用户输入推断需要调用哪些工具，并生成结构化的调用参数；


1.

运行时（`create_agent` 或用户代码）根据返回的调用信息触发工具，把结果喂回模型；


1.

重复直到得到最终答案。


>

💡 **Tool 是 LCEL 的一等公民**：所有 `@tool` 定义的工具都实现了 LangChain 的 `Runnable` 协议——`.invoke()`、`.ainvoke()`、`.batch()`、`.stream()` 全都可用。这意味着 Tool 既可以被 Agent 自主调用，也可以用 `|` 组合到 LCEL Chain 里（后面会看到示例）。

## 三、自定义工具：`@tool` 装饰器

`@tool` 是定义自定义工具最简单的方式。装饰器默认用函数名作为 name、用 docstring 作为 description，因此**函数必须写 docstring**。

### 基础用法


```text
from langchain.tools import tool

@tool
def add_number(a: int, b: int) -> int:
    """两个整数相加"""
    return a + b

print(f"name = {add_number.name}")                  # add_number
print(f"description = {add_number.description}")    # 两个整数相加
print(f"args = {add_number.args}")                  # {'a': {...}, 'b': {...}}
print(f"return_direct = {add_number.return_direct}")# False

res = add_number.invoke({"a": 10, "b": 20})         # 30
```


关于 `return_direct`：默认 `False`，工具执行结果会返回给 Agent，由 Agent 决定下一步（继续调用其他工具、生成回复等）；设为 `True` 时中断循环，把结果直接作为最终答案返回给用户。适合"结果本身就是最终答案"的场景，比如查询订单号后直接返回给用户。

### 通过参数覆盖默认值


```text
@tool(name_or_callable="add_two_number",
      description="two number add",
      return_direct=True)
def add_number(a: int, b: int) -> int:
    """两个整数相加"""
    return a + b
```


### 复杂参数：Pydantic `args_schema`

当工具需要多参数、可选参数、枚举值、参数校验时，推荐用 Pydantic 模型描述输入模式，通过 `args_schema` 传给 `@tool`。这是**生产环境的推荐方式**。

Pydantic 的价值：

-

**参数校验**：自动校验类型和枚举值（比如 `units` 只能是 `celsius`/`fahrenheit`），避免无效参数进入业务逻辑；


-

**清晰的参数描述**：`Field(description=...)` 让模型能准确理解每个参数的含义；


-

**默认值**：简化调用；


-

**复杂结构**：支持嵌套模型、列表、字典。


```text
from langchain_core.tools import tool
from pydantic import BaseModel, Field

class AddNumberInput(BaseModel):
    x: int = Field(description="第一个加数")
    y: int = Field(description="第二个加数")

@tool(name_or_callable="add_two_numbers",
      description="计算两个整数的和",
      args_schema=AddNumberInput)
def add_number(x: int, y: int) -> int:
    """计算两个整数的和"""
    return x + y

res = add_number.invoke({"x": 10, "y": 20})   # 30
```


## 四、工具调用：`bind_tools` 与 `tool_calls`

>

⚠️ **接口变更提示**：早期版本使用 `convert_to_openai_function` + `bind(functions=...)` + `response.additional_kwargs["function_call"]` 的方式。这是 OpenAI 早期 function calling 的遗留接口，2026 年已被 LangChain 标准化的 `bind_tools()` + `tool_calls` 取代。主流模型（Claude、GPT、Gemini、Qwen 等）都原生支持 tool calling，**新代码请直接用 `bind_tools`**。

`bind_tools` 把工具绑定到模型，让模型具备"决定何时/如何调用工具"的能力。模型响应会在标准化的 `tool_calls` 字段里返回调用意图，不再需要从 `additional_kwargs` 里挖 JSON 字符串。

![](https://wiki.suncaper.net/download/attachments/184582227/Gemini_Generated_Image_i9azb3i9azb3i9az.png?version=1&modificationDate=1783441613496&api=v2)


```text
import os
from langchain.tools import tool
from langchain_openai import ChatOpenAI

import os

from dotenv import load_dotenv
from langchain_core.globals import set_debug
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, Field

load_dotenv()
# 开启 debug 日志，自动打印每次发给 AI 的完整消息
# set_debug(True)

# 1. 定义工具
@tool
def add_number(a: int, b: int) -> int:
    """用于计算两个整数的和"""
    print(f"[tool] 输入 a={a}, b={b}")
    return a + b

# 2. 定义模型
chatLLM = ChatOpenAI(
    api_key=os.getenv("API_KEY"),
    base_url=os.getenv("BASE_URL"),
    model="deepseek-chat",
    temperature=0.9
)

# 3. 绑定工具
llm_with_tools = chatLLM.bind_tools([add_number])

# 4. 调用模型
response = llm_with_tools.invoke("5+6 等于多少")

print("模型响应：", response)
print("tool_calls：", response.tool_calls)

# 5. 执行工具调用
tool_map = {"add_number": add_number}
for call in response.tool_calls:
    tool = tool_map.get(call["name"])
    if tool is None:
        continue
    result = tool.invoke(call["args"])   # args 已是 dict，不需要 json.loads
    print(f"[{call['name']}] 返回：{result}")
```


对比旧写法，新接口的好处：

-

**跨模型统一**：`tool_calls` 是 LangChain 标准化字段，切换模型提供商时不用改代码；


-

**免手工解析**：`call["args"]` 直接是 dict，不再需要 `json.loads`；


-

**多工具/并发**：模型可能一次返回多个 tool_call，`tool_calls` 是列表，天然支持。


### 什么时候用 `bind_tools`，什么时候用 `with_structured_output`

-

需要模型"自主决定是否/如何调用工具"——用 `bind_tools`；


-

需要模型"必须返回一个符合特定 schema 的结构化对象"（信息抽取、JSON 输出）——用 `with_structured_output`。后者底层也是基于 tool calling 实现的。


## 五、智能体（Agent）

Agent 把 LLM 与工具组合成"能推理、能选工具、能迭代求解"的系统。上一节 LCEL 只做了一轮，Agent 会自动完成整个循环。

LangChain 1.0 提供 `create_agent` 作为高级入口，底层运行在 LangGraph 上——基础用法不需要懂 LangGraph。

>

📌 **接口变迁提示**：0.2/0.3 时代常见的 `create_tool_calling_agent + AgentExecutor` 写法在 1.0 之后**已经不是推荐入口**。新项目请直接用 `create_agent`——它内建 middleware、streaming、persistence、human-in-the-loop 等生产能力，这些用 `AgentExecutor` 都做不到或做起来很痛苦。

### 静态模型

模型在创建时确定，运行期间不变，是最常见的用法：


```text
from langchain.agents import create_agent
from langchain_core.messages import HumanMessage
from langchain_openai import ChatOpenAI
from langchain.tools import tool
import os

llm = ChatOpenAI(
    api_key=os.environ.get("API_KEY"),
    base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
    model="qwen-plus",
    temperature=0,
)

@tool
def add_number(a: int, b: int) -> int:
    """计算两个整数的和"""
    return a + b

agent = create_agent(llm, tools=[add_number])
res = agent.invoke({"messages": [HumanMessage("计算 5 和 6 的和")]})
print(res)
```


### 多工具复杂任务

Agent 的价值在于**多步骤任务的自主规划**。下面的例子把日期、机票、股票几个工具组合起来，让 Agent 自主拆解任务：


```text
from datetime import datetime
from langchain.agents import create_agent
from langchain.tools import tool
from langchain_openai import ChatOpenAI
import os

@tool
def get_current_date() -> str:
    """获取当前系统日期（格式：YYYY-MM-DD），可用于推导未来日期"""
    return datetime.now().strftime("%Y-%m-%d")

@tool
def search_flights(from_city: str, to_city: str, date: str) -> str:
    """根据出发城市、目的城市和日期搜索可用航班。
    参数：from_city 出发城市；to_city 目的城市；date 出行日期（YYYY-MM-DD）"""
    return f"{from_city} -> {to_city}，日期 {date}，航班 CA1234，¥1200，08:30 起飞"

@tool
def book_flight(flight_id: str, passenger_name: str) -> str:
    """预订指定航班。参数：flight_id 航班号；passenger_name 乘客姓名"""
    return f"预订成功！乘客 {passenger_name} 已预订 {flight_id}"

@tool
def get_stock_price(symbol: str) -> str:
    """获取指定股票的当前价格。参数：symbol 股票代码（如 AAPL）"""
    prices = {"AAPL": "$175.43", "MSFT": "$378.85", "GOOGL": "$142.56"}
    return f"{symbol} 当前价格：{prices.get(symbol.upper(), '未找到')}"

llm = ChatOpenAI(
    api_key=os.environ.get("API_KEY"),
    base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
    model="qwen-plus",
    temperature=0,
)

agent = create_agent(
    llm,
    tools=[get_current_date, search_flights, book_flight, get_stock_price],
)

user_query = """请帮我处理以下几个任务：
1. 查询苹果公司（AAPL）的最新股票价格；
2. 根据明天的日期，帮我搜索从广州到北京的航班；
3. 如果找到合适的航班，请帮我预订一张机票。"""

res = agent.invoke({
    "messages": [
        {"role": "user", "content": user_query},
        {"role": "user", "content": "乘客信息：muller"},
    ]
})
print(res)
```


### 动态模型选择（Middleware 预告）

对于长对话、不同复杂度场景，可能需要在运行时切换模型。这是通过 **middleware** 实现的：


```text
from langchain.agents import create_agent
from langchain.agents.middleware import wrap_model_call, ModelRequest, ModelResponse
from langchain_openai import ChatOpenAI

basic_model = ChatOpenAI(model="gpt-4o-mini")
advanced_model = ChatOpenAI(model="gpt-4o")

@wrap_model_call
def dynamic_model_selection(request: ModelRequest, handler) -> ModelResponse:
    """根据对话长度选择模型"""
    if len(request.state["messages"]) > 10:
        request.model = advanced_model
    else:
        request.model = basic_model
    return handler(request)

agent = create_agent(
    model=basic_model,
    tools=tools,
    middleware=[dynamic_model_selection],
)
```


Middleware 是 LangChain 1.0 引入的运行时切面，可以在模型调用、工具调用、状态更新等环节插入逻辑，用来做**动态模型选择、护栏、日志、人机确认、上下文压缩**等。详细用法（钩子类型、内置 middleware、自定义模式）见《LangChain Middleware 专题》。

## 六、ReAct：Agent 的推理范式

ReAct（**Rea**soning and **Act**ing）是 Agent 背后的核心思想：让模型通过"**推理（Reason）+ 行动（Act）**"迭代解决复杂任务，而不是一步到位生成答案，这和人类"思考→行动→验证"的解题逻辑一致。

-

**推理（Reason）**：分析问题，明确"要做什么、为什么这么做、下一步做什么"；


-

**行动（Act）**：调用工具或执行操作，获取关键信息；


-

**闭环**：用行动结果验证推理，未解决则继续，直到得到答案。


对比传统"直接生成答案"，ReAct 的优势：


| 维度 | 直接生成 | ReAct |
| --- | --- | --- |
| 事实性 | 依赖模型内置知识，易幻觉 | 通过工具获取实时/精准数据，减少幻觉 |
| 可控性 | 无步骤，不可控 | 分步推理 + 行动，可追溯、可调试 |
| 任务复杂度 | 单一问题 | 多步复杂任务（查天气→算温差→写报告） |

### 示例：计算 (5+6)×2

1.

推理：需要先算 5+6，调加法工具；


1.

行动：`add_number(a=5, b=6)` → 11；


1.

推理：加法结果 11，下一步用乘法工具算 11×2；


1.

行动：`multiply_number(a=11, b=2)` → 22；


1.

推理：结果已完整，无需再行动；


1.

输出：最终答案 22。


### 关键要素

-

**Thought**：模型的推理过程；


-

**Action**：具体调用（工具名 + 参数）；


-

**Observation**：工具返回的结果；


-

**Answer**：最终整合的结果。


### 教学演示：手写 ReAct 执行器

>

⚠️ **重要说明**：下面这段代码是**为了让你看清 ReAct 循环的内部机制**——用 prompt 引导模型输出 `Action：xxx` 字符串，Python 侧解析字符串再执行工具。

**2026 年的生产环境不需要这么写**。主流模型都原生支持 tool calling，`create_agent` 内部已经帮你实现了同样的 ReAct 循环，且更健壮（不会因模型少输出一个冒号就崩溃）。这里的手写解析仅作教学用途。

**ReAct 提示词的标准结构**：

-

角色定义——明确身份和约束；


-

流程规则——定义每一步的输出格式；


-

示例演示——1~2 个完整示例（ReAct 高度依赖示例，1 个好示例 > 100 条规则）；


-

用户问题。


**提示词设计要点**：

-

**格式强制**：用编号/符号约束输出，避免模型跳步；


-

**工具清单**：明确工具名、参数类型，减少调用错误；


-

**示例驱动**：示例要覆盖核心流程；


-

**闭环约束**：明确"何时停止"，避免无限循环。


```text
from langchain.tools import tool
from langchain_openai import ChatOpenAI
import os

llm = ChatOpenAI(
    api_key=os.environ.get("API_KEY"),
    base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
    model="qwen-plus",
    temperature=0,
)

@tool("add_number", description="计算两个整数的和")
def add_number(a: int, b: int) -> int:
    return a + b

@tool("multiply_number", description="计算两个整数的积")
def multiply_number(a: int, b: int) -> int:
    return a * b

react_prompt = """
你是一个严格遵循 ReAct 框架的工具调用助手，通过调用工具解决数学计算问题。

# 执行规则
1. Thought：先分析问题，说明"是否需要调用工具、调用哪个、参数是什么"；
2. Action：仅能调用以下工具：
   - add_number(a=int, b=int)：计算两数之和；
   - multiply_number(a=int, b=int)：计算两数之积；
3. Observation：记录工具返回结果；
4. 重复 Thought→Action→Observation，直到无需再调用，输出 Answer。

# 示例
问题：3+4 等于多少
Thought：需要计算 3 和 4 的和，调用 add_number，参数 a=3、b=4
Action：add_number(a=3,b=4)
Observation：7
Answer：3+4 的结果是 7

# 现在开始
问题：{question}
"""

def react_executor(question: str, max_iterations: int = 10):
    tools = {"add_number": add_number, "multiply_number": multiply_number}
    current_prompt = react_prompt.format(question=question)

    for _ in range(max_iterations):
        response = llm.invoke(current_prompt)
        content = response.content
        print(f"模型输出：\n{content}\n")

        if "Action：" in content:
            action_str = content.split("Action：")[1].split("\n")[0].strip()
            tool_name = action_str.split("(")[0]
            args_str = action_str.split("(")[1].replace(")", "")
            args = {k.strip(): int(v.strip())
                    for k, v in (arg.split("=") for arg in args_str.split(","))}

            if tool_name in tools:
                observation = tools[tool_name].invoke(args)
                current_prompt += f"\nObservation：{observation}"
            else:
                current_prompt += "\nObservation：工具不存在"
        elif "Answer：" in content:
            answer = content.split("Answer：")[1].strip()
            print(f"最终答案：{answer}")
            return answer

    print("超出最大迭代次数")
    return None

react_executor("5+6 的和乘以 2 等于多少")
```


### 生产上应该怎么写

同样的任务用 `create_agent` 只需要几行——模型自己用原生 tool calling 输出结构化的调用意图，Agent 自动完成循环，无需字符串解析：


```text
from langchain.agents import create_agent
from langchain_core.messages import HumanMessage

agent = create_agent(llm, tools=[add_number, multiply_number])
res = agent.invoke({"messages": [HumanMessage("5+6 的和乘以 2 等于多少")]})
print(res)
```


## 七、LangChain 抽象体系：LCEL / create_agent / LangGraph 怎么选

学到这里，你已经接触到 LangChain 里三个不同层次的编排抽象。它们不是"新旧替代"的关系，而是**面向不同复杂度的分层**：


| 抽象 | 适用场景 | 特点 |
| --- | --- | --- |
| **LCEL**（`prompt \\| llm \\| parser`） | 线性、无状态的 Chain：简单问答、RAG、结构化输出、摘要 | 用 `\\|` 管道符组合 Runnable，写法优雅，天然支持 stream/batch |
| **`create_agent`** | 循环、有状态的 Agent：工具调用循环、多步任务规划 | 高级入口，内建 ReAct 循环、middleware、streaming、persistence |
| **LangGraph** | 复杂状态机：多 Agent 协作、条件分支、durable execution、人机协作 | 低级 API，手写节点和边，完全自定义 |

**选型建议**：

-

**需求是"确定性的步骤流水线"**（RAG、抽取、翻译）→ **LCEL**；


-

**需求是"让模型自己决定用哪个工具、调几次"** → **`create_agent`**；


-

**需求是"多 Agent 协作、复杂状态机、需要断点续跑"** → **LangGraph**。


这三者是**互通的**——`create_agent` 编译出来就是一个 LangGraph 图，也是一个 LCEL Runnable（有 `.invoke()`、`.stream()`）；Tool 也是 Runnable，可以嵌到 LCEL Chain 里；LangGraph 的节点里也可以塞 LCEL Chain。所以不要把它们对立起来，而是**根据"这一层要不要循环、要不要状态"选合适的抽象**。
