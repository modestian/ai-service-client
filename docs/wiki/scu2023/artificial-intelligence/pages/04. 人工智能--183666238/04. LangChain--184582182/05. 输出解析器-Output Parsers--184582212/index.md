---
title: "05. 输出解析器-Output Parsers"
confluence_page_id: 184582212
confluence_url: https://wiki.suncaper.net/pages/viewpage.action?pageId=184582212
version: 2
updated_at: 2026-07-08T05:26:04.926Z
---
💡 **核心概念**：大模型（LLM）默认的输出形式是自由文本（字符串）。但在实际工程开发中，我们通常需要标准化的结构数据（如 JSON、Python 对象、列表等）以便程序进行后续处理。

LangChain 提供了两套主要方案来实现这一目标：**模型原生的结构化输出（Structured Output）** 与 **输出解析器（Output Parsers）**。

## 1. 两种方案的选择


|  | 结构化输出 `with_structured_output()` | 输出解析器 Output Parsers |
| --- | --- | --- |
| 原理 | 模型原生支持，在生成阶段就遵循 schema | 模型先生成文本，解析器再做后处理转换 |
| 可靠性 | 高（模型"理解"结构） | 较低（依赖 prompt 引导，可能格式错误） |
| 适用模型 | GPT-4o、Claude、Gemini、DeepSeek 等主流模型 | 所有模型（尤其是不支持结构化输出的老模型） |
| 推荐程度 | ⭐ **首选** | 备选 / 轻量场景 |

>

📌 **结论**：如果你使用的模型支持结构化输出（2024 年之后的主流模型基本都支持），优先用 `with_structured_output()`。Output Parsers 作为补充手段了解即可。

![](https://wiki.suncaper.net/download/attachments/184582212/Gemini_Generated_Image_avgv4tavgv4tavgv.png?version=1&modificationDate=1783441613012&api=v2)

## 2. 原生结构化输出 `with_structured_output()`

这是目前 LangChain 推荐的**首选方案**。它利用现代大模型原生的能力（如 Tool Calling / JSON Mode），在生成阶段就强制模型按照指定的结构输出数据，可靠性极高。

### 2.1 基本用法

我们可以使用 Pydantic 来定义期望的数据结构，LangChain 会自动将其转换为模型能够理解的格式说明。


```text
import os
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, Field

load_dotenv()

chatLLM = ChatOpenAI(
    api_key=os.getenv("API_KEY"),
    base_url=os.getenv("BASE_URL"),
    model="deepseek-chat",
    temperature=0
)

# 1. 用 Pydantic 定义你期望的输出结构
class StoryInfo(BaseModel):
    """一个故事的基本信息"""
    title: str = Field(description="故事标题")
    author: str = Field(description="作者名字。若无具体作者请填'佚名'")
    summary: str = Field(description="故事摘要，100字以内")

# 2. 包装模型，获取具备结构化输出能力的 LLM 对象
structured_llm = chatLLM.with_structured_output(StoryInfo, method="function_calling")

# 3. 直接调用，返回的结果将是实例化的 StoryInfo 对象
result = structured_llm.invoke("给我分享一个中国民间故事")

print(type(result))    # <class 'StoryInfo'>
print(result.title)    # 直接用属性访问
print(result.author)
```


>

⚠️ **特殊说明：第三方大模型的 API 兼容性**

默认情况下，`with_structured_output()` 会尝试使用 OpenAI 最新的 Strict JSON Schema 格式。如果你使用的是国内模型（如 DeepSeek、通义千问等）或某些第三方 API，可能会遇到 `400 格式不支持` 的报错。 **解决方案**：在调用时显式指定 **`method="function_calling"`**（如上述代码所示），这是目前各大模型兼容性最好、最稳定的结构化输出底层协议。

### 2.2 什么是 Pydantic？

💡 **什么是 Pydantic？（一句话核心定义）**

**Pydantic 是 Python 中目前最流行、最强大的“数据验证与解析库”。**在传统的 Python 开发中，它用来确保数据格式的正确性；而在当前的 **AI 和大模型开发中，它被视为“将大语言模型的自然语言转换为结构化代码数据的神兵利器”。**

### 🛂 通俗的比喻：它是代码世界的“冷酷安检员”

假设你的程序是一个高级 VIP 俱乐部：

-

**没有 Pydantic 时**：任何人（数据）随便进，系统很容易因为进来了格式不对的数据（比如年龄是个字符串 "二十岁" 而不是数字 20）而突然崩溃报错。


-

**有了 Pydantic 后**：它站在门口，拿着你制定的“安检规则”（模型定义）。只要进来的数据不符合规则，它要么**自动帮你转换**（把字符串 "20" 变成数字 20），要么**直接拦截并抛出精准的报错**（明确告诉你哪里填错了）。


### ⚙️ 为什么在 AI / LangChain 开发中绝对离不开它？

大模型有一个致命的弱点：**它本质上是一个“打字机”，输出的永远是一段纯文本（String）。**但我们在实际写代码时，往往需要把 AI 的结果存入数据库、渲染到前端，这就要求必须是**结构化的对象或 JSON**。

Pydantic 就是横跨在“AI 纯文本”和“Python 严谨代码”之间最完美的桥梁。

**在 AI 开发中，Pydantic 承担了两个核心任务：**

1.

**生成提示词说明书（让 AI 知道怎么回答）**：结合 LangChain，你可以直接把 Pydantic 模型传给它，它会自动生成一段提示词，告诉大模型：“请严格按照这个 JSON 格式给我输出，包含哪些字段，什么类型”。


1.

**拦截并验证 AI 的输出（拿到安全可用的对象）**：当 AI 吐出结果后，Pydantic 会校验它有没有漏掉字段？有没有把数字写成拼音？如果全对，就直接转换成 Python 对象供你调用。


```text


```

在接下来的“输出解析器（Output Parsers）”章节中，**Pydantic 是绝对的C位**。如果你想要构建真正稳定、能在生产环境跑的 AI 应用（而不是仅仅做个聊天机器人的玩具），**利用 Pydantic 约束和解析大模型的输出，是目前的行业唯一标准。**

## 3. 输出解析器 Output Parsers

输出解析器是 LangChain 的另一套方案。它的原理是：通过在提示词（Prompt）中注入格式要求，引导模型输出特定格式的文本，然后再由 Python 程序在本地对这串文本进行反序列化解析。

在以下场景中，输出解析器是必不可少的工具：

1.

只需要对文本做极其简单的处理（如提取纯字符串）。


1.

**使用的模型不支持 Tool Calling/Function Calling 功能。**


### 3.1 字符串解析器 `StrOutputParser`

在不需要复杂结构，只需获取模型回答的纯文本时，`StrOutputParser` 是最常用的解析器。它等价于手动提取 `AIMessage.content`。


```text
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

prompt = ChatPromptTemplate.from_messages([
    ("system", "你是一个翻译助手。"),
    ("human", "将以下内容翻译成英文：{text}")
])

# StrOutputParser 通常放置在链的末端
chain = prompt | chatLLM | StrOutputParser()

result = chain.invoke({"text": "你好世界"})
print(type(result)) # <class 'str'>
print(result)       # "Hello World"
```


### 2.2 Pydantic 解析器 `PydanticOutputParser`

当模型原生不支持结构化输出时，我们可以使用 `PydanticOutputParser` 通过提示词工程来实现类似的效果。

>

⚠️ **特殊说明：推理/思考模型的限制**

目前带有“深度思考”或“推理”模式的模型（如 OpenAI o1, DeepSeek-Reasoner 等），其底层 API **强行禁用了 Function Calling（工具调用）**。如果对这类模型使用前文的 `with_structured_output`，会报类似 `Thinking mode does not support this tool_choice` 的错误。 对于此类模型，**必须使用 `PydanticOutputParser`** 来获取结构化数据。


```text
import os
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, Field

load_dotenv()

chatLLM = ChatOpenAI(
    api_key=os.getenv("API_KEY"),
    base_url=os.getenv("BASE_URL"),
    model="deepseek-reasoner",
    temperature=0
)

# 1. 用 Pydantic 定义你期望的输出结构
class StoryInfo(BaseModel):
    """一个故事的基本信息"""
    title: str = Field(description="故事标题")
    author: str = Field(description="作者")
    summary: str = Field(description="故事摘要，100字以内")

from langchain_core.output_parsers import PydanticOutputParser
from langchain_core.prompts import ChatPromptTemplate

# 1. 实例化解析器
parser = PydanticOutputParser(pydantic_object=StoryInfo)

# 2. 构建 Prompt，并将格式说明注入到提示词中
prompt = ChatPromptTemplate.from_messages([
    ("system",
     "你是一个文学专家。\n\n"
     "【格式要求】\n{format_instructions}\n\n"
     "⚠️注意：请严格输出纯 JSON 对象，不要包含 ```json 等 Markdown 标记，也不要包含任何多余的解释。"
    ),
    ("human", "{query}")
]).partial(format_instructions=parser.get_format_instructions())
# parser.get_format_instructions() 会自动生成对应的 JSON 格式要求文本

# 3. 链式调用：Prompt -> 模型 -> 解析器
chain = prompt | chatLLM | parser

result = chain.invoke({"query": "给我分享一个中国民间故事"})
print(result.summary)
```


>

💡 **提示词技巧：防止解析失败** 大模型（尤其是使用 parser 引导时）经常会习惯性地在 JSON 前后加上 Markdown 标记（如 ````json`) 或是废话说明。这会导致后端的 JSON 解析器抛出 `JSONDecodeError` 或 `Validation Error`。 建议在系统提示词中**明确强调不输出 Markdown 标记和废话**，以显著提高解析的成功率。

### 2.3 其他常用解析器


| 解析器 | 用途 | 示例输出 |
| --- | --- | --- |
| `CommaSeparatedListOutputParser` | 解析逗号分隔的文本为 Python 列表 | `["Python", "Java", "C++"]` |
| `JsonOutputParser` | 轻量级方案，直接解析为 Python Dict | `{"key": "value"}` |

## 3. 方案选择指南

在实际开发中，请根据以下标准选择最合适的方案：

1.

**处理简单对话**：需要最终呈现为普通文本字符串时，无脑使用 `StrOutputParser`。


1.

**获取结构化数据（常规模型）**：优先使用 `with_structured_output(..., method="function_calling")`，它最稳定且无需复杂的提示词工程。


1.

**获取结构化数据（思考型模型）**：因底层 API 限制，必须使用 `PydanticOutputParser` 并配合严谨的防啰嗦提示词。


>

📌 **下章预告**：在下一章中，我们将正式学习 **链（LCEL & Chains）**，了解如何像流水线一样将 Prompt、Model、Parser 串联起来，构建完整的工作流。
