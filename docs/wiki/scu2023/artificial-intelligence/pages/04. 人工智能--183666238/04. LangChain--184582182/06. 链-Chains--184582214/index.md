---
title: "06. 链-Chains"
confluence_page_id: 184582214
confluence_url: https://wiki.suncaper.net/pages/viewpage.action?pageId=184582214
version: 2
updated_at: 2026-07-08T05:29:39.760Z
---
# 06. 链与工作流 - Chains & LCEL

>

💡 **核心概念**：**Chain（链）** 是用于将多个组件（提示模板、大模型、输出解析器、外部工具等）连接起来，形成可复用**工作流**的核心机制。

Chain 的核心思想是通过组合不同的模块化单元，实现比单一组件更强大的功能。比如：

-

将 LLM 与 **Prompt Template** 结合


-

将 LLM 与 **输出解析器** 结合


-

将 LLM 与 **长期记忆** 结合（用于聊天机器人的历史记录）


-

将第一个 LLM 的输出作为第二个 LLM 的输入，构建复杂的多步流水线


在 2026 年的 LangChain 生态中，构建 Chain 的官方标准方式是使用 **LCEL（LangChain表达式语言）**。

## 1. LCEL 及其基本构成

**LangChain表达式语言（LCEL, LangChain Expression Language）** 是一种声明式方法，可以轻松地将多个组件链接成 AI 工作流。它通过 Python 原生操作符（如管道符 `|`）将组件连接成可执行流程，显著简化了代码。

最基础的 LCEL 链由三个部分构成：**提示（Prompt） + 模型（Model） + 输出解析器（OutputParser）**


```text
# 核心心智模型：用户输入 -> 提示模板装配 -> 模型推理 -> 解析器格式化
chain = prompt | model | output_parser

# 执行调用
chain.invoke({"input": "你是谁?"})
```


-

**Prompt**：接受一个字典（变量）作为输入，生成传递给 LLM 的 `PromptValue`。


-

**Model**：接收 `PromptValue`，模型进行推理并输出 `BaseMessage`（或纯字符串）。


-

**OutputParser**：接收模型的输出，将其解析为 Python 字符串、列表或特定的 JSON 对象。


-

**管道符 `|`**：类似于 Unix Shell 中的管道操作符，它自动处理上一个组件输出与下一个组件输入的类型匹配。


### 1.1 核心协议：Runnable 接口（LCEL 的魔法原理）

你可能会觉得很神奇：为什么把提示词、大模型和解析器用一个 `|` 符号连起来（`chain = prompt | model | parser`），它们就能完美配合？并且还能自动拥有流式输出（打字机效果）和多线程并发的能力？

这里的底层秘密，在于 LangChain 的两个精妙设计：**“统一接口标准”与“Python 运算符重载”**。

![](https://wiki.suncaper.net/download/attachments/184582214/Gemini_Generated_Image_p4y98vp4y98vp4y9.png?version=1&modificationDate=1783441613118&api=v2)

#### 魔法一：万物皆为 Runnable（Type-C 接口标准）

在 LangChain 中，无论是一个大模型、一个提示词模板，还是一个普通的 Python 函数，它们在底层都被强制要求实现一个共同的父类——**`Runnable`（可运行协议）**。

这就好比数码圈的 **Type-C 接口**。不管你是手机、电脑还是充电宝，只要大家都用 Type-C，就能互相插拔、完美传输数据。`Runnable` 就是 LangChain 里的 Type-C 标准，它规定了所有组件必须具备以下几个动作：


```text
class Runnable(Protocol):
    # 1. 基础调用（最常用）
    def invoke(self, input: Any) -> Any: ...          # 传入一个输入，等待返回一个结果

    # 2. 批量并发
    def batch(self, inputs: List[Any]) -> List[Any]: ... # 传入一个列表，同时处理多个请求

    # 3. 流式输出
    def stream(self, input: Any) -> Iterator[Any]: ...   # 像流水一样，一个字一个字地往外吐
```


#### 魔法二：管道符 `|` 的真实身份（乐高组装与底层重构）

在普通的 Python 代码里，`|` 是用来做数学“按位或”运算的。但在 LangChain 中，工程师重写了 Python 的魔法方法 `__or__`。

当你敲下 `prompt | model | parser` 时，Python 并没有立刻去执行它们，而是像**拼乐高积木**一样，触发了以下动作：

1.

**自动兼容**：如果你在 `|` 旁边放了一个普通的 Python 字典或函数，LangChain 会自动给它们套上一个“Type-C 转换头”，强行变成 Runnable。


1.

**打包成流水线**：它把这些组件装进了一个名为 `RunnableSequence`（运行序列）的大容器里。


最绝的是，**这个 `RunnableSequence` 容器本身，也是一个 Runnable！** 也就是说，拼装好的这条大链条，依然可以使用 `.invoke()`、`.stream()` 和 `.batch()`。

#### 为什么说我们“免费获得”了流式和并发能力？

如果不用 LCEL，让你自己手写一段代码，实现“把大模型生成的字，一边生成一边解析，立刻展示到屏幕上”，你需要写极其复杂的生成器（Generator）嵌套，处理各种数据碎块（Chunks）。 如果让你实现“同时处理 10 个用户的提问”，你需要自己去写头疼的多线程/线程池（ThreadPoolExecutor）。

但在 LCEL 中，当你把组件用 `|` 拼成 `RunnableSequence` 后，这个大容器就化身成了一位**“极度聪明的车间主任”**：

-

**当你调用 `chain.stream()` 时**：车间主任会在底层自动拉起一条传送带，让大模型每吐出一个字，就瞬间传给解析器处理，直接推送到前端，**无需你写一行迭代器代码**。


-

**当你调用 `chain.batch()` 时**：车间主任会在底层自动为你**开启 Python 线程池**，把你的多个提问分发给多个“工人”同时去跑，跑完再按顺序整理好交给你，**无需你写一行多线程代码**。


**这就是 LCEL 能够一统 LangChain 江湖的核心原因：** 作为学生和开发者，你只需要像搭积木一样关注“业务逻辑怎么拼”；至于那些折磨人的数据流转发、异步高并发，`Runnable` 协议在底层全替你干了！

### 1.2 对比：分步调用 vs LCEL 管道调用


```text
❌ 传统的分步调用（繁琐）：

# 1. 填充模板 -> 2. 调用模型 -> 3. 调用解析器
temp = prompt_template.format(question="讲个冷笑话")
response = chatLLM.invoke(temp)
result = parse.invoke(response)

✅ 改为 LCEL 管道调用（2026 推荐标准）：

import os
from langchain_openai import ChatOpenAI
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate

# 初始化模型 (以兼容 OpenAI 格式的通义千问为例)
chatLLM = ChatOpenAI(
    api_key=os.environ.get('API_KEY'),
    base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
    model="qwen-plus",
    temperature=0
)

prompt_template = PromptTemplate.from_template("你是一个冷笑话高手，根据内容{question}完成用户需求。")
parse = StrOutputParser()

# 核心修改：用管道链一步组合
chain = prompt_template | chatLLM | parse

# 直接传入字典参数，流水线全自动执行
result = chain.invoke({"question": "讲个冷笑话"})
print(result)
```


## 2. 告别传统 Chain (Legacy Chains)

>

🛑 **历史包袱说明**：在早期的 LangChain 版本中，开发者主要使用 `LLMChain`、`SimpleSequentialChain` 和 `SequentialChain`。**目前这些传统类已被官方彻底废弃（Deprecated）**，请在所有新项目中拥抱 LCEL。

-

**替代 `LLMChain`**：直接使用 `prompt | llm`。


-

**替代 `SimpleSequentialChain`**：使用多重管道连接，如 `prompt1 | llm1 | prompt2 | llm2`。


-

**替代 `SequentialChain`**：请看下文的 `RunnablePassthrough` 技术。


## 3. LCEL 进阶：多链串联与变量透传

在真实业务中，我们经常遇到“一个复杂的提示词需要多个参数，而这些参数来源于不同步骤”的情况。LCEL 提供了 `RunnablePassthrough`（透传）和字典并行机制来完美解决这个痛点。

![](https://wiki.suncaper.net/download/attachments/184582214/Gemini_Generated_Image_hne52hne52hne52h.png?version=1&modificationDate=1783441613089&api=v2)

**实战场景：先让大模型写一首诗，然后让大模型把“原主题”和“刚写的诗”一起翻译成英文。**


```text
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough

# 链 1：根据输入写一首四行诗
prompt1 = PromptTemplate.from_template("写一首关于{topic}的四行诗。")
chain1 = prompt1 | chatLLM | StrOutputParser()

# 链 2：翻译，注意这里的模板需要 {topic} 和 {poem} 两个变量！
prompt2 = PromptTemplate.from_template("""
请将以下这首诗翻译成英文。
原主题：{topic}
原诗：
{poem}
""")

# 核心魔法：使用字典组装多个变量
# RunnablePassthrough() 会把最初传入的 {"topic": "秋天"} 原封不动地传递下来
translation_chain = (
    {"poem": chain1, "topic": RunnablePassthrough()}
    | prompt2
    | chatLLM
    | StrOutputParser()
)

# 执行！只需传一个 topic，自动跑完“生成+翻译”全流程
result = translation_chain.invoke({"topic": "秋天"})
print(result)
```


## 4. 记忆链：为 Chain 注入长期记忆

如果要开发聊天机器人，大模型必须拥有上下文记忆能力。在 LCEL 时代，官方推荐的标准做法是使用 `RunnableWithMessageHistory`，它能无缝给任何链套上“记忆外壳”。


```text
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.runnables.history import RunnableWithMessageHistory
from langchain_community.chat_message_histories import ChatMessageHistory

# 1. 准备全局字典，用来在内存中存储每个用户的聊天记录
store = {}

def get_session_history(session_id: str):
    if session_id not in store:
        store[session_id] = ChatMessageHistory()
    return store[session_id]

# 2. 构建基础对话链 (必加 MessagesPlaceholder 给历史记录留占位符)
prompt = ChatPromptTemplate.from_messages([
    ("system", "你是一个友好的AI助手。"),
    MessagesPlaceholder(variable_name="history"),
    ("human", "{question}")
])
base_chain = prompt | chatLLM | StrOutputParser()

# 3. 为基础链包裹上“记忆外壳”
with_memory_chain = RunnableWithMessageHistory(
    base_chain,
    get_session_history,
    input_messages_key="question",  # 指定用户的输入变量名
    history_messages_key="history", # 指定历史记录塞入模板的变量名
)

# 4. 模拟连续对话
config = {"configurable": {"session_id": "user_123"}}

res1 = with_memory_chain.invoke({"question": "嗨，我叫李华，我喜欢打篮球。"}, config=config)
print("AI:", res1)

res2 = with_memory_chain.invoke({"question": "我叫什么名字？我的爱好是什么？"}, config=config)
print("AI:", res2) # AI 能准确回答出李华和打篮球，因为有了上下文记忆！
```


## 5. 高阶场景：内置组合 Chains

除了手动组合基础组件，LangChain 还提供了许多基于 LCEL 封装好的特定场景高级工作流（通常以 `create_*` 命名）。

### 5.1 SQL 查询链：`create_sql_query_chain`

**作用**：让大模型理解用户的自然语言问题，结合数据库表结构，自动生成符合语法的 SQL 语句。相当于“自然语言转 SQL (Text-to-SQL)”引擎。 *(需安装驱动：`pip install pymysql`)*

>

⚠️ **实战安全避坑**：绝不要在生产环境中将具有写入/删除权限的账号交给大模型！大模型可能会生成 `DROP TABLE` 等破坏性语句，**请务必使用只读账号连接数据库**。


```text
from langchain_community.utilities import SQLDatabase
from langchain.chains import create_sql_query_chain # 最新官方导包路径

# 1. 连接 MySQL 数据库 (建议只读账号)
db_uri = "mysql+pymysql://read_only_user:password@192.168.101.252:3306/oasis"
db = SQLDatabase.from_uri(db_uri)

# 2. 创建 SQL 生成链
sql_chain = create_sql_query_chain(chatLLM, db) | StrOutputParser()

# 3. 传入自然语言生成 SQL
sql_query = sql_chain.invoke({"question": "数据表oasis_user里名字叫做管理员的用户有多少个？"})
print("生成的 SQL:", sql_query)

# 4. 执行生成的 SQL (严肃业务中请先做安全校验)
print("执行结果:", db.run(sql_query))
```


### 5.2 文档合并链：`create_stuff_documents_chain`

**作用**：用于**将多个文档对象（Documents）**的内容“塞进（Stuff）”提示词上下文中，一次性传递给 LLM 处理。 **适用场景**：全局理解多篇文档做摘要，它是 **RAG（检索增强生成）** 架构中最核心的拼图之一。限制是只能处理总字数不超模型 Token 上限的文档。


```text
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain_core.documents import Document

# 1. 定义处理文档的提示词模板 (必须包含用于存放文档内容的变量，如 {docs})
prompt = PromptTemplate.from_template("""
根据以下提供的参考文档回答问题。
参考文档：
{docs}

问题：香蕉是什么颜色的？
""")

# 2. 创建 Document Chain，document_variable_name 必须与模板一致
chain = create_stuff_documents_chain(chatLLM, prompt, document_variable_name="docs") | StrOutputParser()

# 3. 模拟外部文档（实际开发中这些文档通常由 Retriever 检索并返回）
docs = [
    Document(page_content="苹果，起源于中亚的天山山脉附近。"),
    Document(page_content="香蕉是黄色的水果，主要产自热带地区。"),
    Document(page_content="蓝莓是蓝色的浆果，含有抗氧化物质。")
]

# 4. 执行链
result = chain.invoke({"docs": docs})
print("AI 回答:", result) # 输出：香蕉是黄色的...
```


>

📌 **下章预告**：在 `create_stuff_documents_chain` 中你看到了 `Document` 对象。在实际业务中，由于模型上下文长度有限，我们不可能把几百页的 PDF 全塞进去。在下一章，我们将学习 **检索器与向量数据库 (Retrievers & Vector Stores)**，揭秘如何精准定位并提取出大模型最需要的几页文档！
