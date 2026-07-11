---
title: "04. 提示词-Prompt Template"
confluence_page_id: 184582208
confluence_url: https://wiki.suncaper.net/pages/viewpage.action?pageId=184582208
version: 2
updated_at: 2026-07-08T05:19:05.551Z
---
💡 **核心价值**：Prompt Template 是 LangChain 中管理、复用和动态构建提示词的核心工具。它解决了硬编码提示词带来的维护困难和灵活性差的问题，使提示词工程从"手工艺"升级为"工业化流水线"。

## 1. 核心概念与价值

### 1.1 为什么需要提示词模板？

**传统硬编码方式**：


```text
# 不好的做法：硬编码
response = llm.invoke("请用中文回答：什么是机器学习？")
```


**使用模板方式**：


```text
# 好的做法：使用模板
from langchain_core.prompts import PromptTemplate
template = PromptTemplate.from_template("请用{language}回答：{question}")
prompt = template.format(language="中文", question="什么是机器学习？")
response = llm.invoke(prompt)
```


**核心优势**：


| 优势 | 说明 | 应用场景 |
| --- | --- | --- |
| **可复用** | 同一模板可用于不同场景 | 批量生成、多语言支持 |
| **可维护** | 修改提示词只需改一处 | 团队协作、版本管理 |
| **可组合** | 多个模板可以串联使用 | 复杂工作流、链式调用 |
| **可版本化** | 模板可以像代码一样管理 | 企业级应用、审计追踪 |

### 1.2 提示词模板的工作原理

Prompt Template 接收用户输入，返回一个传递给 LLM 的信息（即提示词 prompt）。其工作流程如下：

![](https://wiki.suncaper.net/download/attachments/184582208/Gemini_Generated_Image_y48tfy48tfy48tfy.png?version=1&modificationDate=1783441612923&api=v2)

` `

**关键概念**：

- **输入**：以字典作为输入，其中每个键代表要填充的提示模板中的变量
- **输出**：输出一个 `PromptValue`。这个 `PromptValue` 可以传递给 LLM 或 ChatModel，并且还可以转换为字符串或消息列表

## 2. 提示词模板类型详解

LangChain 提供了多种类型的提示词模板，适用于不同的应用场景。

### 2.1 基础文本模板：PromptTemplate

**适用场景**：生成字符串提示，适用于传统的 LLM（非对话模型）

#### 2.1.1 创建方式

**方法1：使用 `from_template()` 方法（推荐）**


```text
from langchain_core.prompts import PromptTemplate

# 定义模板，其中 {name} 是一个变量
template = "请用战国时期文字风格介绍{name}"

# 使用 from_template 方法创建 PromptTemplate 对象
prompt = PromptTemplate.from_template(template)
```


**方法2：直接构造对象**


```text
from langchain_core.prompts import PromptTemplate

# 定义模板
template = "请用战国时期文字风格介绍{name}"

# 使用 PromptTemplate 对象创建提示词模板
prompt = PromptTemplate(
    template=template,
    input_variables=["name"],
)
```


` `

#### 2.1.2 实战示例：CRISPE 框架应用

CRISPE 框架是一种结构化的提示词（Prompt）设计方法。它通过将模糊的自然语言请求拆解为六个具象化的维度，帮助用户将零散的想法转化为严谨的“工程化指令”。这种系统化的组合方式能有效降低大语言模型（LLM）输出的随机性，从而引导 AI 生成更精准、高度可控且符合预期的高质量内容。

以下是对这六大核心要素的细化说明：

-

**上下文（Context）—— 划定认知边界** 提供任务的背景信息、环境设定、目标受众或相关的限制条件。这相当于为 AI 搭建了一个“舞台”，让其充分了解当前的具体情境，确保输出内容契合实际需求，避免脱离实际的“幻觉”或答非所问。


-

**角色（Role）—— 设定专业视角** 为 AI 赋予一个特定的身份或职业标签（例如：“资深数据分析师”、“充满耐心的幼教老师”或“苛刻的影评人”）。这能激活 AI 在特定领域的专业知识库，使其采用该身份特有的思维逻辑和习惯进行解答。


-

**指令（Instruction）—— 明确核心任务** 直接、清晰地下达具体的操作命令。这是提示词的“心脏”，明确告诉 AI 需要“做什么”（例如：“撰写一篇 800 字的新闻稿”、“总结以下文本的三个核心观点”或“将这段代码翻译为 Python”）。


-

**步骤（Steps）—— 规划执行路径** 针对复杂任务，提供详细的逻辑拆解和分步操作指南。通过设定“首先...然后...最后...”或“1, 2, 3...”的执行顺序，引导 AI 按照既定的清晰脉络进行思考和输出，防止逻辑混乱或遗漏关键点。


-

**个性（Persona）—— 塑造表达风格** 定义 AI 在文字表达上的语气、修辞风格和情感特征。通过要求“严谨客观”、“幽默风趣”、“通俗易懂”或“充满同理心”，来精准控制输出内容的“温度”和“语感”，使其更贴合最终的阅读场景。


-

**示例（Examples）—— 提供标准参考** 给出预期的输入与输出样本（即“小样本提示 / Few-shot Prompting”）。通过直观的范例，直接向 AI 展示理想的答复格式、数据结构或行文标准，这能极大程度地消除 AI 对指令的理解偏差。


**总结：** 在实际应用中，您无需在每次对话中都强制塞满这六个要素。而是可以根据任务的复杂程度，灵活挑选和组合 CRISPE 中的模块，以此来精准驾驭 AI，让其成为您最得力的数字助手。

![](https://wiki.suncaper.net/download/attachments/184582208/Gemini_Generated_Image_k12keek12keek12k.png?version=1&modificationDate=1783441612888&api=v2)


```text
import os
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.prompts import PromptTemplate

# 1. 加载环境变量中的 API Key 和 Base URL
load_dotenv()

# 2. 初始化大模型
chatLLM = ChatOpenAI(
    api_key=os.getenv("API_KEY"),  # 身份凭证
    base_url=os.getenv("BASE_URL"),  # 实习生物联网办公区地址
    model="deepseek-v4-flash",
    temperature=0
)

# 3. 定义提示词模板（使用 CRISPE 框架）
template = (
    "你是一名古文学工作者，"  # R (Role) - 角色设定
    "你的语言精准且干练，"      # S (Style) - 风格限定
    "请用战国时期文字风格介绍{name}，"  # I (Instruction) - 任务指令
    "再用明朝风格介绍{name2}，"
    "要求都在100字以内，"       # P (Parameters) - 参数约束
    "不要出现他们的作品名字"     # E (Exception) - 例外情况
)

# 4. 创建 PromptTemplate
prompt = PromptTemplate.from_template(template)

# 5. 链式调用
chain = prompt | chatLLM

# 6. 调用链
response = chain.invoke({
    "name": "李白",
    "name2": "杜甫"
})

print(response.content)
```


#### 2.2 聊天消息模板：ChatPromptTemplate

**适用场景**：构建多角色对话提示词，专门适配 ChatModel（如 GPT-4、通义千问等支持对话格式的模型）

![](https://wiki.suncaper.net/download/attachments/184582208/Gemini_Generated_Image_ojtnb4ojtnb4ojtn.png?version=1&modificationDate=1783441612868&api=v2)


#### 2.2.1 核心概念

ChatPromptTemplate 由多个 Message Prompt Template 组成，每个 Message 对应一种角色：


| 消息类型 | 说明 | 适用场景 |
| --- | --- | --- |
| `SystemMessagePromptTemplate` | 定义系统指令（如角色设定、规则约束） | 初始化对话、设定行为规范 |
| `HumanMessagePromptTemplate` | 定义用户输入（如问题、需求） | 接收用户问题 |
| `AIMessagePromptTemplate` | 定义助手历史回复（用于多轮对话） | 提供上下文、模拟对话 |

💡 PromptTemplate 与 ChatPromptTemplate 核心对比

在 LangChain 中，两者的根本区别在于**最终生成的数据结构**以及**适配的模型类型**：

-

📝 **PromptTemplate（传统单行文本模板）**

  -

**输出形式**：一段扁平的**纯文本字符串（String）**。


  -

**适用场景**：早期的纯文本补全模型。


  -

**特点**：把人设、背景规则和用户问题揉在一段长话里，就像写一封信。缺点是模型难以区分哪部分是“系统死命令”，哪部分是“用户随口问的”。


-

💬 **ChatPromptTemplate（现代结构化对话模板）**

  -

**输出形式**：一个**包含明确角色的消息列表（Message List）**。


  -

**适用场景**：现代主流的对话大模型（Chat Model，如 GPT-4, Claude, DeepSeek）。


  -

**特点**：严格区分了“系统指令（SystemMessage）”和“用户输入（HumanMessage）”，就像微信聊天记录一样角色分明。这不仅天然契合现代大模型的底层训练方式，还能有效防止用户恶意篡改系统规则（提示词注入）。


🌟 **一句话开发建议**：在当前的实际工程开发中，请**默认只使用 ChatPromptTemplate**。

#### 2.2.2 实战示例：多角色对话


```text
import os
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.prompts import (
    ChatPromptTemplate,
    SystemMessagePromptTemplate,
    HumanMessagePromptTemplate
)

# 1. 加载环境变量
load_dotenv()

# 2. 初始化大模型
chatLLM = ChatOpenAI(
    api_key=os.getenv("API_KEY"),
    base_url=os.getenv("BASE_URL"),
    model="deepseek-v4-flash",
    temperature=0
)

# 3. 定义 System 指令（固定角色和规则）
system_template = "你是{role}，语言风格{style}，回答需{word_limit}"
system_prompt = SystemMessagePromptTemplate.from_template(system_template)

# 4. 定义 User 输入（动态问题）
human_template = "请介绍{name}和{name2}，要求{forbid}"
human_prompt = HumanMessagePromptTemplate.from_template(human_template)

# 5. 组合为 ChatPromptTemplate
chat_prompt = ChatPromptTemplate.from_messages([
    system_prompt,  # 系统指令（优先执行）
    human_prompt    # 用户输入（动态参数）
])

# 6. 链式调用
chain = chat_prompt | chatLLM

# 7. 传入参数
response = chain.invoke({
    "role": "古文学工作者",
    "style": "精准干练",
    "word_limit": "100字以内",
    "name": "李白",
    "name2": "杜甫",
    "forbid": "不要提及作品名称"
})

print("模型回复：\n", response.content)
```


#### 2.2.3 使用 AIMessagePromptTemplate 注入历史上下文

通过 `AIMessagePromptTemplate` 加入历史回复，实现上下文关联：


```text
import os
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.prompts import (
    ChatPromptTemplate,
    SystemMessagePromptTemplate,
    HumanMessagePromptTemplate,
    AIMessagePromptTemplate
)

# 1. 加载环境变量
load_dotenv()

# 2. 初始化大模型
chatLLM = ChatOpenAI(
    api_key=os.getenv("API_KEY"),
    base_url=os.getenv("BASE_URL"),
    model="deepseek-v4-flash",
    temperature=0
)

# 3. 定义 System 指令
system_template = """
你是一个友好的对话助手，会**记住用户提供的个人信息**（如名字），并在后续对话中准确使用。
"""
system_prompt = SystemMessagePromptTemplate.from_template(system_template)

# 4. 定义多轮对话的 Message 模板
# 第一轮：用户告诉AI名字
human_prompt1 = HumanMessagePromptTemplate.from_template("我叫{user_name}。")

# 第一轮：AI回复（确认已记住）
ai_prompt1 = AIMessagePromptTemplate.from_template("你好，{user_name}！很高兴认识你~")

# 第二轮：用户询问“我是谁”
human_prompt2 = HumanMessagePromptTemplate.from_template("我是谁？")

# 5. 组合为多轮 ChatPromptTemplate
chat_prompt = ChatPromptTemplate.from_messages([
    system_prompt,       # 系统角色（规则：记住用户信息）
    human_prompt1,       # 第一轮用户输入（告诉名字）
    ai_prompt1,          # 第一轮AI回复（确认记忆）
    human_prompt2        # 第二轮用户输入（询问“我是谁”）
])

# 6. 链式调用
chain = chat_prompt | chatLLM

# 7. 传入参数（仅需填充 user_name）
response = chain.invoke({"user_name": "张三"})

print("AI回复：", response.content)
```


⚠️ **注意**：上述方式将对话历史硬编码在模板中，仅用于理解消息类型的工作原理。 真实的多轮对话应用中，历史消息应由 Memory 组件（如 `ConversationBufferMemory`） 或 `RunnableWithMessageHistory` 动态管理，而非手动拼装。

 详见后续章节：**Memory 与对话管理**。

#### 2.3 少样本学习模板：FewShotPromptTemplate

**适用场景**：通过示例来教模型如何回答，尤其适合需要"参考案例"的场景（如分类、生成、推理等）

💡 **实际项目中的选择**

如果你的示例是固定的且数量较少（3-5 个），直接将它们写在 System Prompt 中是最简单高效的做法， 无需使用 `FewShotPromptTemplate`。

`FewShotPromptTemplate` 的真正价值在于搭配**示例选择器**（如 `SemanticSimilarityExampleSelector`） 使用——当你有大量候选示例，需要根据用户输入动态挑选最相关的几个时，它才比手写更有优势。

如果示例规模进一步增大（数百条以上），建议评估**模型微调**或 **RAG** 方案， 而非将所有压力放在 Prompt 层面


#### 2.3.1 核心组成

一个完整的 `FewShotPromptTemplate` 需包含 3 个关键部分：

1. **示例集**：结构化的参考案例
1. **示例格式化器**：定义单个示例的展示格式
1. **最终提示词模板**：将示例、系统指令、用户输入组合成完整提示词

#### 2.3.2 实战示例：情绪分类


```text
import os

from dotenv import load_dotenv
from langchain_core.prompts import ChatPromptTemplate, FewShotChatMessagePromptTemplate
from langchain_openai import ChatOpenAI

# 1. 加载环境变量中的 API Key 和 Base URL
load_dotenv()

# 2. 初始化大模型对象（相当于雇佣实习生并登记信息）
chatLLM = ChatOpenAI(
    api_key=os.getenv("API_KEY"),          # 身份凭证
    base_url=os.getenv("BASE_URL"),        # 实习生物联网办公区地址
    model="deepseek-v4-flash",             # 指定雇佣哪位实习生（模型名称）
    temperature=0.7,                       # 实习生的“发散思维”程度
    max_tokens=1000                        # 实习生最多能写多少字
)

# 3. 定义示例集
examples = [
    {"user_input": "今天升职了，晚上要去吃大餐！", "emotion": "开心"},
    {"user_input": "钥匙丢了，赶不上高铁了...", "emotion": "难过"},
    {"user_input": "被人插队还理直气壮，太气人了！", "emotion": "愤怒"},
]

# 4. 定义单个示例的格式（对话结构）
example_prompt = ChatPromptTemplate.from_messages([
    ("human", "{user_input}"),
    ("ai", "{emotion}"),
])

# 5. 构建少样本模板
few_shot_prompt = FewShotChatMessagePromptTemplate(
    examples=examples,
    example_prompt=example_prompt,
)

# 6. 组合最终 prompt
final_prompt = ChatPromptTemplate.from_messages([
    ("system", "请根据用户的话判断情绪（开心/难过/愤怒）。"),
    few_shot_prompt,
    ("human", "{user_query}"),
])

# 7. 链式调用（与全文一致）
chain = final_prompt | chatLLM
response = chain.invoke({"user_query": "养了3年的猫丢了，我快哭了"})
print("AI回复：", response.content)
```


#### 2.3.3 高级用法：示例选择器

LangChain 提供了多种示例选择器，根据不同策略选择最相关的示例：


| 选择器类型 | 工作原理 | 适用场景 |
| --- | --- | --- |
| `LengthBasedExampleSelector` | 根据长度选择示例，控制上下文窗口 | 上下文长度受限的场景 |
| `SemanticSimilarityExampleSelector` | 根据语义相似性选择最相关的示例 | 需要高精度匹配的场景 |
| `MaxMarginalRelevanceExampleSelector` | 平衡相关性和多样性 | 避免示例重复的场景 |

` `


```text
from langchain.prompts import SemanticSimilarityExampleSelector
from langchain_community.vectorstores import Chroma
from langchain_openai import OpenAIEmbeddings
# 假设已有示例集 examples
example_selector = SemanticSimilarityExampleSelector.from_examples(
    examples,
    OpenAIEmbeddings(),
    Chroma,
    k=2  # 选择最相关的2个示例
)
# 使用示例选择器创建 FewShotPromptTemplate
few_shot_template = FewShotPromptTemplate(
    example_selector=example_selector,
    example_prompt=example_prompt,
    prefix="请根据用户的话判断情绪（开心/难过/愤怒）：",
    suffix="用户：{user_query}\n情绪：",
    input_variables=["user_query"]
)
```


#### 2.4 管道提示词模板：PipelinePrompt（很少使用）

**适用场景**：把几个提示词组合在一起使用，形成复杂的提示词流水线


```text
from langchain_core.prompts import PromptTemplate, PipelinePrompt
# 1. 定义最终提示词模板
final_prompt = PromptTemplate.from_template(
    "你是一位{role}专家，请用{style}的风格回答：{question}"
)
# 2. 定义角色提示词
role_prompt = PromptTemplate.from_template("你是一位{domain}专家")
# 3. 定义风格提示词
style_prompt = PromptTemplate.from_template("请用{tone}的语气回答")
# 4. 创建管道提示词
input_prompts = [("role", role_prompt), ("style", style_prompt)]
pipeline_prompt = PipelinePrompt.from_pipeline(
    final_prompt=final_prompt,
    pipeline_prompts=input_prompts
)
# 5. 使用
prompt_value = pipeline_prompt.format(
    domain="Python",
    tone="幽默",
    question="什么是装饰器？"
)
```


## 3. 高级特性与最佳实践

### 3.1 使用 partial_variables 预先固定参数（比较少）

`partial_variables` 允许你在创建 `PromptTemplate` 时，预先传入部分参数的固定值，剩余参数留待后续 `invoke()` 或 `format()`时动态传入。 **适用场景**：部分参数在多次调用中保持不变（如固定角色、风格），仅需动态替换少数变量（如不同人物名称）。


```text
from langchain_core.prompts import PromptTemplate
# 1. 定义模板
template = (
    "你是{role}，"
    "语言{style1}，"
    "请用{style2}风格介绍{name}，"
    "再用明朝风格介绍{name2}，"
    "要求{word_limit}，"
    "{forbid}"
)
# 2. 创建 PromptTemplate 并通过 partial_variables 固定部分参数
prompt = PromptTemplate.from_template(
    template=template,
    partial_variables={
        "role": "一名古文学工作者",
        "style1": "精准且干练",
        "style2": "战国时期文字",
        "word_limit": "都在100字以内",
        "forbid": "不要出现他们的作品名字"
    }
)
# 3. 链式调用
chain = prompt | chatLLM
# 4. 动态传入剩余参数（仅需传递 {name} 和 {name2}）
response = chain.invoke({
    "name": "李白",
    "name2": "杜甫"
})
```


### 3.2 从 YAML 文件加载提示词模板

在 LangChain 中，从 YAML 文件加载提示词模板是一种更灵活的方式，尤其适合模板内容复杂、需要版本管理或团队协作的场景。

#### 3.2.1 YAML 文件格式

**prompt_template.yaml**：


```text
_type: prompt
input_variables: [name, name2]  # 动态参数（需在调用时传入）
partial_variables:  # 预先固定的参数（多次调用不变）
  role: "一名古文学工作者"
  style1: "精准且干练"
  style2: "战国时期文字"
  word_limit: "都在100字以内"
  forbid: "不要出现他们的作品名字"
template: |
  你是{role}，
  语言{style1}，
  请用{style2}风格介绍{name}，
  再用明朝风格介绍{name2}，
  要求{word_limit}，
  {forbid}
```


**参数说明**：

- `_type: prompt`：指定这是一个基础提示词模板（必填）
- `input_variables`：声明动态参数（需与模板中的 `{name}` `{name2}` 对应）
- `partial_variables`：预先固定的参数（如角色、风格要求）
- `template`：提示词内容（支持多行字符串，用 `|` 保留格式）

#### 3.2.2 加载与使用


```text
import os
from langchain_openai import ChatOpenAI
from langchain_core.prompts import load_prompt
# 1. 读取环境变量中的 API 密钥
API_KEY = os.environ.get('API_KEY')
# 2. 初始化大模型
chatLLM = ChatOpenAI(
    api_key=API_KEY,
    base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
    model="qwen-plus",
    temperature=0
)
# 3. 从 YAML 文件加载提示词模板
prompt = load_prompt("prompt_template.yaml", "utf8")
# 4. 链式调用
chain = prompt | chatLLM
# 5. 动态传入参数
response = chain.invoke({
    "name": "李白",
    "name2": "杜甫"
})
print("模型输出：\n", response.content)
```


### 3.3 提示词模板的最佳实践

#### 3.3.1 设计原则

1. **单一职责原则**：每个模板只负责一类任务
1. **参数化设计**：将可变内容参数化，提高复用性
1. **格式标准化**：统一输出格式，便于解析处理
1. **版本管理**：对模板进行版本控制，便于追踪变更

#### 3.3.2 性能优化技巧

1. **使用缓存**：对相同输入的提示词结果进行缓存
1. **批量处理**：使用 `batch()` 方法批量生成提示词
1. **异步调用**：使用 `ainvoke()` 方法进行异步调用
1. **精简模板**：避免冗长描述，保持模板简洁

#### 3.3.3 常见问题与解决方案


| 问题 | 原因 | 解决方案 |
| --- | --- | --- |
| 变量替换错误 | 变量名不匹配 | 检查模板中的变量名与传入参数是否一致 |
| 输出格式不稳定 | 模板描述不清晰 | 使用更明确的格式要求，或添加示例 |
| 上下文过长 | 模板包含过多信息 | 使用示例选择器，或精简模板内容 |
| 多语言支持困难 | 模板语言固定 | 使用多语言模板，或动态切换模板 |

📌 **下章预告**：在下一章中，我们将学习输出解析器，了解如何将模型的自然语言输出转换为程序可用的结构化数据，这是构建可靠 AI 应用的关键环节。
