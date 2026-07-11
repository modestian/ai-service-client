---
title: "02. 扩展LLM的能力"
confluence_page_id: 183666810
confluence_url: https://wiki.suncaper.net/pages/viewpage.action?pageId=183666810
version: 1
updated_at: 2026-07-05T14:33:30.857Z
---
LangChain的名称源自其核心方法之一——链(chain)。虽然我们可以独立运行LLM，但链的真正威力在与其他组件协同工作，甚至在多条链相互配合时才能充分展现。这种架构不仅能拓展LLM的能力，还能实现链与链之间的无缝衔接。

LangChain中最基础的链的形态是单链。尽管链可以有多种形态和复杂度，但通常其表现为将LLM与补充工具、提示词模板或特定功能相结合。图7-3直观展示了这种将组件与LLM相连接的设计理念。

![](https://wiki.suncaper.net/download/attachments/183666810/image-2025-7-10_22-19-19.png?version=1&modificationDate=1783262010950&api=v2)

实际应用中，链的复杂度可能快速提升。我们既可以扩展提示词模板的功能，也可以通过整合多个独立链构建复杂系统。为了深入理解链的运作机制，让我们以Phi-3的提示词模板为例进行剖析。

## 一、提示词模板

首先需要为Phi-3创建符合其规范的提示词模板链式架构。前文已探讨过transformers.pipeline自动应用聊天模板的机制，但其他工具包往往需要显式定义提示词模板。借助LangChain，我们可以通过链式架构创建标准化提示词模板，这为掌握提示词模板的实际应用提供了绝佳实践。

如图7-4所示，核心思路是通过链式连接将提示词模板与LLM整合，从而自动生成完整的提示词。这种方式避免了每次调用LLM时重复粘贴模板的烦琐操作，只需定义用户与系统提示词即可。

![](https://wiki.suncaper.net/download/attachments/183666810/image-2025-7-10_22-20-15.png?version=1&modificationDate=1783262010942&api=v2)

Phi-3的模板包含四个核心要素：·

- <s> 标记提示词开始；·
- <|user|> 标记用户指令开始；·
- <|assistant|> 标记模型输出开始；·
- <|end|> 标记提示词或模型输出结束。

图7-5通过具体案例演示了这些要素的排列结构。

![](https://wiki.suncaper.net/download/attachments/183666810/image-2025-7-10_22-20-53.png?version=1&modificationDate=1783262010933&api=v2)

构建基础链式架构时，首先需要创建符合Phi-3规范的提示词模板。该模板通过system_prompt参数传递LLM的任务规范，再使用input_prompt参数提出具体的查询请求。这种分层设计使模型能准确理解上下文并生成预期输出


```text
from langchain import PromptTemplate
# 创建一个包含input_prompt变量的提示词模板
template = """<s><|user|>
{input_prompt}<|end|>
<|assistant|>"""
prompt = PromptTemplate(
    template=template,
    input_variables=["input_prompt"]
)
```


要构建首个链式架构，我们可以将预先设计的提示词模板与LLM相连接，形成完整的处理流程：


```text
basic_chain = prompt | llm
```


要使用这一链式架构，我们需要调用invoke函数，同时需要通过input_prompt参数插入问题：


```text
# 使用链式架构
basic_chain.invoke(
    {
        "input_prompt": "Hi! My name is Maarten. What is 1 + 1?",
    }
)
```


输出直接给出了响应，未生成任何不必要的词元。通过构建这样的链式架构，我们在后续调用LLM时，就无须每次都从头开始设计提示词模板。值得注意的是，与之前不同，本次示例并未禁用采样功能，因此你得到的实际输出可能会与示例存在差异。为更清晰地呈现流程机制，图7-6直观展示了采用单链架构时提示词模板与LLM的衔接关系。

![](https://wiki.suncaper.net/download/attachments/183666810/image-2025-7-10_22-24-14.png?version=1&modificationDate=1783262010916&api=v2)

此示例默认LLM需要特定的模板，但实际情况并非总是如此。例如OpenAI的GPT-3.5模型，其API已封装了底层模板处理逻辑。

提示词模板还可用于定义提示词中可能变化的其他参数。以企业命名场景为例，若需为各类产品重复输入同一个问题模板，效率将十分低下，此时可采用可复用提示词模板的方案：


```text
# 创建一个为企业生成名字的链式架构
template = "Create a funny name for a business that
sells {product}."
name_prompt = PromptTemplate(
    template=template,
    input_variables=["product"]
)
```


向链式架构添加提示词模板仅是提升LLM能力的第一步。本章将探讨多种为现有链式架构添加模块化组件的扩展方法，我们将从记忆机制入手。

## 二、多提示词链式结构

在前述示例中，我们构建了由提示词模板和LLM构成的单链架构。由于示例相对简单，LLM能够轻松处理提示词。然而，实际应用中存在更复杂的场景，往往需要设计冗长或结构精密的提示词，方能生成契合复杂需求的响应。

为此，我们可以将复杂的提示词拆解为若干可按顺序执行的子任务。这种方法虽然需要多次调用LLM，但通过使用更简单的提示词，结合中间输出，能够有效降低系统复杂度，如图7-7所示。

![](https://wiki.suncaper.net/download/attachments/183666810/image-2025-7-10_22-26-15.png?version=1&modificationDate=1783262010907&api=v2)

这种多提示词机制是前述单链架构的自然延伸。我们串联多个链式模块，让每个环节专注处理特定子任务，形成完整的处理流程。

以故事生成场景为例。若要生成包含标题、摘要、角色描述等复杂要素的故事，相比将所有信息压缩进一个提示词，更优的做法是将生成过程分解为可管理的阶段性任务。

以下案例可清晰说明这一机制。假设我们需要生成包含三个要素的故事：

- 标题
- 主要角色描述·
- 故事梗概

我们采用链式架构设计，用户仅需提供初始输入，系统即可按顺序生成所有要素。该流程如图7-8所示。

![](https://wiki.suncaper.net/download/attachments/183666810/image-2025-7-10_22-27-25.png?version=1&modificationDate=1783262010899&api=v2)

在具体实现中，我们使用LangChain框架处理首个组件——标题生成。作为整条链的起始点，这是唯一需要接收用户输入的组件。我们来定义提示词模板，其中summary变量表示用户输入，title变量表示输出。


```text
from langchain import LLMChain
# 创建一个链式架构来生成故事的标题
template = """<s><|user|>
Create a title for a story about {summary}. Only return the title.<|end|>
<|assistant|>"""
title_prompt = PromptTemplate(template=template, input_variables=["summary"])
title = LLMChain(llm=llm, prompt=title_prompt, output_key="title")
```


接下来我们通过一个实例直观展示这两个变量的作用：


```text
title.invoke({"summary": "a girl that lost her mother"})
```


我们已经得到了一个绝佳的故事标题！值得注意的是，我们可以看到输入(summary)与输出(title)的对应关系。接下来我们将生成第二个核心部分——角色描述。

我们结合故事梗概和先前生成的标题来生成这一部分。为了确保链式架构能正确调用这些组件，我们设计了一个包含{summary}和{title}占位符的新提示词模板：


```text
# 使用故事梗概和标题创建一个链式架构来生成角色描述
template = """<s><|user|>
Describe the main character of a story about {summary} with the title {title}.
Use only two sentences.<|end|>
<|assistant|>"""
character_prompt = PromptTemplate(
    template=template, input_variables=["summary", "title"]
)
character = LLMChain(llm=llm, prompt=character_prompt, output_key="character")
```


虽然目前我们可以手动利用character变量生成角色描述，但它最终将被整合到自动化链式架构中运行。

现在，我们创建最终组件，该组件将整合故事梗概、标题和角色描述，以生成剧情概要：


```text
# 使用故事梗概、标题和角色描述创建一个链式架构来生成故事
template = """<s><|user|>
Create a story about {summary} with the title {title}. The main character is:
{character}. Only return the story and it cannot be longer than one paragraph.
<|end|>
<|assistant|>"""
story_prompt = PromptTemplate(
    template=template, input_variables=["summary", "title", "character"]
)
story = LLMChain(llm=llm, prompt=story_prompt, output_key="story")
```


至此，我们已成功生成全部三个组件，接下来便可将它们连接整合，构建完整的链式架构：


```text
# 将三个组件组合在一起，创建完整的链式架构
llm_chain = title | character | story
```


我们可以沿用之前的示例来运行新构建的链式架构：


```text
llm_chain.invoke("a girl that lost her mother")
```


运行该链即可输出全部三个组件，仅需输入一个简短的提示词（即故事梗概）便可实现。将复杂问题拆解为多个子任务的另一个优势在于，我们能够独立调用各个组件，例如标题提取，使用单一提示词策略则难以实现此类精准调用。
