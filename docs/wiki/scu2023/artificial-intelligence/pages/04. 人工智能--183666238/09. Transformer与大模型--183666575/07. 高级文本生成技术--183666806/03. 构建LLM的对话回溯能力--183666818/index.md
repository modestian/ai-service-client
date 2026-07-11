---
title: "03. 构建LLM的对话回溯能力"
confluence_page_id: 183666818
confluence_url: https://wiki.suncaper.net/pages/viewpage.action?pageId=183666818
version: 1
updated_at: 2026-07-05T14:33:31.003Z
---
直接使用未经定制的LLM时，系统默认不具备对话记忆能力。即使在前序提示词中告知模型用户的姓名等信息，模型也无法在后续对话中记住这些信息。

我们通过先前构建的basic_chain实例来演示这一特性。首先向LLM输入个人信息：


```text
# 告诉LLM我们的名字
basic_chain.invoke({"input_prompt": "Hi! My name is Maarten. What is 1 + 1?"})
```


接下来，我们让模型重复我们提供的名字：


```text
# 接下来，让LLM重复这个名字
basic_chain.invoke({"input_prompt": "What is my name?"})
```


可见，LLM已经“忘记”我们告诉它的名字了。这种“健忘”特性源于其无状态设计——它们不会主动记忆任何先前的对话内容！如图7-9所示，与不具备记忆能力的LLM对话往往难以获得理想体验。

![](https://wiki.suncaper.net/download/attachments/183666818/image-2025-7-10_22-33-39.png?version=1&modificationDate=1783262011085&api=v2)

为了让这些模型具备状态记忆，我们可以在既有处理链路中引入特定类型的记忆模块。本节将重点介绍两种广泛应用于对话记忆保持的方法：·

- 对话缓冲区
- 对话摘要

## 一、对话缓冲区

赋予LLM记忆能力最直观的方式，就是通过历史对话内容唤醒其“回忆”​。如图7-10所示，具体实现方式是将完整的对话记录直接注入输入提示词。

![](https://wiki.suncaper.net/download/attachments/183666818/image-2025-7-10_22-34-29.png?version=1&modificationDate=1783262011075&api=v2)

在LangChain框架中，这种记忆机制被定义为ConversationBufferMemory。其实现需要我们对既有提示词系统进行改造，使其具备对话历史存储功能。

我们首先构建基础提示词模板：


```text
# 创建一个包含聊天历史的新的提示词模板
template = """<s><|user|>Current conversation:{chat_history}
{input_prompt}<|end|>
<|assistant|>"""
prompt = PromptTemplate(
    template=template,
    input_variables=["input_prompt", "chat_history"]
)
```


注意，我们还添加了一个输入变量chat_history。该变量用于在向LLM提问前存储对话历史。

接下来，创建LangChain的ConversationBufferMemory实例并将其关联到chat_history输入变量。ConversationBufferMemory能够完整记录我们与LLM的所有对话。

最后，我们将LLM核心模块、记忆系统与提示词模板整合为一条完整的链：


```text
from langchain.memory import ConversationBufferMemory
# 定义要使用的记忆类型
memory = ConversationBufferMemory(memory_key="chat_history")
# 将LLM、提示词和记忆串联在一起
llm_chain = LLMChain(
    prompt=prompt,
    llm=llm,
    memory=memory
)
```


为验证我们是否正确实现了该机制，可通过向LLM提出简单问题来构建对话历史记录：


```text
# 生成对话并问一个简单问题
llm_chain.invoke({"input_prompt": "Hi! My name is Maarten. What is 1 + 1?"})
```


你可以在text键中获取生成的文本内容，在input_prompt中查看输入提示词，并在chat_history中查阅聊天记录。请注意，由于这是我们首次使用该链式架构，因此聊天记录为空。接下来，我们将继续询问LLM是否记得我们所使用的名字。


```text
# LLM是否记得我们给出的名字？
llm_chain.invoke({"input_prompt": "What is my name?"})
```


通过为链式架构添加记忆能力，LLM能够利用对话历史回溯我们先前提供的名字。图7-11展示了这个功能更完善的增强型链式架构，体现了这一新增功能的实现原理。

![](https://wiki.suncaper.net/download/attachments/183666818/image-2025-7-10_22-37-43.png?version=1&modificationDate=1783262011067&api=v2)

## 二、窗口式对话缓冲区

在前述示例中，我们已经构建了一个具备记忆能力的聊天机器人。用户可与之持续对话，系统会完整记录所有历史交互内容。然而随着对话轮次增加，输入提示词的文本长度会持续增长，最终可能超出模型的词元限制。

控制上下文窗口的有效策略是仅保留最近k轮对话记录。LangChain框架提供的ConversationBufferWindowMemory组件，可精准配置输入提示词中包含的对话轮次数量：


```text
from langchain.memory import ConversationBufferWindowMemory
# 仅在记忆中保留最后两轮对话
memory = ConversationBufferWindowMemory(k=2, memory_key="chat_history")
# 将LLM、提示词和记忆串联在一起
llm_chain = LLMChain(
    prompt=prompt,
    llm=llm,
    memory=memory
)
```


在这种记忆机制下，我们可以设计一系列测试问题来验证模型会记忆哪些具体内容。首先从两轮对话展开分析：


```text
# 提出两个问题并在记忆中生成两次对话
llm_chain.predict(input_prompt="Hi! My name is Maarten and I am 33 years old.
What is 1 + 1?")
llm_chain.predict(input_prompt="What is 3 + 3?")
```


截至目前，所有交互记录均保存在chat_history中。值得注意的是，LangChain在底层实现中将这些对话记录保存为用户（标记为Human）与LLM（标记为AI）之间的交互信息。接下来，我们验证模型是否确实记住了我们给出的名字：


```text
# 检查模型是否记得我们给出的名字
llm_chain.invoke({"input_prompt":"What is my name?"})
```


通过text的输出结果可以看出，LLM准确记住了我们给出的名字。值得注意的是，此时聊天历史记录已根据前一个问题进行了更新。在新增一轮对话后，此时对话已达到三次。由于记忆机制仅保留最近两次对话内容，系统已不再保留首个提问的相关记忆。鉴于我们在初次交互时提供了年龄信息，现在我们验证LLM是否确实已忘记该信息：


```text
# 检查模型是否记得我们给的年龄
llm_chain.invoke({"input_prompt":"What is my age?"})
```


LLM无法得知我们的年龄，因为该信息并未存储在聊天记录中。虽然这种方法能缩小聊天记录的规模，但它仅能保留最近的几次对话，对于长期交流而言仍显不足。让我们进一步探讨如何对聊天记录进行摘要提炼。

## 三、对话摘要

正如前文所述，让LLM具备记忆对话的能力对良好交互体验至关重要。然而，使用ConversationBufferMemory时，对话内容会持续增长，并逐渐逼近模型的词元限制。尽管ConversationBufferWindowMemory能在一定程度上解决词元限制问题，但它仅保留最后k轮对话。

虽然采用更大上下文窗口的LLM是一个解决方案，但处理上下文词元仍需在生成响应前完成，这可能导致计算时间增加。为此，我们将介绍一种更复杂的技术方案——ConversationSummaryMemory。该技术会对完整对话记录进行摘要提炼，保留核心信息。

提炼摘要的过程由另一个LLM完成：该模型接收完整对话历史作为输入，并负责生成简明的摘要。使用外部LLM的显著优势在于，对话系统无须局限于单一模型。如图7-12所示，该流程通过两阶段处理实现。

![](https://wiki.suncaper.net/download/attachments/183666818/image-2025-7-10_22-41-40.png?version=1&modificationDate=1783262011059&api=v2)

这意味着每次向主LLM发起查询时，系统会执行两次模型调用：·

- 用户提示词处理
- 摘要提示词

生成要在LangChain中实现此功能，首先需要准备用于摘要的专用提示词模板：


```text
# 创建摘要提示词模板
summary_prompt_template = """<s><|user|>Summarize the conversations and update
with the new lines.
Current summary:
{summary}
new lines of conversation:
{new_lines}
New summary:<|end|>
<|assistant|>"""
summary_prompt = PromptTemplate(
    input_variables=["new_lines", "summary"],
    template=summary_prompt_template
)
```


在LangChain中运用ConversationSummaryMemory的实现逻辑与先前的示例大致相同，主要区别在于需要额外配置一个专门负责摘要任务的LLM。虽然本示例中对话摘要和用户提示词处理采用了同一个LLM，但在实际应用中，开发者完全可以选择较小规模的模型来执行摘要任务，这样既能保持语义理解能力，又可显著提升处理速度：


```text
from langchain.memory import ConversationSummaryMemory
# 定义我们将使用的记忆类型
memory = ConversationSummaryMemory(
    llm=llm,
    memory_key="chat_history",
    prompt=summary_prompt
)
# 将LLM、提示词和记忆串联在一起
llm_chain = LLMChain(
    prompt=prompt,
    llm=llm,
    memory=memory
)
```


构建完链式架构后，我们可以通过如下的简短对话测试其摘要功能：


```text
# 生成对话并询问名字
llm_chain.invoke({"input_prompt": "Hi! My name is Maarten. What is 1 + 1?"})
llm_chain.invoke({"input_prompt": "What is my name?"})
```


在每轮对话结束后，链式架构会对截至当前轮次的对话内容进行摘要提炼。请注意，首轮对话是通过在chat_history中创建对话描述来实现摘要提炼的。

随着对话的持续进行，系统会在每轮对话结束后自动生成摘要，并适时补充新增信息：


```text
# 检查是否已对到目前为止的所有内容进行了摘要提炼
llm_chain.invoke({"input_prompt": "What was the first question I asked?"})
```


当用户提出新问题时，LLM随即更新摘要，将先前的对话纳入其中，正确推断出了最初的问题。要获取最新摘要，只需查看之前创建的记忆变量即可：


```text
# 查看到目前为止的摘要内容
memory.load_memory_variables({})
```


这个更为复杂的链式架构如图7-13所示，该架构整合了前述附加功能。

![](https://wiki.suncaper.net/download/attachments/183666818/image-2025-7-10_22-45-15.png?version=1&modificationDate=1783262011051&api=v2)

通过提炼摘要可以有效压缩聊天记录长度，避免在LLM推理过程中消耗过多词元。不过这种方法存在两个局限：首先，原始问题信息未直接保留于聊天历史中，模型需要依赖上下文进行推测；其次，系统需要对同一LLM进行两次调用（分别用于响应提示词和摘要）​，这会增加计算时延。

我们通常需要在响应速度、记忆容量和准确率之间寻求平衡。ConversationBufferMemory虽然响应迅速，但会占用大量词元；而ConversationSummaryMemory虽然处理较慢，却能释放词元供后续使用。表7-1详细列举了我们当前研究的记忆类型的优缺点。

表7-1：不同记忆类型的优缺点对比。

![](https://wiki.suncaper.net/download/attachments/183666818/image-2025-7-10_22-46-1.png?version=1&modificationDate=1783262011044&api=v2)
