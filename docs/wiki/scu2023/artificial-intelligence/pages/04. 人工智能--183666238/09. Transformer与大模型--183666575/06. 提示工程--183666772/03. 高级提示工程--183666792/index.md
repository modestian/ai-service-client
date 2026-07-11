---
title: "03. 高级提示工程"
confluence_page_id: 183666792
confluence_url: https://wiki.suncaper.net/pages/viewpage.action?pageId=183666792
version: 1
updated_at: 2026-07-05T14:33:30.392Z
---
从表面上看，创建一个好的提示词似乎很简单，只需要提出一个具体的问题，做到准确，添加一些示例就可以了。然而，提示工程实际上可能会很快变得很复杂，在使用LLM时，这个环节常常被低估。在这里，我们将介绍几种构建提示词的高级技术，从构建复杂提示词的迭代工作流开始，到使用一连串的LLM获得更好的结果。最终，我们甚至会讲到高级推理技术。

## 一、提示词的潜在复杂性

正如我们在6.2节中探讨的那样，提示词通常由多个组件组成。在我们的第一个示例中，提示词包含了指令、数据和输出指示器。如前所述，提示词并不限于这三个组件，你可以根据需要构建任意复杂的提示词。

这些高级组件可以很快让提示词变得相当复杂。一些常见的组件如下。

**角色定位**

描述LLM应该扮演什么角色。例如，如果你想问一个关于天体物理学的问题，可以使用“你是一位天体物理学专家”​。

**指令**

任务本身。指令应该尽可能具体，避免留下太大的解释空间。

**上下文**

描述问题或任务背景的附加信息。它回答了“为什么提出这个指令”这样的问题。

**格式**

LLM输出生成文本的格式。如果不指定格式，LLM会自行决定格式，这在自动化系统中会造成麻烦。

**受众**

生成文本的目标对象。这也描述了输出的水平。在教育目的下，使用ELI5（Explain likeI'm 5，​“向5岁的孩子解释”​）通常很有帮助。

**语气**

LLM在生成文本中应该使用的语气。如果你要给老板写一封正式的邮件，你肯定不想使用非正式的语气。

**数据**

与任务本身相关的主要数据。为了进一步说明，我们扩展之前的分类提示词，使用上述所有组件，如图6-11所示。

![](https://wiki.suncaper.net/download/attachments/183666792/image-2025-7-10_21-26-4.png?version=1&modificationDate=1783262010456&api=v2)


这个复杂的提示词展示了提示词的模块化特性。我们可以自由地添加和删除组件，并判断它们对输出的影响。如图6-12所示，我们可以逐步构建提示词，探索每次更改的效果。

![](https://wiki.suncaper.net/download/attachments/183666792/image-2025-7-10_21-26-28.png?version=1&modificationDate=1783262010447&api=v2)

这些变化不仅限于简单地添加或删除组件。正如我们之前在首因效应和近因效应中看到的那样，它们的顺序也会影响LLM输出的质量。换句话说，在为你的应用场景寻找最佳提示词时，实验是至关重要的。在提示工程中，我们本质上是在进行一个迭代的实验循环。

亲自动手试一试，在复杂提示词的基础上添加、删除部分组件，观察它对所生成输出的影响。你很快就会注意到哪些组件值得保留。你可以将自己的数据添加到data变量中：


```text
# 提示词的组件
persona = "You are an expert in Large Language models. You excel at breaking down
complex papers into digestible summaries.\n"
instruction = "Summarize the key findings of the paper provided.\n"
context = "Your summary should extract the most crucial points that can help
researchers quickly understand the most vital information of the paper.\n"
data_format = "Create a bullet-point summary that outlines the method. Follow this
up with a concise paragraph that encapsulates the main results.\n"
audience = "The summary is designed for busy researchers that quickly need to grasp the newest trends in Large Language Models.\n"
tone = "The tone should be professional and clear.\n"
text = "MY TEXT TO SUMMARIZE"
data = f"Text to summarize: {text}"
# 完整提示词（删除和添加片段以查看它对输出的影响）
query = persona + instruction + context + data_format + audience + tone + data
```


我们可以添加各种组件，包括创意性组件，比如情感刺激（例如，​“这对我的职业生涯非常重要”）​。提示工程的乐趣之一在于，你可以尽可能发挥创造力，探索哪些组件的组合最适合你的应用场景。在开发适合你自己需求的格式时，几乎没有限制。

从某种意义上说，这是在对LLM所学习的内容以及它如何响应某些提示词进行逆向工程。然而，请注意，某些提示词在不同的模型上效果不同，因为这些模型的训练数据不一样，或者它们的训练目标各异。

## 二、上下文学习：提供示例

在前面的章节中，我们尝试准确描述LLM应该做什么。虽然准确和具体的描述有助于LLM理解用例，但我们可以更进一步：与其描述任务，为什么不直接展示任务呢？我们可以为LLM提供我们想要完成的目标任务的具体示例。这通常被称为上下文学习(in-context learning)，其中，我们为模型提供正确的示例。

如图6-13所示，根据向LLM展示的示例数量，上下文学习可以有多种形式。零样本提示不使用示例，单样本提示使用一个示例，少样本提示使用两个或更多示例。

![](https://wiki.suncaper.net/download/attachments/183666792/image-2025-7-10_21-28-20.png?version=1&modificationDate=1783262010436&api=v2)

我们相信“一例胜千言”​。这些示例直接展示了LLM应该实现什么以及如何实现。

我们可以用一个简单的例子来说明这种方法，这个例子来自描述该方法的原始论文。提示词的目标是生成一个包含虚构词的句子。为了提高生成句子的质量，我们可以向生成模型展示一个包含虚构词的句子的示例。

为此，我们需要区分用户(user)的问题和模型(assistant)提供的答案。我们还展示了如何使用模板处理这种交互：


```text
# 使用虚构词的单个句子示例
one_shot_prompt = [
    {
        "role": "user",
        "content": "A 'Gigamuru' is a type of Japanese musical instrument. An example of a sentence that uses the word Gigamuru is:"
    },
    {
        "role": "assistant",
        "content": "I have a Gigamuru that my uncle gave me as a gift. I love to play it at home."
    },
    {
        "role": "user",
        "content": "To 'screeg' something is to swing a sword at it. An example of a sentence that uses the word screeg is:"
    }
]
print(tokenizer.apply_chat_template(one_shot_prompt, tokenize=False))
```


提示词展示了区分user和assistant的必要性。如果我们不这样做，就会看起来像是在自言自语。通过这些交互，我们可以生成如下输出：


```text
# 生成输出
outputs = pipe(one_shot_prompt)
print(outputs[0]["generated_text"])
```


它正确生成了回答！与所有提示词组件一样，单样本或少样本提示并不是提示工程的终极解决方案。我们可以将它作为组件，进一步增强我们给出的描述。通过随机采样，模型仍然可以“选择”忽略指令。

## 三、链式提示：分解问题

在前面的例子中，我们探讨了将提示词分解成模块化组件以提高LLM的性能。虽然这种方法适用于许多场景，但对于高度复杂的提示词或应用场景可能并不可行。

除了在提示词内部分解问题，我们还可以在提示词之间这样做。本质上，我们是将一个提示词的输出作为下一个提示词的输入，从而创建一个连续的交互链来解决我们的问题。

为了说明这一点，假设我们想要使用LLM基于一些产品特征创建产品名称、口号和销售宣传语。我们可以要求LLM一次性完成这些任务，但这里我们将问题分解成几个部分。

如图6-14所示，我们得到一条流水线：首先创建产品名称，然后将其与产品特征结合起来作为输入来创建口号，最后使用特征、产品名称和口号来创建销售宣传语。

![](https://wiki.suncaper.net/download/attachments/183666792/image-2025-7-10_21-30-57.png?version=1&modificationDate=1783262010429&api=v2)

链式提示技术让LLM能够在每个独立问题上投入更多时间，而不是一次性解决整个问题。让我们用一个小例子来说明这一点。首先，我们为一个聊天机器人创建名称和口号：


```text
# 为产品创建名称和口号
product_prompt = [
    {"role": "user", "content": "Create a name and slogan for a chatbot that leverages LLMs."}
]
outputs = pipe(product_prompt)
product_description = outputs[0]["generated_text"]
print(product_description)
```


然后，我们可以使用生成的输出作为LLM的输入来生成销售宣传语：


```text
# 基于产品名称和口号生成销售宣传语
sales_prompt = [
    {"role": "user", "content": f"Generate a very short sales pitch for the
 following product: '{product_description}'"}
]
outputs = pipe(sales_prompt)
sales_pitch = outputs[0]["generated_text"]
print(sales_pitch)
```


虽然我们需要调用两次模型，但这样做的一个重要优势是我们可以为每次调用设置不同的参数。例如，名称和口号所需的词元数量相对较少，而宣传语可以更长。

这种方法可以用于多种场景。

**响应验证**

让LLM对之前生成的输出进行二次检查。

**并行提示**

并行创建多个提示词，最后合并结果。例如，让多个LLM并行生成多个食谱，然后使用组合结果创建购物清单。

**写故事**

通过将问题分解成多个组件来利用LLM写书或故事。比如，先写一个概要，再发展人物角色，接着构建叙事节奏，然后深入创作对话。

在下一章中，我们将自动化这个过程，解决简单的LLM链带来的局限性。我们将把其他技术组件串联在一起，如记忆、工具等。在此之前，接下来的一节将进一步探讨链式提示的理念，介绍更复杂的链式提示方法，如自洽性、思维链和思维树。
