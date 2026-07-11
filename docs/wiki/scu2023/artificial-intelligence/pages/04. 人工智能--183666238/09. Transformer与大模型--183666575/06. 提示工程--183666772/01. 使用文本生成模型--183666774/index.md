---
title: "01. 使用文本生成模型"
confluence_page_id: 183666774
confluence_url: https://wiki.suncaper.net/pages/viewpage.action?pageId=183666774
version: 1
updated_at: 2026-07-05T14:33:29.989Z
---
在开始学习提示工程的基础知识之前，了解文本生成模型的基础知识至关重要。我们如何选择模型？是使用专有模型还是开源模型？如何控制生成的输出？这些问题将作为我们使用文本生成模型的起点。

## 一、选择文本生成模型

选择文本生成模型首先需要在专有模型和开源模型之间做出选择。虽然专有模型通常性能更好，但在本书中我们更多关注开源模型，因为它们提供了更强的灵活性，且可以免费使用。图6-1展示了一些具有影响力的基础模型，这些LLM在海量文本数据上进行了预训练，通常会针对特定应用进行微调。

![](https://wiki.suncaper.net/download/attachments/183666774/image-2025-7-10_21-0-44.png?version=1&modificationDate=1783262010160&api=v2)

这些基础模型经过微调，已经产生了数百甚至数千个模型，每种模型在特定任务上的表现各有千秋。选择使用哪个模型可能是一项艰巨的任务。我们建议从小型基础模型开始。因此，我们继续使用Phi-3-mini，它有38亿个参数，可以在显存容量不超过8 GB的设备上运行。总的来说，从小模型逐步扩展到大模型的学习体验通常比反之更顺畅。较小的模型不仅是入门的绝佳选择，还为后续进阶到更大的模型奠定了坚实的基础。

## 二、加载文本生成模型

正如前几章所述，加载模型最直接的方法是使用transformers库:


```text
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline
# 加载模型和分词器
model = AutoModelForCausalLM.from_pretrained(
    "microsoft/Phi-3-mini-4k-instruct",
    device_map="cuda",
    torch_dtype="auto",
    trust_remote_code=True,
)
tokenizer = AutoTokenizer.from_pretrained("microsoft/Phi-3-mini-4k-instruct")
# 创建流水线
pipe = pipeline(
    "text-generation",
    model=model,
    tokenizer=tokenizer,
    return_full_text=False,
    max_new_tokens=500,
    do_sample=False,
)
```


与前几章相比，本章将更深入地探讨提示词模板的开发和使用。为了说明这一点，让我们回顾一下第1章的例子，当时我们要求LLM讲一个关于熊猫的笑话：


```text
# 提示词
messages = [
    {"role": "user", "content": "Create a funny joke about panda."}
]
# 生成输出
output = pipe(messages)
print(output[0]["generated_text"])
```


在底层，transformers.pipeline首先将我们的消息转换为特定的提示词模板。我们可以通过访问底层分词器来探索这个过程：


```text
# 应用提示词模板
prompt = pipe.tokenizer.apply_chat_template(messages, tokenize=False)
print(prompt)

# 结果
<s><|user|>
Create a funny joke about chickens.<|end|>
<|assistant|>
```


你可能还记得我们在第2章学习的特殊词元<|user|>和<|assistant|>。这个提示词模板（如图6-2所示）是模型训练期间使用的。它不仅提供了对话中“谁说了什么”的信息，还可以通过<|end|>词元指示模型应该在何时停止生成文本。这个提示词会直接传递给LLM并一次性处理完毕。

![](https://wiki.suncaper.net/download/attachments/183666774/image-2025-7-10_21-8-11.png?version=1&modificationDate=1783262010133&api=v2)

在下一章中，我们将自定义这个模板的某些部分。在本章中，我们可以使用transformers.pipeline来帮助我们处理聊天模板。接下来，让我们探索如何控制模型的输出。

## 三、控制模型输出

除了提示工程，我们还可以通过调整模型参数来控制输出类型。下面我们来介绍一下最常用的模型参数：temperature和top_p。

模型参数控制着输出的随机性。LLM令人兴奋的技术特点之一是，它能够为完全相同的提示词生成不同的响应。每当LLM需要生成一个词元时，它都会为每个可能的词元分配一个可能性分数。

如图6-3所示，在句子“I am driving a...”​（我正在开……）中，a后面接词元car（车）或truck（卡车）的可能性通常比接词元elephant（大象）要大。然而，生成elephant的可能性仍然存在，只是要小得多。

![](https://wiki.suncaper.net/download/attachments/183666774/image-2025-7-10_21-11-20.png?version=1&modificationDate=1783262010077&api=v2)

在加载模型时，我们特意设置了do_sample=False，以确保输出具有一定的一致性。这意味着模型不会进行采样，只会选择最可能的下一个词元。然而，要使用temperature和top_p参数，我们需要设置do_sample=True。

**temperature**

temperature（温度）决定生成文本的随机性或创造性。它定义了选择本来不太可能出现的词元的概率。其基本原理是，temperature为0时每次都会生成相同的响应，因为它总是选择可能性最大的词。如图6-4所示，较高的temperature值允许生成可能性更小的词。

![](https://wiki.suncaper.net/download/attachments/183666774/image-2025-7-10_21-12-28.png?version=1&modificationDate=1783262010066&api=v2)

因此，较高的temperature（如0.8）通常会产生更多样化的输出，而较低的temperature（如0.2）会产生更具确定性的输出。你可以在流水线中这样使用temperature：


```text
# 使用较高的温度
output = pipe(messages, do_sample=True, temperature=1)
print(output[0]["generated_text"])
```


**top_p**

top-p采样，也称为核采样(nucleus sampling)，是一种控制LLM可以考虑哪些词元子集（核）的采样技术。它会考虑概率最高的若干词元，直到达到其累积概率限制。如果我们将top_p设置为0.1，模型会从概率最高的词元开始考虑，直到这些词元的累积概率达到0.1。如果我们将top_p设置为1，模型会考虑所有词元。如图6-5所示，降低top_p值会减少LLM考虑的词元数量，通常会生成“更具确定性”的输出；而提高top_p值则允许LLM从更多词元中进行选择，从而生成“更具创造性”的输出。

![](https://wiki.suncaper.net/download/attachments/183666774/image-2025-7-10_21-13-57.png?version=1&modificationDate=1783262010057&api=v2)

同样，top_k参数精确控制LLM可以考虑的词元数量。如果你将其值更改为100，LLM将只考虑可能性最大的前100个词元。你可以在流水线中这样使用top_p：


```text
# 使用较高的top_p
output = pipe(messages, do_sample=True, top_p=1)
print(output[0]["generated_text"])
```


如表6-1所示，这些参数允许用户在创造性（高temperature和高top_p）和可预测性（低temperature和低top_p）之间进行调节。

![](https://wiki.suncaper.net/download/attachments/183666774/image-2025-7-10_21-15-4.png?version=1&modificationDate=1783262010049&api=v2)
