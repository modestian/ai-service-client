---
title: "03.使用生成式模型进行文本分类"
confluence_page_id: 183666719
confluence_url: https://wiki.suncaper.net/pages/viewpage.action?pageId=183666719
version: 1
updated_at: 2026-07-05T14:33:29.172Z
---
使用生成式语言模型（如 OpenAI 的 GPT 模型）进行分类，与我们迄今为止所做的工作略有不同。这些模型接收一些文本作为输入并生成文本，因此被恰当地命名为序列到序列模型。这与我们的任务特定模型形成鲜明对比，后者输出的是一个类别，如图 4-17 所示。

![](https://wiki.suncaper.net/download/attachments/183666719/image-2025-7-4_16-10-44.png?version=1&modificationDate=1783262009262&api=v2)

*图 4-17. 任务特定模型从词元序列生成数值，而生成式模型从词元序列生成词元序列。*

这些生成式模型通常在多种任务上进行训练，并且通常不会开箱即用地执行您的用例。例如，如果我们给一个生成式模型一篇影评而没有任何上下文，它不知道该怎么处理。

相反，我们需要帮助它理解上下文，并引导它得出我们想要的答案。如图 4-18 所示，这个引导过程主要通过您给模型的指令（或提示）来完成。迭代地改进您的提示以获得您偏好的输出，这被称为提示工程。

![](https://wiki.suncaper.net/download/attachments/183666719/image-2025-7-4_16-11-42.png?version=1&modificationDate=1783262009253&api=v2)

*图 4-18. 提示工程允许更新提示以改善模型生成的输出。*

在本节中，我们将演示如何利用不同类型的生成式模型来对我们的烂番茄数据集进行分类。

## 一、使用文本到文本转换 Transformer (T5)

在本书中，我们主要探讨仅编码器（表示）模型（如 BERT）和仅解码器（生成）模型（如 ChatGPT）。然而，正如第 1 章所讨论的，原始的 Transformer 架构实际上由一个编码器-解码器架构组成。与仅解码器模型一样，这些编码器-解码器模型是序列到序列模型，通常属于生成式模型的范畴。

一个利用这种架构的有趣模型家族是文本到文本转换 Transformer（Text-to-Text Transfer Transformer），即 T5 模型。如图 4-19 所示，其架构类似于原始的 Transformer，其中 12 个解码器和 12 个编码器堆叠在一起。⁷

![](https://wiki.suncaper.net/download/attachments/183666719/image-2025-7-4_16-14-37.png?version=1&modificationDate=1783262009241&api=v2)

*图 4-19. T5 架构类似于原始的 Transformer 模型，一个解码器-编码器架构。*

利用这种架构，这些模型首先使用掩码语言建模进行预训练。在训练的第一步中，如图 4-20 所示，预训练期间掩盖的不是单个词元，而是词元集合（或词元跨度）。

![](https://wiki.suncaper.net/download/attachments/183666719/image-2025-7-4_16-15-6.png?version=1&modificationDate=1783262009233&api=v2)

*图 4-20. 在训练的第一步，即预训练中，T5 模型需要预测可能包含多个词元的掩码。*

训练的第二步，即微调基础模型，才是真正神奇的地方。模型不是为某个特定任务进行微调，而是将每个任务都转换为一个序列到序列的任务并同时进行训练。如图 4-21 所示，这使得模型能够在多种任务上进行训练。

![](https://wiki.suncaper.net/download/attachments/183666719/image-2025-7-4_16-15-40.png?version=1&modificationDate=1783262009222&api=v2)

*图 4-21. 通过将特定任务转换为文本指令，T5 模型可以在微调期间在多种任务上进行训练。*

这种微调方法在论文“Scaling instruction-finetuned language models”中得到了扩展，该论文在微调期间引入了一千多个任务，这些任务更接近我们从 GPT 模型中了解到的指令。⁸ 这催生了 Flan-T5 模型家族，它们受益于这种广泛的任务多样性。

要使用这个预训练的 Flan-T5 模型进行分类，我们将首先通过 "text2text-generation" 任务加载它，这个任务通常是为这些编码器-解码器模型保留的：


```text
# 加载我们的模型
pipe = pipeline(
    "text2text-generation",
    model="google/flan-t5-small",
    device="cuda:0"
)
```


Flan-T5 模型有多种大小（flan-t5-small/base/large/xl/xxl），我们将使用最小的一种来加快速度。不过，您可以随意尝试更大的模型，看看是否能改善结果。

与我们的任务特定模型相比，我们不能只给模型一些文本就期望它输出情感。相反，我们必须指示模型这样做。

因此，我们在每个文档前加上提示“以下句子是正面的还是负面的？”：


```text
# 准备我们的数据
prompt = "Is the following sentence positive or negative? "
data = data.map(
    lambda example: {"t5": prompt + example['text']}
)
data

# 输出结果
DatasetDict({
 train: Dataset({
  features: ['text', 'label', 't5'],
  num_rows: 8530
 })
 validation: Dataset({
  features: ['text', 'label', 't5'],
  num_rows: 1066
 })
 test: Dataset({
  features: ['text', 'label', 't5'],
  num_rows: 1066
 })
})
```


创建更新后的数据后，我们可以像任务特定示例一样运行 pipeline：


```text
# 运行推理
y_pred = []
for output in tqdm(pipe(KeyDataset(data["test"], "t5")), total=len(data["test"])):
    text = output[0]["generated_text"]
    y_pred.append(0 if text == "negative" else 1)
```


由于这个模型生成文本，我们确实需要将文本输出转换为数值。输出词“negative”被映射为 0，而“positive”被映射为 1。

这些数值现在允许我们以之前相同的方式测试模型的质量：

```text


```


```text
evaluate_performance(data["test"]["label"], y_pred)

precision    recall  f1-score   support
Negative Review       0.83      0.85      0.84       533
Positive Review       0.85      0.83      0.84       533

       accuracy                           0.84      1066
      macro avg       0.84      0.84      0.84      1066
   weighted avg       0.84      0.84      0.84      1066
```


F1 分数为 0.84，很明显，这个 Flan-T5 模型为了解生成式模型的能力提供了一个极好的初步印象。

## 二、使用 ChatGPT 进行分类

尽管本书通篇关注开源模型，但语言 AI 领域的另一个主要组成部分是闭源模型；特别是 ChatGPT。

虽然原始 ChatGPT 模型（GPT-3.5）的底层架构没有公开，但我们可以从其名称中推断，它基于我们迄今为止在 GPT 模型中看到的仅解码器架构。幸运的是，OpenAI 分享了训练过程的概述，其中涉及一个重要组成部分，即偏好调整（preference tuning）。如图 4-22 所示，OpenAI 首先手动创建了针对输入提示（指令数据）的期望输出，并使用该数据创建了其模型的第一个变体。

![](https://wiki.suncaper.net/download/attachments/183666719/image-2025-7-4_16-18-15.png?version=1&modificationDate=1783262009213&api=v2)

*图 4-22. 手动标注的由指令（提示）和输出组成的数据被用于进行微调（指令微调）。*

OpenAI 使用生成的模型来产生多个输出，这些输出由人工从最好到最差进行排序。如图 4-23 所示，这种排序展示了对某些输出的偏好（偏好数据），并被用来创建其最终模型 ChatGPT。

![](https://wiki.suncaper.net/download/attachments/183666719/image-2025-7-4_16-18-37.png?version=1&modificationDate=1783262009207&api=v2)

*图 4-23. 手动排序的偏好数据被用来生成最终模型 ChatGPT。*

与指令数据相比，使用偏好数据的一个主要好处是它所代表的细微差别。通过展示一个“好”的输出和一个“更好”的输出之间的差异，生成模型学会了生成更符合人类偏好的文本。在第 12 章中，我们将探讨这些微调和偏好调整方法是如何工作的，以及您如何自己执行它们。

使用闭源模型的过程与我们迄今为止看到的开源示例有很大不同。我们不是加载模型，而是通过 OpenAI 的 API 访问模型。

在我们进入分类示例之前，您首先需要在 [https://oreil.ly/AEXvA](https://oreil.ly/AEXvA) 上创建一个免费账户，并在这里创建一个 API 密钥：[https://oreil.ly/lrTXl](https://oreil.ly/lrTXl)。完成之后，您就可以使用您的 API 与 OpenAI 的服务器通信了。

我们可以使用这个密钥来创建一个客户端：


```text
Generated python

import openai

# 创建客户端
client = openai.OpenAI(api_key="YOUR_KEY_HERE")
```


使用这个客户端，我们创建 chatgpt_generation 函数，它允许我们根据特定的提示、输入文档和所选模型生成一些文本：


```text
def chatgpt_generation(prompt, document, model="gpt-3.5-turbo-0125"):
    """根据提示和输入文档生成输出。"""
    messages=[
        {
            "role": "system",
            "content": "You are a helpful assistant."
        },
        {
            "role": "user",
            "content": prompt.replace("[DOCUMENT]", document)
        }
    ]
    chat_completion = client.chat.completions.create(
        messages=messages,
        model=model,
        temperature=0
    )
    return chat_completion.choices[0].message.content
```


接下来，我们需要创建一个模板来要求模型执行分类：


```text
# 定义一个提示模板作为基础
prompt = """Predict whether the following document is a positive
or negative movie review:
[DOCUMENT]
If it is positive return 1 and if it is negative return 0. Do not
give any other answers.
"""
# 使用 GPT 预测目标
document = "unpretentious , charming , quirky , original"
chatgpt_generation(prompt, document)
```


这个模板只是一个示例，可以根据您的需要进行更改。目前，我们保持尽可能的简单，以说明如何使用这样的模板。

在对可能很大的数据集使用此功能之前，务必始终跟踪您的使用情况。像 OpenAI 提供的外部 API，如果您执行大量请求，成本可能会迅速增加。在撰写本文时，使用 "gpt-3.5-turbo-0125" 模型运行我们的测试数据集成本为 3 美分，这在免费账户的额度内，但未来可能会发生变化。

>

**提示**
在处理外部 API 时，您可能会遇到速率限制错误。当您调用 API 的频率过高时，就会出现这些错误，因为一些 API 可能会限制您每分钟或每小时的使用速率。

为防止这些错误，我们可以实施几种重试请求的方法，包括一种称为指数退避（exponential backoff）的方法。它在每次遇到速率限制错误时执行一个短暂的休眠，然后重试失败的请求。如果再次失败，休眠时间将增加，直到请求成功或达到最大重试次数。

要在 OpenAI 中使用它，有一份很棒的指南可以帮助您入门。

接下来，我们可以对测试数据集中的所有评论运行此操作以获取其预测。如果您想为其他任务节省您的（免费）额度，可以跳过此步骤。


```text
# 如果您想节省（免费）额度，可以跳过此部分
predictions = [
    chatgpt_generation(prompt, doc)
    for doc in tqdm(data["test"]["text"])
]
```


与前面的例子一样，我们需要将输出从字符串转换为整数以评估其性能：


```text
# 提取预测
y_pred = [int(pred) for pred in predictions]

# 评估性能
evaluate_performance(data["test"]["label"], y_pred)

Use code with caution.PythonGenerated code

precision    recall  f1-score   support

Negative Review       0.87      0.97      0.92       533
Positive Review       0.96      0.86      0.91       533

       accuracy                           0.91      1066
      macro avg       0.92      0.91      0.91      1066
   weighted avg       0.92      0.91      0.91      1066
```


0.91 的 F1 分数已经让我们一窥那个将生成式 AI 带给大众的模型的性能。然而，由于我们不知道模型是在什么数据上训练的，我们不能轻易地使用这类指标来评估模型。据我们所知，它实际上可能已经在我们的数据集上训练过了！

在第 12 章中，我们将探讨如何在更通用的任务上评估开源和闭源模型。
