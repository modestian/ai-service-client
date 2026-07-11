---
title: "03. LLM的内部机制"
confluence_page_id: 183666664
confluence_url: https://wiki.suncaper.net/pages/viewpage.action?pageId=183666664
version: 1
updated_at: 2026-07-05T14:33:28.282Z
---
既然我们已经对词元化（tokenization）和嵌入（embeddings）有了概念，就可以深入探讨语言模型，看看它是如何工作的。在本章中，我们将了解 Transformer 语言模型工作原理的一些核心思想。我们的重点将放在文本生成模型上，以便能对生成式大语言模型（generative LLM）有更深入的了解。

我们将探讨相关概念，并提供一些代码示例来加以演示。让我们从加载一个语言模型开始，并通过声明一个流水线（pipeline）为文本生成做好准备。在初次阅读时，您可以先跳过代码，专注于理解所涉及的概念。再次阅读时，这些代码将帮助您开始应用这些概念。


```text
import torch
 from transformers import
 AutoModelForCausalLM, AutoTokenizer,
pipeline
 # 加载模型和分词器
 tokenizer = AutoTokenizer.from_pretrained("microsoft/Phi-3-mini-4k-instruct")
 model = AutoModelForCausalLM.from_pretrained(
 "microsoft/Phi-3-mini-4k-instruct",
 device_map="cuda",
 torch_dtype="auto",
 trust_remote_code=
 True
 ,
 )
 # 创建一个流水线
 generator = pipeline(
 "text-generation",
 model=model,
 tokenizer=tokenizer,
 return_full_text=
 False
 ,
max_new_tokens=50,
 do_sample=
 False
 ,
 )
```


# 一、Transformer 模型概述

让我们从对模型进行宏观概述开始探索，然后我们将看到自 2017 年 Transformer 模型问世以来，后续的研究工作是如何对其进行改进的。

## 1.1、训练好的 Transformer LLM 的输入与输出

理解 Transformer LLM 行为最常见的方式是，将其想象成一个接收文本输入并生成文本响应的软件系统。一旦一个足够大的“文本输入-文本输出”模型在足够大的高质量数据集上进行训练，它就能够生成令人印象深刻且实用的输出。图 3-1 展示了使用这样一个模型来撰写一封电子邮件。

![](https://wiki.suncaper.net/download/attachments/183666664/image-2025-7-4_15-3-2.png?version=1&modificationDate=1783262008733&api=v2)

*图 3-1. 在高层抽象中，Transformer LLM 接收一个文本提示，并输出生成的文本。*

模型并非在一次操作中生成所有文本；实际上它是一次只生成一个词元（token）。图 3-2 展示了响应输入提示的四个词元生成步骤。每一步词元生成都是模型的一次前向传播（forward pass）（这是机器学习领域的说法，意思是输入进入神经网络，流经其所需的计算，并在计算图的另一端产生输出）。

![](https://wiki.suncaper.net/download/attachments/183666664/image-2025-7-4_15-3-23.png?version=1&modificationDate=1783262008724&api=v2)

*图 3-2. Transformer LLM 一次只生成一个词元，而不是一次性生成全部文本。*

在每生成一个词元后，我们会通过将输出的词元附加到输入提示的末尾来调整下一次生成的输入提示。我们可以在图 3-3 中看到这一点。

![](https://wiki.suncaper.net/download/attachments/183666664/image-2025-7-4_15-3-43.png?version=1&modificationDate=1783262008715&api=v2)

*图 3-3. 输出的词元被附加到提示中，然后这个新文本再次被提供给模型，进行另一次前向传播以生成下一个词元。*

这为我们提供了一个更准确的模型图景，即它仅仅是根据输入提示来预测下一个词元。围绕神经网络的软件基本上是以循环方式运行它，以顺序地扩展生成的文本，直至完成。

在机器学习中，有一个专门的词用来描述那些利用自己早期预测来进行后期预测的模型（例如，模型生成的第一个词元被用来生成第二个词元）。它们被称为**自回归（autoregressive）模型**。这就是为什么你会听到文本生成 LLM 被称为自回归模型的原因。这通常用于区分文本生成模型和像 BERT 这样的文本表示模型，后者不是自回归的。

当我们使用 LLM 生成文本时，底层发生的就是这种自回归的、逐词元生成的过程，如下所示：


```text
prompt = "Write an email apologizing to Sarah for the tragic
gardening mishap. Explain how it happened."
 output = generator(prompt)
 print(output[0]['generated_text'])
```


这将生成以下文本：


```text
Solution 1:
Subject: My Sincere Apologies for the Gardening Mishap
 Dear Sarah,
 I hope this message finds you well. I am writing to express my
deep
```


我们可以看到模型从主题开始写邮件。它突然停止是因为达到了我们通过设置 max_new_tokens 为 50 个词元所建立的限制。如果我们增加这个值，它将继续生成直到邮件写完。

## 1.2、前向传播的组成部分

除了循环之外，两个关键的内部组件是分词器和语言模型头（LM head）。图 3-4 显示了这些组件在系统中的位置。我们在上一章中看到，分词器如何将文本分解为一系列词元 ID，这些 ID 随后成为模型的输入。

分词器之后是神经网络：一个由多个 Transformer 模块（Transformer blocks）堆叠而成，负责所有处理工作。这个堆栈之后是 LM 头，它将堆栈的输出转换为关于下一个最可能词元的概率得分。

![](https://wiki.suncaper.net/download/attachments/183666664/image-2025-7-4_15-5-42.png?version=1&modificationDate=1783262008707&api=v2)

*图 3-4. 一个 Transformer LLM 由一个分词器、一个 Transformer 模块堆栈和一个语言模型头组成。*

回顾第二章，分词器包含一个词元表——即分词器的词汇表（vocabulary）。模型为词汇表中的每个词元都有一个关联的向量表示（词元嵌入）。图 3-5 展示了一个拥有 50,000 个词元的模型的词汇表和相关的词元嵌入。

![](https://wiki.suncaper.net/download/attachments/183666664/image-2025-7-4_15-6-3.png?version=1&modificationDate=1783262008698&api=v2)

*图 3-5. 分词器拥有一个包含 50,000 个词元的词汇表。模型拥有与这些词元相关联的嵌入。*

计算的流程遵循从上到下的箭头方向。对于每个生成的词元，处理过程会按顺序流经堆栈中的每个 Transformer 模块一次，然后到达 LM 头，最终输出下一个词元的概率分布，如图 3-6 所示。

![](https://wiki.suncaper.net/download/attachments/183666664/image-2025-7-4_15-6-19.png?version=1&modificationDate=1783262008689&api=v2)

*图 3-6. 在前向传播结束时，模型会为词汇表中的每个词元预测一个概率得分。*

LM 头本身是一个简单的神经网络层。它是可以附加到 Transformer 模块堆栈上的多种可能的“头”之一，用以构建不同类型的系统。其他类型的 Transformer 头包括序列分类头和词元分类头。

我们可以通过简单地打印模型变量来显示层的顺序。对于这个模型，我们有：


```text
Phi3ForCausalLM(
 (model): Phi3Model(
 (embed_tokens): Embedding(32064, 3072, padding_idx=32000)
 (embed_dropout): Dropout(p=0.0, inplace=
 False
 )
 (layers): ModuleList(
 (0-31): 32 x Phi3DecoderLayer(
 (self_attn): Phi3Attention(
 (o_proj): Linear(in_features=3072, out_features=3072,
bias=
 False
 )
 (qkv_proj): Linear(in_features=3072,
out_features=9216, bias=
 False
 )
 (rotary_emb): Phi3RotaryEmbedding()
 )
 (mlp): Phi3MLP(
 (gate_up_proj): Linear(in_features=3072,
out_features=16384, bias=
 False
 )
 (down_proj): Linear(in_features=8192,
out_features=3072, bias=
 False
 )
          (activation_fn): SiLU()
        )
        (input_layernorm): Phi3RMSNorm()
        (resid_attn_dropout): Dropout(p=0.0, inplace=
 False
 )
        (resid_mlp_dropout): Dropout(p=0.0, inplace=
 False
 )
        (post_attention_layernorm): Phi3RMSNorm()
      )
    )
    (norm): Phi3RMSNorm()
  )
  (lm_head): Linear(in_features=3072, out_features=32064,
bias=
 False
 )
 )
```


观察这个结构，我们可以注意到以下亮点：

-

这向我们展示了模型的各种嵌套层。模型的主体部分被标记为 model，其后是 lm_head。


-

在 Phi3Model 模型内部，我们看到了嵌入矩阵 embed_tokens 及其维度。它有 32,064 个词元，每个词元的向量大小为 3,072。


-

暂时跳过 dropout 层，我们可以看到下一个主要组件是 Transformer 解码层堆栈。它包含 32 个类型为 Phi3DecoderLayer 的模块。


-

这些 Transformer 模块中的每一个都包含一个注意力层和一个前馈神经网络（也称为 mlp 或多层感知机）。我们将在本章后面更详细地介绍这些内容。


-

最后，我们看到 lm_head 接收一个大小为 3,072 的向量，并输出一个与模型所知词元数量相等的向量。该输出是每个词元的概率得分，帮助我们选择输出词元。


## 1.3、从概率分布中选择单个词元（采样/解码）

在处理结束时，模型的输出是词汇表中每个词元的概率得分，正如我们之前在图 3-6 中所见。从概率分布中选择单个词元的方法称为**解码策略**。图 3-7 展示了在一个例子中，这如何导致选择了“Dear”这个词元。

最简单的解码策略是总是选择概率得分最高的词元。在实践中，对于大多数用例，这往往不会产生最佳的输出。一个更好的方法是增加一些随机性，有时选择概率第二或第三高的词元。这里的想法基本上是根据概率得分从概率分布中进行采样，正如统计学家会说的那样。

对于图 3-7 中的例子，这意味着如果“Dear”这个词元有 40% 的概率成为下一个词元，那么它就有 40% 的机会被选中（而不是像贪心搜索那样，因为它得分最高而直接选择它）。因此，通过这种方法，所有其他词元都有机会根据其得分被选中。

![](https://wiki.suncaper.net/download/attachments/183666664/image-2025-7-4_15-7-35.png?version=1&modificationDate=1783262008681&api=v2)

*图 3-7. 模型前向传播后概率最高的词元。我们的解码策略通过基于概率进行采样来决定输出哪个词元。*

每次都选择得分最高的词元称为**贪心解码（greedy decoding）**。如果你在 LLM 中将 temperature 参数设置为零，就会发生这种情况。我们将在第六章中讨论 temperature 的概念。

让我们更仔细地看看演示这个过程的代码。在这个代码块中，我们将输入词元通过模型，然后通过 lm_head：


```text
prompt = "The capital of France is"
 # 对输入提示进行分词
 input_ids = tokenizer(prompt, return_tensors="pt").input_ids
 # 将输入词元转移到 "cuda" 设备
 input_ids = input_ids.to("cuda")
 # 获取 lm_head 之前的模型输出
 model_output = model.model(input_ids)
 # 获取 lm_head 的输出
 lm_head_output = model.lm_head(model_output[0])
```


现在，lm_head_output 的形状是 [1, 6, 32064]。我们可以使用 lm_head_output[0,-1] 来访问最后生成的词元的概率得分，它在批量维度（batch dimension）上使用索引 0；索引 –1 获取序列中的最后一个词元。这现在是一个包含所有 32,064 个词元概率得分的列表。我们可以获取得分最高的词元 ID，然后将其解码以得到生成的输出词元的文本：


```text
token_id = lm_head_output[0,-1].argmax(-1)
 tokenizer.decode(token_id)

在这种情况下，结果是：

Paris
```


## 1.4、并行词元处理和上下文大小

Transformer 最引人注目的特性之一是，与之前语言处理中的神经网络架构相比，它们更适合并行计算。在文本生成中，当我们观察每个词元是如何被处理时，我们对此有了初步的认识。我们从上一章知道，分词器会将文本分解为词元。然后，每个输入词元都流经其自己的计算路径（这至少是一个很好的初步直觉）。我们可以在图 3-8 中看到这些单独的处理轨道或流。

![](https://wiki.suncaper.net/download/attachments/183666664/image-2025-7-4_15-8-50.png?version=1&modificationDate=1783262008672&api=v2)

*图 3-8. 每个词元都通过其自己的计算流进行处理（在注意力步骤中它们之间会有一些交互，我们稍后会看到）。*

当前的 Transformer 模型对于它们能一次性处理多少个词元有限制。这个限制被称为模型的**上下文长度**。一个具有 4K 上下文长度的模型只能处理 4K 个词元，并且只会有 4K 个这样的处理流。

每个词元流都以一个输入向量开始（嵌入向量和一些位置信息；我们将在本章后面讨论位置嵌入）。在流的末尾，另一个向量作为模型处理的结果出现，如图 3-9 所示。

![](https://wiki.suncaper.net/download/attachments/183666664/image-2025-7-4_15-9-12.png?version=1&modificationDate=1783262008662&api=v2)

*图 3-9. 每个处理流都接收一个向量作为输入，并产生一个相同大小的最终结果向量（通常称为模型维度）。*

对于文本生成，只有最后一个流的输出结果被用来预测下一个词元。该输出向量是 LM 头在计算下一个词元概率时的唯一输入。

你可能想知道，如果我们丢弃了除最后一个词元之外所有词元的输出，为什么还要费力计算所有的词元流。答案是，先前数据流的计算是必需的，并且在计算最终数据流时会被使用到。是的，我们没有使用它们的最终输出向量，但我们在 Transformer 模块的注意力机制中使用了较早的输出（在每个 Transformer 模块中）。

如果你正在跟随代码示例，回想一下 lm_head 的输出形状是 [1, 6, 32064]。这是因为它的输入形状是 [1, 6, 3072]，这是一个包含一个输入字符串的批次，该字符串包含六个词元，每个词元都由一个大小为 3,072 的向量表示，这对应于经过 Transformer 模块堆栈后的输出向量。

我们可以访问这些矩阵并通过打印来查看它们的维度：


```text
model_output[0].shape

输出：
torch.Size([1, 6, 3072])
```


同样，我们可以打印 LM 头的输出：


```text
lm_head_output.shape

输出：

torch.Size([1, 6, 32064])
```


## 1.5、通过缓存键和值来加速生成

回想一下，在生成第二个词元时，我们只是将输出词元附加到输入中，然后再次通过模型进行一次前向传播。如果我们让模型能够缓存先前计算的结果（特别是一些在注意力机制中的特定向量），我们就不再需要重复计算先前数据流了。这时唯一需要的计算是针对最后一个数据流的。这是一种称为**键值（kv）缓存**的优化技术，它显著加快了生成过程。键（Keys）和值（values）是注意力机制的核心组成部分，我们将在本章后面看到。

图 3-10 显示了在生成第二个词元时，由于我们缓存了先前数据流的结果，只有一个处理流是活跃的。

![](https://wiki.suncaper.net/download/attachments/183666664/image-2025-7-4_15-10-51.png?version=1&modificationDate=1783262008652&api=v2)

*图 3-10. 在生成文本时，缓存先前词元的计算结果很重要，而不是一遍又一遍地重复相同的计算。*

在 Hugging Face Transformers 中，缓存是默认启用的。我们可以通过将 use_cache 设置为 False 来禁用它。我们可以通过请求一次长文本生成，并分别计时有缓存和无缓存的生成时间，来看到速度上的差异：


```text
prompt = "Write a very long email apologizing to Sarah for the
tragic gardening mishap. Explain how it happened."
 # 对输入提示进行分词
 input_ids = tokenizer(prompt, return_tensors="pt").input_ids
 input_ids = input_ids.to("cuda")
```


然后我们计时使用缓存生成 100 个词元需要多长时间。我们可以在 Jupyter 或 Colab 中使用 %%timeit 魔术命令来计时执行所需的时间（它会多次运行命令并取平均值）：

```text


```


```text
%%timeit -n 1
 # 生成文本
 generation_output = model.generate(
 input_ids=input_ids,
 max_new_tokens=100,
 use_cache=
 True
 )
```


在带有 T4 GPU 的 Colab 上，这需要 4.5 秒。然而，如果我们禁用缓存，需要多长时间呢？


```text
%%timeit -n 1
 # 生成文本
 generation_output = model.generate(
 input_ids=input_ids,
 max_new_tokens=100,
 use_cache=
 False
 )
```


结果是 21.8 秒。一个巨大的差异。事实上，从用户体验的角度来看，即使是四秒的生成时间，对于一个盯着屏幕等待模型输出的用户来说，也往往是很长的时间。这就是为什么 LLM API 会在模型生成输出词元时以流式方式传输它们，而不是等待整个生成过程完成。

## 1.6、Transformer 模块内部

我们现在可以讨论绝大多数处理发生的地方：Transformer 模块。如图 3-11 所示，Transformer LLM 由一系列 Transformer 模块组成（在原始 Transformer 论文中通常是 6 个，在许多大型 LLM 中则超过一百个）。每个模块处理其输入，然后将其处理结果传递给下一个模块。

![](https://wiki.suncaper.net/download/attachments/183666664/image-2025-7-4_15-12-36.png?version=1&modificationDate=1783262008636&api=v2)

*图 3-11. Transformer LLM 的大部分处理发生在一系列 Transformer 模块内部，每个模块将其处理结果作为输入传递给后续模块。*

一个 Transformer 模块（图 3-12）由两个相继的组件组成：

1.

**注意力层**主要负责从其他输入词元和位置中整合相关信息。


1.

**前馈层**容纳了模型的大部分处理能力。


**![](https://wiki.suncaper.net/download/attachments/183666664/image-2025-7-4_15-13-2.png?version=1&modificationDate=1783262008622&api=v2)**

*图 3-12. 一个 Transformer 模块由一个自注意力层和一个前馈神经网络组成。*

## 1.7、前馈神经网络概览

一个简单的例子可以帮助我们直观地理解前馈神经网络：如果我们向一个语言模型传递简单的输入“The Shawshank”，期望它会生成“Redemption”作为最可能的下一个词（指 1994 年的电影）。

前馈神经网络（在所有模型层中共同作用）是这些信息的来源，如图 3-13 所示。当模型成功地在一个庞大的文本档案库（其中包含许多对“The Shawshank Redemption”的提及）上进行训练以建模语言时，它学习并存储了使其能成功完成此任务的信息（和行为）。

![](https://wiki.suncaper.net/download/attachments/183666664/image-2025-7-4_15-13-30.png?version=1&modificationDate=1783262008614&api=v2)

*图 3-13. Transformer 模块的前馈神经网络组件可能完成了模型的大部分记忆和插值工作。*

一个 LLM 要成功训练，需要记忆大量信息。但它不仅仅是一个大型数据库。记忆只是生成令人印象深刻文本的配方中的一个成分。模型能够使用同样的机制在数据点和更复杂的模式之间进行插值，从而实现泛化——这意味着在它过去未见过且不在其训练数据集中的输入上也能表现良好。

>

**注意**

当你使用一个现代商业 LLM 时，你得到的输出并不是前面提到的严格意义上的“语言模型”的输出。将“The Shawshank”传递给像 GPT-4 这样的聊天 LLM 会产生如下输出：

"The Shawshank Redemption" is a 1994 film directed by Frank Darabont and is based on the novella "Rita Hayworth and Shawshank Redemption" written by Stephen King. ...etc.

这是因为原始语言模型（如 GPT-3）对人们来说很难正确使用。因此，语言模型会经过指令微调（instruction-tuning）以及基于人类偏好和反馈的微调，以使其输出符合人们的期望。

## 1.8、注意力层概览

为了正确地建模语言，上下文至关重要。仅基于前一个词元的简单记忆和插值作用有限。我们知道这一点，因为这是在神经网络出现之前构建语言模型的主要方法之一（参见 Daniel Jurafsky 和 James H. Martin 的《语音与语言处理》第三章“N-gram 语言模型”）。

注意力是一种帮助模型在处理特定词元时整合上下文的机制。思考以下提示：

“The dog chased the squirrel because it”（狗追松鼠因为它）

为了让模型预测“it”后面会是什么，它需要知道“it”指的是什么。它指的是狗还是松鼠？

在一个训练好的 Transformer LLM 中，注意力机制会做出这个判断。注意力将上下文中的信息添加到“it”这个词元的表示中。我们可以在图 3-14 中看到一个简单的版本。

![](https://wiki.suncaper.net/download/attachments/183666664/image-2025-7-4_15-14-4.png?version=1&modificationDate=1783262008607&api=v2)

*图 3-14. 自注意力层从先前的位置整合相关信息，以帮助处理当前词元。*

模型这样做是基于从训练数据集中看到和学到的模式。也许之前的句子也提供了更多线索，例如，将狗称为“she”，从而明确“it”指的是松鼠。

### 1.8.1、Attention is all you need

值得更深入地探讨注意力机制。该机制最精简的版本如图 3-15 所示。它显示了多个词元位置进入注意力层；最后一个是当前正在处理的位置（粉色箭头）。注意力机制作用于该位置的输入向量。它将上下文中的相关信息整合到它为该位置产生的输出向量中。

![](https://wiki.suncaper.net/download/attachments/183666664/image-2025-7-4_15-15-24.png?version=1&modificationDate=1783262008599&api=v2)

*图 3-15. 对注意力的一个简化框架：一个输入序列和一个正在处理的当前位置。由于我们主要关心这个位置，该图展示了一个输入向量和一个根据注意力机制整合了序列中先前元素信息的输出向量。*

注意力机制涉及两个主要步骤：

1.

一种为每个先前输入词元与当前正在处理的词元（在粉色箭头中）的相关性打分的方法。


1.

使用这些分数，我们将来自不同位置的信息组合成一个单一的输出向量。


图 3-16 展示了这两个步骤。

![](https://wiki.suncaper.net/download/attachments/183666664/image-2025-7-4_15-15-42.png?version=1&modificationDate=1783262008591&api=v2)

*图 3-16. 注意力由两个主要步骤组成：为每个位置进行相关性评分，然后根据这些分数整合信息。*

为了赋予 Transformer 更广泛的注意力能力，注意力机制被复制并并行执行多次。这些并行的注意力应用中的每一个都构成一个**注意力头（attention head）**。这增加了模型对输入序列中复杂模式的建模能力，这些模式需要同时关注不同的模式。

图 3-17 直观地展示了注意力头如何并行运行，其前有一个信息拆分的步骤，其后有一个整合所有头结果的步骤。

![](https://wiki.suncaper.net/download/attachments/183666664/image-2025-7-4_15-16-7.png?version=1&modificationDate=1783262008583&api=v2)

*图 3-17. 通过并行执行多次注意力，我们获得了更好的 LLM，从而增加了模型关注不同类型信息的能力。*

### 1.8.2、注意力是如何计算的

让我们看看在一个注意力头内部，注意力是如何计算的。
在开始计算之前，让我们观察以下几点作为起始位置：

-

注意力层（对于一个生成式 LLM）正在为单个位置处理注意力。


-

该层的输入是：

  -

当前位置或词元的向量表示。


  -

先前词元的向量表示。


-

目标是为当前位置生成一个新的表示，该表示整合了来自先前词元的相关信息：

  -

例如，如果我们正在处理句子“Sarah fed the cat because it”中的最后一个位置，我们希望“it”能代表猫——所以注意力将“cat”的信息融入到表示中。


-

训练过程会产生三个投影矩阵，它们生成了在此计算中相互作用的组件：

  -

一个**查询（query）**投影矩阵


  -

一个**键（key）**投影矩阵


  -

一个**值（value）**投影矩阵


图 3-18 显示了在注意力计算开始前所有这些组件的起始位置。为简单起见，我们只看一个注意力头，因为其他头的计算方式相同，只是使用它们各自的投影矩阵。

![](https://wiki.suncaper.net/download/attachments/183666664/image-2025-7-4_15-17-8.png?version=1&modificationDate=1783262008574&api=v2)

*图 3-18. 在开始自注意力计算之前，我们有该层的输入以及用于查询、键和值的投影矩阵。*

注意力计算首先将输入与投影矩阵相乘，以创建三个新矩阵。这些被称为**查询（queries）**、**键（keys）**和**值（values）**矩阵。这些矩阵包含了输入词元的信息，这些信息被投影到三个不同的空间中，以帮助执行注意力的两个步骤：

1.

相关性评分


1.

整合信息


图 3-19 展示了这三个新矩阵，以及这三个矩阵的最后一行如何与当前位置相关联，而其上方的行则与先前位置相关联。

![](https://wiki.suncaper.net/download/attachments/183666664/image-2025-7-4_15-18-5.png?version=1&modificationDate=1783262008558&api=v2)

*图 3-19. 注意力是通过查询、键和值矩阵的相互作用来实现的。这些矩阵是通过将层的输入与投影矩阵相乘产生的。*

### 1.8.3、自注意力：相关性评分

在生成式 Transformer 中，我们一次生成一个词元。这意味着我们一次处理一个位置。因此，这里的注意力机制只关心这一个位置，以及如何从其他位置提取信息来为这个位置提供信息。

注意力的相关性评分步骤是通过将当前位置的**查询向量**与**键矩阵**相乘来完成的。这会产生一个分数，表明每个先前的词元有多相关。将该结果通过一个 **softmax** 操作可以使这些分数归一化，使它们的总和为 1。图 3-20 显示了此计算产生的相关性分数。

![](https://wiki.suncaper.net/download/attachments/183666664/image-2025-7-4_15-18-38.png?version=1&modificationDate=1783262008548&api=v2)

*图 3-20. 对先前词元的相关性评分是通过将与当前位置关联的查询与键矩阵相乘来完成的。*

### 1.8.4、自注意力：整合信息

现在我们有了相关性分数，我们将与每个词元相关联的**值向量**乘以该词元的分数。将这些结果向量相加，就产生了该注意力步骤的输出，如图 3-21 所示。

![](https://wiki.suncaper.net/download/attachments/183666664/image-2025-7-4_15-19-12.png?version=1&modificationDate=1783262008536&api=v2)

*图 3-21. 注意力通过将先前位置的相关性分数乘以它们各自的值向量来整合相关信息。*

## 2、Transformer 架构的近期改进

自 Transformer 架构发布以来，已经有大量工作致力于改进它并创建更好的模型。这涵盖了在更大数据集上进行训练、对训练过程和学习率进行优化，同时也扩展到了架构本身。在撰写本文时，原始 Transformer 的许多思想仍然没有改变。有一些架构思想已被证明是有价值的。它们为 Llama 2 等近期 Transformer 模型的性能做出了贡献。在本章的最后一部分，我们将回顾 Transformer 架构的一些重要近期发展。

## 2.1、更高效的注意力

研究社区最关注的领域是 Transformer 的注意力层。这是因为注意力计算是该过程中计算成本最高的部分。

### 2.1.1、局部/稀疏注意力

随着 Transformer 模型越来越大，像稀疏注意力（“Generating long sequences with sparse transformers”）和滑动窗口注意力（“Longformer: The long-document transformer”）等思想为注意力计算的效率提供了改进。

稀疏注意力限制了模型可以关注的先前词元的上下文范围，我们可以在图 3-22 中看到这一点。

![](https://wiki.suncaper.net/download/attachments/183666664/image-2025-7-4_15-21-15.png?version=1&modificationDate=1783262008507&api=v2)

*图 3-22. 局部注意力通过只关注少量先前位置来提升性能**。***

GPT-3 是一个采用了这种机制的模型。但它并非对所有的 Transformer 模块都使用这种机制——如果模型只能看到少量先前的词元，生成质量会大幅下降。GPT-3 架构交织使用了全注意力和高效注意力的 Transformer 模块。因此，Transformer 模块在全注意力（例如，第 1 和第 3 块）和稀疏注意力（例如，第 2 和第 4 块）之间交替。

为了展示不同类型的注意力，请看图 3-23，它显示了不同注意力机制的工作方式。每个图都显示了在处理当前词元（深蓝色）时可以关注哪些先前的词元（浅蓝色）。

![](https://wiki.suncaper.net/download/attachments/183666664/image-2025-7-4_15-20-35.png?version=1&modificationDate=1783262008516&api=v2)

*图 3-23. 全注意力与稀疏注意力。图 3-24 解释了颜色编码。（来源：“Generating long sequences with sparse transformers”。）*

每一行对应一个正在被处理的词元。颜色编码指示了模型在处理深蓝色单元格中的词元时能够关注哪些词元。图 3-24 更清晰地描述了这一点。

![](https://wiki.suncaper.net/download/thumbnails/183666664/image-2025-7-4_15-21-34.png?version=1&modificationDate=1783262008498&api=v2)

*图 3-24. 注意力图显示了哪个词元正在被处理，以及注意力机制允许它关注哪些先前的词元。*

这张图也显示了解码器 Transformer 模块（构成大多数文本生成模型）的自回归特性；它们只能关注先前的词元。这与 BERT 形成对比，后者可以关注两侧（因此 BERT 中的 B 代表双向 Bidirectional）。

### 2.1.2、多查询与分组查询注意力

Transformer 最近一个更高效的注意力调整是分组查询注意力（grouped-query attention，GQA；“GQA: Training generalized multi-query transformer models from multi-head checkpoints”），Llama 2 和 3 等模型都使用了这种方法。图 3-25 展示了这些不同类型的注意力，下一节将继续解释它们。

![](https://wiki.suncaper.net/download/attachments/183666664/image-2025-7-4_15-22-30.png?version=1&modificationDate=1783262008491&api=v2)

*图 3-25. 不同类型注意力的比较：原始的多头注意力、分组查询注意力和多查询注意力（来源：“Fast transformer decoding: One write-head is all you need”）。*

分组查询注意力建立在多查询注意力（“Fast transformer decoding: One write-head is all you need”）之上。这些方法通过减小相关矩阵的大小来提高大型模型的推理可扩展性。

### 2.1.3、优化注意力：从多头到多查询再到分组查询

本章前面我们展示了 Transformer 论文如何描述多头注意力。《图解 Transformer》详细讨论了如何使用查询、键和值矩阵来进行注意力操作。图 3-26 显示了每个“注意力头”如何为给定输入计算其自身独特的查询、键和值矩阵。

多查询注意力优化这一点的方法是在所有头之间共享键和值矩阵。因此，每个头唯一的矩阵将是查询矩阵，如图 3-27 所示。

![](https://wiki.suncaper.net/download/attachments/183666664/image-2025-7-4_15-22-59.png?version=1&modificationDate=1783262008482&api=v2)

*图 3-26. 注意力是使用查询、键和值矩阵进行的。在多头注意力中，每个头都有这些矩阵的独特版本。*

*![](https://wiki.suncaper.net/download/attachments/183666664/image-2025-7-4_15-23-19.png?version=1&modificationDate=1783262008473&api=v2)*

*图 3-27. 多查询注意力通过在所有注意力头之间共享键和值矩阵，提供了一种更高效的注意力机制。*

然而，随着模型规模的增长，这种优化可能会过于严苛，我们可以承受使用多一点内存来提高模型质量。这就是分组查询注意力发挥作用的地方。它不是将键和值矩阵的数量削减到每种一个，而是允许我们使用更多（但少于头的数量）。图 3-28 显示了这些分组以及每组注意力头如何共享键和值矩阵。

![](https://wiki.suncaper.net/download/attachments/183666664/image-2025-7-4_15-23-53.png?version=1&modificationDate=1783262008464&api=v2)

*图 3-28. 分组查询注意力牺牲了多查询注意力的一点效率，以换取质量上的巨大提升，它允许多个共享的键/值矩阵组；每个组都有其各自的注意力头集合。*

### 2.1.4、Flash **Attention**

Flash Attention 是一种流行的方法和实现，它为在 GPU 上训练和推理 Transformer LLM 提供了显著的速度提升。它通过优化在 GPU 的共享内存（SRAM）和高带宽内存（HBM）之间加载和移动的值来加速注意力计算。这在论文“FlashAttention: Fast and memory-efficient exact attention with IO-awareness”和随后的“FlashAttention-2: Faster attention with better parallelism and work partitioning”中有详细描述。

## 2.2、Transformer 模块

回想一下，Transformer 模块的两个主要组件是注意力层和前馈神经网络。一个更详细的模块视图还会揭示我们在图 3-29 中看到的残差连接和层归一化操作。

![](https://wiki.suncaper.net/download/attachments/183666664/image-2025-7-4_15-24-55.png?version=1&modificationDate=1783262008454&api=v2)

*图 3-29. 来自原始 Transformer 论文的 Transformer 模块。*

在撰写本文时，最新的 Transformer 模型仍然保留了主要组件，但进行了一些调整，我们可以在图 3-30 中看到。

我们在这个版本的 Transformer 模块中看到的一个不同之处是，归一化发生在注意力和前馈层之前。据报道，这可以减少所需的训练时间（请阅读：“On layer normalization in the Transformer architecture”）。这里的另一个归一化改进是使用 RMSNorm，它比原始 Transformer 中使用的 LayerNorm 更简单、更高效（请阅读：“Root mean square layer normalization”）。最后，与原始 Transformer 的 ReLU 激活函数不同，像 SwiGLU（在“GLU Variants Improve Transformer”中描述）这样的新变体现在更为常见。

![](https://wiki.suncaper.net/download/attachments/183666664/image-2025-7-4_15-25-25.png?version=1&modificationDate=1783262008434&api=v2)

*图 3-30. 2024 年代的 Transformer（如 Llama 3）的 Transformer 模块具有一些调整，如预归一化和使用分组查询注意力及旋转位置嵌入优化的注意力。*

### 2.2.1 位置嵌入 (RoPE)

自原始 Transformer 以来，位置嵌入一直是关键组件。它们使模型能够跟踪序列/句子中词元/单词的顺序，这是语言中不可或缺的信息来源。在过去几年提出的许多位置编码方案中，旋转位置嵌入（rotary positional embeddings，或“RoPE”，在“RoFormer: Enhanced Transformer with rotary position embedding”中引入）尤其值得指出。

原始 Transformer 论文和一些早期变体具有绝对位置嵌入，其本质上是将第一个词元标记为位置 1，第二个标记为位置 2……等等。这些可以是静态方法（其中位置向量使用几何函数生成）或学习方法（其中模型训练在学习过程中为它们分配值）。当我们将模型规模扩大时，这些方法会带来一些挑战，这要求我们寻找提高其效率的方法。

例如，高效训练具有大上下文的模型的一个挑战是，训练集中的许多文档比该上下文短得多。将整个（比如说）4K 的上下文分配给一个短的 10 个词的句子会很低效。因此，在模型训练期间，文档被打包到训练批次的每个上下文中，如图 3-31 所示。

![](https://wiki.suncaper.net/download/attachments/183666664/image-2025-7-4_15-26-5.png?version=1&modificationDate=1783262008418&api=v2)

*图 3-31. 打包（Packing）是有效地将短训练文档组织到上下文中的过程。它包括在单个上下文中组合多个文档，同时最小化上下文末尾的填充。*

通过阅读“Efficient sequence packing without cross-contamination: Accelerating large language models without impacting performance”和观看“Introducing packed BERT for 2X training speed-up in natural language processing”中的精彩视觉效果，了解更多关于打包的信息。

位置嵌入方法必须适应这一点和其他实际考虑。例如，如果文档 50 从位置 50 开始，那么如果我们告诉模型第一个词元是第 50 号，我们就会误导模型，这会影响其性能（因为它会假设存在先前的上下文，而实际上早期的词元属于模型应该忽略的另一个不相关的文档）。

与在正向传播开始时添加的静态、绝对嵌入不同，旋转嵌入是一种编码位置信息的方法，它能捕获绝对和相对的词元位置信息。它基于在其嵌入空间中旋转向量的思想。在正向传播中，它们被添加在注意力步骤中，如图 3-32 所示。

![](https://wiki.suncaper.net/download/attachments/183666664/image-2025-7-4_15-26-27.png?version=1&modificationDate=1783262008409&api=v2)

*图 3-32. 旋转嵌入应用于注意力步骤中，而不是在正向传播的开始。*

在注意力过程中，位置信息被专门混合到查询和键矩阵中，就在我们将它们相乘进行相关性评分之前，如图 3-33 所示。

![](https://wiki.suncaper.net/download/attachments/183666664/image-2025-7-4_15-26-51.png?version=1&modificationDate=1783262008402&api=v2)

*图 3-33. 旋转位置嵌入在自注意力的相关性评分步骤之前，被添加到词元的表示中。*

### 3.3.4、其他架构实验和改进

Transformer 的许多调整都在持续地被提出和研究。“A Survey of Transformers”强调了几个主要方向。Transformer 架构也在不断地适应 LLM 之外的领域。计算机视觉是 Transformer 架构研究发生很多的领域（参见：“Transformers in vision: A survey”和“A survey on vision transformer”）。其他领域包括机器人学（参见：“Open X-Embodiment: Robotic learning datasets and RT-X models”）和时间序列（参见：“Transformers in time series: A survey”）。
