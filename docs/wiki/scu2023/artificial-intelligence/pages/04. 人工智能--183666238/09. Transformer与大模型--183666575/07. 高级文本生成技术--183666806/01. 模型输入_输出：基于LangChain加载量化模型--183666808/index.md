---
title: "01. 模型输入/输出：基于LangChain加载量化模型"
confluence_page_id: 183666808
confluence_url: https://wiki.suncaper.net/pages/viewpage.action?pageId=183666808
version: 1
updated_at: 2026-07-05T14:33:30.785Z
---
在利用LangChain扩展LLM能力之前，需先完成模型加载。延续前几章的惯例，我们仍选用Phi-3模型，但本次将采用其GGUF变体版本。该版本通过量化技术对原始模型进行压缩，有效减少了LLM参数存储所需的位数。位，也称比特(bit)，即由一系列0和1组成的二进制编码，用于表示数值。位数越多，能够表示的数值范围就越广，但相应地，就需要更多的内存空间来存储（如图7-2所示）​。

![](https://wiki.suncaper.net/download/attachments/183666808/image-2025-7-10_22-14-9.png?version=1&modificationDate=1783262010816&api=v2)

量化技术通过减少表示LLM参数所需的位数，在尽可能保留原始信息完整性的前提下实现模型压缩。尽管该过程会带来轻微精度损失，但能显著提升运算速度、降低显存占用，且模型准确性与原始版本基本持平。

我们通过一个类比来说明量化原理：当被询问当前时间时，回答“14时16分”虽是正确答案，但并非绝对精确。​“14时16分12秒”则更为准确，但在实际场景中，这种秒级精度往往没有必要。量化过程与此类似——它通过舍弃次要精度信息（如秒）​，保留关键特征信息（如时和分）​，在信息完整性与存储效率之间取得平衡。

第12章将深入探讨量化的技术原理。如果你希望更为形象、直观地理解量化，推荐大家同时参考本书作者Maarten的文章“A Visual Guide to Quantization”​。当前阶段需要明确的是：我们将采用16位版本的Phi-3模型。

通常建议选择至少4位量化的模型，此类方案能够在压缩效率与准确率之间达到最佳平衡。尽管存在3位甚至2位的量化模型，但其性能损失较为明显，这种情况下更推荐选用高精度的更小的模型。

首先访问Phi-3-mini-4k-instruct-gguf模型下载页面，注意其中包含不同位宽的版本文件。我们选择的FP16模型代表16位基础版本：


```text
!wget https://huggingface.co/microsoft/Phi-3-mini-4k-instruct-gguf/resolve/main/Phi-3-mini-4k-instruct-fp16.gguf
```


我们使用llama-cpp-python结合LangChain加载GGUF文件：


```text
from langchain import LlamaCpp
# 注意确保模型路径在你的系统上是正确的
llm = LlamaCpp(
    model_path="Phi-3-mini-4k-instruct-fp16.gguf",
    n_gpu_layers=-1,
    max_tokens=500,
    n_ctx=2048,
    seed=42,
    verbose=False
)
```


在LangChain框架中，开发者可调用invoke函数生成模型的输出结果：


```text
llm.invoke("Hi! My name is Maarten. What is 1 + 1?")
```


遗憾的是，我们并未获得任何输出结果。正如前文章节所述，Phi-3需要采用特定的提示词模板。相较于使用transformers库的示例，我们需要显式地应用该模板。为了避免每次在LangChain中使用Phi-3时重复复制与粘贴模板，我们可以借助LangChain的核心功能之一——“链”来实现流程优化。本章所有示例均支持用任意LLM运行。这意味着在学习过程中，你可以选择Phi-3、GPT、Llama 3或其他任何模型进行实践[插图]。我们将默认采用Phi-3模型，但鉴于技术的快速演进，建议关注更新迭代的模型版本。你可通过Open LLM Leaderboard（开源LLM排行榜）遴选最适合实际需求的模型。

若你缺乏本地运行LLM的硬件条件，可考虑使用在线服务ChatGPT进行实验：


```text
from langchain.chat_models import ChatOpenAI
# 创建基于聊天的LLM
chat_model = ChatOpenAI(openai_api_key="MY_KEY")
```
