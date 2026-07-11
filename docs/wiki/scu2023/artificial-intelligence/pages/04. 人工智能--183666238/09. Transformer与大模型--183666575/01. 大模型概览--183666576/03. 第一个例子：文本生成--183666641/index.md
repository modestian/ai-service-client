---
title: "03. 第一个例子：文本生成"
confluence_page_id: 183666641
confluence_url: https://wiki.suncaper.net/pages/viewpage.action?pageId=183666641
version: 1
updated_at: 2026-07-05T14:33:27.716Z
---
使用语言模型的一个重要环节是选择合适的模型。寻找和下载大型语言模型（LLM）的主要来源是 **Hugging Face Hub**。Hugging Face 是著名的 **Transformers** 软件包背后的组织，多年来一直推动着语言模型的整体发展。顾名思义，该软件包正是基于我们在“语言AI近代史”一节中讨论过的 Transformer 框架构建的。

在撰写本文时，你可以在 Hugging Face 平台上找到超过 80 万个模型，涵盖了从大型语言模型和计算机视觉模型，到处理音频和表格数据的各类模型，用途极其广泛。在这里，你能找到几乎所有开源的 LLM。

虽然我们将在本书中探索各种模型，但让我们用一个生成式模型来开始编写第一行代码。在本书中，我们使用的主要生成式模型是 **Qwen1.5-0.5B-Chat**，这是一个非常小（仅5亿参数）但性能依然不错的模型。由于其极小的体积，该模型几乎可以在任何现代消费级设备上运行，甚至在没有独立显卡（GPU）的情况下，仅用 CPU 也能获得可接受的速度。如果你执行**量化**（一种我们将在第 7 章和第 12 章中进一步讨论的压缩技术），对硬件的要求会进一步降低。此外，该模型采用的许可证允许在满足特定条件的情况下用于商业目的，这为许多应用场景提供了便利！

请记住，新的、经过改进的 LLM 会被频繁发布。为确保本书内容不过时，大多数示例都设计为可以与任何 LLM 配合使用。我们也会在本书相关的代码仓库中重点介绍不同的模型供你尝试。

让我们开始吧！当你使用一个 LLM 时，通常会加载两个模型：

-

生成式模型本身


-

其底层的分词器 (tokenizer)


**分词器**负责在将输入文本送入生成式模型之前，将其分割成词元（token）。你可以在 Hugging Face 网站上找到分词器和模型，只需要传入相应的 ID 即可。在这个例子中，我们使用 **"Qwen/Qwen1.5-0.5B-Chat"** 作为模型的主要路径。

我们可以使用 transformers 库来加载分词器和模型。请注意，我们假设你有一块 NVIDIA GPU (device_map="cuda")，但你也可以选择其他设备。


```text
from transformers import AutoModelForCausalLM, AutoTokenizer

# 加载模型和分词器
model = AutoModelForCausalLM.from_pretrained(
    "Qwen/Qwen1.5-0.5B-Chat",
    device_map="cuda", # 如果没有GPU，可以改为 "cpu"
    torch_dtype="auto",
    trust_remote_code=True,
)
tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen1.5-0.5B-Chat")
```


运行这段代码会开始下载模型，根据你的网络连接情况，可能需要几分钟时间。

虽然现在我们已经足以开始生成文本，但 transformers 库中有一个很好的技巧可以简化这个过程，那就是 **transformers.pipeline**。它将模型、分词器和文本生成过程封装在一个单一的函数中：


```text
from transformers import pipeline

# 创建一个 pipeline
generator = pipeline(
    "text-generation",
    model=model,
    tokenizer=tokenizer,
    return_full_text=False, # 设置为 False，这样输出就不会包含你的原始输入
    max_new_tokens=500,     # 模型将生成的最大 token 数
    do_sample=False         # 设置为 False，模型将总是选择最可能的下一个 token
)
```


以下参数值得一提：

-

**return_full_text**
将其设置为 False 后，将不会返回你的提示，而只返回模型的输出。


-

**max_new_tokens**
模型将生成的最大词元数。通过设置一个限制，我们可以防止输出过长和冗余，因为有些模型可能会持续生成直到达到其上下文窗口的上限。


-

**do_sample**
模型是否使用采样策略来选择下一个词元。将其设置为 False 后，模型将总是选择最可能的下一个词元。在第 6 章中，我们将探讨几种可以为模型输出注入一些创造力的采样参数。


为了生成我们的第一段文本，让我们指示模型讲一个关于鸡的笑话。为了做到这一点，我们以一个字典列表的格式来构建提示，其中每个字典都与对话中的一个实体相关。我们的角色是 **"user"**，并使用 **"content"** 键来定义我们的提示：


```text
messages = [
    {"role": "user", "content": "生成一个大熊猫和小熊猫的笑话"}
]

# 生成输出
output = generator(messages)
print(output[0]["generated_text"])

# 输出
有一天，一只大熊猫和一只小熊猫在森林里玩。小熊猫说：“我比你大。” 大熊猫说：“我也比你大。” 小熊猫又说：“那我们来比赛谁先爬到树梢吧！” 大熊猫说：“好啊！不过我得先吃掉你。” 小熊猫说：“那我们就先吃掉你。” 大熊猫说：“好的！” 于是，他们开始比赛了。小熊猫先爬到了树梢，而大熊猫则慢悠悠地爬了下来。最后，小熊猫赢了。
```
