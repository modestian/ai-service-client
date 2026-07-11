---
title: "03. 使用QLoRA进行指令微调"
confluence_page_id: 183666939
confluence_url: https://wiki.suncaper.net/pages/viewpage.action?pageId=183666939
version: 1
updated_at: 2026-07-05T14:33:33.067Z
---
在了解了QLoRA的工作原理后，我们将这些知识付诸实践。在本节中，我们将使用QLoRA微调Llama的一个完全开源且规模较小的版本——TinyLlama，使其能够遵循指令。我们可以将这个模型视为基座模型或预训练模型，它经过了语言建模训练，但还不能遵循指令。

## 一、模板化指令数据

为了让LLM遵循指令，我们需要准备遵循对话模板的指令数据。如图12-19所示，这个对话模板能够区分LLM生成的内容和用户生成的内容。

![](https://wiki.suncaper.net/download/attachments/183666939/image-2025-7-13_15-34-31.png?version=1&modificationDate=1783262013095&api=v2)

我们选择使用这个对话模板来展示所有示例，因为TinyLlama的对话版本使用了相同的格式。我们使用的数据是UltraChat数据集的一个小子集[插图]。这个数据集是原始UltraChat数据集的过滤版本，包含近20万条用户与LLM之间的对话。

首先创建一个函数format_prompt来确保对话遵循这个模板。


```text
from transformers import AutoTokenizer
from datasets import load_dataset
# 加载分词器以使用其对话模板
template_tokenizer = AutoTokenizer.from_pretrained(
    "TinyLlama/TinyLlama-1.1BChat-v1.0"
)
def format_prompt(example):
    """利用TinyLlama使用的<|user|>模板格式化提示词"""
    # 格式化回答
    chat = example["messages"]
    prompoptimt = template_tokenizer.apply_chat_template(chat, tokenize=False)
    return {"text": prompt}
# 加载数据并利用TinyLlama使用的模板进行格式化
dataset = (
    load_dataset("HuggingFaceH4/ultrachat_200k", split="test_sft")
      .shuffle(seed=42)
      .select(range(3_000))
)
dataset = dataset.map(format_prompt)
```


## 二、模型量化

现在我们有了数据，可以开始加载模型了。我们将应用QLoRA中的Q（量化）​，并使用bitsandbytes包将预训练模型压缩为4位表示。

我们可以在BitsAndBytesConfig中定义量化方案。我们将遵循原始QLoRA论文中的步骤，用4位精度加载模型(load_in_4bit)，并使用标准化的浮点数表示(bnb_4bit_quant_type)和双重量化(bnb_4bit_use_double_quant)。


```text
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
model_name = "TinyLlama/TinyLlama-1.1B-intermediate-step-1431k-3T"
# 4位量化配置——QLoRA中的Q
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,  # 用4位精度加载模型
    bnb_4bit_quant_type="nf4",  # 量化类型
    bnb_4bit_compute_dtype="float16",  # 计算数据类型
    bnb_4bit_use_double_quant=True,  # 应用嵌套量化
)
# 在GPU上加载要训练的模型
model = AutoModelForCausalLM.from_pretrained(
    model_name,
    device_map="auto",
    # 普通SFT可以忽略此设置
    quantization_config=bnb_config,
)
model.config.use_cache = False
model.config.pretraining_tp = 1
# 加载Llama分词器
tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
tokenizer.pad_token = "<PAD>"
tokenizer.padding_side = "left"
```


这种量化方法可以在保持大部分原始权重精度的同时减小原始模型的大小。量化后，加载模型只需要约1 GB显存。相比之下，不进行量化则需要约4 GB显存。请注意，在微调过程中，显存需求会增加，因此仅有加载模型所需的约1 GB显存是不够的。

## 三、LoRA配置

下面需要使用peft库定义LoRA配置，这代表微调过程的超参数：


```text
from peft import LoraConfig, prepare_model_for_kbit_training, get_peft_model
# 准备LoRA配置
peft_config = LoraConfig(
    lora_alpha=128,  # LoRA缩放
    lora_dropout=0.1,  # LoRA层的dropout
    r=64,  # 秩
    bias="none",
    task_type="CAUSAL_LM",
    target_modules= # 目标层
     ["k_proj", "gate_proj", "v_proj", "up_proj", "q_proj", "o_proj", "down_proj"]
)
# 准备用于训练的模型
model = prepare_model_for_kbit_training(model)
model = get_peft_model(model, peft_config)
```


- **r**: 压缩矩阵的秩（回顾图12-13）​。增大这个值会使压缩矩阵变大，从而降低压缩率，进而提高模型的表示能力。该参数的值通常在4和64之间。
- **lora_alpha**: 控制添加到原始权重的变化量。本质上，它平衡了原始模型的知识与新任务的知识。经验法则是将该参数的值设置为r值的两倍。
- **target_modules**: 控制哪些层作为目标。LoRA过程可以选择忽略特定层，如特定的投影层。这可以加快训练速度，但会降低性能，反之亦然。

调整以上参数是很有价值的实验，可以帮助你直观地理解哪些值有效，哪些值无效。你可以在Sebastian Raschka的Ahead of AI中找到关于LoRA微调的更多实用技巧。

这个示例展示了一种高效的模型微调方式。如果你想进行全量微调，可以在加载模型时移除quantization_config参数，并跳过创建peft_config。这样，你就可以从使用QLoRA的指令微调转向全量微调。

## 四、训练配置

最后，我们需要像第11章那样配置训练参数：


```text
from transformers import TrainingArguments
output_dir = "./results"
# 训练参数
training_arguments = TrainingArguments(
    output_dir=output_dir,
    per_device_train_batch_size=2,
    gradient_accumulation_steps=4,
    optim="paged_adamw_32bit",
    learning_rate=2e-4,
    lr_scheduler_type="cosine",
    num_train_epochs=1,
    logging_steps=10,
    fp16=True,
    gradient_checkpointing=True
)
```


需要注意以下参数。

- **num_train_epochs**：训练轮次。较大的值往往会降低性能，我们通常倾向于将该参数设为较小的值。
- **learning_rate**： 决定每次权重更新迭代的步长。QLoRA的作者发现，对于较大的模型（参数量超过330亿个）​，增大该参数的值，效果更好。
- **lr_scheduler_type**：基于余弦的调度器，用于动态调整学习率。它会从零开始线性增加学习率，直到达到设定值。之后，学习率会按照余弦函数的值递减。
- **optim**： 原始QLoRA论文中使用的分页优化器。

优化这些参数是一项困难的任务，没有既定的指导方案。需要通过实验来找出最适合特定的数据集、模型大小和目标任务的参数取值。

虽然本节描述的是指令微调，但我们也可以使用QLoRA来微调指令模型。例如，我们可以微调对话模型以生成特定的SQL代码，或创建符合特定格式的JSON输出。只要有可用的数据（包含适当的查询-回复对）​，QLoRA就是一个非常有效的技术，可以把现有的对话模型微调得更适合具体用例。

## 五、训练

所有的模型和参数都已经准备就绪，我们可以开始对模型进行微调了。首先加载SFTTrainer，然后直接运行trainer.train()：


```text
from trl import SFTTrainer
# 设置监督微调参数
trainer = SFTTrainer(
    model=model,
    train_dataset=dataset,
    dataset_text_field="text",
    tokenizer=tokenizer,
    args=training_arguments,
    max_seq_length=512,
    # 普通SFT可以忽略此设置
    peft_config=peft_config,
)
# 训练模型
trainer.train()
# 保存QLoRA权重
trainer.model.save_pretrained("TinyLlama-1.1B-qlora")
```


根据logging_steps参数的设置，训练过程中每10步就会打印一次损失值。如果你使用的是Google Colab提供的免费GPU（在撰写本书时是Tesla T4）​，训练可能需要一小时左右。你可以趁机休息一会儿！

## 六、合并权重

在训练完QLoRA权重后，我们还需要将它们与原始权重结合才能使用。我们用16位精度而不是量化后的4位精度重新加载模型，以合并权重。虽然分词器在训练过程中没有更新，但为了便于访问，我们将其与模型保存在同一个文件夹中。


```text
from peft import AutoPeftModelForCausalLM
model = AutoPeftModelForCausalLM.from_pretrained(
    "TinyLlama-1.1B-qlora",
    low_cpu_mem_usage=True,
    device_map="auto",
)
# 合并LoRA和基座模型
merged_model = model.merge_and_unload()
```


合并适配器和基座模型后，我们可以使用之前定义的提示词模板：


```text
from transformers import pipeline
# 使用预定义的提示词模板
prompt = """<|user|>
Tell me something about Large Language Models.</s>
<|assistant|>
"""
# 运行我们的指令微调模型
pipe = pipeline(task="text-generation", model=merged_model, tokenizer=tokenizer)
print(pipe(prompt)[0]["generated_text"])

# 结果
Large Language Models (LLMs) are artificial intelligence (AI) models that
learn language and understand what it means to say things in a particular
language. They are trained on huge amounts of text...
```


聚合权重后的输出表明，模型能够很好地遵循我们的指令，这是基座模型无法实现的。
