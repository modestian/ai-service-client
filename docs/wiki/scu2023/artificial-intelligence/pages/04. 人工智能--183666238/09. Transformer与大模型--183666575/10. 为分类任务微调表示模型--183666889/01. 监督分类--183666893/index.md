---
title: "01. 监督分类"
confluence_page_id: 183666893
confluence_url: https://wiki.suncaper.net/pages/viewpage.action?pageId=183666893
version: 1
updated_at: 2026-07-05T14:33:32.286Z
---
回顾第4章，我们利用预训练的表示模型处理监督分类任务时，采用的模型可分为两类：专门用于情感分析的特定任务模型和用于创建嵌入向量的嵌入模型，如图11-1所示。

![](https://wiki.suncaper.net/download/attachments/183666893/image-2025-7-13_13-21-24.png?version=1&modificationDate=1783262012369&api=v2)

为充分展示预训练模型的分类潜力，两种模型均保持参数冻结（不可训练状态）​。嵌入模型通过独立可训练的分类头（分类器）来实现影评情感预测。

本节将采用类似的架构，但允许模型参数与分类头在训练过程中同步更新。如图11-2所示，我们不再使用嵌入模型，而是直接微调预训练的BERT模型，以构建类似于我们在第4章中使用的特定任务模型。相较于嵌入模型方案，该方法将表示模型与分类头作为一个整体架构进行端到端微调。

![](https://wiki.suncaper.net/download/attachments/183666893/image-2025-7-13_13-21-48.png?version=1&modificationDate=1783262012360&api=v2)

为此，我们不再冻结模型参数，而是允许其保持可训练状态，在训练过程中动态更新。如图11-3所示，我们将采用一个预训练的BERT模型作为基础架构，并为其添加一个神经网络分类头，二者都将通过微调来适应具体分类任务的需求。

![](https://wiki.suncaper.net/download/attachments/183666893/image-2025-7-13_13-22-8.png?version=1&modificationDate=1783262012351&api=v2)

在实际训练过程中，预训练的BERT模型与分类头将共同进行参数更新。二者不再是彼此独立的训练组件，而是通过参数联动实现协同优化，从而生成更具判别力的语义表征。

## 一、微调预训练的BERT模型

我们将沿用第4章使用的烂番茄数据集进行模型的微调。该数据集包含来自影评网站的5331条正面影评与5331条负面影评。


```text
from datasets import load_dataset
# 准备数据并进行数据划分
tomatoes = load_dataset("rotten_tomatoes")
train_data, test_data = tomatoes["train"], tomatoes["test"]
```


分类任务的第一步是选择合适的基础模型。在本示例中，我们选用bert-base-cased模型，该模型已在英文维基百科和一个由未出版书籍组成的大型数据集上完成了预训练。

我们需要预先确定想要预测的标签数量。这一步是必要的，因为要在预训练模型的基础上构建前馈神经网络。


```text
from transformers import AutoTokenizer, AutoModelForSequenceClassification
# 加载模型和分词器
model_id = "bert-base-cased"
model = AutoModelForSequenceClassification.from_pretrained(
    model_id, num_labels=2
)
tokenizer = AutoTokenizer.from_pretrained(model_id)
```


接下来，我们将对数据进行分词处理：


```text
from transformers import DataCollatorWithPadding
# 对批次中的序列进行填充，使其长度与最长序列一致
data_collator = DataCollatorWithPadding(tokenizer=tokenizer)
def preprocess_function(examples):
    """对输入数据进行分词处理"""
    return tokenizer(examples["text"], truncation=True)
# 对训练数据和测试数据进行分词处理
tokenized_train = train_data.map(preprocess_function, batched=True)
tokenized_test = test_data.map(preprocess_function, batched=True)
```


在构建训练器(Trainer)之前，我们需要准备一个专用的数据收集器(DataCollator)。数据收集器的主要功能是构建数据批次，同时支持数据增强技术的应用。

如第9章所述的分词处理流程，我们需要对输入文本进行填充操作，以确保生成大小一致的表示。这正是DataCollatorWithPadding工具的核心作用。

完整的训练示例还需要明确定义若干评估指标：


```text
import numpy as np
from datasets import load_metric
def compute_metrics(eval_pred):
   """计算F1分数"""
   logits, labels = eval_pred
   predictions = np.argmax(logits, axis=-1)
   load_f1 = load_metric("f1")
   f1 = load_f1.compute(predictions=predictions, references=labels)["f1"]
   return {"f1": f1}
```


通过compute_metrics函数，我们可以定义任意数量的评估指标，这些指标在训练过程中被实时显示或记录保存。该功能对于监测模型训练尤为重要，因为它能帮助我们及时检测过拟合现象。

下面我们初始化Trainer对象：


```text
from transformers import TrainingArguments, Trainer
# 用于参数调优的训练参数
training_args = TrainingArguments(
   "model",
   learning_rate=2e-5,
   per_device_train_batch_size=16,
   per_device_eval_batch_size=16,
   num_train_epochs=1,
   weight_decay=0.01,
   save_strategy="epoch",
   report_to="none"
)
# 执行训练过程的Trainer
trainer = Trainer(
   model=model,
   args=training_args,
   train_dataset=tokenized_train,
   eval_dataset=tokenized_test,
   tokenizer=tokenizer,
   data_collator=data_collator,
   compute_metrics=compute_metrics,
)
```


该模型的F1分数为0.85，这明显高于第4章中特定任务模型的F1分数(0.80)。这表明自行微调模型可能比直接使用预训练模型更具优势，整个训练过程仅需数分钟即可完成。

## 二、冻结层

为进一步展示训练整个网络的重要性，以下示例将演示如何使用Hugging FaceTransformers冻结网络的部分层。

本例将冻结BERT模型的主体结构，仅允许对分类头进行更新。这种对比实验设计极具参考价值，因为我们维持其他条件不变，仅对指定层进行冻结操作。

首先，我们需要重新初始化模型以重置参数状态：


```text
# 加载模型和分词器
model = AutoModelForSequenceClassification.from_pretrained(
    model_id, num_labels=2
)
tokenizer = AutoTokenizer.from_pretrained(model_id)
```


我们预训练的BERT模型包含多个可冻结层。通过检查这些层，我们能够深入理解网络结构，并确定可能需要冻结的部分。


```text
# 打印层的名称
for name, param in model.named_parameters():
    print(name)


# 打印层的结果
bert.embeddings.word_embeddings.weight
bert.embeddings.position_embeddings.weight
bert.embeddings.token_type_embeddings.weight
bert.embeddings.LayerNorm.weight
bert.embeddings.LayerNorm.bias
bert.encoder.layer.0.attention.self.query.weight
bert.encoder.layer.0.attention.self.query.bias
...
bert.encoder.layer.11.output.LayerNorm.weight
bert.encoder.layer.11.output.LayerNorm.bias
bert.pooler.dense.weight
bert.pooler.dense.bias
classifier.weight
classifier.bias
```


该模型由12个（编号为0~11）编码器块构成，每个块均包含注意力头、前馈神经网络以及层归一化组件。图11-4详细地展示了该架构，并标注了所有可被冻结的模块。在基础架构上方还配置了独立的分类头模块。

![](https://wiki.suncaper.net/download/attachments/183666893/image-2025-7-13_13-33-31.png?version=1&modificationDate=1783262012343&api=v2)

通过选择性冻结特定网络层，我们能在提升计算效率的同时，仍使模型主体通过分类任务进行参数更新。在典型配置中，建议将冻结层与可训练层进行交替排列。

如第4章所述，我们将冻结除分类头之外的所有结构：


```text
for name, param in model.named_parameters():
     # 可训练的分类头
     if name.startswith("classifier"):
        param.requires_grad = True
      # 冻结其他所有结构
     else:
        param.requires_grad = False
```


如图11-5所示，我们冻结了除前馈神经网络（分类头）之外的所有结构。

![](https://wiki.suncaper.net/download/attachments/183666893/image-2025-7-13_13-34-16.png?version=1&modificationDate=1783262012333&api=v2)

在成功冻结除分类头之外的所有结构后，即可继续进行模型训练：


```text
from transformers import TrainingArguments, Trainer
# 执行训练过程的Trainer
trainer = Trainer(
   model=model,
   args=training_args,
   train_dataset=tokenized_train,
   eval_dataset=tokenized_test,
   tokenizer=tokenizer,
   data_collator=data_collator,
   compute_metrics=compute_metrics,
)
trainer.train()
```


你可能已经注意到训练速度明显提升。这是因为我们仅对分类头进行训练，相比微调整个模型，这能显著提升训练速度。


```text
trainer.evaluate()

{'eval_loss': 0.6821751594543457,
 'eval_f1': 0.6331058020477816,
 'eval_runtime': 4.0175,
 'eval_samples_per_second': 265.337,
 'eval_steps_per_second': 16.677,
 'epoch': 1.0}
```


该模型的F1分数仅为0.63，相较于最初的分数(0.85)显著下降。与其冻结几乎所有层，不如如图11-6所示，仅冻结前10个编码器块，然后观察这种调整对模型性能的影响。这种策略的显著优势在于：既能有效降低计算开销，又能使梯度更新通过部分预训练模型进行反向传播。

![](https://wiki.suncaper.net/download/attachments/183666893/image-2025-7-13_13-36-8.png?version=1&modificationDate=1783262012323&api=v2)


```text
# 加载模型
model_id = "bert-base-cased"
model = AutoModelForSequenceClassification.from_pretrained(
    model_id, num_labels=2
)
tokenizer = AutoTokenizer.from_pretrained(model_id)
# 编码器块11从索引165开始
# 我们冻结该块之前的所有结构
for index, (name, param) in enumerate(model.named_parameters()):
    if index < 165:
        param.requires_grad = False
# 执行训练过程的Trainer
trainer = Trainer(
   model=model,
   args=training_args,
   train_dataset=tokenized_train,
   eval_dataset=tokenized_test,
   tokenizer=tokenizer,
   data_collator=data_collator,
   compute_metrics=compute_metrics,
)
trainer.train()
```


在完成训练后，我们对模型性能进行全面评估：


```text
trainer.evaluate()
{'eval_loss': 0.40812647342681885,
 'eval_f1': 0.8,
 'eval_runtime': 3.7125,
 'eval_samples_per_second': 287.137,
 'eval_steps_per_second': 18.047,
 'epoch': 1.0}
```


该模型的F1分数为0.8，这比我们之前冻结全部层时取得的0.63有了显著提升。这一结果表明，尽管我们通常会优先考虑训练尽可能多的层，但在计算资源受限的情况下，仅训练部分层仍能取得可接受的效果。

为进一步验证这种效果，我们延续之前的实验范式，逐步冻结编码器块并实施微调操作，同时评估模型性能。如图11-7所示，仅需训练前5个编码器块（垂直虚线标注位置）即可获得接近完整训练所有编码器块的性能表现。

![](https://wiki.suncaper.net/download/attachments/183666893/image-2025-7-13_13-37-34.png?version=1&modificationDate=1783262012317&api=v2)

随着训练轮次的增加，冻结与不冻结策略在训练耗时和资源消耗方面的差异将越发显著。因此建议尝试不同的冻结配置方案，在性能与效率之间找到最优平衡点。
