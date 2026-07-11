---
title: "03. 基于掩码语言建模的继续预训练"
confluence_page_id: 183666908
confluence_url: https://wiki.suncaper.net/pages/viewpage.action?pageId=183666908
version: 1
updated_at: 2026-07-05T14:33:32.522Z
---
在前述示例中，我们主要采用预训练模型并通过微调来完成分类任务。整个过程可分为两个步骤：首先对模型进行预训练（已完成的基础工作）​，然后针对特定任务进行微调。图11-14直观地展示了这一流程。

![](https://wiki.suncaper.net/download/attachments/183666908/image-2025-7-13_13-48-23.png?version=1&modificationDate=1783262012580&api=v2)

这种两步法虽被广泛应用，但在处理特定领域数据时具有一定的局限性。预训练模型通常基于非常通用的数据（如维基百科内容）进行训练，可能无法充分适应特定领域的专业词汇。

为此，我们可以在两个步骤之间增加继续预训练(continued pretraining)环节。具体而言，就是在预训练好的BERT模型的基础上，继续使用特定领域的数据实施掩码语言建模(MLM)训练。比如从一个通用的BERT模型优化到专门用于医学领域的BioBERT模型，再微调至用于药物分类的BioBERT模型。

这将更新子词表示，使其更好地适应特定领域的词汇。如图11-15所示，新增的继续预训练环节通过领域数据上的MLM任务优化模型。实践证明，在预训练的BERT模型上继续进行预训练能显著提升模型在分类任务中的性能，是微调过程中极具价值的增强手段。

![](https://wiki.suncaper.net/download/attachments/183666908/image-2025-7-13_13-49-28.png?version=1&modificationDate=1783262012566&api=v2)

我们无须从头开始预训练整个模型，只需在对其进行微调以用于分类任务之前简单地进行继续预训练。这种方法还能帮助模型更好地适应特定领域，甚至是特定组织的专业术语。图11-16进一步展示了企业可能采用的模型演进路径。

![](https://wiki.suncaper.net/download/attachments/183666908/image-2025-7-13_13-49-49.png?version=1&modificationDate=1783262012557&api=v2)

在本示例中，我们将演示如何实施步骤2——对预训练好的BERT模型进行继续预训练。我们使用与之前相同的数据集，即烂番茄影评数据集。

首先加载我们迄今一直使用的bert-base-cased模型，并为其配置掩码语言建模任务：


```text
from transformers import AutoTokenizer, AutoModelForMaskedLM
# 加载掩码语言建模(MLM)模型
model = AutoModelForMaskedLM.from_pretrained("bert-base-cased")
tokenizer = AutoTokenizer.from_pretrained("bert-base-cased")
```


此前，我们使用过能够动态填充输入内容的DataCollatorWithPadding。

本例将采用能够执行词元的掩码操作的数据整理器。掩码操作通常有两种实现方式：词元掩码和整词掩码。当使用词元掩码时，系统会随机掩码句子中15%的独立词元，这可能导致某个单词的部分字符被掩码。为了实现对整个单词的掩码，我们可以使用整词掩码，如图11-17所示。

![](https://wiki.suncaper.net/download/attachments/183666908/image-2025-7-13_13-50-46.png?version=1&modificationDate=1783262012550&api=v2)

通常，预测整个单词比预测单个词元更具挑战性，这种设计会促使模型在训练过程中学习更准确和精细的语义表示，从而提升性能。但需注意的是，这种方法需要更长的收敛时间。为加快训练速度，本示例将采用DataCollatorForLanguageModeling实现词元掩码。若需实施整词掩码，只需将数据整理器替换为DataCollatorForWholeWordMask即可。另外，我们将掩码概率（mlm_probability参数）设置为0.15，即在每个句子中随机选择15%的词元进行掩码处理。


```text
from transformers import DataCollatorForLanguageModeling
# 掩码词元
data_collator = DataCollatorForLanguageModeling(
    tokenizer=tokenizer,
    mlm=True,
    mlm_probability=0.15
)
```


接下来，我们将创建用于执行掩码语言建模任务的Trainer，并指定下列参数配置：


```text
# 用于参数调优的训练参数
training_args = TrainingArguments(
   "model",
   learning_rate=2e-5,
   per_device_train_batch_size=16,
   per_device_eval_batch_size=16,
   num_train_epochs=10,
   weight_decay=0.01,
   save_strategy="epoch",
   report_to="none"
)
# 初始化Trainer
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=tokenized_train,
    eval_dataset=tokenized_test,
    tokenizer=tokenizer,
    data_collator=data_collator
)
```


这里有几个值得注意的关键参数。我们以20个训练周期进行训练，同时保持任务规模精简。建议尝试调整学习率与权重衰减系数，观察其对模型微调效果的影响。在启动训练循环前，我们预先保存预训练的分词器。由于分词器参数在训练过程中不会更新，因此训练完成后无须重复保存。但值得注意的是，在继续预训练流程结束后，需完整保存更新后的模型状态。


```text
# 保存预训练的分词器
tokenizer.save_pretrained("mlm")
# 训练模型
trainer.train()
# 保存更新后的模型
model.save_pretrained("mlm")
```


这样，我们便在mlm文件夹中得到了更新后的模型。为评估其性能，我们通常会在各类任务上对模型进行微调。但就当前阶段而言，我们可以通过运行若干掩码任务来检验模型是否从继续训练中获得了知识提升。

我们通过在继续预训练之前加载预训练模型来完成这一操作。以句子“What a horrible[MASK]!”为例，模型将对“​[MASK]​”位置的单词进行预测。


```text
from transformers import pipeline
# 加载并创建预测
mask_filler = pipeline("fill-mask", model="bert-base-cased")
preds = mask_filler("What a horrible [MASK]!")
# 打印结果
for pred in preds:
    print(f">>> {pred["sequence"]}")


>>> What a horrible idea!
>>> What a horrible dream!
>>> What a horrible thing!
>>> What a horrible day!
>>> What a horrible thought!
```


输出中包含idea、dream和day等单词，这些预测结果都非常合理。接下来，我们看看更新后的模型会做出怎样的预测。


```text
# 加载并创建预测
mask_filler = pipeline("fill-mask", model="mlm")
preds = mask_filler("What a horrible [MASK]!")
# 打印结果
for pred in preds:
    print(f">>> {pred["sequence"]}")


>>> What a horrible movie!
>>> What a horrible film!
>>> What a horrible mess!
>>> What a horrible comedy!
>>> What a horrible story!
```


这次输出中包含movie、film、mess等单词，相较于预训练模型，该模型更贴合我们输入的数据特征。

下一步便是在本章开头提到的分类任务上对这个模型进行微调，只需按照以下方式加载模型即可开始：


```text
from transformers import AutoModelForSequenceClassification
# 用于分类的微调
model = AutoModelForSequenceClassification.from_pretrained("mlm", num_labels=2)
tokenizer = AutoTokenizer.from_pretrained("mlm")
```
