---
title: "02. 少样本分类"
confluence_page_id: 183666901
confluence_url: https://wiki.suncaper.net/pages/viewpage.action?pageId=183666901
version: 1
updated_at: 2026-07-05T14:33:32.406Z
---
少样本分类作为监督学习分类的一种特殊技术，能使分类器仅通过少量标注样本即可学习并识别不同的目标标签。对于缺乏现成的标注数据的分类任务而言，这种技术尤为实用。这种技术的核心思想是通过为每个类别精心标注少量高质量的数据点来完成模型训练。图11-8直观地展示了基于少量标注数据进行模型训练的方法。

![](https://wiki.suncaper.net/download/attachments/183666901/image-2025-7-13_13-38-45.png?version=1&modificationDate=1783262012485&api=v2)

## 一、少样本场景下的高效微调方案

为实现少样本文本分类，我们采用名为SetFit的高效框架。该框架基于sentence-transformers架构构建，能够在训练过程中动态优化文本表示质量。仅需少量标注样本，SetFit框架的表现即可媲美前文示例中基于大规模标注数据集微调的BERT模型。

SetFit的核心算法流程包含三个关键阶段。

1. ** 采样训练数据**。通过对标注数据的类内与类间样本选择，生成包含正例（相似）与负例（不相似）的句子对。
1. **微调嵌入模型**。利用生成的训练数据，对预训练的嵌入模型进行微调。
1. **训练分类器**。在优化后的嵌入模型的基础上构建分类头，并使用之前生成的训练数据对其进行训练。

在微调嵌入模型之前，我们需要生成训练数据。该模型假设训练数据为包含正例（相似）和负例（不相似）的句子对。然而，当我们处理分类任务时，原始输入数据通常并不具备此类标签。

以图11-9所示的训练数据集为例，该数据集将文本分为两类：关于编程语言的文本和关于宠物的文本。

![](https://wiki.suncaper.net/download/attachments/183666901/image-2025-7-13_13-40-7.png?version=1&modificationDate=1783262012476&api=v2)

如步骤1所示（见图11-10）​，SetFit通过类内和类间的选择机制生成所需数据。例如，在有16个运动类句子的情况下，我们可创建16×(16-1)/2=120个正例句子对，通过跨类别采样创建负例句子对。

![](https://wiki.suncaper.net/download/attachments/183666901/image-2025-7-13_13-40-24.png?version=1&modificationDate=1783262012466&api=v2)

步骤2的核心是利用生成的句子对微调嵌入模型。具体而言，我们采用对比学习方法对预训练的BERT模型进行微调。正如第10章所述，对比学习可通过正例（相似的句子对）和负例（不相似的句子对）的对比训练，获得精准的句子嵌入。

由于步骤1已生成所需的句子对，因此我们可以直接使用这些数据微调SentenceTransformer模型。虽然对比学习的概念前文已有阐述，但为便于理解，图11-11仍对此方法进行了可视化说明。

![](https://wiki.suncaper.net/download/attachments/183666901/image-2025-7-13_13-41-30.png?version=1&modificationDate=1783262012457&api=v2)

微调嵌入模型的目标是使其生成适应分类任务的嵌入向量。通过微调嵌入模型，类别的相关性及其相对关系被提炼至嵌入向量中。

在步骤3中，我们为所有句子生成嵌入向量，并将这些嵌入向量作为分类器的输入。我们可以使用微调后的SentenceTransformer模型将句子转化为嵌入向量，作为特征使用。分类器通过学习经过优化的嵌入向量，实现对未知句子的准确预测。步骤3的流程如图11-12所示。

通过整合所有步骤，我们最终构建出一个高效且优雅的流程，能够在每个类别仅有少量标注数据的情况下完成分类任务。该流程巧妙地利用了现有的标注数据资源，尽管这些数据与目标任务并不完全匹配。图11-13整合了三个步骤，完整展示了SetFit在少样本场景下的全流程架构。

![](https://wiki.suncaper.net/download/attachments/183666901/image-2025-7-13_13-42-15.png?version=1&modificationDate=1783262012447&api=v2)

![](https://wiki.suncaper.net/download/attachments/183666901/image-2025-7-13_13-42-29.png?version=1&modificationDate=1783262012440&api=v2)

SetFit的具体实现包含三个核心阶段：首先，通过类内和类间选择生成句子对；其次，利用这些句子对微调预训练的SentenceTransformer模型；最后，采用微调后的模型生成句子嵌入，并基于此训练分类器。

## 二、少样本分类的微调

在前述示例中，我们在包含约8500条影评的数据集上进行训练。然而，由于这是一个少样本学习场景，我们仅需从每个类别中抽取16个样本。对于二分类任务，这意味着仅使用32个句子即可完成训练。相较于常规训练所需的8500条影评，样本规模缩减了3个数量级，差异尤为显著。


```text
from setfit import sample_dataset
# 我们通过从每个类别中抽取16个样本来模拟少样本设置
sampled_train_data = sample_dataset(tomatoes["train"], num_samples=16)
```


在完成数据采样后，我们将选取预训练的SentenceTransformer模型进行微调。官方文档提供了预训练的SentenceTransformer模型的详细列表，本次选用的是sentence-transformers/all-mpnet-base-v2。该模型在MTEB排行榜中名列前茅，MTEB排行榜全面展示了嵌入模型在语义搜索、聚类分析等多类任务中的性能表现。


```text
from setfit import SetFitModel
# 加载预训练的SentenceTransformer模型
model = SetFitModel.from_pretrained("sentence-transformers/all-mpnet-base-v2")
```


加载预训练的SentenceTransformer模型后，我们即可创建训练器SetFitTrainer了。该训练器默认采用逻辑回归模型作为待训练的分类器。

与使用Hugging Face Transformers时的操作类似，我们可以通过训练器来配置相关参数。例如将num_epochs参数设为3，这意味着对比学习过程将完成3轮迭代训练。


```text
from setfit import TrainingArguments as SetFitTrainingArguments
from setfit import Trainer as SetFitTrainer
# 定义训练参数
args = SetFitTrainingArguments(
    num_epochs=3, # 用于对比学习的轮次
    num_iterations=20 # 要生成的文本对数量
)
args.eval_strategy = args.evaluation_strategy
# 创建训练器
trainer = SetFitTrainer(
    model=model,
    args=args,
    train_dataset=sampled_train_data,
    eval_dataset=test_data,
    metric="f1"
)
```


我们只需调用train函数即可启动训练循环。执行该操作后，可得到如下输出：


```text
# 训练循环
trainer.train()

***** Running training *****
  Num unique pairs = 1280
  Batch size = 16
  Num epochs = 3
  Total optimization steps = 240
```


经过微调的SentenceTransformer模型共生成了1280个句子对。默认情况下，系统会为数据集中的每个样本生成20个句子对组合，即20×32=640个基础样本。由于每个正例对和负例对都需要进行双向扩展，因此实际数量为640×2=1280个句子对。考虑到最初我们仅有32个标注句子，能够生成1280个句子对已经非常出色！

当未明确定义分类头时，系统默认采用逻辑回归模型。若需自定义分类头，可以在SetFitTrainer中通过指定以下模型来实现。


```text
# 从Hub加载SetFit模型
model = SetFitModel.from_pretrained(
    "sentence-transformers/all-mpnet-base-v2",
    use_differentiable_head=True,
    head_params={"out_features": num_classes},
)
# 创建训练器
trainer = SetFitTrainer(
    model=model,
    ...
)
```


此处的num_classes表示我们需要预测的类别总数。接下来，我们将对模型进行评估以考察其性能表现：


```text
# 在测试数据上评估模型
trainer.evaluate()

{'f1': 0.8363988383349468}
```


仅用32个标注句子，F1分数就达到了0.84。考虑到模型仅在原始数据的一小部分上进行训练，这个结果堪称惊艳！值得注意的是，在第4章中，我们也获得了相同的性能表现，但当时是在完整数据的嵌入向量上训练逻辑回归模型的。这一流程充分体现了投入时间标注少量样本的巨大潜力。

SetFit不仅能胜任少样本分类任务，还适用于完全无标注的零样本分类场景。SetFit的工作原理是，通过标注名称生成合成样本来模拟分类任务，随后在这些样本上训练SetFit模型。例如，当目标标签为happy和sad时，系统可能自动生成类似The example ishappy和This example is sad的合成句子。
