---
title: "02. 构建嵌入模型"
confluence_page_id: 183666877
confluence_url: https://wiki.suncaper.net/pages/viewpage.action?pageId=183666877
version: 1
updated_at: 2026-07-05T14:33:31.996Z
---
构建嵌入模型的方法有很多，我们通常采用对比学习。这对许多嵌入模型来说至关重要，因为通过对比学习，模型能够高效地学习语义表示。

然而，这不是一个“零成本”的过程。我们需要理解如何生成对比样本、如何训练模型，以及如何正确评估模型。

## 一、生成对比样本

在预训练嵌入模型时，你会经常看到自然语言推理(NLI)数据集中的数据。NLI任务的目标是研究给定前提是否蕴含假设（蕴含）​、是否与假设矛盾（矛盾）或者两者都不成立（中性）​。

如图10-8所示，当前提是“He is in the cinema watching Coco”​（他在电影院观看《寻梦环游记》​）​，而假设是“He is watching Frozen at home”​（他在家观看《冰雪奇缘》​）时，这些陈述是矛盾的；当前提是“He is in the cinema watchingCoco”​（他在电影院观看《寻梦环游记》​）​，而假设是“In the movie theater, he iswatching the Disney movie Coco”​（他在电影院观看迪士尼电影《寻梦环游记》​）时，这些陈述是蕴含的。

![](https://wiki.suncaper.net/download/attachments/183666877/image-2025-7-13_11-20-1.png?version=1&modificationDate=1783262012051&api=v2)

如果仔细观察“蕴含”和“矛盾”这两个概念，你会发现它们描述的是两个输入之间的相似度。因此，我们可以使用NLI数据集来生成对比学习所需的负例（矛盾）和正例（蕴含）​。

在构建和微调嵌入模型的过程中，我们将使用来自通用语言理解评估基准（GeneralLanguage Understanding Evaluation benchmark，简称GLUE基准）的数据。GLUE基准包含9个语言理解任务，用于评估和分析模型性能。

GLUE基准的任务之一是多类型自然语言推理(MNLI)语料库，它包含392702个有推理关系标注（矛盾、中性、蕴含）的句子对。我们将使用其中的50000个标注句子对来创建一个最小示例，这样就不需要长时间的训练。不过请注意，数据集越小，训练或微调嵌入模型就越不稳定。如果可能，在保证数据质量的前提下，最好使用更大的数据集：


```text
from datasets import load_dataset
# 从GLUE加载MNLI数据集
# 0 = 蕴含，1 = 中性，2 = 矛盾
train_dataset = load_dataset(
    "glue", "mnli", split="train"
).select(range(50_000))
train_dataset = train_dataset.remove_columns("idx")
```


我们来看一个示例：


```text
train_dataset[2]
```


这展示了一个前提和假设之间存在蕴含关系的示例，因为它们是正相关的，且含义几乎10.4.2 训练模型。

## 二、训练模型

现在我们有了包含训练样本的数据集，接下来就可以创建嵌入模型了。通常我们会选择一个现有的sentence-transformers模型并进行微调，但在这个示例中，将从头开始训练一个嵌入模型。

这意味着我们必须明确两件事。首先，我们需要确定一个用于嵌入单词的预训练Transformer模型。我们将使用BERT基座模型（不区分大小写版）作为入门模型。当然，还有许多模型也经过了sentence-transformers的评估。最值得一提的是，当将microsoft/mpnet-base用作词嵌入模型时，通常能得到不错的结果：


```text
from sentence_transformers import SentenceTransformer
# 使用一个基座模型
embedding_model = SentenceTransformer('bert-base-uncased')
```


默认情况下，sentence-transformers中LLM的所有层都是可训练的。虽然可以冻结某些层，但通常不建议这样做，因为在所有层都解冻的情况下，模型性能往往更好。

其次，我们需要定义一个用于优化模型的损失函数。正如本节开始提到的，sentence-transformers最早使用的是softmax损失函数。为便于说明，我们先使用softmax，稍后再介绍性能更好的损失函数。


```text
from sentence_transformers import losses
# 定义损失函数。在softmax损失函数中，我们还需要显式设置标签数量
train_loss = losses.SoftmaxLoss(
    model=embedding_model,
    sentence_embedding_dimension=embedding_model.get_sentence_embedding_dimension(),
    num_labels=3
)
```


在训练模型之前，我们定义一个评估器来评估训练过程中模型的性能，并根据评估结果保存表现最佳的模型。

我们可以使用语义文本相似度基准(Semantic Textual Similarity Benchmark，STSB)来评估模型的性能。这是一个由人工标注的句子对构成的数据集，相似度得分在1和5之间。

我们使用这个数据集来探索模型在语义相似度任务上的表现。此外，我们还要处理STSB数据，确保所有的值都在0和1之间。


```text
from sentence_transformers.evaluation import EmbeddingSimilarityEvaluator
# 为STSB创建嵌入相似度评估器
val_sts = load_dataset("glue", "stsb", split="validation")
evaluator = EmbeddingSimilarityEvaluator(
    sentences1=val_sts["sentence1"],
    sentences2=val_sts["sentence2"],
    scores=[score/5 for score in val_sts["label"]],
    main_similarity="cosine",
)
```


现在我们有了评估器，接下来要创建SentenceTransformerTrainingArguments，这与使用Hugging Face Transformers进行训练类似（我们将在第11章中探讨）​。


```text
from sentence_transformers.training_args import SentenceTransformerTrainingArguments
# 定义训练参数
args = SentenceTransformerTrainingArguments(
    output_dir="base_embedding_model",
    num_train_epochs=1,
    per_device_train_batch_size=32,
    per_device_eval_batch_size=32,
    warmup_steps=100,
    fp16=True,
    eval_steps=100,
    logging_steps=100,
)
```


需要注意以下参数。

**num_train_epochs**

训练轮次。为了加快训练速度，我们将其设为1，但通常建议把这个值设置得大一些。

**per_device_train_batch_size**

在训练过程中每个设备（如GPU或CPU）同时处理的样本数量。一般来说，该参数的值越大，训练速度越快。

**per_device_eval_batch_size**

在评估过程中每个设备（如GPU或CPU）同时处理的样本数量。一般来说，该参数的值越大，评估速度越快。

**warmup_steps**

学习率从0线性增加到初始学习率所需的步数。注意，在本次训练过程中，我们没有指定自定义的学习率。

**fp16**

启用此参数后，我们可以进行混合精度训练，使用16位浮点数(FP16)而不是默认的32位浮点数(FP32)进行计算。这可以减少内存使用量并有可能提高训练速度。

至此，我们已经定义了数据、嵌入模型、损失函数和评估器，可以开始训练模型了。我们可以使用SentenceTransformerTrainer来训练模型：


```text
from sentence_transformers.trainer import SentenceTransformerTrainer
# 训练嵌入模型
trainer = SentenceTransformerTrainer(
    model=embedding_model,
    args=args,
    train_dataset=train_dataset,
    loss=train_loss,
    evaluator=evaluator
)
trainer.train()
```


训练完模型后，我们可以使用评估器来获取这个任务的性能：


```text
# 评估我们训练好的模型
evaluator(embedding_model)

{'pearson_cosine': 0.5982288436666162,
 'spearman_cosine': 0.6026682018489217,
 'pearson_manhattan': 0.6100690915500567,
 'spearman_manhattan': 0.617732600131989,
 'pearson_euclidean': 0.6079280934202278,
 'spearman_euclidean': 0.6158926913905742,
 'pearson_dot': 0.38364924527804595,
 'spearman_dot': 0.37008497926991796,
 'pearson_max': 0.6100690915500567,
 'spearman_max': 0.617732600131989}
```


在该过程中出现了几种不同的距离度量指标，我们最感兴趣的是pearson_cosine。它是中心化向量之间的余弦相似度，其值介于0和1之间，值越大表示相似度越高。我们得到的pearson_cosine的值为0.59，它将在本章中作为基准值。

## 三、深入评估

一个好的嵌入模型不仅仅能够在STSB测试中取得优异分数。正如上文所述，GLUE基准包含多个用于评估嵌入模型的任务。然而，用于评估嵌入模型的基准还有很多，为了统一评估过程，大规模文本嵌入基准(Massive Text Embedding Benchmark，MTEB)应运而生。MTEB涵盖8个嵌入任务，涉及58个数据集和112种语言。

为了公开比较前沿嵌入模型的性能，业界建立了MTEB排行榜，展示了各嵌入模型在相关任务上的得分。


```text
from mteb import MTEB
# 选择评估任务
evaluation = MTEB(tasks=["Banking77Classification"])
# 计算结果
results = evaluation.run(model)


{'Banking77Classification': {'mteb_version': '1.1.2',
 'dataset_revision': '0fd18e25b25c072e09e0d92ab615fda904d66300',
 'mteb_dataset_name': 'Banking77Classification',
 'test': {'accuracy': 0.4926298701298701,
 'f1': 0.49083335791288685,
 'accuracy_stderr': 0.010217785746224237,
 'f1_stderr': 0.010265814957074591,
 'main_score': 0.4926298701298701,
 'evaluation_time': 31.83}}}
```


这为我们提供了针对特定任务的多个评估指标，我们可以利用这些指标来探索模型的性能。

MTEB的优点不仅在于任务和语言的多样性，还在于可以节省评估时间。尽管有许多嵌入模型，但我们通常需要高准确率与低延迟的模型。语义搜索等使用嵌入模型的任务通常需要快速推理。

由于在整个MTEB上测试模型可能需要几小时（取决于你的GPU）​，因此在本章中，我们将使用STSB来进行演示。

当你完成模型训练和评估后，重启Python环境很重要，这将为本章后续的训练示例清空显存。记得重启Python环境，确保所有显存都被清空。

## 四、损失函数

我们使用softmax损失函数来训练模型，为的是说明最早的sentence-transformers模型是如何训练的。实际上，可供选择的损失函数种类繁多，我们通常不建议使用softmax，因为其他损失函数可能更高效。

我们不会详细介绍每一个损失函数，这里只介绍两个常用且表现普遍较好的损失函数：

1. 余弦相似度损失函数
1. 多负例排序损失函数

除了这里讨论的损失函数，还有许多损失函数可供选择。例如，MarginMSE损失函数非常适合训练或微调交叉编码器。sentence-transformers框架实现了许多有趣的损失函数。

**余弦相似度损失函数**

余弦相似度损失函数是一个直观且易用的损失函数，适用于多种用例和数据集。它通常用于语义文本相似度任务。在这些任务中，我们为文本对分配相似度分数，并据此优化模型。

我们不会严格区分句子对是正例还是负例，而是假设句子对在一定程度上相似或不相似。通常，这个值介于0和1之间，分别表示不相似和相似（见图10-9）​。

余弦相似度损失函数的原理很简单——首先计算两段文本的两个嵌入向量之间的余弦相似度，然后将其与标注的相似度分数进行比较。模型将学会识别句子之间的相似度。

![](https://wiki.suncaper.net/download/thumbnails/183666877/image-2025-7-13_11-51-42.png?version=1&modificationDate=1783262012043&api=v2)

余弦相似度损失函数最适合用于标注句子对数据，标注表示句子对之间的相似度，通常在0和1之间。要将余弦相似度损失函数用于NLI数据集，我们需要将蕴含(0)、中性(1)和矛盾(2)这3种标注转换为0和1之间的值。蕴含表示句子之间相似度高，所以我们将其相似度分数设为1。相比之下，中性和矛盾都表示相似度不高，所以我们将其相似度分数设为0。下面是使用余弦相似度损失函数的示例代码：


```text
from datasets import Dataset, load_dataset
# 从GLUE加载MNLI数据集
# 0 = 蕴含, 1 = 中性, 2 = 矛盾
train_dataset = load_dataset(
    "glue", "mnli", split="train"
).select(range(50_000))
train_dataset = train_dataset.remove_columns("idx")
# 中性/矛盾=0，蕴含=1
mapping = {2: 0, 1: 0, 0:1}
train_dataset = Dataset.from_dict({
    "sentence1": train_dataset["premise"],
    "sentence2": train_dataset["hypothesis"],
    "label": [float(mapping[label]) for label in train_dataset["label"]]
})
```


和之前一样，我们创建一个评估器：


```text
from sentence_transformers.evaluation import EmbeddingSimilarityEvaluator
# 为STSB创建嵌入相似度评估器
val_sts = load_dataset("glue", "stsb", split="validation")
evaluator = EmbeddingSimilarityEvaluator(
    sentences1=val_sts["sentence1"],
    sentences2=val_sts["sentence2"],
    scores=[score/5 for score in val_sts["label"]],
    main_similarity="cosine"
)
```


然后，我们按照之前的步骤操作，但选择余弦相似度损失函数：


```text
from sentence_transformers import losses, SentenceTransformer
from sentence_transformers.trainer import SentenceTransformerTrainer
from sentence_transformers.training_args import SentenceTransformerTrainingArguments
# 定义模型
embedding_model = SentenceTransformer("bert-base-uncased")
# 损失函数
train_loss = losses.CosineSimilarityLoss(model=embedding_model)
# 定义训练参数
args = SentenceTransformerTrainingArguments(
    output_dir="cosineloss_embedding_model",
    num_train_epochs=1,
    per_device_train_batch_size=32,
    per_device_eval_batch_size=32,
    warmup_steps=100,
    fp16=True,
    eval_steps=100,
    logging_steps=100,
)
# 训练模型
trainer = SentenceTransformerTrainer(
    model=embedding_model,
    args=args,
    train_dataset=train_dataset,
    loss=train_loss,
    evaluator=evaluator
)
trainer.train()
```


训练后评估模型，得到以下分数：


```text
# 评估我们训练的模型
evaluator(embedding_model)

{'pearson_cosine': 0.7222322163831805,
 'spearman_cosine': 0.7250508271229599,
 'pearson_manhattan': 0.7338163436711481,
 'spearman_manhattan': 0.7323479193408869,
 'pearson_euclidean': 0.7332716434966307,
 'spearman_euclidean': 0.7316999722750905,
 'pearson_dot': 0.660366792336156,
 'spearman_dot': 0.6624167554844425,
 'pearson_max': 0.7338163436711481,
 'spearman_max': 0.7323479193408869}
```


pearson_cosine的值为0.72，与使用softmax损失函数的示例（pearson_cosine的值为0.59）相比有了很大的提升。这显示了损失函数对模型性能的影响。

请重启Python环境，下面我们将探索一个更常用且性能更好的损失函数，即多负例排序损失函数。

**多负例排序损失函数**

多负例排序损失函数也常被称为InfoNCE或NTXentLoss函数。它使用正例句子对或包含一对正例句子和一个不相关句子的三元组。这个不相关的句子被称为负例，它体现了正例句子与其他（不相关）内容之间的差异。

例如，可能存在问题/答案、图片/图片说明、论文标题/论文摘要等配对样本。这些配对样本的特点在于，我们可以确信它们是难正例(hard positive)对。在MNR损失函数中（见图10-10）​，负例对是通过将一个正例对中的元素与另一个正例对中的元素混合生成的。以论文标题和论文摘要为例，我们可以通过将一篇论文的标题与一个完全不相关的论文摘要组合起来生成负例对。这些负例被称为批内负例(in-batch negative)，也可以用于生成三元组。

![](https://wiki.suncaper.net/download/attachments/183666877/image-2025-7-13_11-56-24.png?version=1&modificationDate=1783262012031&api=v2)

在生成这些正例对和负例对之后，我们计算它们的嵌入向量和余弦相似度。相似度分数用于回答一个问题：这些文本对是负例对还是正例对？换句话说，这被视为一个分类任务，我们可以使用交叉熵损失来优化模型。

要构建三元组，我们首先从一个锚句（标注为premise）开始，用于与其他句子进行比较。然后，使用MNLI数据集，我们仅选择正例句子对（标注为entailment）​。为了添加负例句子，我们随机采样句子作为hypothesis。


```text
import random
from tqdm import tqdm
from datasets import Dataset, load_dataset
# 从GLUE加载MNLI数据集
mnli = load_dataset("glue", "mnli", split="train").select(range(50_000))
mnli = mnli.remove_columns("idx")
mnli = mnli.filter(lambda x: True if x["label"] == 0 else False)
# 准备数据并添加软负例
train_dataset = {"anchor": [], "positive": [], "negative": []}
soft_negatives = mnli["hypothesis"]
random.shuffle(soft_negatives)
for row, soft_negative in tqdm(zip(mnli, soft_negatives)):
    train_dataset["anchor"].append(row["premise"])
    train_dataset["positive"].append(row["hypothesis"])
    train_dataset["negative"].append(soft_negative)
train_dataset = Dataset.from_dict(train_dataset)
```


由于我们只选择了标注为entailment的句子，因此行数从50000减少到了16875。

接下来，我们定义一个评估器：


```text
from sentence_transformers.evaluation import EmbeddingSimilarityEvaluator
# 为STSB创建嵌入相似度评估器
val_sts = load_dataset("glue", "stsb", split="validation")
evaluator = EmbeddingSimilarityEvaluator(
    sentences1=val_sts["sentence1"],
    sentences2=val_sts["sentence2"],
    scores=[score/5 for score in val_sts["label"]],
    main_similarity="cosine"
)
```


然后，我们像之前一样进行训练，但使用MNR损失函数：


```text
from sentence_transformers import losses, SentenceTransformer
from sentence_transformers.trainer import SentenceTransformerTrainer
from sentence_transformers.training_args import SentenceTransformerTrainingArguments
# 定义模型
embedding_model = SentenceTransformer('bert-base-uncased')
# 损失函数
train_loss = losses.MultipleNegativesRankingLoss(model=embedding_model)
# 定义训练参数
args = SentenceTransformerTrainingArguments(
    output_dir="mnrloss_embedding_model",
    num_train_epochs=1,
    per_device_train_batch_size=32,
    per_device_eval_batch_size=32,
    warmup_steps=100,
    fp16=True,
    eval_steps=100,
    logging_steps=100,
)
# 训练模型
trainer = SentenceTransformerTrainer(
    model=embedding_model,
    args=args,
    train_dataset=train_dataset,
    loss=train_loss,
    evaluator=evaluator
)
trainer.train()
```


我们看看这个数据集和损失函数与之前的示例相比情况如何


```text
# 评估我们训练的模型
evaluator(embedding_model)

{'pearson_cosine': 0.8093892326162132,
 'spearman_cosine': 0.8121064796503025,
 'pearson_manhattan': 0.8215001523827565,
 'spearman_manhattan': 0.8172161486524246,
 'pearson_euclidean': 0.8210391407846718,
 'spearman_euclidean': 0.8166537141010816,
 'pearson_dot': 0.7473360302629125,
 'spearman_dot': 0.7345184137194012,
 'pearson_max': 0.8215001523827565,
 'spearman_max': 0.8172161486524246}
```


与我们之前使用余弦相似度损失函数训练的模型（pearson_cosine的值为0.72）相比，使用MNR损失函数训练的模型（pearson_cosine的值为0.80）似乎更加准确。

当使用MNR损失函数时，较大的批量大小通常表现更好，因为更大的批量会使任务更具挑战性。这是因为模型需要从更大的潜在句子对集合中找到最匹配的句子。你可以尝试设置不同的批量大小，以感受其效果。

我们使用MNR损失函数的方式存在一个缺点。由于负例是从其他问题/答案对中采样的，这些批内的或者说“简单”的负例可能与问题完全不相关，因此嵌入模型找到正确答案的任务变得相当容易。相反，我们希望有与问题非常相关但不是正确答案的负例。这样的负例被称为难负例(hard negative)。这会使嵌入模型的任务更具挑战性，因为它必须学习更细微的表示。因此，嵌入模型的性能通常会有显著提升。

下面是一个难负例的好例子。假设有这样一个问题：​“How many people live inAmsterdam?”​（阿姆斯特丹有多少人口？​）​，与这个问题相关的一个答案是：​“Almost a million people live in Amsterdam”​（阿姆斯特丹的人口接近一百万）​。要生成一个好的难负例，理想情况下答案应包含与阿姆斯特丹和该城市人口数量有关的信息。例如，​“More than a million people live in Utrecht, which is morethan Amsterdam”​（乌得勒支的人口超过一百万，比阿姆斯特丹还多）​。这个答案与问题相关，但不是真正的答案，所以这是一个好的难负例。图10-11展示了简单负例和难负例之间的差异。

![](https://wiki.suncaper.net/download/attachments/183666877/image-2025-7-13_12-1-14.png?version=1&modificationDate=1783262012024&api=v2)

收集负例大致可以分为以下三个步骤。

- 获取简单负例。像之前那样，通过随机采样文档来获取。
- 获取半难负例。我们可以使用预训练的嵌入模型，对所有句子嵌入应用余弦相似度，以找到高度相关的句子。通常，这并不会生成难负例，因为这种方法仅会找到相似的句子，而不是问题/答案对。
- 获取难负例。难负例通常需要手动标注（例如，通过生成半难负例的方式）​，或者使用生成模型来判断或生成句子对。
