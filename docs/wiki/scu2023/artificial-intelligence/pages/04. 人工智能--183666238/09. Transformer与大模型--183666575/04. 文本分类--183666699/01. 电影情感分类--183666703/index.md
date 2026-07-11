---
title: "01. 电影情感分类"
confluence_page_id: 183666703
confluence_url: https://wiki.suncaper.net/pages/viewpage.action?pageId=183666703
version: 1
updated_at: 2026-07-05T14:33:28.915Z
---
我们用来探索文本分类技术的数据可以在 Hugging Face Hub 上找到，这是一个托管模型和数据的平台。我们将使用著名的“rotten_tomatoes”数据集来训练和评估我们的模型。¹ 它包含来自烂番茄网站的 5,331 条正面影评和 5,331 条负面影评。

要加载这些数据，我们使用 datasets 包，本书将通篇使用它：


```text
from datasets import load_dataset

# 加载我们的数据
data = load_dataset("rotten_tomatoes")

# 打印结果
data

DatasetDict({
    train: Dataset({
        features: ['text', 'label'],
        num_rows: 8530
    })
    validation: Dataset({
        features: ['text', 'label'],
        num_rows: 1066
    })
    test: Dataset({
        features: ['text', 'label'],
        num_rows: 1066
    })
})
```


数据被分为训练集、测试集和验证集。在本章中，我们将在训练模型时使用训练集，并使用测试集来验证结果。请注意，如果您使用训练集和测试集进行了超参数调整，额外的验证集可用于进一步验证模型的泛化能力。

让我们看一些训练集中的例子：


```text
data["train"][0, -1]

# 输出结果
{'text': ['the rock is destined to be the 21st century\'s new "
conan " and that he\'s going to make a splash even greater than
arnold schwarzenegger , jean-claud van damme or steven segal
.',
  'things really get weird , though not particularly scary :
the movie is all portent and no content .'],
 'label': [1, 0]}
```


这些简短的影评被标记为正面（1）或负面（0）。这意味着我们将专注于二元情感分类。

## 一、使用表示模型进行文本分类

使用预训练表示模型进行分类通常有两种方式：使用任务特定模型或使用嵌入模型。正如我们在前一章中探讨的，这些模型是通过在特定下游任务上微调一个基础模型（如 BERT）来创建的，如图 4-3 所示。

![](https://wiki.suncaper.net/download/attachments/183666703/image-2025-7-4_15-40-8.png?version=1&modificationDate=1783262009009&api=v2)

*图 4-3. 一个基础模型被微调用于特定任务；例如，执行分类或生成通用目的的嵌入。*

任务特定模型是一个为特定任务（如情感分析）训练的表示模型，例如 BERT。正如我们在第 1 章中探讨的，嵌入模型生成通用目的的嵌入，这些嵌入可用于各种任务，不仅限于分类，还包括语义搜索（见第 8 章）。

在第 11 章中，我们介绍了为分类任务微调 BERT 模型的过程，而创建嵌入模型则在第 10 章中介绍。在本章中，我们保持这两个模型冻结（不可训练），只使用它们的输出，如图 4-4 所示。

![](https://wiki.suncaper.net/download/attachments/183666703/image-2025-7-4_15-40-28.png?version=1&modificationDate=1783262008999&api=v2)

*图 4-4. 直接使用任务特定模型进行分类，或间接使用通用目的的嵌入进行分类。*

我们将利用其他人已经为我们微调好的预训练模型，并探索如何使用它们来分类我们选择的影评。

## 二、模型选择

在撰写本文时，Hugging Face Hub 上有超过 60,000 个用于文本分类的模型和超过 8,000 个生成嵌入的模型，因此选择合适的模型并不像您想象的那么简单。此外，选择一个适合您用例的模型至关重要，并需要考虑其语言兼容性、底层架构、大小和性能。

让我们从底层架构开始。正如我们在第 1 章中探讨的，BERT 是一个著名的仅编码器架构，是创建任务特定模型和嵌入模型的流行选择。虽然像 GPT 系列这样的生成式模型非常强大，但仅编码器模型在任务特定用例中同样表现出色，并且体积通常要小得多。

多年来，已经开发出许多 BERT 的变体，包括 RoBERTa²、DistilBERT³、ALBERT⁴ 和 DeBERTa⁵，每种都在不同的上下文中进行训练。您可以在图 4-5 中找到一些著名的类 BERT 模型的概览。

![](https://wiki.suncaper.net/download/attachments/183666703/image-2025-7-4_15-41-35.png?version=1&modificationDate=1783262008988&api=v2)

*图 4-5. 常见类 BERT 模型发布的年表。这些被认为是基础模型，主要用于在下游任务上进行微调。*

为任务选择合适的模型本身就是一门艺术。尝试 Hugging Face Hub 上成千上万的预训练模型是不可行的，所以我们需要高效地选择模型。

话虽如此，有几个模型是很好的起点，能让您对这类模型的基准性能有所了解。可以将它们视为可靠的基线：

-

BERT base model (uncased)


-

RoBERTa base model


-

DistilBERT base model (uncased)


-

DeBERTa base model


-

bert-tiny


-

ALBERT base v2


对于任务特定模型，我们选择 **Twitter-RoBERTa-base for Sentiment Analysis** 模型。这是一个在推文上针对情感分析进行微调的 RoBERTa 模型。尽管它不是专门为影评训练的，但探索这个模型的泛化能力会很有趣。

在选择生成嵌入的模型时，**MTEB 排行榜**是一个很好的起点。它包含了在多个任务上进行基准测试的开源和闭源模型。请确保不仅考虑性能，在实际解决方案中，推理速度的重要性不应被低估。因此，在本节中，我们将使用 **sentence-transformers/all-mpnet-base-v2** 作为嵌入模型。这是一个小巧但性能出色的模型。

## 三、使用任务特定模型

现在我们已经选定了任务特定的表示模型，让我们开始加载模型：


```text
from transformers import pipeline

# 我们 HF 模型的路径
model_path = "cardiffnlp/twitter-roberta-base-sentiment-latest"
# 将模型加载到 pipeline 中
pipe = pipeline(
    model=model_path,
    tokenizer=model_path,
    return_all_scores=True,
    device="cuda:0"
)
```


在加载模型的同时，我们也加载了分词器（tokenizer），它负责将输入文本转换为单独的词元（token），如图 4-6 所示。虽然 tokenizer 参数不是必需的（因为它会自动加载），但它展示了底层发生的情况。

![](https://wiki.suncaper.net/download/attachments/183666703/image-2025-7-4_15-45-4.png?version=1&modificationDate=1783262008979&api=v2)

*图 4-6. 输入句子在被任务特定模型处理之前，首先被送入分词器。*

这些词元是大多数语言模型的核心，正如在第 2 章中深入探讨的那样。这些词元的一个主要好处是，即使它们不在训练数据中，也可以组合起来生成表示，如图 4-7 所示。

![](https://wiki.suncaper.net/download/attachments/183666703/image-2025-7-4_15-45-27.png?version=1&modificationDate=1783262008971&api=v2)

*图 4-7. 通过将未知单词分解为词元，仍然可以生成词嵌入。*

加载完所有必要组件后，我们可以继续在数据的测试集上使用我们的模型：


```text
import numpy as np
from tqdm import tqdm
from transformers.pipelines.pt_utils import KeyDataset

# 运行推理
y_pred = []
for output in tqdm(pipe(KeyDataset(data["test"], "text")), total=len(data["test"])):
    negative_score = output[0]["score"]
    positive_score = output[2]["score"]
    assignment = np.argmax([negative_score, positive_score])
    y_pred.append(assignment)
```


现在我们已经生成了预测，剩下要做的就是评估。我们创建一个小函数，以便在本章中方便地使用：


```text
from sklearn.metrics import classification_report

def evaluate_performance(y_true, y_pred):
    """创建并打印分类报告"""
    performance = classification_report(
        y_true, y_pred,
        target_names=["Negative Review", "Positive Review"]
    )
    print(performance)
```


接下来，让我们创建分类报告：


```text
evaluate_performance(data["test"]["label"], y_pred)


precision    recall  f1-score   support
Negative Review       0.76      0.88      0.81       533
Positive Review       0.86      0.72      0.78       533

       accuracy                           0.80      1066
      macro avg       0.81      0.80      0.80      1066
   weighted avg       0.81      0.80      0.80      1066
```


要读懂这个分类报告，让我们首先探讨如何识别正确和错误的预测。根据我们预测的正确性（真/假）和预测的类别（阳性/阴性），有四种组合。我们可以将这些组合以矩阵的形式表示，通常称为混淆矩阵，如图 4-8 所示。

![](https://wiki.suncaper.net/download/attachments/183666703/image-2025-7-4_15-47-25.png?version=1&modificationDate=1783262008962&api=v2)


*图 4-8. 混淆矩阵描述了我们可以做出的四种类型的预测。*

利用混淆矩阵，我们可以推导出几个公式来描述模型的质量。在先前生成的分类报告中，我们可以看到四种这样的方法，即精确率、召回率、准确率和 F1 分数：

-

**精确率（Precision）** 衡量找到的项目中有多少是相关的，这表明了相关结果的准确性。


-

**召回率（Recall）** 指的是找到了多少相关的类别，这表明了其找到所有相关结果的能力。


-

**准确率（Accuracy）** 指的是模型在所有预测中做出的正确预测数，这表明了模型的整体正确性。


-

**F1 分数（F1 score）** 平衡了精确率和召回率，以衡量模型的整体性能。


这四个指标在图 4-9 中进行了说明，该图使用前面提到的分类报告来描述它们。

![](https://wiki.suncaper.net/download/attachments/183666703/image-2025-7-4_15-48-0.png?version=1&modificationDate=1783262008955&api=v2)

*图 4-9. 分类报告描述了评估模型性能的几个指标。*

在本书的示例中，我们将考虑 F1 分数的加权平均值，以确保每个类别都得到平等的对待。我们的预训练 BERT 模型给了我们 0.80 的 F1 分数（我们从 weighted avg 行和 f1-score 列读取此值），对于一个未在我们特定领域数据上训练的模型来说，这已经很棒了！

为了提高所选模型的性能，我们可以做几件事，包括选择一个在我们领域数据（本例中为影评）上训练过的模型，例如 DistilBERT base uncased finetuned SST-2。我们也可以将注意力转向另一种表示模型，即嵌入模型。
