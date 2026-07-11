---
title: "02. 利用嵌入向量的分类任务"
confluence_page_id: 183666711
confluence_url: https://wiki.suncaper.net/pages/viewpage.action?pageId=183666711
version: 1
updated_at: 2026-07-05T14:33:29.048Z
---
在前面的例子中，我们使用了一个预训练的任务特定模型进行情感分析。但是，如果我们找不到一个为这个特定任务预训练的模型该怎么办？我们是否需要自己微调一个表示模型？答案是不需要！

有时候，如果您有足够的计算资源，您可能想自己微调模型（参见第 11 章）。然而，不是每个人都能接触到大量的计算资源。这时，通用目的的嵌入模型就派上用场了。

## 一、监督分类

与前面的例子不同，我们可以通过一种更经典的方法自己完成部分训练过程。我们不直接使用表示模型进行分类，而是使用嵌入模型来生成特征。然后，这些特征可以被送入一个分类器，从而创建一个两步法，如图 4-10 所示。

![](https://wiki.suncaper.net/download/attachments/183666711/image-2025-7-4_15-55-27.png?version=1&modificationDate=1783262009129&api=v2)

*图 4-10. 特征提取步骤和分类步骤是分开的。*

这种分离的一个主要好处是我们不需要微调我们的嵌入模型，这可能成本高昂。相反，我们可以在 CPU 上训练一个分类器，比如逻辑回归。

第一步，我们使用嵌入模型将文本输入转换为嵌入，如图 4-11 所示。请注意，该模型同样保持冻结状态，在训练过程中不被更新。

![](https://wiki.suncaper.net/download/attachments/183666711/image-2025-7-4_15-56-4.png?version=1&modificationDate=1783262009121&api=v2)

*图 4-11. 在第 1 步中，我们使用嵌入模型提取特征并将输入文本转换为嵌入。*

我们可以使用 sentence-transformer 这个流行的包来执行此步骤，以利用预训练的嵌入模型。⁶ 创建嵌入非常直接：


```text
from sentence_transformers import SentenceTransformer

# 加载模型
model = SentenceTransformer("sentence-transformers/all-mpnet-base-v2")

# 将文本转换为嵌入
train_embeddings = model.encode(data["train"]["text"], show_progress_bar=True)
test_embeddings = model.encode(data["test"]["text"], show_progress_bar=True)
```


正如我们在第 1 章中介绍的，这些嵌入是输入文本的数值表示。嵌入的值的数量，或维度，取决于底层的嵌入模型。让我们来探索一下我们模型的维度：


```text
train_embeddings.shape

(8530, 768)
```


这表明我们的 8,530 个输入文档中的每一个都有 768 的嵌入维度，因此每个嵌入包含 768 个数值。

在第二步中，这些嵌入作为分类器的输入特征，如图 4-12 所示。该分类器是可训练的，不限于逻辑回归，可以采取任何形式，只要它能执行分类。

![](https://wiki.suncaper.net/download/thumbnails/183666711/image-2025-7-4_15-57-19.png?version=1&modificationDate=1783262009112&api=v2)

*图 4-12. 使用嵌入作为我们的特征，我们在训练数据上训练一个逻辑回归模型。*

我们将保持这一步的简单性，使用逻辑回归作为分类器。为了训练它，我们只需要使用生成的嵌入和我们的标签：


```text
from sklearn.linear_model import LogisticRegression

# 在我们的训练嵌入上训练一个逻辑回归模型
clf = LogisticRegression(random_state=42)
clf.fit(train_embeddings, data["train"]["label"])
```


接下来，让我们评估我们的模型：


```text
# 预测先前未见过的实例
y_pred = clf.predict(test_embeddings)
evaluate_performance(data["test"]["label"], y_pred)

precision    recall  f1-score   support
Negative Review       0.85      0.86      0.85       533
Positive Review       0.86      0.85      0.85       533

       accuracy                           0.85      1066
      macro avg       0.85      0.85      0.85      1066
   weighted avg       0.85      0.85      0.85      1066
```


通过在我们的嵌入之上训练一个分类器，我们成功地获得了 0.85 的 F1 分数！这展示了在保持底层嵌入模型冻结的同时，训练一个轻量级分类器的可能性。

>

**提示**
在这个例子中，我们使用 sentence-transformers 来提取我们的嵌入，这可以从 GPU 中获益以加速推理。然而，我们可以通过使用外部 API 来创建嵌入，从而消除对 GPU 的依赖。生成嵌入的流行选择是 Cohere 和 OpenAI 的服务。因此，这将允许整个流程完全在 CPU 上运行。

## 二、如果我们没有标注数据怎么办？

在我们之前的例子中，我们有可以利用的标注数据，但在实践中可能并非总是如此。获取标注数据是一项资源密集型任务，可能需要大量的人力。此外，收集这些标签真的值得吗？

为了测试这一点，我们可以执行零样本分类（zero-shot classification），即我们没有任何标注数据来探索任务是否可行。虽然我们知道标签的定义（它们的名称），但我们没有标注数据来支持它们。零样本分类试图预测输入文本的标签，即使模型没有在这些标签上训练过，如图 4-13 所示。

![](https://wiki.suncaper.net/download/attachments/183666711/image-2025-7-4_15-59-22.png?version=1&modificationDate=1783262009103&api=v2)

*图 4-13. 在零样本分类中，我们没有标注数据，只有标签本身。零样本模型决定输入与候选标签的关系。*

要用嵌入进行零样本分类，我们可以使用一个巧妙的技巧。我们可以根据标签应该代表什么来描述我们的标签。例如，影评的负面标签可以被描述为“这是一条负面影评”。通过描述和嵌入标签及文档，我们就有了可以处理的数据。这个过程如图 4-14 所示，它允许我们生成自己的目标标签，而无需任何实际的标注数据。


![](https://wiki.suncaper.net/download/attachments/183666711/image-2025-7-4_15-59-59.png?version=1&modificationDate=1783262009094&api=v2)


*图 4-14. 要嵌入标签，我们首先需要给它们一个描述，例如“一条负面影评”。然后可以通过 sentence-transformers 将其嵌入。*

我们可以像之前一样使用 .encode 函数创建这些标签嵌入：


```text
# 为我们的标签创建嵌入
label_embeddings = model.encode(["A negative review", "A positive review"])
```


要为文档分配标签，我们可以对文档-标签对应用余弦相似度。这是向量之间夹角的余弦值，通过嵌入的点积除以它们长度的乘积来计算，如图 4-15 所示。

![](https://wiki.suncaper.net/download/attachments/183666711/image-2025-7-4_16-3-43.png?version=1&modificationDate=1783262009086&api=v2)

*图 4-15. 余弦相似度是两个向量或嵌入之间的夹角。在这个例子中，我们计算一个文档和两个可能的标签（正面和负面）之间的相似度。*

我们可以使用余弦相似度来检查一个给定文档与候选标签描述的相似程度。与文档相似度最高的标签被选为最终标签，如图 4-16 所示。

![](https://wiki.suncaper.net/download/attachments/183666711/image-2025-7-4_16-4-3.png?version=1&modificationDate=1783262009080&api=v2)

*图 4-16. 在嵌入标签描述和文档之后，我们可以对每个标签-文档对使用余弦相似度。*

要在嵌入上执行余弦相似度，我们只需要将文档嵌入与标签嵌入进行比较，并获得最佳匹配对：


```text
from sklearn.metrics.pairwise import cosine_similarity

# 为每个文档找到最匹配的标签
sim_matrix = cosine_similarity(test_embeddings, label_embeddings)
y_pred = np.argmax(sim_matrix, axis=1)
```


就这样！我们只需要为我们的标签想出名称就可以执行分类任务。让我们看看这种方法的效果如何：


```text
evaluate_performance(data["test"]["label"], y_pred)

precision    recall  f1-score   support
Negative Review       0.78      0.77      0.78       533
Positive Review       0.77      0.79      0.78       533

       accuracy                           0.78      1066
      macro avg       0.78      0.78      0.78      1066
   weighted avg       0.78      0.78      0.78      1066
```


>

**注意**
如果您熟悉基于 Transformer 模型的零样本分类，您可能会想知道为什么我们选择用嵌入来说明这一点。虽然自然语言推理模型在零样本分类方面非常出色，但这里的例子展示了嵌入在各种任务中的灵活性。您将在本书中看到，嵌入在大多数语言 AI 用例中都能找到，并且通常是一个被低估但极其重要的组成部分。

考虑到我们根本没有使用任何标注数据，0.78 的 F1 分数相当令人印象深刻！这恰恰说明了嵌入是多么通用和有用，特别是当您对如何使用它们有一点创意时。

>

**提示**
让我们来考验一下这种创造力。我们决定使用“一条负面/正面影评”作为我们标签的名称，但这可以改进。相反，我们可以通过使用“一条非常负面/正面的**电影**评论”来使它们更具体，更贴近我们的数据。这样，嵌入将捕捉到它是一篇影评，并会更多地关注两个标签的极端情况。试试看，并探索它如何影响结果。
