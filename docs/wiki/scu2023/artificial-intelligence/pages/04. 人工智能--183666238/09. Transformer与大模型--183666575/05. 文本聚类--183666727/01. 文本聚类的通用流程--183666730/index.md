---
title: "01. 文本聚类的通用流程"
confluence_page_id: 183666730
confluence_url: https://wiki.suncaper.net/pages/viewpage.action?pageId=183666730
version: 1
updated_at: 2026-07-05T14:33:29.366Z
---
在本章中，我们将在ArXiv文章上运行聚类和主题建模算法。ArXiv是一个主要面向计算机科学、数学和物理领域的开放的学术文章平台。为了与本书主题保持一致，我们将探索计算与语言领域的文章。arxiv_nlp这一数据集包含1991年至2024年间来自ArXivcs.CL（计算与语言）板块的44949篇摘要。我们加载数据，并为每篇文章的摘要、标题和年份创建单独的变量：


```text
from datasets import load_dataset

dataset = load_dataset("maartengr/arxiv_nlp")["train"]
# Extract metadata
abstracts = dataset["Abstracts"]
titles = dataset["Titles"]
```


文本聚类不仅可以发现已知的数据模式，更可以挖掘不为人知的数据模式。它可以帮助你直观地理解任务（如分类任务）及其复杂性。因此，文本聚类的应用范围广阔，不仅限于快速、探索性的数据分析。虽然文本聚类的方法有很多，从基于图的神经网络到基于质心的聚类技术，但当前比较流行的通用流程主要包含以下三个步骤（每一步对应一种算法）​：

 第一步，使用嵌入模型(embedding model)将输入文档转换为嵌入向量；第二步，使用降维模型(dimensionality reduction model)将嵌入向量降至更低维度空间；第三步，使用聚类模型(cluster model)对降维后的嵌入向量进行聚类。

## 一、嵌入向量

第一步是将我们的文本数据转换为嵌入向量，如图5-3所示。回顾前几章的内容，嵌入向量是试图捕捉文本含义的数值表示。

![](https://wiki.suncaper.net/download/attachments/183666730/image-2025-7-10_20-4-14.png?version=1&modificationDate=1783262009457&api=v2)

选择为语义相似度任务优化的嵌入模型对聚类任务特别重要，因为我们是在寻找语义相似的一组文档。与上一章一样，我们将使用MTEB排行榜来选择嵌入模型。我们需要一个在聚类任务上表现不错且足够小，能快速运行的嵌入模型。这次选择thenlper/gte-small模型。这是一个较新的模型，在聚类任务上的表现优于前者，而且由于体积小

，推理速度更快。当然，你也可以随意尝试其他新近发布的模型。


```text
from sentence_transformers import SentenceTransformer
# Create an embedding for each abstract
embedding_model = SentenceTransformer("thenlper/gte-small")
embeddings = embedding_model.encode(abstracts, show_progress_bar=True)
```


检查一下每个文档嵌入包含多少个值：


```text
# Check the dimensions of the resulting embeddings
embeddings.shape
```


每个嵌入向量包含384个值，这些值共同构成了文档的语义表示。你可以将这些嵌入向量视为我们要进行聚类的特征。

## 二、嵌入降维

在进行聚类之前，首先需要考虑嵌入向量的高维特性。随着维度的增加，每个维度中可能的取值数量呈指数级增长，在每个维度中寻找所有子空间变得越来越复杂。因此，高维数据对许多聚类技术来说是一个难题，因为识别有意义的聚类变得更加困难。我们可以通过降维来解决这个问题。如图5-4所示，降维技术允许我们减小维度空间的大小，用更少的维度来表示相同的数据。降维技术的目标是通过寻找低维表示来保持高维数据的全局结构。

![](https://wiki.suncaper.net/download/attachments/183666730/image-2025-7-10_20-13-32.png?version=1&modificationDate=1783262009449&api=v2)

请注意，降维是一种压缩技术，其底层算法并不是随意删除维度这么简单。为了帮助聚类模型更高效地创建有意义的簇，如图5-5所示，我们的聚类流程中的第二步采用了降维处理。

![](https://wiki.suncaper.net/download/attachments/183666730/image-2025-7-10_20-13-53.png?version=1&modificationDate=1783262009441&api=v2)

主成分分析(Principal Component Analysis，PCA)[插图]以及统一流形逼近和投影(Uniform Manifold Approximation and Projection，UMAP)[插图]是著名的降维方法。对于这个流程，我们选择使用UMAP，因为它在处理非线性关系和结构方面比PCA表现更好。需要注意的是，降维技术并非完美无缺。它们无法完美地将高维数据压缩到低维表示中。这个过程总是会损失一些信息。因此，需要在降维和保留尽可能多的信息之间找到平衡点。要执行降维，需要实例化UMAP类并将生成的嵌入向量传递给它：


```text
from umap import UMAP

# We reduce the input embeddings from 384 dimensions to 5
umap_model = UMAP(n_components=5, min_dist=0.0, metric='cosine', random_state=42)
reduced_embeddings = umap_model.fit_transform(embeddings)
print(reduced_embeddings.shape)
```


我们可以使用n_components参数来决定低维空间的形状，这里设为5维。通常，5和10之间的值能很好地捕捉高维全局结构。min_dist参数是嵌入点之间的最小距离。我们将其设为0，通常这会产生更紧密的簇。我们将metric设置为"cosine"，因为基于欧氏距离的方法在处理高维数据时会遇到问题。请注意，在UMAP中设置random_state将使结果在不同会话中可重现，但会禁用并行处理，因此会导致训练速度变慢。

## 三、对降维后的嵌入向量进行聚类

第三步是对降维后的嵌入向量进行聚类。

![](https://wiki.suncaper.net/download/attachments/183666730/image-2025-7-10_20-19-4.png?version=1&modificationDate=1783262009415&api=v2)

虽然我们通常选择像k均值聚类(k-means)这样的基于质心的算法，但它需要生成一组预设的簇，而我们事先并不知道簇的数量。而基于密度的算法可以自由计算簇的数量，并且不会强制所有数据点属于某个簇，如图5-7所示。

![](https://wiki.suncaper.net/download/attachments/183666730/image-2025-7-10_20-19-28.png?version=1&modificationDate=1783262009406&api=v2)

一个常见的基于密度的算法是HDBSCAN（Hierarchical Density-Based SpatialClustering of Applications with Noise，具有噪声的分层密度空间聚类）[插图]。HDBSCAN是聚类算法DBSCAN的层次化变体，它无须显式指定簇的数量就能发现密集的（微型）簇[插图]。作为一种基于密度的方法，HDBSCAN还可以检测数据中的离群点， 即不属于任何簇的数据点。这些离群点不会被分配或强制归属于任何簇，换句话说，它们会被忽略。由于ArXiv文章可能包含一些小众论文，使用能够检测离群点的模型可能会很有帮助。与之前的包一样，使用HDBSCAN也很简单。我们只需要实例化模型，并将降维后的嵌入向量传递给它：


```text
from hdbscan import HDBSCAN
# We fit the model and extract the clusters
hdbscan_model = HDBSCAN(min_cluster_size=50, metric="euclidean", cluster_selection_method="eom").fit(reduced_embeddings)
clusters = hdbscan_model.labels_
# How many clusters did we generate?
len(set(clusters))
```


使用HDBSCAN，我们在数据集中生成了156个簇。要创建更多簇，需要减小min_cluster_size的值，它代表一个簇的最小规模。

## 四、检查生成的簇

现在我们已经生成了簇，可以手动检查每个簇并探索每个簇中分配的文档，以了解其内容。例如，从簇0中随机抽取几个文档：


```text
import numpy as np
 # Print first three documents in cluster 0
cluster = 0
for index in np.where(clusters==cluster)[0][:3]:
 print(abstracts[index][:300] + "... \n")

# 结果如下：
This works aims to design a statistical machine translation
from English text
 to American Sign Language (ASL). The system is based on Moses
tool with some
 modifications and the results are synthesized through a 3D
avatar for
 interpretation. First, we translate the input text to gloss, a
written fo...
 Researches on signed languages still strongly dissociate lin-
guistic issues
 related on phonological and phonetic aspects, and gesture
studies for
 recognition and synthesis purposes. This paper focuses on the
imbrication of
 motion and meaning for the analysis, synthesis and evaluation
of sign lang..
```


从打印的文档来看，这个簇似乎主要包含有关手语翻译的文档，很有趣！我们可以更进一步，尝试可视化结果，这样就不用手动检查所有文档了。为此，我们需要将文档嵌入降至二维，这样就可以在x-y平面上绘制文档：


```text
import pandas as pd

# (Original: # 将384维的嵌入向量降至二维以便于可视化)
# Reduce the 384-dimensional embedding vectors to two dimensions for easier visualization
reduced_embeddings = UMAP(
    n_components=2,
    min_dist=0.0,
    metric="cosine",
    random_state=42  # Note: random_state needs a value, I've added 42 for reproducibility
).fit_transform(embeddings)

# (Original: # 创建数据框)
# Create a DataFrame
df = pd.DataFrame(reduced_embeddings, columns=["x", "y"])
df["title"] = titles
df["cluster"] = [str(c) for c in clusters]

# (Original: # 选择离群点和非离群点 (聚类))
# Select outliers and non-outliers (from clustering)
clusters_df = df.loc[df.cluster != "-1", :]
outliers_df = df.loc[df.cluster == "-1", :]
```


我们还分别为簇和离群点创建了数据框（clusters_df和outliers_df）​，通常我们想要关注并突出显示这些簇。出于可视化目的使用任何降维技术都会造成信息损失，其结果仅仅是原始嵌入向量的一个近似表示。尽管它很有参考价值，但可能会使簇靠得更近或远离其实际位置。因此，人工评估（也就是我们自己检查簇）是聚类分析的关键组成部分！为了生成静态图，我们将使用广为人知的绘图库matplotlib：


```text
import matplotlib.pyplot as plt

# (Original: # 分别绘制离群点和非离群点)
# Plot the outliers and non-outliers separately
plt.scatter(outliers_df.x, outliers_df.y, alpha=0.05, s=2, c="grey")
plt.scatter(
    clusters_df.x, clusters_df.y, c=clusters_df.cluster.astype(int),
    alpha=0.6, s=2, cmap="tab20b"
)
plt.axis("off")
```


结果如图5-8所示，它很好地捕捉到了主要的簇。注意观察那些颜色相同的点，颜色相同表明HDBSCAN将它们分到了同一组。由于我们有大量的簇，绘图库会在簇之间循环使用颜色，所以并非所有绿色的点都属于同一个簇。

![](https://wiki.suncaper.net/download/attachments/183666730/image-2025-7-10_20-28-20.png?version=1&modificationDate=1783262009399&api=v2)

这种可视化效果很吸引人，但还不足以让我们看到聚类过程内部发生了什么。要扩展这种可视化效果，我们可以从文本聚类转向主题建模。
