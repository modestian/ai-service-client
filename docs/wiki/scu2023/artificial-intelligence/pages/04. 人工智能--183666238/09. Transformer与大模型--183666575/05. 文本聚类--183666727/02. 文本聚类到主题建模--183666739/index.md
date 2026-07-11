---
title: "02. 文本聚类到主题建模"
confluence_page_id: 183666739
confluence_url: https://wiki.suncaper.net/pages/viewpage.action?pageId=183666739
version: 1
updated_at: 2026-07-05T14:33:29.507Z
---
文本聚类是在大型文档集合中发现结构的有力工具。在之前的例子中，我们可以手动检查每个簇，并根据其文档集合来识别它们。例如，我们分析了一个包含手语相关文档的簇，因此可以说这个簇的主题是“手语”​。这种在文本数据集合中寻找主题或潜在语义的思路，通常被称为主题建模。如图5-9所示，传统上，主题建模的目标是找到一组最能代表、捕捉主题含义的关键词或短语。主题建模技术并非将主题标记为“手语”​，而是使用诸如“手势”​“语言”​“翻译”等关键词来描述主题。因此，结果并不是单一的标签，用户需要通过这些关键词来理解主题的含义。

![](https://wiki.suncaper.net/download/attachments/183666739/image-2025-7-10_20-30-33.png?version=1&modificationDate=1783262009829&api=v2)

经典方法，如潜在狄利克雷分配(latent Dirichlet allocation，LDA)，假设每个主题都由语料库词表中词的概率分布来表示[插图]。图5-10展示了词表中的每个词是如何根据其与每个主题的相关性被评分的。

![](https://wiki.suncaper.net/download/attachments/183666739/image-2025-7-10_20-30-53.png?version=1&modificationDate=1783262009821&api=v2)

这些经典方法通常使用词袋技术提取文本数据的主要特征，而没有考虑词和短语的上下文及含义。相比之下，文本聚类示例则考虑了这两方面，因为它依赖基于Transformer的嵌入向量，这种嵌入向量通过注意力机制针对语义相似性和上下文含义进行了优化。在本节中，我们将通过一个高度模块化的文本聚类和主题建模框架BERTopic，将文本聚类扩展到主题建模领域。

## 一、BERTopic：一个模块化主题建模框架

BERTopic是一种主题建模技术，它利用语义相似的文本聚类来提取各种类型的主题表示[插图]。BERTopic处理流程可以分为两个部分。第一部分是聚类。首先，如图5-11所示，我们采用与前面文本聚类示例相同的步骤进行主题建模。我们对文档进行嵌入、降维，最后对降维后的嵌入向量进行聚类，从而创建语义相似的文档组。

![](https://wiki.suncaper.net/download/attachments/183666739/image-2025-7-10_20-31-49.png?version=1&modificationDate=1783262009811&api=v2)

其次，它利用经典的词袋方法，对词表中的词在语料库中的分布建模。正如我们在第1章中简要讨论的，词袋模型将文档看作由一组词组成的“袋子”​，统计每个词在文档中出现的次数。由此产生的表示，可以用来提取文档中出现最频繁的那些词。

![](https://wiki.suncaper.net/download/attachments/183666739/image-2025-7-10_20-33-11.png?version=1&modificationDate=1783262009793&api=v2)

然而，这里有两个需要注意的问题。其一，这是文档级别的表示，而我们需要的是簇级别的视角。为了解决这个问题，我们统计整个簇中而不是单个文档中的词频，如图5-13所示。

![](https://wiki.suncaper.net/download/attachments/183666739/image-2025-7-10_20-33-59.png?version=1&modificationDate=1783262009785&api=v2)

其二，像the和I这样的停用词(stop word)在文档中经常出现，但对文档的实际含义贡献很小。BERTopic使用基于类的词频-逆文档频率(c-TF-IDF)，来提升对单个簇更有意义的词的权重，降低在所有簇中都常用的词的权重。词袋中的每个词的词频（c-TF-IDF中的c-TF）都要乘以每个词的IDF值。如图5-14所示，IDF值的计算方法是：所有簇中所有词的平均频次(A)除以当前词的总频次([插图])，加上1，再取对数（本书此处及后续取对数操作的底数均为e）​。

![](https://wiki.suncaper.net/download/attachments/183666739/image-2025-7-10_20-34-24.png?version=1&modificationDate=1783262009777&api=v2)

结果是每个词的权重(IDF)，我们可以将其与词频(c-TF)相乘得到加权值(c-TF-IDF)。BERTopic处理流程的第二部分是主题表示。如图5-15所示，此处允许我们生成之前看到的词分布。我们可以使用scikit-learn的CountVectorizer来生成词袋（或词频）表示。在这里，每个簇被视为一个主题，对语料库的词表有特定的排序。

![](https://wiki.suncaper.net/download/attachments/183666739/image-2025-7-10_20-34-57.png?version=1&modificationDate=1783262009768&api=v2)

将聚类和主题表示这两个部分结合在一起，就形成了完整的BERTopic处理流程，如图5-16所示。通过这个处理流程，我们可以聚类语义相似的文档，并从簇中生成由几个关键词表示的主题。一个词在主题中的权重越高，它就越能代表该主题。

![](https://wiki.suncaper.net/download/attachments/183666739/image-2025-7-10_20-35-26.png?version=1&modificationDate=1783262009762&api=v2)

该处理流程的一个主要优势是，聚类和主题表示这两个部分在很大程度上是相互独立的。例如，使用c-TF-IDF时，我们不依赖于聚类文档时使用的模型。这使得处理流程的每个组件都具有显著的模块化特性。正如我们将在本章后面探讨的那样，这是微调主题表示的绝佳起点。如图5-17所示，sentence-transformers是默认的嵌入模型，但可以用任何其他嵌入技术替换。这同样适用于所有其他步骤。如果你不想使用HDBSCAN生成离群点，可以使用k均值聚类替代。

![](https://wiki.suncaper.net/download/attachments/183666739/image-2025-7-10_20-35-56.png?version=1&modificationDate=1783262009754&api=v2)

你可以把这种模块化看作乐高积木：处理流程的每个部分都可以完全被另一个类似的算法替换。通过这种模块化的方式，新发布的模型可以被整合到其架构中。随着语言人工智能领域的发展，BERTopic也在不断成长！

**BERTopic的模块化特性**

BERTopic的模块化设计还有另一个优势：它可以在使用同一个基础模型的前提下，根据不同的使用场景灵活调整。例如，BERTopic支持多种算法变体：·

- 引导式主题建模·
- （半）监督主题建模·
- 层次化主题建模·
- 动态主题建模·
- 多模态主题建模·
- 多视角主题建模· 在线和增量主题建模·
- 零样本主题建模·
- ……

模块化和算法的灵活性是作者将BERTopic打造成主题建模一站式解决方案的基础。你可以在BERTopic的官方文档或GitHub仓库中找到其完整功能概述。

要在我们的ArXiv数据集上运行BERTopic，可以使用之前定义的模型和嵌入向量（虽然这不是必需的）​：


```text
from bertopic import BERTopic

# (Original: # 使用之前定义的模型训练我们的模型)
# Use the previously defined models to train our model
topic_model = BERTopic(
    embedding_model=embedding_model,
    umap_model=umap_model,
    hdbscan_model=hdbscan_model,
    verbose=True
).fit(abstracts, embeddings)
```


让我们先来探索一下创建的主题。get_topic_info()方法可以帮助我们快速了解所发现的主题：


```text
topic_model.get_topic_info()
```


![](https://wiki.suncaper.net/download/attachments/183666739/image-2025-7-10_20-39-50.png?version=1&modificationDate=1783262009746&api=v2)

每个主题都由几个关键词表示，这些关键词在Name列中用“_”连接。Name列显示了最能代表该主题的四个关键词，让我们能够快速了解主题的内容。你可能已经注意到，第一个主题被标记为-1。该主题包含了所有无法归入某个主题的文档，这些文档被视为离群点。这是聚类算法HDBSCAN的结果，它不会强制所有点都被聚类。要删除离群点，可以使用非离群算法（如k均值聚类）​，或使用BERTopic的reduce_outliers()函数将离群点重新分配到主题中。我们可以使用get_topic()函数查看特定的主题，探索哪些关键词最能代表它们。例如，主题0包含以下关键词：

![](https://wiki.suncaper.net/download/attachments/183666739/image-2025-7-10_20-40-17.png?version=1&modificationDate=1783262009738&api=v2)

主题0包含关键词speech、asr和recognition等。基于这些关键词，该主题看起来是关于自动语音识别(automatic speech recognition，ASR)的。我们可以使用find_topics()函数基于搜索词来查找特定主题。让我们搜索一个关于主题建模的主题：

![](https://wiki.suncaper.net/download/attachments/183666739/image-2025-7-10_20-40-44.png?version=1&modificationDate=1783262009731&api=v2)

这表明主题22与我们的搜索词具有较高的相似度（超过0.95）​。进一步查看该主题，可以看到它确实是一个关于主题建模的主题。

![](https://wiki.suncaper.net/download/attachments/183666739/image-2025-7-10_20-41-30.png?version=1&modificationDate=1783262009722&api=v2)

尽管已知这个主题是关于主题建模的，我们还是看看BERTopic文章的摘要是否也被分配到了这个主题：

![](https://wiki.suncaper.net/download/attachments/183666739/image-2025-7-10_20-41-56.png?version=1&modificationDate=1783262009707&api=v2)

确实如此！这些功能让我们能够快速找到感兴趣的主题。BERTopic的模块化设计为用户提供了大量选择，可能因此会让人感到无从下手。为此，BERTopic的作者编写了最佳实践指南（参见GitHub上关于BERTopic的“Best Practices”​）​，其中介绍了加快训练速度、改进表示等常见做法。

为了让主题探索变得更容易，我们可以回顾一下文本聚类示例。在例子中，我们创建了一个静态可视化工具来查看所创建主题的一般结构。借助BERTopic，我们可以创建一个交互式版本，快速探索主题模型识别出了哪些主题以及特定主题下的相关文档。

要做到这一点，我们需要使用通过UMAP创建的二维嵌入向量reduced_embeddings。此外，将鼠标悬停在文档上将显示标题（而不是摘要）​，这样能够快速了解主题中的文档：


```text
# (Original: # 可视化主题和文档)
# Visualize topics and documents
fig = topic_model.visualize_documents(
    titles,
    reduced_embeddings=reduced_embeddings,
    width=1200,
    hide_annotations=True
)

# (Original: # 更新图例字体设置以便于可视化)
# Update legend font settings for better visualization
fig.update_layout(font=dict(size=16))
```


如图5-18所示，这个交互式图表让我们能够快速了解所创建的主题。你可以放大查看单个文档，或者双击右侧的主题单独查看。

![](https://wiki.suncaper.net/download/attachments/183666739/image-2025-7-10_20-44-3.png?version=1&modificationDate=1783262009697&api=v2)

BERTopic提供了多种可视化选项，其中有三种值得探索，有助于了解主题之间的关系：


```text
# (Original: # 可视化带有关键词排名的条形图)
# Visualize a bar chart with keyword rankings
topic_model.visualize_barchart()

# (Original: # 可视化主题之间的关系)
# Visualize the relationships between topics
topic_model.visualize_heatmap(n_clusters=30)

# (Original: # 可视化主题的潜在层次结构)
# Visualize the latent hierarchical structure of topics
topic_model.visualize_hierarchy()
```


## 二、添加特殊的“乐高积木块”

我们目前介绍的BERTopic处理流程虽然具有快速且模块化的优点，但仍有一个缺点：它仍然通过词袋模型来表示主题，没有考虑语义结构。解决方案是利用词袋表示的优势，即它能够快速生成有意义的表示，结合更强大但速度较慢的技术（如嵌入模型）来优化它。如图5-19所示，我们可以对词的初始分布进行重新排序，以改进最终的表示。需要注意的是，对初始结果集进行重新排序的思想是语义搜索的主要特点之一，我们将在第8章详细讨论相关主题。

![](https://wiki.suncaper.net/download/attachments/183666739/image-2025-7-10_20-46-35.png?version=1&modificationDate=1783262009680&api=v2)

因此，如图5-20所示，我们可以设计一个新的“乐高积木块”​，它接收这个初始主题表示，输出改进后的表示。

![](https://wiki.suncaper.net/download/attachments/183666739/image-2025-7-10_20-46-54.png?version=1&modificationDate=1783262009672&api=v2)

在BERTopic中，这类重排序模型被称为表示模型。这种方法的一个主要优势是，优化主题表示的过程只需要循环执行与主题数量相等的次数。例如，我们有数百万个文档和一百个主题，表示模块只需要对每个主题应用一次，而无须对每个文档都应用一次。如图5-21所示，BERTopic设计了多种表示模块，允许你微调表示。表示模块甚至可以多次堆叠，使用不同的方法来微调表示。

![](https://wiki.suncaper.net/download/attachments/183666739/image-2025-7-10_20-47-24.png?version=1&modificationDate=1783262009662&api=v2)

在探索如何使用这些表示模块之前，我们需要做两件事。第一，我们要保存原始的主题表示，这样就更容易比较使用和不使用表示模型的结果：


```text
# 保存原始表示
from copy import deepcopy
original_topics = deepcopy(topic_model.topic_representations_)
```


第二，我们创建一个简单的封装函数，用于快速可视化主题词的差异，以比较使用和不使用表示模型的结果：


```text
def topic_differences(model, original_topics, nr_topics=5):
    """显示两个模型之间主题表示的差异"""
    df = pd.DataFrame(columns=["Topic", "Original", "Updated"])
    for topic in range(nr_topics):
        # 每个模型、每个主题提取前5个词
        og_words = " | ".join(list(zip(*original_topics[topic]))[0][:5])
        new_words = " | ".join(list(zip(*model.get_topic(topic)))[0][:5])
        df.loc[len(df)] = [topic, og_words, new_words]
    return df
```


**KeyBERTInspired**

我们要探索的第一个表示模块是KeyBERTInspired。顾名思义，KeyBERTInspired是受关键词提取包KeyBERT[插图]启发的方法。KeyBERT通过计算、比较词嵌入和文档嵌入之间的余弦相似度来提取文本中的关键词。BERTopic使用了类似的方法。KeyBERTInspired使用c-TF-IDF来提取每个主题中最具代表性的文档，方法是计算文档的c-TF-IDF值与其对应主题的相似度。如图5-22所示，它计算每个主题的平均文档嵌入，并将其与候选关键词的嵌入向量进行比较，以重新排序关键词。

![](https://wiki.suncaper.net/download/attachments/183666739/image-2025-7-10_20-49-22.png?version=1&modificationDate=1783262009654&api=v2)

由于BERTopic的模块化特性，我们可以使用KeyBERTInspired更新初始主题表示，而无须执行降维和聚类步骤：


```text
from bertopic.representation import KeyBERTInspired
# 使用KeyBERTInspired更新主题表示
representation_model = KeyBERTInspired()
topic_model.update_topics(abstracts, representation_model=representation_model)
# 展示主题差异
topic_differences(topic_model, original_topics)
```


![](https://wiki.suncaper.net/download/attachments/183666739/image-2025-7-10_20-50-13.png?version=1&modificationDate=1783262009644&api=v2)

与原始模型相比，更新后的模型提取出的主题更易于阅读。这也展示了基于嵌入的技术的缺点。在原始模型中，像nmt（主题3）这样代表神经机器翻译的词被删除了，因为模型无法正确表示这个实体。对于领域专家来说，这些缩写的信息是非常有价值的。

**最大边际相关性**

使用c-TF-IDF和前面展示的KeyBERTInspired技术，生成的主题表示中仍然存在显著的冗余。

例如，在主题表示中同时出现了summaries和summary这样相似的词，这就形成了冗余。我们可以使用最大边际相关性(maximal marginal relevance，MMR)来使主题表示更加多样化。该算法的目的是找到一组相互之间具有差异性，但仍然与所比较的文档相关的关键词。它实现这一点的原理是嵌入一组候选关键词，并迭代计算下一个最佳关键词。这需要设置一个多样性参数，用于指示关键词需要多大的差异性。

在BERTopic中，我们使用MMR将初始关键词集（比如30个）转换为更小但更多样化的关键词集（比如10个）​。它过滤掉冗余词，只保留对主题表示有新贡献的词。实现这一点相当简单：


```text
from bertopic.representation import MaximalMarginalRelevance
# 将主题表示更新为最大边际相关性
representation_model = MaximalMarginalRelevance(diversity=0.2)
topic_model.update_topics(abstracts, representation_model=representation_model)
# 展示主题差异
topic_differences(topic_model, original_topics)
```


![](https://wiki.suncaper.net/download/attachments/183666739/image-2025-7-10_20-51-44.png?version=1&modificationDate=1783262009627&api=v2)

生成的主题显示出更多样化的表示。例如，主题4不仅显示了summary的相关词，还添加了几个其他可能对整体表示有更多贡献的词。KeyBERTInspired和MMR都是改进初始主题表示的出色技术。特别是KeyBERTInspired，由于它注重词和文档之间的语义关系，因此几乎去除了所有的停用词。

## 三、文本生成的“乐高积木块”

在前面的例子中，BERTopic中的表示模块一直用作重排序模块。然而，正如我们在上一章探讨的那样，生成模型在各种任务中都具有巨大潜力。

我们可以通过遵循重排序过程的一部分，在BERTopic中高效地使用生成模型。我们不使用生成模型来识别所有文档的主题（可能有数百万个）​，而是使用生成模型为我们的主题生成标签。如图5-23所示，我们不是生成或重排关键词，而是要求模型基于先前生成的关键词和一小组典型文档生成简短的标签。

![](https://wiki.suncaper.net/download/attachments/183666739/image-2025-7-10_20-52-55.png?version=1&modificationDate=1783262009620&api=v2)

图5-23中的提示词包含两个组成部分。首先，通过[DOCUMENTS]标签插入的文档是最能代表该主题的一小部分文档，通常是4个，这些文档是基于其c-TF-IDF值与主题的余弦相似度最高而选择的。其次，构成主题的关键词也会传递给提示词，并使用[KEYWORDS]标签引用。这些关键词可以由c-TF-IDF或我们之前讨论过的任何其他表示方法生成。

因此，我们只需要为每个主题使用一次生成模型（可能有数百个主题）​，而无须为每个文档使用一次（可能有数百万个文档）​。我们可以从多种生成模型中选择，包括开源模型和专有模型。让我们从上一章探讨过的FLAN-T5模型开始。我们创建一个适用于该模型的提示词，并通过representation_model参数在BERTopic中使用它：


```text
from transformers import pipeline
from bertopic.representation import TextGeneration
prompt = """I have a topic that contains the following documents:
[DOCUMENTS]
The topic is described by the following keywords: '[KEYWORDS]'.
Based on the documents and keywords, what is this topic about?"""
# 使用FLAN-T5更新主题表示
generator = pipeline("text2text-generation", model="google/flan-t5-small")
representation_model = TextGeneration(
    generator, prompt=prompt, doc_length=50, tokenizer="whitespace"
)
topic_model.update_topics(abstracts, representation_model=representation_model)
# 展示主题差异
topic_differences(topic_model, original_topics)
```


![](https://wiki.suncaper.net/download/attachments/183666739/image-2025-7-10_20-53-58.png?version=1&modificationDate=1783262009612&api=v2)

将这些标签与原始表示进行比较，有些标签，如Summarization（摘要）​，看起来很合理。然而，其他一些标签，如Science/Tech（科学/技术）似乎过于宽泛，没有很好地体现原始主题。让我们看看OpenAI的GPT-3.5表现如何，这个模型不仅更大，而且应该具有更强的语言能力：


```text
import openai
from bertopic.representation import OpenAI
prompt = """
I have a topic that contains the following documents:
[DOCUMENTS]
The topic is described by the following keywords: [KEYWORDS]
Based on the information above, extract a short topic label in the following
format:
topic: <short topic label>
"""
# 使用GPT-3.5更新主题表示
client = openai.OpenAI(api_key="YOUR_KEY_HERE")
representation_model = OpenAI(
    client, model="gpt-3.5-turbo", exponential_backoff=True, chat=True,
prompt=prompt
)
topic_model.update_topics(abstracts, representation_model=representation_model)
# 展示主题差异
topic_differences(topic_model, original_topics)
```


![](https://wiki.suncaper.net/download/attachments/183666739/image-2025-7-10_20-55-4.png?version=1&modificationDate=1783262009601&api=v2)

生成的标签令人印象深刻！我们甚至还没有使用GPT-4，但得到的标签似乎比之前的例子更有信息量。需要注意的是，BERTopic不仅限于使用OpenAI的产品，还支持本地后端。

虽然看起来我们不再需要关键词了，但关键词仍然能代表输入文档的特征。没有任何模型是完美的，因此通常建议生成多个主题表示。BERTopic支持通过不同的方式来表示所有主题。例如，你可以同时使用KeyBERTInspired、MMR和GPT-3.5从不同的视角解释同一主题。

有了这些由GPT-3.5生成的标签，我们可以使用datamapplot包创建精美的可视化图表（图5-24）​：


```text
# 可视化主题和文档
fig = topic_model.visualize_document_datamap(
    titles,
    topics=list(range(20)),
    reduced_embeddings=reduced_embeddings,
    width=1200,
    label_font_size=11,
    label_wrap_width=20,
    use_medoids=True,
)
```


![](https://wiki.suncaper.net/download/attachments/183666739/image-2025-7-10_20-56-27.png?version=1&modificationDate=1783262009592&api=v2)
