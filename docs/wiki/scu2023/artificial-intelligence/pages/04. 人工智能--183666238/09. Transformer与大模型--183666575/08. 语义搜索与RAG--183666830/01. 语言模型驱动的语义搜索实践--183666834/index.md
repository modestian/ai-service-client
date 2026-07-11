---
title: "01. 语言模型驱动的语义搜索实践"
confluence_page_id: 183666834
confluence_url: https://wiki.suncaper.net/pages/viewpage.action?pageId=183666834
version: 1
updated_at: 2026-07-05T14:33:31.400Z
---
接下来我们将系统探讨提升语言模型搜索性能的核心类型，依次解析稠密检索、重排序以及RAG的实现原理。

## 一、稠密检索

基于词嵌入的文本嵌入（向量化）技术可将语义信息映射至数值空间。如图8-4所示，这种空间映射使得语义相近的文本在向量空间中彼此邻近——例如文本1与文本2的语义相似度较高，而二者与文本3的语义距离相对较远。

![](https://wiki.suncaper.net/download/attachments/183666834/image-2025-7-11_17-16-43.png?version=1&modificationDate=1783262011663&api=v2)

基于此特性可构建智能搜索系统：当用户发起查询时，系统首先将查询语句编码至与文档库相同的向量空间，随后通过近邻搜索算法寻找空间距离最近的文档作为检索结果（图8-5）​。

![](https://wiki.suncaper.net/download/attachments/183666834/image-2025-7-11_17-17-2.png?version=1&modificationDate=1783262011652&api=v2)

从图8-5中的距离分布可以看出，对于该查询而言，文本2是最佳匹配结果，文本1次之。但这里可能引发两个值得探讨的问题。

是否应该将文本3纳入结果？这取决于系统设计者的决策。通常需要设置相似度阈值来过滤无关结果（特别是在语料库中缺乏相关文档时）​。·

查询与最佳结果的语义是否真正相关？答案并非绝对肯定的。正因如此，语言模型需要通过问-答对训练来提升检索能力，这一过程将在第10章详细阐述。

图8-6展示了文档在嵌入前的分块处理流程。经过分块的文档通过嵌入模型转化为向量表示，最终存储在向量数据库中以备检索。

![](https://wiki.suncaper.net/download/attachments/183666834/image-2025-7-11_17-17-57.png?version=1&modificationDate=1783262011638&api=v2)

**稠密检索实例解析**

以下以电影《星际穿越》(Interstellar)英文维基百科页面的检索为例，演示Cohere平台的稠密检索流程。具体实施步骤包括：

1. 对目标文本进行预处理和句子分割；
1. 生成句子的向量表示；
1. 建立搜索索引；
1. 执行搜索并分析结果。

请访问Cohere网站，注册并获取Cohere API密钥，将其填入下方代码区域即可免费运行本示例。

首先导入必要的库：


```text
import cohere
import numpy as np
import pandas as pd
from tqdm import tqdm
# 在此粘贴你的API密钥，切记不要公开分享
api_key = ''
# 从os.cohere.ai创建并获取Cohere API密钥
co = cohere.Client(api_key)
```


获取文本语料库并进行分块处理。我们以电影《星际穿越》的英文维基百科页面的开头部分的内容为例，首先获取原始文本数据，随后将其按句子进行切分：


```text
texts = text.split('.')
texts = [t.strip('\n') for t in texts]
```


嵌入文本片段。

现在我们开始对文本执行嵌入操作。我们将这些文本发送至Cohere API，即可获得每一段文本对应的向量表示：


```text
# 获取嵌入向量
response = co.embed(
  texts=texts,
  input_type="search_document",
).embeddings
embeds = np.array(response)
print(embeds.shape)
```


输出结果为(15, 4096)，表明存在15个向量，每个向量的维度均为4096。

**构建搜索索引。**在实施搜索前，需预先构建搜索索引。该索引用于存储嵌入向量，其核心优化目标是实现海量数据点场景下的高效最近邻检索：


```text
import faiss
dim = embeds.shape[1]
index = faiss.IndexFlatL2(dim)
print(index.is_trained)
index.add(np.float32(embeds))
```


**通过索引进行搜索**。现在，我们可以使用任意查询语句来搜索数据集。只需将查询语句编码为嵌入向量，并将其输入索引系统，系统便会从维基百科页面中检索出语义最相近的句子。

接下来定义搜索函数：


```text
def search(query, number_of_results=3):
  # 1. 获取查询的嵌入向量
  query_embed = co.embed(texts=[query],
                input_type="search_query",).embeddings[0]
  # 2. 检索最近邻
  distances , similar_item_ids = index.search(np.float32([query_embed]), number_of_results)
  # 3. 格式化结果
  texts_np = np.array(texts) # 将文本列表转换为numpy数组以便索引
  results = pd.DataFrame(data={'texts': texts_np[similar_item_ids[0]],
                              'distance': distances[0]})
  # 4. 打印并返回结果
  print(f"Query:'{query}'\nNearest neighbors:")
  return results
```


至此，我们已经可以编写查询指令并执行文本搜索了！


```text
query = "how precise was the science"
results = search(query)
results
```


此时将生成如下输出：

![](https://wiki.suncaper.net/download/attachments/183666834/image-2025-7-11_17-23-39.png?version=1&modificationDate=1783262011629&api=v2)

第一个结果与查询的相似度最高，因此成为最匹配的检索结果。从示例中可以看出，该结果完美解答了提出的问题。值得注意的是，这种结果在单纯使用关键词搜索时是不可能实现的，因为关键词搜索结果中排名最靠前的条目并未包含查询语句中的原始关键词。

为验证这一现象，我们可以定义一个关键词搜索函数。这里采用BM25算法，该算法是当前使用最广泛的词汇搜索方法之一。


```text
from rank_bm25 import BM25Okapi
from sklearn.feature_extraction import _stop_words
import string
def bm25_tokenizer(text):
    tokenized_doc = []
    for token in text.lower().split():
        token = token.strip(string.punctuation)
        if len(token) > 0 and token not in _stop_words.ENGLISH_STOP_WORDS:
            tokenized_doc.append(token)
    return tokenized_doc
　
　
tokenized_corpus = []
for passage in tqdm(texts):
    tokenized_corpus.append(bm25_tokenizer(passage))
bm25 = BM25Okapi(tokenized_corpus)
def keyword_search(query, top_k=3, num_candidates=15):
    print("Input question:", query)
    ##### BM25搜索（词汇搜索） #####
    bm25_scores = bm25.get_scores(bm25_tokenizer(query))
    top_n = np.argpartition(bm25_scores, -num_candidates)[-num_candidates:]
    bm25_hits = [{'corpus_id': idx, 'score': bm25_scores[idx]} for idx in top_n]
    bm25_hits = sorted(bm25_hits, key=lambda x: x['score'], reverse=True)
    print(f"Top-3 lexical search (BM25) hits")
    for hit in bm25_hits[0:top_k]:
        print("\t{:.3f}\t{}".format(hit['score'], texts[hit['cor
pus_id']].replace("\n", " ")))
```


现在，当我们针对同一查询进行搜索时，得到的结果与稠密检索的呈现方式有所不同：


```text
keyword_search(query = "how precise was the science")
```


注意，尽管第一个结果与查询都包含science这个词，但它并未真正回答问题。在下一节中，我们将探讨如何通过添加重排器来改进搜索系统。但在深入讨论之前，让我们先完成对这一技术的全面概述，了解稠密检索的缺陷及文本分块方法。

理解稠密检索的局限性及其解决方案具有重要意义。例如，当文本中完全不存在答案时会发生什么？系统仍会返回结果及其相似度距离。示例场景如下：

![](https://wiki.suncaper.net/download/attachments/183666834/image-2025-7-11_17-26-7.png?version=1&modificationDate=1783262011610&api=v2)

在这种情况下，一种可行的方法是设定相关性阈值，例如设置最大距离阈值。而许多搜索系统会将能得到的最佳匹配结果呈现给用户，由用户自行判断相关性。通过追踪用户对搜索结果的点击行为及满意度反馈，可以持续优化搜索系统的迭代版本。

稠密检索的另一短板在于无法精准匹配特定短语，这类场景更适合关键词匹配技术。这正是建议采用混合搜索（结合语义搜索与关键词搜索）而非单纯依赖稠密检索的重要原因。

当将稠密检索系统应用于其训练数据之外的领域时，其性能也会显著下降。例如，若检索模型基于互联网和维基百科数据进行训练，而后部署于法律文本场景（假设训练数据中法律领域内容不足）​，则模型在法律领域的表现将大打折扣。

需要特别指出的是，本示例中的每个句子都包含独立信息单元，而我们所展示的查询恰好精准对应这些信息单元。但答案分布于多个句子中的复杂问题应如何处理？这揭示了稠密检索系统的关键设计参数：如何实现长文本的最优分块处理？为何必须进行分块处理？

**长文本分块策略**

Transformer语言模型的上下文长度限制带来了技术挑战——我们无法输入超过模型词元限制的超长文本。那么应如何有效嵌入长文本呢？图8-7展示了两种主流方案：单文档单向量方案与单文档多向量方案。

![](https://wiki.suncaper.net/download/attachments/183666834/image-2025-7-11_17-28-14.png?version=1&modificationDate=1783262011600&api=v2)

**单文档单向量方案。**该方案使用单个向量表示整个文档。常见实现方式包括以下两种。

- 仅嵌入文档的代表性段落，忽略剩余内容。例如仅嵌入标题或文档开头部分。这种方式虽适用于快速搭建演示系统，但会导致大量信息未被索引而无法检索。该方法适合文档首段即能概括核心观点的情况（如维基百科条目）​，但在实际系统中并非最佳选择，因其会排除大量可检索信息。
- 将文档分割为多个块并对各块进行嵌入处理，随后将这些块聚合为单个向量。常用聚合方式是对各向量取平均值，但此方式存在信息高度压缩的缺陷，导致文档中的大量细节丢失。这种方案或许能满足某些信息检索需求，却难以覆盖其他情况。在实际应用中，用户往往需要搜索文章中的特定信息片段，若这些概念能拥有独立向量则更有利于精准捕获。

这种方案或许能满足某些信息检索需求，却难以覆盖其他情况。在实际应用中，用户往往需要搜索文章中的特定信息片段，若这些概念能拥有独立向量则更有利于精准捕获。

**单文档多向量方案**。该方案将文档切分为较小的块并进行块级嵌入，使搜索索引转变为块嵌入索引，而非文档整体嵌入索引。图8-8展示了多种文本分块方式的对比效果。

![](https://wiki.suncaper.net/download/attachments/183666834/image-2025-7-11_17-29-43.png?version=1&modificationDate=1783262011589&api=v2)

分块策略的优势在于实现文本的完整覆盖，使向量能够捕捉文本中的独立语义单元，从而构建表达力更强的搜索索引。图8-9列举了若干典型的实现方式。

![](https://wiki.suncaper.net/download/attachments/183666834/image-2025-7-11_17-30-1.png?version=1&modificationDate=1783262011580&api=v2)

针对长文本的最佳分块方式，要根据系统需处理的文本类型和查询特征进行选择。

- 以句子作为独立块的处理方式可能粒度过小，导致向量无法捕捉足够的上下文信息。· 以段落为单位进行分块是更优的选择。当文本段落较短时，这种方法效果良好；若段落较长，则建议每3～8个句子划分为一个块。
- 某些文本块的含义高度依赖上下文，可通过以下方式增强上下文相关性。· 在块中附加文档标题。
- 引入一部分上下文内容。通过构建重叠块结构（即相邻块包含部分重复文本）​，可有效地保留上下文信息。图8-10所示即为这种方式的典型应用。

![](https://wiki.suncaper.net/download/attachments/183666834/image-2025-7-11_17-30-55.png?version=1&modificationDate=1783262011571&api=v2)

随着稠密检索技术的持续演进，更多创新的分块策略正在涌现——部分方案已开始利用LLM实现动态智能分块，以生成语义连贯的文本单元。

**最近邻搜索与向量数据库**

完成查询嵌入后，如图8-11所示，我们需要在文档库中检索与之最相似的向量。最基础的实现方式是直接计算查询向量与文档库向量之间的距离。对于数千至数万量级的向量，使用NumPy即可高效完成这种计算。

![](https://wiki.suncaper.net/download/attachments/183666834/image-2025-7-11_17-32-49.png?version=1&modificationDate=1783262011561&api=v2)

当处理百万量级的向量时，建议采用Annoy或FAISS等近似最近邻(approximate nearest neighbor，ANN)搜索库进行优化检索。这些工具可在毫秒级响应时间内处理海量数据，部分方案还可借助GPU加速和分布式集群部署实现超大规模索引的高效服务。

另一类解决方案是专为向量检索设计的数据库系统（如Weaviate、Pinecone）​。这类向量数据库支持动态增删向量而无须重建索引，并提供向量距离之外的过滤搜索、自定义搜索等高级功能。

**面向稠密检索的嵌入模型微调**

如第4章所述，通过微调可显著提升LLM在特定任务中的表现。在检索场景中，优化目标需要从词元嵌入扩展至文本级语义嵌入。该过程的核心在于构建由查询语句和相关文档组成的训练数据集。

以某数据集中的例句“Interstellar premiered on October26, 2014, in Los Angeles”​（​《星际穿越》于2014年10月26日在洛杉矶首映）为例，其对应的有效查询可能如下所示。

相关查询1：​“Interstellar release date”​（​《星际穿越》上映日期）​。

相关查询2：​“When did Interstellar premiere”​（​《星际穿越》是什么时候首映的）​。

微调过程的目标是使这些查询的嵌入向量更接近目标句子的嵌入向量。同时，模型需要处理与句子无关的查询，例如下面这个例子。

不相关查询：​“Interstellar cast”​（​《星际穿越》演员阵容）​。

基于这些样本，我们得到三组数据——两对正例和一对负例。如图8-12所示，假设微调前这三个查询与结果文档的嵌入距离相等——这种情况也算合理，因为它们都涉及《星际穿越》​。

![](https://wiki.suncaper.net/download/attachments/183666834/image-2025-7-11_17-35-31.png?version=1&modificationDate=1783262011549&api=v2)

微调的核心作用是拉近相关查询与文档的距离，同时推离不相关查询。这种效果可通过图8-13直观呈现。

![](https://wiki.suncaper.net/download/attachments/183666834/image-2025-7-11_17-35-47.png?version=1&modificationDate=1783262011540&api=v2)

## 二、重排序

许多组织已构建自有搜索系统。对于这些组织而言，将语言模型整合至搜索流程的最终环节是更便捷的实现方式。此环节通过调整搜索结果顺序提升查询的相关性，能显著改善搜索质量——微软必应正是采用类似BERT的模型实现了这一优化。图8-14展示了作为两阶段搜索系统中第二阶段的重排序的架构。

![](https://wiki.suncaper.net/download/attachments/183666834/image-2025-7-11_17-37-34.png?version=1&modificationDate=1783262011530&api=v2)

重排序示例

重排器接收搜索查询与一组搜索结果，返回按相关性优化排序的文档列表，使相关性最高的结果位于前列。Cohere的Rerank端点提供了一种简单的方式来使用重排器，仅需传入查询和文本即可获得优化排序，无须训练或调参：


```text
query = "how precise was the science"
results = co.rerank(query=query, documents=texts, top_n=3, return_docu
ments=True)
results.results
```


我们可以打印这些结果：


```text
for idx, result in enumerate(results.results):
  print(idx, result.relevance_score , result.document.text)
```


这表明重排器对第一个结果更具信心，为其分配了超过0.16的相关性分数，而其他结果的相关性分数则显著偏低。

在这个基础示例中，我们向重排器传递了全部15个文档。但在实际应用中，索引可能包含成千上万个条目，通常需要先筛选出100或1000个候选结果，再将其提交给重排器。这个筛选过程被称为搜索流程的第一阶段检索。

第一阶段检索可采用关键词搜索、稠密检索，或是更优的方案——结合两者的混合搜索。通过回顾前面的示例，我们可以看到，在关键词搜索系统后加入重排器是如何提升系统性能的。

我们调整关键词搜索函数的工作流程：首先通过关键词搜索获取前10个结果，随后使用重排器从中精选出最优的3个结果：


```text
def keyword_and_reranking_search(query, top_k=3, num_candidates=10):
    print("Input question:", query)
    ##### BM25搜索（词汇搜索）#####
    bm25_scores = bm25.get_scores(bm25_tokenizer(query))
    top_n = np.argpartition(bm25_scores, -num_candidates)[-num_candidates:]
    bm25_hits = [{'corpus_id': idx, 'score': bm25_scores[idx]} for idx in top_n]
    bm25_hits = sorted(bm25_hits, key=lambda x: x['score'], reverse=True)
    print(f"Top-3 lexical search (BM25) hits")
    for hit in bm25_hits[0:top_k]:
        print("\t{:.3f}\t{}".format(hit['score'], texts[hit['corpus_id']].replace("\n", " ")))
    # 添加重排序
    docs = [texts[hit['corpus_id']] for hit in bm25_hits]
    print(f"\nTop-3 hits by rank-API ({len(bm25_hits)} BM25 hits re-ranked)")
    results = co.rerank(query=query, documents=docs, top_n=top_k, return_documents=True)
    # print(results.results)
    for hit in results.results:
        # print(hit)
        print("\t{:.3f}\t{}".format(hit.relevance_score, hit.document.text.replace("\n", " ")))
```


现在，我们可以发送查询请求：首先检查关键词搜索的结果，从中筛选出前10个相关结果，再将其传递给重排器进行处理。


```text
keyword_and_reranking_search(query = "how precise was the science")
```


通过观察可以发现，关键词搜索仅对均包含部分关键词的两个结果进行评分。在重排序后的第二组结果中，重排器成功将第二个结果提升为与查询相关性最高的结果。虽然这只是一个简单的示例，但足以让我们直观感受重排序的效果。在实际应用中，这样的处理流程能显著提升搜索质量。例如在多语言基准测试MIRACL中，重排器可使性能指标nDCG@10从36.5提升至62.8（本章后续将详细说明评估方法）​。

**使用sentence-transformers实现开源检索与重排序**

若需在本地部署检索与重排序系统，可采用sentence-transformers(SBERT)库。具体配置方法请参考官方文档，并查阅“Retrieve & Re-Rank”​（检索与重排序）部分获取详细的步骤说明和代码实现。

#### 重排序模型工作机制

构建LLM搜索重排器的常规方法是将查询与每个候选结果共同输入交叉编码器架构的LLM。如图8-15所示，这种机制允许模型同时分析查询文本与文档内容后生成相关性评分。尽管文档采用批量处理方式，但每个文档都会单独跟查询进行匹配评估。最终模型根据这些分数重新排列搜索结果。该技术在论文“Multi-Stage Document Ranking with BERT”中有详尽阐述，学界常称其为monoBERT方法。

![](https://wiki.suncaper.net/download/attachments/183666834/image-2025-7-11_17-51-47.png?version=1&modificationDate=1783262011521&api=v2)

这种基于相关性分数的搜索机制本质上可视为分类任务。模型接收输入后输出0和1之间的分数，0代表完全不相关，1代表高度相关。这与第4章讨论的分类问题原理相通。

欲深入了解LLM在搜索领域的发展脉络，强烈推荐阅读“Pretrained Transformers for Text Ranking: BERT and Beyond”​，该论文系统梳理了截至2021年的相关技术演进。

## 三、检索评估指标体系

语义搜索系统的评估沿用信息检索(information retrieval，IR)领域的经典指标。我们重点解析其中最具代表性的指标之一：均值平均精确率[插图](mean average precision，mAP)。

完整的搜索系统评估框架包含三大要素：文档库、查询集合，以及表明查询与文档对应关系的相关性判断。如图8-16所示，这些组件共同构成评估基础。

![](https://wiki.suncaper.net/download/attachments/183666834/image-2025-7-11_17-57-1.png?version=1&modificationDate=1783262011509&api=v2)

基于该测试套件，我们可进一步探讨搜索系统的评估方法。让我们从简单的案例入手：假设将查询1输入两个搜索系统后，我们获得两组结果。若将返回结果限定为三个（如图8-17所示）​，即可展开对比分析。

![](https://wiki.suncaper.net/download/attachments/183666834/image-2025-7-11_17-57-21.png?version=1&modificationDate=1783262011501&api=v2)

要判定系统优劣，需参照该查询的相关性标注数据。图8-18直观呈现了两个系统的返回结果中相关文档的分布情况。

![](https://wiki.suncaper.net/download/attachments/183666834/image-2025-7-11_17-57-39.png?version=1&modificationDate=1783262011492&api=v2)

此案例中系统1的优越性显而易见。直觉上，我们可以直接统计各系统召回的相关结果数量——系统1在三个结果中命中两个相关文档，而系统2仅命中一个。但若如图8-19所示，两个系统在三个结果中都只召回一个相关文档，但排序位置不同，又该如何评判？

![](https://wiki.suncaper.net/download/attachments/183666834/image-2025-7-11_17-57-57.png?version=1&modificationDate=1783262011483&api=v2)

此情境下，我们可直观认为系统1表现更优，因为其将相关结果放置在更重要的首位。但如何将这种优势转化为可量化的数值指标？

针对此类情况，通常采用平均精确率(average precision，AP)进行评分：系统1在该查询上的得分为1，而系统2的得分仅为0.3。接下来我们将解析平均精确率的计算逻辑，并说明如何通过该指标基于测试套件的全部查询综合评估系统表现。

**基于平均精确率的单查询评分**

基于单个查询对搜索系统进行评分时，我们聚焦于相关文档的识别与排序。首先考察测试套件中仅含单个相关文档的查询场景。

第一种情况很简单：搜索系统将相关结果（这是该查询唯一可用的相关结果）置于首位。这使得系统获得了满分1。计算过程如图8-20所示，在第一个位置存在一个相关结果，因此位置1的精确率达1（计算方法为前k个位置的相关结果的数量除以当前查看的位置序号）​。

![](https://wiki.suncaper.net/download/attachments/183666834/image-2025-7-11_17-58-39.png?version=1&modificationDate=1783262011473&api=v2)

由于我们仅对相关文档进行评分，可以忽略不相关文档的分数并终止计算。但若系统将唯一相关结果置于第三位会如何？这种情况对评分的影响如图8-21所示，系统会因提前呈现不相关文档而受到得分惩罚。

![](https://wiki.suncaper.net/download/attachments/183666834/image-2025-7-11_17-59-6.png?version=1&modificationDate=1783262011465&api=v2)

接下来我们观察包含多个相关文档的查询案例。如图8-22所示，计算过程中需将所有相关文档处k个结果的精确率纳入平均值的计算。

![](https://wiki.suncaper.net/download/attachments/183666834/image-2025-7-11_17-59-24.png?version=1&modificationDate=1783262011456&api=v2)

**基于均值平均精确率的多查询评分**

在理解k个结果的精确率与单查询平均精确率后，我们可将其扩展至适用于测试套件中所有查询的评估指标——均值平均精确率。如图8-23所示，该指标通过取各查询平均精确率的均值计算得出。

![](https://wiki.suncaper.net/download/attachments/183666834/image-2025-7-11_17-59-49.png?version=1&modificationDate=1783262011449&api=v2)

你可能会疑惑，为什么同样涉及“取平均数”的操作，要分别称“平均”和“均值”​。这应该是出于美观和通顺的考虑，​“均值平均精确率”要好于“平均平均精确率”​。

现在我们已经有了可用于系统间横向对比的单一指标。若需深入了解信息检索评估指标，可参阅Christopher D. Manning、Prabhakar Raghavan和Hinrich Schütze合著的Introductionto Information Retrieval（Cambridge University Press出版）中“Evaluation in Information Retrieval”一章。

除均值平均精确率外，搜索系统还常使用归一化折损累积增益(normalized discounted cumulative gain，nDCG)作为评估指标。该指标具有更精细的考量维度，因为在测试套件和评分机制中，文档的相关性并非二元的（只有相关与不相关）​，而是允许标注不同等级的相关程度。
