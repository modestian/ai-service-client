---
title: "05. 向量存储 Vector Stores"
confluence_page_id: 184582267
confluence_url: https://wiki.suncaper.net/pages/viewpage.action?pageId=184582267
version: 1
updated_at: 2026-07-07T16:26:58.469Z
---
将文本向量化之后，下一步就是进行向量的存储。这部分包含两块：

- **向量的存储 **：将非结构化数据向量化后，完成存储
- **向量的查询 **：查询时，嵌入非结构化查询并检索与嵌入查询“最相似”的嵌入向量。即具有相似性检索能力

![](https://wiki.suncaper.net/download/attachments/184582267/image-2026-2-27_10-53-31.png?version=1&modificationDate=1783441618492&api=v2)![](https://wiki.suncaper.net/download/attachments/184582267/image-2026-2-27_10-53-42.png?version=1&modificationDate=1783441618499&api=v2)

**常用的向量数据库 **

LangChain提供了超过 **50种 **不同向量存储（Vector Stores）的集成，从开源的 **本地向量存储 **到 **云托管 **的私有向量存储，允许你选择最适合需求的向量存储。

LangChain支持的向量存储参考 **VectorStore **接口和实现

主流 Vector Stores 选型对比（按使用场景分类）


| 向量存储名称 | 类型 | 核心特点 | 向量维度支持 | 部署方式 | 推荐使用场景 |
| --- | --- | --- | --- | --- | --- |
| **Chroma** | 轻量级开源 | 开箱即用、无需额外部署、内存 / 磁盘双模式 | 任意维度 | 本地 / 单机 | 开发测试、小型项目、轻量 RAG |
| **FAISS** | 开源库（Meta） | 检索速度极快、支持量化压缩、纯向量检索 | 超高维度（万级） | 本地 / 单机 | 高性能检索、大规模向量库、科研 / 实验 |
| **Pinecone** | 托管云服务 | 全托管、高可用、支持分片 / 扩容 | 任意维度 | 云端 | 生产环境、企业级应用、高并发检索 |
| **Weaviate** | 开源 / 托管 | 混合检索（向量 + 关键词）、支持 GraphQL | 任意维度 | 本地 / 云端 | 复杂检索场景、知识图谱融合 |
| **Milvus** | 开源分布式 | 分布式架构、支持百亿级向量、高可用 | 任意维度 | 本地 / 集群 | 大规模生产环境、企业级向量库 |
| **PGVector** | 数据库插件 | 基于 PostgreSQL、支持 SQL + 向量 | 任意维度 | 本地 / 云端 | 已有 PG 数据库、混合数据存储（结构化 + 向量） |
| **阿里云向量数据库** | 托管云服务 | 中文优化、与 DashScope 无缝集成 | 任意维度 | 云端 | 阿里云生态、中文 RAG、企业级应用 |

使用向量数据库组件时需要同时传入包含 **文本块的Document类对象 **以及 **文本向量化组件 **，向量数据库组件会自动完成将文本向量化的工作，并写入数据库中。

举例：从TXT文档中加载数据，向量化后存储到Chroma数据库


```text
from langchain_chroma import Chroma
from langchain_community.document_loaders import TextLoader
from langchain_community.embeddings import DashScopeEmbeddings
from langchain_text_splitters import CharacterTextSplitter

# 加载文档
loader = TextLoader("../data/deepseek.txt", encoding="utf-8")
documents = loader.load()

# 文档嵌入模型： 阿里通义千问嵌入模型(提前在环境变量中增加DASHSCOPE_API_KEY，值同API_KEY)
embeddings = DashScopeEmbeddings(model="text-embedding-v2", )

# 创建文本拆分器
text_splitter = CharacterTextSplitter(
    chunk_size=50,  # 每块大小
    chunk_overlap=5,  # 块与块之间的重复字符数
    separator=""
)
# 拆分文档
docs = text_splitter.split_documents(documents)
# 存储：将文档和数据存储到向量数据库中
# Chroma.from_documents(docs, embeddings, persist_directory='./chroma_db')
db = Chroma.from_documents(docs, embeddings)

query = "葡萄什么颜色"
docs = db.similarity_search(query, k=1)
print(docs[0].page_content)


```


**注意：**Chroma主要有两种存储模式： **内存模式 **和 **持久化模式 **。当使用persist_directory参数时，数据会保存到指定目录；如果没有指定，则默认使用内存存储。

**① 相似性检索（similarity_search） **

接收字符串作为参数：


```text
query = "葡萄什么颜色"
docs = db.similarity_search(query, k=1) # k=1表示返回1个最相关文档
```


**② 支持直接对问题向量查询（similarity_search_by_vector） **

搜索与给定嵌入向量相似的文档，它**接受嵌入向量作为参数**，而不是字符串。


```text
query = "葡萄什么颜色"
embedding_vector = embedding.embed_query(query)
docs = db.similarity_search_by_vector(embedding_vector, k=3)
```


**③ 相似性检索，支持过滤元数据（filter）**


```text
query = "葡萄什么颜色"
docs = db.similarity_search(
query=query,
k=3,
filter={"source": "水果"})
```


**④ 通过L2距离分数进行搜索（similarity_search_with_score） **

- 根据查询向量，返回语义相似的文档列表；
- 同时返回每个文档与查询的**相似度得分**（距离值）；
- 得分规则：**值越小，相似度越高**（基于余弦距离 / 欧氏距离计算）。

说明：分数值越小，检索到的文档越和问题相似。分值取值范围：[0，正无穷)


```text
docs = db.similarity_search_with_score(
    "葡萄什么颜色?"
)
for doc, score in docs:
    print(f" [L2距离得分={score:.3f}] {doc.page_content} [{doc.metadata}]")
```


**⑤ 通过余弦相似度分数进行搜索（_similarity_search_with_relevance_scores） **

- 返回 **0~1 之间的相关性分数**：1 表示完全匹配，0 表示完全不匹配，数值越高相似度越高（符合人类直觉）；
- 底层是对 “距离值” 的归一化转换（如将余弦距离转成相关性分数）；
- 方法名以 `_` 开头，虽看似 “私有方法”，但实际可安全使用（是 LangChain 预留的标准化接口）。


```text
docs = db._similarity_search_with_relevance_scores(
    "葡萄什么颜色?"
)
for doc, score in docs:
    print(f"* [余弦相似度得分={score:.3f}] {doc.page_content} [{doc.metadata}]")
```


**⑥ MMR（最大边际相关性，max_marginal_relevance_search）**

普通的 `similarity_search` 只返回**最相似**的结果，容易出现 “结果扎堆”（比如多个结果都是同一内容的不同片段）；而 `max_marginal_relevance_search`（MMR）的核心逻辑是：

1. **相关性优先**：先筛选出与查询相似的候选结果；
1. **多样性优化**：在候选结果中，选择 “相似度高 + 与已选结果差异大” 的文档，平衡相关性和多样性；
1. 最终返回的结果既相关，又能覆盖更多维度的信息，避免重复。


```text
docs = db.max_marginal_relevance_search(
    query="葡萄什么颜色",
    lambda_mult=0.8,  # 侧重相似性
)
```


参数说明： **lambda_mult **参数值介于 0 到 1 之间，用于确定结果之间的多样性程度，其中 0 对应最大多样性，1 对应最小多样性。默认值为 0.5。
