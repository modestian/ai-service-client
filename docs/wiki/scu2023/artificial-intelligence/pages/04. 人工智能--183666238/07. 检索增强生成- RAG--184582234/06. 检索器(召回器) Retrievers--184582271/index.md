---
title: "06. 检索器(召回器) Retrievers"
confluence_page_id: 184582271
confluence_url: https://wiki.suncaper.net/pages/viewpage.action?pageId=184582271
version: 1
updated_at: 2026-07-07T16:26:58.560Z
---
从“向量存储”的代码实现中可以看到，向量数据库本身已经包含了实现召回功能的函数方法( **similarity_search等 **)。该函数通过计算原始查询向量与数据库中存储向量之间的相似度来实现召回。

LangChain还提供了 **更加复杂的召回策略 **，这些策略被集成在Retrievers（检索器或召回器）组件中。

Retrievers（检索器）是一种用于从大量文档中检索与给定查询相关的文档或信息片段的工具。检索器**不需要存储文档 **，只需要 **返回（或检索）文档 **即可。

**Retrievers 的执行步骤： **

- 步骤1：将输入查询转换为向量表示。
- 步骤2：在向量存储中搜索与查询向量最相似的文档向量（通常使用余弦相似度或欧几里得距离等度量方法）。
- 步骤3：返回与查询最相关的文档或文本片段，以及它们的相似度得分。

简单一句话：**VectorStore 是存向量的地方，Retriever 是从里面 “查东西” 的高级接口。**

- VectorStore：负责存、删、查向量（底层）
- Retriever：负责**把查询变成真正可用的检索结果**（上层）

之前用的：

- `similarity_search`
- `similarity_search_with_score`
- `max_marginal_relevance_search`

这些都是 **VectorStore 的底层方法**。而 **Retriever 是把这些方法封装成统一接口**，给 LLM、Chain、RAG 直接用。

Retriever 一般和 VectorStore 配套实现，通过 **as_retriever()** 方法获取。

基本使用：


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
db = Chroma.from_documents(docs, embeddings)

# 从向量数据库中得到检索器
retriever = db.as_retriever()
# 使用检索器检索
docs = retriever.invoke("深度学习是什么？")
print(docs)
```


## **使用相关检索策略**

**① 默认检索器使用相似性搜索**


```text
# 获取检索器
retriever = db.as_retriever(search_kwargs={"k": 4}) #这里设置返回的文档数
```


**② 分数阈值查询 **

只有相似度超过这个值才会召回


```text
retriever = db.as_retriever(
	search_type="similarity_score_threshold",
	search_kwargs={"score_threshold": 0.1}
)
```


注意只会返回满足阈值分数的文档，不会获取文档的得分。如果想查询文档的得分是否满足阈值，可以使用向量数据库的 **similarity_search_with_relevance_scores **查看

**③ MMR搜索（Max Marginal Relevance，最大边际相关性）**


```text
retriever = db.as_retriever(
    search_type="mmr",  # 指定检索类型为 MMR
    search_kwargs={
        "k": 3,          # 最终返回 3 个结果
        "fetch_k": 20,   # 先筛选 20 个相似候选（候选池）
        "lambda_mult": 0.5  # 平衡系数：0.5=相关性和多样性各占一半
    }
)
```
