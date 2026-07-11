---
title: "02. RAG增强"
confluence_page_id: 183666861
confluence_url: https://wiki.suncaper.net/pages/viewpage.action?pageId=183666861
version: 1
updated_at: 2026-07-05T14:33:31.745Z
---
随着LLM的大规模应用，用户开始频繁向其提问并期待事实性回应。模型虽然能正确回答部分问题，但也会出现大量看似自信实则错误的答案。业界主流解决方案是采用RAG技术，该技术最早在2020年的论文“Retrieval-Augmented Generationfor Knowledge-Intensive NLP Tasks”中提出，其架构如图8-24所示

![](https://wiki.suncaper.net/download/attachments/183666861/image-2025-7-11_18-1-13.png?version=1&modificationDate=1783262011782&api=v2)

RAG系统兼具检索与生成的双重能力，可视为传统生成系统的升级版：既有效减少了幻觉现象，又显著提升了回答的事实准确性。该技术还支持“与数据对话”(chat with my data)的应用场景，使企业和个人能够将LLM与内部数据或特定数据源（如书籍内容）对接。这种模式同样适用于搜索引擎领域。当前越来越多的搜索引擎（例如Perplexity、Microsoft Bing AI和Google Gemini）正在集成LLM，用于生成搜索结果摘要或直接回答用户提问。

## 一、从搜索到RAG

现在我们尝试将普通搜索系统升级为RAG系统，核心方法是在搜索流程末端接入LLM。具体实现方式是将用户的问题与检索获得的前若干个相关文档共同输入LLM，使其基于检索提供的上下文生成答案。图8-25展示了该过程的典型示例。

![](https://wiki.suncaper.net/download/attachments/183666861/image-2025-7-11_18-2-17.png?version=1&modificationDate=1783262011771&api=v2)

这种生成过程被称为基于知识的生成，因为检索系统提供的相关信息为模型构建了特定上下文，使其能够在目标领域内进行定向生成。延续前文嵌入式搜索的案例，图8-26直观展示了如何在搜索流程后衔接基于知识的生成环节。

![](https://wiki.suncaper.net/download/attachments/183666861/image-2025-7-11_18-2-37.png?version=1&modificationDate=1783262011764&api=v2)

## 二、示例：使用LLM API进行基于知识的生成

接下来我们了解如何在搜索结果后添加基于知识的生成步骤，构建首个RAG系统。本示例将使用Cohere的托管LLM（基于本章前文所述的搜索系统）​，通过嵌入式搜索获取相关性最高的文档后，将这些文档与问题共同输入co.chat端点，从而生成基于知识的答案：


```text
query = "income generated"
# 1.检索
# 我们将使用嵌入式搜索，但理想情况下应该使用混合搜索
results = search(query)
# 2.基于知识的生成
docs_dict = [{'text': text} for text in results['texts']]
response = co.chat(
    message = query,
    documents=docs_dict
)
print(response.text)
```


## 三、示例：使用本地模型的RAG

现在，让我们尝试使用本地模型复现这一基础功能。尽管较小的本地模型在性能上可能不及大型托管模型，且无法实现文本片段引用功能，但演示这一流程仍具有重要参考价值。首先，我们需要下载一个量化模型。加载生成模型通过以下步骤加载模型：


```text
!wget https://huggingface.co/microsoft/Phi-3-mini-4k-instruct-gguf/resolve/main/Phi-3-mini-4k-instruct-q4.gguf
```


借助llama.cpp、llama-cpp-python与LangChain实现文本生成模型的加载流程：


```text
from langchain import LlamaCpp
# 注意确保模型路径在你的系统上是正确的！
llm = LlamaCpp(
    model_path="Phi-3-mini-4k-instruct-q4.gguf",
    n_gpu_layers=-1,
    max_tokens=500,
    n_ctx=2048,
    seed=42,
    verbose=False
)
```


**加载嵌入模型**

现在，我们加载一个用于生成嵌入向量的语言模型。在本示例中，我们将选用BAAI/bge-small-en-v1.5模型。截至撰写本书时，该模型在MTEB排行榜的嵌入模型类别中名列前茅，同时模型体积较小。


```text
from langchain.embeddings.huggingface import HuggingFaceEmbeddings
# 用于将文本转换为数值表示的嵌入模型
embedding_model = HuggingFaceEmbeddings(
    model_name='BAAI/bge-small-en-v1.5'
)
```


现在我们可以通过嵌入模型完成向量数据库的初始化流程：


```text
from langchain.vectorstores import FAISS
# 创建本地向量数据库
db = FAISS.from_texts(texts, embedding_model)
```


**RAG提示词**

提示词模板在RAG流程中具有关键性作用，这是我们将相关文档信息传递给LLM的核心。为此，我们将创建名为context的附加输入变量，该变量专门用于向LLM提供检索所得的文档内容：


```text
from langchain import PromptTemplate
# 创建提示词模板
template = """<|user|>
Relevant information:
{context}
Provide a concise answer the following question using the relevant information
provided above:
{question}<|end|>
<|assistant|>"""
prompt = PromptTemplate(
    template=template,
    input_variables=["context", "question"]
)
　
　
from langchain.chains import RetrievalQA
# RAG流程
rag = RetrievalQA.from_chain_type(
    llm=llm,
    chain_type='stuff',
    retriever=db.as_retriever(),
    chain_type_kwargs={
        "prompt": prompt
    },
    verbose=True
)
```


现在，我们可以调用模型并提出问题：


```text
rag.invoke('Income generated')
```


## 四、高级RAG

本节列举几种提升RAG系统性能的进阶技术。

**查询改写**

当RAG系统作为聊天机器人时，若用户提问冗长或需要关联对话上下文，基础RAG在信息检索环节可能表现欠佳。此时，使用LLM将原始查询转化为更利于检索的简洁形式是一种有效的策略。例如：

用户提问：​“我们明天有一篇关于动物的作文要交。我喜欢企鹅，可以写关于企鹅的。但我也可以写海豚。它们是动物吗？也许是吧。我们写海豚吧。比如，它们生活在哪里？​”

这个原始查询应被改写为：

查询：​“海豚生活在哪里”此类改写可通过特定提示词或API实现。例如，Cohere的co.chat便内置了专用的查询改写模式。

**多查询RAG**

此方法扩展查询改写能力，支持针对复杂问题生成多个关联查询。

例如：用户提问：​“比较NVIDIA 2020年与2023年的财报。​”

理想情况是找到同时包含两年数据的文档，但更有效的做法是生成两个独立查询：

查询1：​“NVIDIA 2020年财报”

查询2：​“NVIDIA 2023年财报”

随后将两次检索的最佳结果输入模型进行事实性回答。进一步改进，可赋予改写器自主判断能力：需要执行检索，或直接生成可靠的答案。

**多跳RAG**

针对需要分步推理的复杂问题，系统需执行连续检索。例如：

用户提问：​“2023年排名最靠前的汽车制造商有哪几个？它们是否都生产电动汽车？​”

处理流程如下：

第1步，查询1：​“2023年排名最靠前的汽车制造商”

基于检索结果（如丰田、大众和现代）​，生成后续查询：

第2步，查询1：​“丰田汽车公司电动汽车”

第2步，查询2：​“大众汽车集团电动汽车”

第2步，查询3：​“现代汽车公司电动汽车”查询路由

**查询路由**

该技术使模型具备多数据源定向检索能力。

例如：· 用户提出人力资源相关问题 检索公司知识库（如Notion）

用户提出客户数据相关问题 检索CRM系统（如Salesforce）

**智能体RAG**

依赖于LLM对信息价值的评估能力，以及其整合多源数据的处理能力。这种新特性使得LLM愈发接近于能在现实世界执行任务的智能体。值得注意的是，数据源本身亦可抽象为工具。正如我们已经见到基于Notion的搜索功能，同理应也能实现向Notion发布内容的技术路径。

需特别说明的是，并非所有LLM都具备本节讨论的RAG功能。截至本书撰写时，仅有少数头部托管模型尝试支持此类特性。值得关注的是，Cohere推出的Command R+在此类任务中表现卓越，且其开放权重版本也可供使用。

## 五、RAG效果评估

RAG模型的评估体系仍处于快速发展阶段。推荐阅读论文“Evaluating Verifiability inGenerative Search Engines”(2023)，该研究通过人工评估对比了多种生成式搜索系统[插图]，其评估框架包含四个核心维度。

1. 流畅性(fluency)
生成文本的语言流畅度与逻辑连贯性。
1. 感知效用(perceived utility)
回答内容的信息价值与实用价值。
1. 引用召回率(citation recall)
外部事实陈述中获得完整引证支持的比例。
1. 引用精确率(citation precision)
引用内容对相关论断的支持的有效性。

尽管人工评估仍是黄金标准，但学界正探索通过LLM-as-a-judge范式实现自动化评估，即使用高性能LLM对生成结果进行多维度评分。Ragas便是实现此类评估的开源工具库，它还包含以下两个评估指标。

- 忠实度(faithfulness)答案与所提供上下文的一致性程度。
- 答案相关性(answer relevance)答案与提问主题的契合度。

Ragas官方文档详细阐述了各项指标的计算公式。
