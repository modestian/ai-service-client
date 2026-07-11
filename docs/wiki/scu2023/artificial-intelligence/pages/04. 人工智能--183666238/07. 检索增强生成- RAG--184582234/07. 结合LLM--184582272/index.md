---
title: "07. 结合LLM"
confluence_page_id: 184582272
confluence_url: https://wiki.suncaper.net/pages/viewpage.action?pageId=184582272
version: 1
updated_at: 2026-07-07T16:26:58.586Z
---
举例1：通过FAISS构建一个可搜索的向量索引数据库，并结合RAG技术让LLM去回答问题。

**情况1：不用RAG给LLM灌输上下文数据**


```text
import os
from langchain_openai import ChatOpenAI

API_KEY = os.environ.get("API_KEY")
llm = ChatOpenAI(api_key=API_KEY,
                 base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
                 model="qwen-plus",
                 temperature=0)


res = llm.invoke("葡萄什么颜色")

print(res.content)
```


**情况2：使用RAG给LLM灌输上下文数据**


```text
import os

from langchain_community.document_loaders import TextLoader
from langchain_community.embeddings import DashScopeEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import PromptTemplate
from langchain_openai import ChatOpenAI
from langchain_text_splitters import CharacterTextSplitter

API_KEY = os.environ.get("API_KEY")
llm = ChatOpenAI(api_key=API_KEY,
                 base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
                 model="qwen-plus",
                 temperature=0)

# 2. 创建自定义提示词模板
prompt_template = """请使用以下提供的文本内容来回答问题。仅使用提供的文本信息，如果文本中
没有相关信息，请回答"抱歉，提供的文本中没有这个信息"。
文本内容：
{context}
问题：{question}
回答：
"
"""
prompt = PromptTemplate.from_template(prompt_template)
# 文档嵌入模型
embeddings = DashScopeEmbeddings(model="text-embedding-v2", )
# 加载文档
loader = TextLoader("../data/deepseek.txt", encoding="utf-8")
documents = loader.load()
# 创建文本拆分器
text_splitter = CharacterTextSplitter(
    chunk_size=50,  # 每块大小
    chunk_overlap=5,  # 块与块之间的重复字符数
    separator=""
)
texts = text_splitter.split_documents(documents)
# 创建向量存储
vectorstore = FAISS.from_documents(
    documents=texts,
    embedding=embeddings
)
# 获取检索器
retriever = vectorstore.as_retriever()
docs = retriever.invoke("葡萄什么颜色？")
# 创建链
chain = prompt | llm
# 提问
result = chain.invoke(input={"question":"葡萄什么颜色？","context":docs})
print("\n回答:", result.content)
```
