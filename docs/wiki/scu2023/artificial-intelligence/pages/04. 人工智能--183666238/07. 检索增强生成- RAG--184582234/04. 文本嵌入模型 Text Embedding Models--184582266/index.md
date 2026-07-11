---
title: "04. 文本嵌入模型 Text Embedding Models"
confluence_page_id: 184582266
confluence_url: https://wiki.suncaper.net/pages/viewpage.action?pageId=184582266
version: 1
updated_at: 2026-07-07T16:26:58.418Z
---
## **嵌入模型概述**

**Text Embedding Models**：文档嵌入模型，提供将文本编码为向量的能力，即 **文档向量化 **。 **文档写入**和 **用户查询匹配 **前都会先执行文档嵌入编码，即向量化。

通过嵌入，模型可以计算文本间的**语义距离（semantic distance）**，即衡量两段文字在含义上的相似程度。例如：

- “我喜欢吃苹果”和“我爱吃水果”之间的向量距离会非常接近；
- 而“我喜欢吃苹果”和“今天下雨了”的距离则相对较远。

在嵌入空间中，相似的文本被映射到相邻的区域。下图展示了一个典型的嵌入空间逻辑（简化为二维）：


| 文本 | 向量示例 | 语义含义 |
| --- | --- | --- |
| “猫” | [0.71, 0.23, 0.54, …] | 动物，宠物 |
| “狗” | [0.72, 0.22, 0.55, …] | 动物，宠物 |
| “汽车” | [0.12, 0.89, 0.03, …] | 交通工具 |

在这种表示下，模型可以轻松判断“猫”和“狗”语义接近，而与“汽车”相差较远。这正是嵌入技术在检索和推荐中被广泛采用的原因。

随着 GPT、Claude、Gemini 等大型语言模型的普及，嵌入技术进入了一个全新阶段。主流服务包括：


| 提供方 | 模型名称 | 向量维度 | 核心特点 | 推荐使用场景 |
| --- | --- | --- | --- | --- |
| **OpenAI** | text-embedding-3-small | 512/1536（默认 1536） | 高性价比、多语言、可变维度、8k 上下文 | 通用 RAG、语义搜索、低成本生产系统 |
|  | text-embedding-3-large | 256/1024/3072（默认 3072） | 顶级性能、长文本、高精度检索 | 金融 / 法律 / 医疗等高精密度 RAG、跨语言检索 |
| **Cohere** | embed-english-v3.0 | 1024 | 英文专用、双模式（文档 / 查询）、向量压缩 | 英文知识库、企业搜索、语义匹配 |
|  | embed-multilingual-v3.0 | 1024 | 100 + 语言、跨语言检索、企业级部署 | 国际化产品、多语言 RAG、跨境内容检索 |
| **Google** | gemini-embedding-001 | 768 | 多语言、长文本、与 Gemini 生态无缝集成 | 谷歌云生态、多模态 RAG、内容推荐 |
| **Mistral** | mistral-embed | 1024 | 检索精度高、速度快、性价比优 | 高召回 RAG、垂直领域检索、企业级搜索 |
| **百度** | ERNIE-Embedding | 768/1024 | 中文深度优化、知识图谱融合、长文本 | 中文 RAG、智能客服、内容推荐、百度生态应用 |
| **阿里云** | text-embedding-async-v2 | 1024 | 中文优化、高并发、向量数据库兼容 | 阿里云生态、中文知识库、电商搜索 |

### `DashScopeEmbeddings 是什么`

`DashScopeEmbeddings` 是 LangChain 对接阿里云**模型服务（DashScope）** 的文本嵌入类，底层调用阿里云的 `text-embedding` 系列模型（如 `text-embedding-v2`），特点是：

- 中文语义优化，适配中文场景（如电商、政务、知识库）；
- 支持高并发、批量嵌入，兼容主流向量数据库；
- 向量维度固定为 1024，检索精度和效率均衡；
- 可通过阿里云 API 调用，无需本地部署。

安装阿里云 SDK

pip install dashscope

注意：提前配置环境变量DASHSCOPE_API_KEY，值为阿里百炼平台的key

LangChain中针对向量化模型的封装提供了两种接口，一种针对 **文档的向量化(embed_documents) **，一种针对 **句子的向量化embed_query **。

**文档的向量化（embed_documents）**


```text
embeddings_model = DashScopeEmbeddings(model="text-embedding-v2", )
texts = [
    "你好啊!",
    "你好!",
    "你是谁?",
    "我是张三",
    "你好，我是李四!"
]
# 生成嵌入向量
embeddings = embeddings_model.embed_documents(texts)
for i in range(len(texts)):
    print(f"{texts[i]}:{embeddings[i][:3]}", end="\n\n")
```


**句子的向量化（embed_query）**


```text
from langchain_community.embeddings import DashScopeEmbeddings

embeddings_model = DashScopeEmbeddings(model="text-embedding-v2", )
text = "你是谁?"
# 生成嵌入向量
embedded_query = embeddings_model.embed_query(text=text)
print(embedded_query[:5])
```
