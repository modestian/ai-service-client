---
title: "03. 索引流水线：从 PDF 到 OpenSearch"
confluence_page_id: 184582258
confluence_url: https://wiki.suncaper.net/pages/viewpage.action?pageId=184582258
version: 4
updated_at: 2026-07-10T14:13:16.583Z
---
上一节把 OpenSearch 的 CRUD 用熟了，但存的是"图书元数据"这种结构化玩具数据。真正的 RAG 系统面对的是 **PDF、Word、Markdown 这些原始文档**——它们要经过一整条流水线，才能变成 OpenSearch 里可以被语义检索的 chunk。

这一节就动手搭这条流水线：

![](https://wiki.suncaper.net/download/attachments/184582258/Gemini_Generated_Image_3oly053oly053oly.png?version=1&modificationDate=1783441618099&api=v2)

四个环节——**解析、清洗、分块、嵌入入库**——每一步都是 RAG 效果的隐形分水岭。这一节把每一步讲清楚、拼成完整的 `indexing.py`，然后跑通端到端的入库。

## 2.3.1 索引流水线的整体设计

先明确几个设计决策，避免后面代码写着写着走偏：

**（1）中间格式统一为 Markdown**

PDF、Word、HTML 格式差异巨大，直接对每种格式做特殊处理会让代码分叉。**统一先转成 Markdown**，之后所有环节（清洗、分块、Embedding）都处理 Markdown 文本，代码路径就收敛了。这也是 MinerU 的默认输出——它把复杂 PDF 转成结构清晰的 Markdown（保留标题层级、表格、图片引用）。

**（2）Chunk 是入库的基本单位**

一份文档进入 OpenSearch 后不是一条记录，而是**几十到几百个 chunk**。每个 chunk 都有自己的向量、自己的元数据（属于哪份文档、哪一节、第几页）。查询时命中的也是 chunk，而不是整份文档。

**（3）Index 结构提前建好**

RAG 用的 index 我们先在 OpenSearch 里建好 mapping（包含向量字段），Python 只负责往里写 chunk。

**（4）幂等入库**

用 `document_id + chunk_index` 作为 `_id`，重复入库就是覆盖，不会产生重复数据。开发迭代时不用担心"跑几次就有几倍数据"。

## 2.3.2 在 OpenSearch里创建 RAG index

RAG 用的 index 比图书 index 多几个字段——最关键的是**向量字段**和**中文分词器**。假设你已经在 OpenSearch 里装好了 IK 分词器（可以在 Elasticvue 的 REST 面板执行 `GET _cat/plugins` 验证，能看到 `analysis-ik` 就是装好了）。

在 Elasticvue 的 **REST** 面板里执行：


```text
PUT rag_kb_v1
{
  "settings": {
    "index": {
      "number_of_shards": 1,
      "number_of_replicas": 0,
      "knn": true
    },
    "analysis": {
      "analyzer": {
        "ik_analyzer": {
          "type": "ik_max_word"
        }
      }
    }
  },
  "mappings": {
    "properties": {
      "chunk_id":     { "type": "keyword" },
      "document_id":  { "type": "keyword" },
      "source_file":  { "type": "keyword" },
      "chunk_index":  { "type": "integer" },
      "text": {
        "type": "text",
        "analyzer": "ik_analyzer",
        "search_analyzer": "ik_analyzer"
      },
      "embedding": {
        "type": "knn_vector",
        "dimension": 768,
        "method": {
          "name": "hnsw",
          "space_type": "cosinesimil",
          "engine": "lucene",
          "parameters": {
            "ef_construction": 128,
            "m": 16
          }
        }
      },
      "section":      { "type": "keyword" },
      "page_no":      { "type": "integer" },
      "created_at":   { "type": "date" }
    }
  }
}
```


**先说向量相关的几个新概念**：

-

**`"knn": true`**：**必须开**，否则 `knn_vector` 字段无法建索引；


-

**`knn_vector`**：OpenSearch 存向量的专用字段类型；


-

**`dimension: 768`**：向量维度，**必须和 embedding 模型输出维度一致**。本章用 `bge-base-zh-v1.5`，就是 768；


-

**`[method.name](http://method.name): hnsw`**：ANN 算法。HNSW 是精度和速度平衡最好的算法，几乎是默认选择；


-

**`space_type: cosinesimil`**：余弦相似度。因为 embedding 向量做过归一化，余弦相似度和内积等价，两者都可以；


-

**`ef_construction` / `m`**：HNSW 的两个关键参数（建图深度、每个节点连接数），默认值够本章用。生产可以按精度/速度权衡调优。


**再说中文分词器**：

-

**`ik_max_word`**：细粒度分词，把"中华人民共和国"切成 `[中华人民共和国, 中华人民, 中华, 华人, 人民共和国, 人民, 共和国, 共和, 国]` 等所有可能组合，**召回高、term 数多**；


-

**`ik_smart`**：智能粗粒度分词，同样的词切成 `[中华人民共和国]`，**精度高、term 数少**；


-

**`text` 字段的 `analyzer` 和 `search_analyzer`**：分别指定入库时和查询时用的分词器。**通常保持一致**——如果入库用 `ik_max_word`（分得细，覆盖多种组合），查询用 `ik_smart`（分得粗），两边 term 对不齐会造成召回下降；


-

**默认 standard 分词器**对中文是逐字切（"民法典"切成 `[民, 法, 典]`），BM25 效果很差，中文场景一定要换 IK。


**其他字段说明**：

-

**`chunk_id`**：chunk 的唯一标识，格式 `{document_id}_chunk_{index}`，用作 OpenSearch 的 `_id`；


-

**`document_id`**：所属文档的 ID，方便"删除某份文档所有 chunk"；


-

**`text`**：chunk 的原文，用于 BM25 检索和 LLM 输入；


-

**`section` / `page_no`**：便于答案溯源，用户看到"来自某文档第 X 节第 Y 页"；


-

**`created_at`**：入库时间，2.9 讲时间加权时会用到。


**验证分词器效果**（在 Elasticvue REST 面板里试一下）：


```text
POST rag_kb_v1/_analyze
{
  "analyzer": "ik_analyzer",
  "text": "民法典规定的物权是指权利人依法对特定的物享有直接支配和排他的权利"
}
```


返回的 `tokens` 应该是有意义的词语（民法典、规定、物权、权利人、依法……），而不是一个字一个字。

建好后在 Elasticvue 的 Indices 面板里能看到 `rag_kb_v1`，doc count 是 0。

## 2.3.3 用 MinerU 解析 PDF

MinerU 是本章的 PDF 处理主力。它的核心能力：**能识别复杂布局（多列、表格、公式、图片）、能保留标题层级、输出的 Markdown 结构清晰**。相比 PyPDFLoader 直接"把文本抠出来"的粗暴方式，MinerU 的产出可以直接进入后续分块环节。

**模型下载源：切换到 ModelScope**

MinerU 首次运行会自动下载布局识别、公式识别几个模型。**默认从 Hugging Face 下载，国内网络下载很慢甚至失败**。设置环境变量把下载源切到 **ModelScope**（阿里的模型托管平台，国内速度快很多）：

在 `.env` 里加一行：


```text
# .env
MINERU_MODEL_SOURCE=modelscope
```


也可以在 shell 里直接 export：


```text
export MINERU_MODEL_SOURCE=modelscope
```


**首次运行的时机**：第一次调用 MinerU 时会自动下载模型（几百 MB），需要几分钟。之后模型缓存在本地，就快了。

**基本用法**（`indexing.py` 里的第一部分）：


```text
# indexing.py
import os
# 必须在 import mineru 之前设置，否则不生效
os.environ.setdefault("MINERU_MODEL_SOURCE", "modelscope")

from pathlib import Path
from mineru.cli.common import do_parse, read_fn


def parse_pdf_with_mineru(pdf_path: str, output_dir: str = "./mineru_output") -> str:
    """用 MinerU 解析 PDF，返回生成的 Markdown 文件路径"""
    pdf_path = Path(pdf_path)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # 读取 PDF 字节
    pdf_bytes = read_fn(pdf_path)

    # 执行解析
    # backend="pipeline" 是 MinerU 的默认流水线（布局识别 + OCR + 公式识别）
    # lang="ch" 表示中文优化
    do_parse(
        output_dir=str(output_dir),
        pdf_file_names=[pdf_path.stem],
        pdf_bytes_list=[pdf_bytes],
        p_lang_list=["ch"],
        backend="pipeline",
        parse_method="auto",   # 自动判断是文本 PDF 还是扫描 PDF
    )

    # MinerU 的输出结构：output_dir/{pdf_name}/auto/{pdf_name}.md
    md_path = output_dir / pdf_path.stem / "auto" / f"{pdf_path.stem}.md"
    if not md_path.exists():
        raise FileNotFoundError(f"MinerU 输出未找到: {md_path}")

    return str(md_path)


if __name__ == "__main__":
    md_path = parse_pdf_with_mineru("knowledge_base/sample.pdf")
    print(f"生成 Markdown: {md_path}")
    print("---")
    print(Path(md_path).read_text(encoding="utf-8")[:500])
```


**MinerU 的输出结构**（跑完看看 `mineru_output/` 目录）：


```text
mineru_output/
└── sample/
    └── auto/
        ├── sample.md                  # 主要产出：Markdown
        ├── sample_content_list.json   # 结构化 JSON（含每段的类型、页码、坐标）
        ├── sample_middle.json         # 中间结果
        ├── sample_model.json          # 模型输出
        └── images/                    # 抽取的图片
```


**本章只用 `[sample.md](http://sample.md)`**——够后续分块和入库了。如果你需要更精细的元数据（每段的确切页码），可以从 `sample_content_list.json` 里读，本章为了简洁跳过这个细节。

## 2.3.4 加载其他格式：Markdown / Word / TXT

真实项目里除了 PDF，还有 Markdown、Word 等格式。这些用 LangChain 的 Loader 就够了，不需要 MinerU：


```text
# indexing.py
from langchain_community.document_loaders import (
    TextLoader,
    UnstructuredWordDocumentLoader,
)

def load_document_as_text(file_path: str) -> str:
    """读取文件"""
    return Path(file_path).read_text(encoding="utf-8")

# 支持各种格式的loader
# def load_document_as_text(file_path: str) -> str:
#     """根据后缀选择合适的 Loader，返回纯文本"""
#     ext = Path(file_path).suffix.lower()
#
#     if ext == ".pdf":
#         # PDF 走 MinerU
#         md_path = parse_pdf_with_mineru(file_path)
#         return Path(md_path).read_text(encoding="utf-8")
#
#     elif ext == ".md":
#         return Path(file_path).read_text(encoding="utf-8")
#
#     elif ext == ".txt":
#         return TextLoader(file_path, encoding="utf-8").load()[0].page_content
#
#     elif ext in (".doc", ".docx"):
#         docs = UnstructuredWordDocumentLoader(file_path).load()
#         return "\n\n".join(doc.page_content for doc in docs)
#
#     else:
#         raise ValueError(f"不支持的文件格式: {ext}")
```


**为什么 Markdown 直接读**：MinerU 的输出已经是 Markdown，其他 Markdown 源文件也一样，直接读文件内容比走 Loader 更快。

## 2.3.5 文本清洗

从 MinerU 或 Loader 拿到的文本通常有一些噪声：

-

连续多个换行；


-

页眉页脚残留（"第 5 页共 20 页"）；


-

图片占位符（`![](images/xxx.png)`）；


-

特殊字符、多余空格。


写一个简单的清洗函数——不追求"完美"，只处理最常见的噪声：


```text
# indexing.py（续）
import re


def clean_text(text: str) -> str:
    # 待实现
    pass
```


**关于清洗策略**：清洗规则和具体文档有关——不同来源的 PDF、不同排版的 Word 都有独特的噪声模式。**先跑通再迭代**：先用最简清洗把流水线跑起来，之后跟着实际文档观察，遇到问题再加规则。**不要一上来就写一堆正则规则**，那是过早优化。

## 2.3.6 文本分块

清洗完的长文本需要切成 chunk。用 LangChain 的 `RecursiveCharacterTextSplitter`——它按分隔符层级递归切分，优先在语义边界（段落、句子）切开：


```text
# indexing.py
from langchain_text_splitters import RecursiveCharacterTextSplitter


def split_text_to_chunks(
    text: str,
    chunk_size: int = 500,
    chunk_overlap: int = 50,
) -> list[str]:
    """切分文本为 chunk"""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        # 分隔符优先级：先按段落切、再按换行、再按句号、再按逗号
        separators=["\n\n", "\n", "。", "！", "？", "，", " ", ""],
        length_function=len,
    )
    return splitter.split_text(text)
```


**几个参数的经验值**：

-

**`chunk_size=500`**：每个 chunk 最多 500 个字符。这个值和 embedding 模型的输入长度、检索精度都有关——太大 embedding 会稀释语义，太小会丢失上下文。**中文场景 300-800 是主流经验区间**，500 是个稳妥的默认值；


-

**`chunk_overlap=50`**：相邻 chunk 之间重叠 50 个字符。作用是避免关键信息刚好被切在 chunk 边界——例如"根据规定" 和 "员工应当..." 被切成两段，overlap 保证至少一段能看到完整的语义单元；


-

**`separators`**：递归切分的分隔符层级。按段落先切，切不下去再按句子，直到满足 chunk\_size。中文场景要显式加入 `。！？，` 这些标点。


**分块效果验证**：


```text
if __name__ == "__main__":
    # md_path = parse_pdf_with_mineru("knowledge_base/sample.pdf")
    # print(f"生成 Markdown: {md_path}")
    # print("---")
    # print(Path(md_path).read_text(encoding="utf-8")[:500])
    text = load_document_as_text("mineru_output/sample/auto/sample.md")
    chunks = split_text_to_chunks(text)

    for chunk in chunks:
        print("\n----------------")
        print("-----chunk分隔符-----")
        print("------------------\n")
        print(chunk)
```


分块是 RAG 效果的关键——**第 1 章讲过 Small2Big、语义分块、Late Chunking 等高级策略**，本章先用最基础的递归分块把主链路跑通，效果不够好时再考虑升级。

## 2.3.7 Embedding

Chunk 有了，下一步给每个 chunk 生成向量。用 `bge-base-zh-v1.5`——中文场景的经典选择：


```text
# indexing.py（续）
from langchain_huggingface import HuggingFaceEmbeddings
from config import settings


_embedding_model = None


def get_embedding_model() -> HuggingFaceEmbeddings:
    """加载 embedding 模型（单例）"""
    global _embedding_model
    if _embedding_model is None:
        _embedding_model = HuggingFaceEmbeddings(
            model_name=settings.embedding_model_path,    # 本地路径或 HF 模型名
            model_kwargs={"device": "cpu"},               # 有 GPU 改成 "cuda"
            encode_kwargs={"normalize_embeddings": True}, # 归一化，配合余弦相似度
        )
    return _embedding_model


def embed_chunks(chunks: list[str]) -> list[list[float]]:
    """把 chunk 列表转换成向量列表"""
    model = get_embedding_model()
    return model.embed_documents(chunks)
```


**几个要点**：

-

**单例加载**——`HuggingFaceEmbeddings` 底层是 sentence-transformers，加载模型要几秒，绝不要每次调用都重新加载；


-

**`normalize_embeddings: True`**——把向量归一化到单位长度，这样余弦相似度等价于内积，OpenSearch 计算更快；


-

**`embed_documents` vs `embed_query`**——两个方法在 bge 模型上处理逻辑一样，但语义上前者用于文档（入库），后者用于查询。有些 embedding 模型对二者有不同的 prompt 前缀，用错会掉效果。**入库一律用 `embed_documents`**。


**关于 embedding 模型选型**：

-

`bge-base-zh-v1.5`：768 维，速度和效果的平衡点，本章用它；


-

`bge-large-zh-v1.5`：1024 维，效果更好但慢一些；


-

`bge-m3`：多语言 + 多粒度（支持 dense/sparse/colbert 三种向量），新项目常用；


-

云 API 版本：DeepSeek/OpenAI/百川都提供 embedding API，不想自己部署可以用。


本章用本地 `bge-base-zh-v1.5` 是最经济的选择——一次下载模型，之后 embedding 完全免费。

## 2.3.8 写入 OpenSearch

万事俱备，把 chunk + embedding + 元数据打包，批量写入 OpenSearch：


```text
# indexing.py（续）
import hashlib
from datetime import datetime
from opensearchpy.helpers import bulk
from opensearch_client import get_opensearch_client


def make_document_id(file_path: str) -> str:
    """根据文件路径生成稳定的 document_id"""
    return hashlib.md5(file_path.encode("utf-8")).hexdigest()[:12]


def build_chunk_docs(
    file_path: str,
    chunks: list[str],
    embeddings: list[list[float]],
) -> list[dict]:
    """把 chunk + embedding 打包成 OpenSearch 文档"""
    document_id = make_document_id(file_path)
    source_file = Path(file_path).name
    now = datetime.utcnow().isoformat()

    docs = []
    for idx, (chunk, embedding) in enumerate(zip(chunks, embeddings)):
        chunk_id = f"{document_id}_chunk_{idx:04d}"
        docs.append({
            "chunk_id":    chunk_id,
            "document_id": document_id,
            "source_file": source_file,
            "chunk_index": idx,
            "text":        chunk,
            "embedding":   embedding,
            "created_at":  now,
        })
    return docs


def index_chunks_to_opensearch(docs: list[dict], index_name: str = None):
    """批量写入 OpenSearch"""
    client = get_opensearch_client()
    index_name = index_name or settings.opensearch_index

    actions = [
        {
            "_op_type": "index",
            "_index": index_name,
            "_id": doc["chunk_id"],
            "_source": doc,
        }
        for doc in docs
    ]
    success, errors = bulk(client, actions, chunk_size=100)
    # 让新数据立即可查
    client.indices.refresh(index=index_name)

    print(f"写入完成:成功 {success} 条，失败 {len(errors)} 条")
    if errors:
        for err in errors[:3]:
            print(err)
    return success, errors

if __name__ == "__main__":
    # md_path = parse_pdf_with_mineru("knowledge_base/sample.pdf")
    # print(f"生成 Markdown: {md_path}")
    # print("---")
    # print(Path(md_path).read_text(encoding="utf-8")[:500])
    file_path = "mineru_output/sample/auto/sample.md"
    text = load_document_as_text(file_path)
    chunks = split_text_to_chunks(text)
    embedded_chunks = embed_chunks(chunks)

    print(f"chunks 数量: {len(embedded_chunks)}")
    print(f"每个向量的维度: {len(embedded_chunks[0])}")

    docs = build_chunk_docs(file_path, chunks, embedded_chunks)

    index_chunks_to_opensearch(docs)
```


**几个要点**：

-

**`chunk_id = document_id + chunk_index`**——幂等 key。重跑不产生重复；文档更新只需删掉这个 `document_id` 下所有 chunk 再重跑；


-

**`bulk(chunk_size=100)`**——一次发送 100 条。太少 QPS 上不去，太多单个请求可能超出 OpenSearch 的请求大小限制。100-500 是常用范围；


-

**`refresh(index=...)`**——批量结束后手动 refresh 一次让数据可见。**不要在 bulk 里加 `refresh=True`**，那会让每条都刷新，性能直接崩。


## 2.3.9 在 Elasticvue 里验证入库结果

回到 Elasticvue：

-

**Indices** 面板里点开 `rag_kb_v1`，看 doc count 是否符合预期（比如 3 份文档 × 平均 50 个 chunk ≈ 150 条）；


-

**Search** 面板里选 `rag_kb_v1`，能看到 chunk 列表，每条包含 `text`、`document_id`、`chunk_index` 等字段——但 `embedding` 是一大坨浮点数，看着眼晕。


**只看关键字段**（在 REST 面板里）：


```text
GET rag_kb_v1/_search
{
  "size": 3,
  "_source": ["chunk_id", "document_id", "source_file", "chunk_index", "text"]
}
```


`_source` 里显式排除 `embedding` 字段——每个 embedding 都是几 KB 浮点数，查看时排除掉更清爽。这个技巧在 2.4 章节查询代码里也会用到。

**看某份文档切成了多少 chunk**：


```text
GET rag_kb_v1/_count
{
  "query": {
    "term": { "source_file": "sample.pdf" }
  }
}
```


**顺便验证 BM25 是否用上了 IK 分词器**——试一下中文查询：


```text
GET rag_kb_v1/_search
{
  "size": 3,
  "_source": ["chunk_id", "text"],
  "query": {
    "match": { "text": "民法典" }
  }
}
```


如果分词器工作正常，命中的 chunk 里 `text` 都应该包含"民法典"这个完整词，而不是零散的"民 / 法 / 典"字。

## 2.3.10 重跑与更新策略

流水线搭好后，日常会遇到几种"重跑"场景，分别怎么处理：

**（1）同一份文档没变，重跑索引**

因为 `chunk_id` 是幂等的，直接重跑 `index_document(...)`——每条 chunk 会被覆盖写入，最终结果和第一次一样。**开发迭代时可以放心重跑**。

**（2）文档内容更新了（比如政策改版）**

问题：旧版本的 chunk 内容变了，但 `chunk_index` 可能还是 0-N。如果新版本切成的 chunk 数量变了（比如从 50 个变成 45 个），**多出的 45-49 号旧 chunk 不会被覆盖，会留在 index 里造成脏数据**。

解决：更新前先删掉这份文档的所有 chunk，用上面提供的 `reindex_document(file_path)` 就行：

```text
reindex_document("knowledge_base/sample.pdf")
```

**（3）改了 mapping（比如加了新字段、换了 embedding 模型、换了分词器）**

这种场景 mapping 变了，最省事的做法是**删掉 index 重建，全量重跑**——在 Elasticvue 里删 index → 重新 PUT mapping → Python 全量索引。生产环境有更复杂的 reindex 方案（别名切换），本章不展开。
