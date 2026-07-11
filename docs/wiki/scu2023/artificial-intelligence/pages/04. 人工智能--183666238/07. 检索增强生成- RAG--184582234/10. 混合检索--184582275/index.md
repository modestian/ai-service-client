---
title: "10. 混合检索"
confluence_page_id: 184582275
confluence_url: https://wiki.suncaper.net/pages/viewpage.action?pageId=184582275
version: 1
updated_at: 2026-07-07T16:26:58.699Z
---
**混合检索**是将稀疏检索**与**稠密向量检索结合的技术，通过互补优势提升召回率和精准度。其核心逻辑是：**关键词检索确保精确匹配，向量检索捕捉语义关联**，最终通过结果融合实现“双保险”。

#### 核心机制：双引擎并行与结果融合

**双引擎并行**

-

  - **稀疏检索（BM25）**：基于词频统计，精准匹配查询中的关键词（如专业术语、错误码），适合处理“精确匹配”场景（例如用户查询“TS-999错误”）。
  - **稠密向量检索**：通过Embedding模型将文本转化为向量，捕捉语义相似性（例如用户问“如何延长电池寿命”，匹配文档中的“电池耐用技巧”）。


**结果融合策略**

-

  - **加权求和**：对两种检索结果的得分进行归一化（如BM25得分归一化到0-1，向量相似度取余弦值），按权重分配（如α=0.6给BM25，1-α=0.4给向量），公式为：
FinalScore=α⋅BM25Score+(1−α)⋅VectorScore
  - **排序融合（RRF）**：不依赖原始得分，通过排名倒数求和（如文档在BM25中排第1，向量中排第3，则得分为1/(1+1) + 1/(3+1) = 0.75），避免不同检索系统的得分范围差异。


#### 关键实现步骤

1.

**索引构建**

  - 为文档同时建立**倒排索引（BM25）和向量索引（如OpenSearch、Chroma）**，确保两种检索独立运行。
  - 预处理需统一（如统一小写、去停用词），避免因文本处理不一致导致结果偏差。


1.

**查询处理**

  - 用户查询同时送入两个检索引擎，分别返回Top-K结果（如各取前20条）。
  - 对结果进行去重（避免同一文档重复出现），保留唯一候选集。


1.

**融合与排序**

  - 对候选集的两种得分进行归一化（如Min-Max缩放），按预设权重融合后重新排序，返回最终结果。


通过混合检索，可同时解决“关键词遗漏”和“语义模糊”问题，在RAG系统、企业知识库等场景中显著提升检索效果。

举例：


```text
import os
import torch
import glob
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer
from langchain_community.document_loaders import TextLoader, DirectoryLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from tqdm import tqdm
from opensearchpy import OpenSearch, helpers
from rank_bm25 import BM25Okapi  # 新增：BM25库

# 配置 Hugging Face 镜像（加速模型下载）
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"


# ======================
# 1. 本地 Embedding 模型初始化（核心：私有化部署）
# ======================
class LocalBGEEmbeddings:
    """自定义本地 BGE Embedding 类，适配 LangChain 接口"""

    def __init__(self, device="cpu"):
        self.model = SentenceTransformer(
            model_name_or_path="./local_models/models--BAAI--bge-base-zh-v1.5/snapshots/f03589ceff5aac7111bd60cfc7d497ca17ecac65",
            device=device
        )
        self.query_prefix = "为这个句子生成表示以用于检索相关文档："

    def embed_query(self, text):
        """生成查询向量（带BGE前缀）"""
        text = text.strip()
        embeddings = self.model.encode(
            self.query_prefix + text,
            normalize_embeddings=True,
            batch_size=1,
            show_progress_bar=False
        )
        return embeddings.tolist()

    def embed_documents(self, texts, batch_size=32):
        """批量生成文档向量"""
        texts = [text.strip() for text in texts if text.strip()]
        if not texts:
            return []
        embeddings = self.model.encode(
            texts,
            normalize_embeddings=True,
            batch_size=batch_size,
            show_progress_bar=True,
            convert_to_numpy=True
        )
        return embeddings.tolist()


# ======================
# 2. OpenSearch 客户端初始化
# ======================
def init_opensearch_client():
    """连接 OpenSearch 服务（支持本地/云服务）"""
    load_dotenv()  # 加载 .env 文件中的配置（可选）
    return OpenSearch(
        hosts=[{"host": "localhost", "port": 9200}],
        http_compress=True,
        use_ssl=False,  # 生产环境建议开启 SSL
        verify_certs=False,
        timeout=30
    )


# ======================
# 3. 创建 OpenSearch 索引（支持向量+BM25检索）
# ======================
def create_opensearch_index(client: OpenSearch, index_name="local_rag_docs", embedding_dim=768):
    """创建支持 KNN 向量检索 + BM25 稀疏检索的索引"""
    index_settings = {
        "settings": {
            "number_of_shards": 1,
            "number_of_replicas": 0,
            "knn": True,  # 启用向量检索
            "analysis": {  # 配置BM25所需的中文分词器
                "analyzer": {
                    "ik_max_word": {
                        "type": "custom",
                        "tokenizer": "ik_max_word"
                    }
                }
            }
        },
        "mappings": {
            "properties": {
                "text": {  # 文本内容（支持BM25检索）
                    "type": "text",
                    "analyzer": "ik_max_word"  # 中文分词
                },
                "metadata": {  # 文档元数据（如文件路径）
                    "type": "object"
                },
                "embedding": {  # 向量字段（支持KNN检索）
                    "type": "knn_vector",
                    "dimension": embedding_dim,
                    "method": {
                        "name": "hnsw",
                        "space_type": "cosinesimil",
                        "parameters": {"ef_construction": 128, "m": 16}
                    }
                }
            }
        }
    }
    if not client.indices.exists(index=index_name):
        client.indices.create(index=index_name, body=index_settings)
        print(f"索引 {index_name} 创建成功（支持向量+BM25检索）")
    else:
        print(f"索引 {index_name} 已存在")


# ======================
# 4. 批量写入 OpenSearch
# ======================
def bulk_write_to_opensearch(client: OpenSearch, docs, embeddings, index_name="local_rag_docs"):
    """将文档和向量批量写入 OpenSearch"""
    actions = []
    for idx, (doc, embedding) in enumerate(zip(docs, embeddings)):
        # 构造元数据（保留文件路径等信息）
        metadata = {
            "file_path": doc.metadata.get("source", ""),
            "chunk_idx": idx,
            "total_chunks": len(docs)
        }
        # 构造批量写入动作
        actions.append({
            "_index": index_name,
            "_id": f"doc_{idx}",  # 自定义文档 ID（可替换为 UUID）
            "_source": {
                "text": doc.page_content,
                "metadata": metadata,
                "embedding": embedding
            }
        })
    # 执行批量写入
    if actions:
        success, failed = helpers.bulk(client, actions)
        print(f"成功写入 {success} 条文档，失败 {failed} 条")
    else:
        print("无文档可写入")


# ======================
# 5. 混合检索（向量+BM25）
# ======================
def hybrid_search(
        client: OpenSearch,
        query: str,
        query_embedding: list,
        index_name: str = "local_rag_docs",
        k: int = 5,
        alpha: float = 0.5  # 权重参数：0=纯BM25，1=纯向量
):
    """
    混合检索：向量检索 + BM25检索，加权融合结果

    Args:
        client: OpenSearch客户端
        query: 用户查询文本
        query_embedding: 查询向量
        index_name: 索引名称
        k: 返回结果数量
        alpha: 向量检索权重（BM25权重为1-alpha）

    Returns:
        融合后的Top-K结果（按得分降序排列）
    """
    # --------------------------
    # 步骤1：向量检索（KNN）
    # --------------------------
    vector_search_body = {
        "size": k * 2,  # 取2倍k以避免结果重复
        "query": {
            "knn": {
                "embedding": {
                    "vector": query_embedding,
                    "k": k * 2
                }
            }
        },
        "_source": ["text", "metadata"]
    }
    vector_response = client.search(index=index_name, body=vector_search_body)
    vector_hits = {hit["_id"]: hit for hit in vector_response["hits"]["hits"]}
    vector_scores = {hit["_id"]: hit["_score"] for hit in vector_response["hits"]["hits"]}

    # --------------------------
    # 步骤2：BM25检索（全文检索）
    # --------------------------
    bm25_search_body = {
        "size": k * 2,
        "query": {
            "match": {
                "text": query  # 使用ik分词器对query进行分词
            }
        },
        "_source": ["text", "metadata"]
    }
    bm25_response = client.search(index=index_name, body=bm25_search_body)
    bm25_hits = {hit["_id"]: hit for hit in bm25_response["hits"]["hits"]}
    bm25_scores = {hit["_id"]: hit["_score"] for hit in bm25_response["hits"]["hits"]}

    # --------------------------
    # 步骤3：归一化得分（Min-Max缩放）
    # --------------------------
    all_ids = set(vector_scores.keys()).union(set(bm25_scores.keys()))
    # 向量得分归一化
    vector_min = min(vector_scores.values()) if vector_scores else 0
    vector_max = max(vector_scores.values()) if vector_scores else 1
    normalized_vector = {
        doc_id: (score - vector_min) / (vector_max - vector_min + 1e-8)
        for doc_id, score in vector_scores.items()
    }
    # BM25得分归一化
    bm25_min = min(bm25_scores.values()) if bm25_scores else 0
    bm25_max = max(bm25_scores.values()) if bm25_scores else 1
    normalized_bm25 = {
        doc_id: (score - bm25_min) / (bm25_max - bm25_min + 1e-8)
        for doc_id, score in bm25_scores.items()
    }

    # --------------------------
    # 步骤4：加权融合
    # --------------------------
    final_scores = {}
    for doc_id in all_ids:
        v_score = normalized_vector.get(doc_id, 0)
        b_score = normalized_bm25.get(doc_id, 0)
        final_scores[doc_id] = alpha * v_score + (1 - alpha) * b_score

    # --------------------------
    # 步骤5：按得分排序并返回Top-K
    # --------------------------
    sorted_ids = sorted(final_scores.keys(), key=lambda x: final_scores[x], reverse=True)[:k]
    final_results = []
    for doc_id in sorted_ids:
        # 优先从向量检索结果中取源数据（若不存在则取BM25结果）
        hit = vector_hits.get(doc_id, bm25_hits.get(doc_id))
        final_results.append({
            "doc_id": doc_id,
            "score": final_scores[doc_id],
            "text": hit["_source"]["text"],
            "metadata": hit["_source"]["metadata"]
        })
    return final_results


# ======================
# 主流程：文档加载 → 向量生成 → OpenSearch 存储 → 混合检索
# ======================
if __name__ == "__main__":
    # 1. 初始化本地 Embedding 模型
    device = "cuda" if torch.cuda.is_available() else "cpu"
    local_embeddings = LocalBGEEmbeddings(device=device)
    print(f"模型加载完成，运行设备：{device}")

    # 2. 加载并拆分文档
    loader = DirectoryLoader(
        "../datas/",
        glob="*.txt",
        loader_cls=TextLoader,
        loader_kwargs={"encoding": "utf-8"}
    )
    documents = loader.load()
    print(f"共加载 {len(documents)} 个文档")

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50,
        separators=["\n\n", "\n", "。", "！", "？", "，", "、"]
    )
    docs = text_splitter.split_documents(documents)
    print(f"文档拆分后共 {len(docs)} 个文本块")

    # 3. 批量生成向量
    print("\n开始批量生成稠密向量...")
    doc_texts = [doc.page_content for doc in docs]
    embeddings_list = local_embeddings.embed_documents(
        doc_texts,
        batch_size=32 if device == "cpu" else 64
    )
    print(f"向量生成完成，共 {len(embeddings_list)} 个向量，维度：{len(embeddings_list[0])}")

    # 4. 连接 OpenSearch 并写入
    os_client = init_opensearch_client()
    create_opensearch_index(os_client)
    bulk_write_to_opensearch(os_client, docs, embeddings_list)
    print("向量已存储到 OpenSearch 数据库")

    # 5. 混合检索测试（核心新增部分）
    query = "项目整体介绍了什么内容"
    query_embedding = local_embeddings.embed_query(query)
    print(f"\n=== 混合检索结果（query：{query}）===")

    # 执行混合检索（alpha=0.5：向量和BM25各占50%权重）
    hybrid_results = hybrid_search(
        client=os_client,
        query=query,
        query_embedding=query_embedding,
        k=3,
        alpha=0.5
    )

    # 输出结果
    for i, result in enumerate(hybrid_results):
        print(f"{i + 1}. 融合得分：{result['score']:.4f}")
        print(f"   文档ID：{result['doc_id']}")
        print(f"   内容：{result['text'][:100]}...\n")


```


#### 关键说明

1.

**索引配置增强**
在`create_opensearch_index`中明确配置了`analysis`模块，确保`text`字段使用`ik_max_word`分词器，为BM25检索提供中文分词支持。


1.

**混合检索函数`hybrid_search`**

  - **双检索并行**：同时执行向量KNN检索和BM25全文检索，各取2倍k的结果以避免遗漏。
  - **得分归一化**：通过Min-Max缩放将向量得分（余弦相似度）和BM25得分（TF-IDF加权值）统一到0-1区间，消除量纲差异。
  - **加权融合**：通过`alpha`参数控制向量与BM25的权重（建议取值0.3-0.7，可根据场景调整）。
  - **结果去重与排序**：合并两个检索结果，按融合得分排序返回Top-K。


1.

**测试结果**
输出融合得分、文档ID和内容预览，方便验证效果。


#### 其他建议

- **调整`alpha`参数**：若需要更精准的关键词匹配，可降低`alpha`（如`alpha=0.3`）；若需要更泛化的语义匹配，可提高`alpha`（如`alpha=0.7`）。
- **对比纯向量/纯BM25检索**：通过修改`alpha`为0或1，观察结果差异，选择最适合业务场景的权重。
- **优化分词器**：若使用英文文档，可将`ik_max_word`替换为`standard`分词器，适配英文检索。
