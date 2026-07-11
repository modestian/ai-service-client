---
title: "11.重排序"
confluence_page_id: 184582276
confluence_url: https://wiki.suncaper.net/pages/viewpage.action?pageId=184582276
version: 1
updated_at: 2026-07-07T16:26:58.732Z
---
**Reranking（重排序）** 是信息检索与推荐系统中的关键环节，核心作用是**对初步召回的候选结果进行二次精细排序**，通过更深度的语义理解提升结果与用户需求的匹配度。它通常作为“两阶段检索”的第二阶段，解决传统检索（如BM25、向量检索）的局限性（如语义模糊、关键词漏检），尤其在RAG（检索增强生成）场景中直接影响LLM生成答案的准确性。

### 核心定位与作用

1.

**技术定位**
重排序是“粗召回→精排序”流程的关键环节：

  - **第一阶段（初排）**：通过BM25（关键词匹配）或向量检索（语义相似度）快速召回大量候选文档（如Top 100）。
  - **第二阶段（重排序）**：对候选文档进行深度语义评估，重新排序后输出Top-K（如Top 10）最相关结果。


1.

**核心价值**

  - 解决初排结果的“噪声问题”（如关键词匹配但语义无关的文档）。
  - 提升复杂场景的理解能力（如多模态意图、长尾关键词、跨语言查询）。
  - 优化RAG流程：确保LLM仅接收最相关的上下文，减少“幻觉”并提升生成效率。


下载BGE-Reranker模型


```text
from huggingface_hub import snapshot_download

# 直接指定镜像仓库地址
model_dir = snapshot_download(
    repo_id="BAAI/bge-reranker-v2-m3",
    cache_dir="./local_models",
    local_dir_use_symlinks=False,
    # 手动指定镜像源（优先级高于HF_ENDPOINT）
    endpoint="https://hf-mirror.com"
)
print("模型已下载到：", model_dir)


```


举例


```text
import os
import torch
import glob
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer, CrossEncoder  # 新增CrossEncoder
from langchain_community.document_loaders import TextLoader, DirectoryLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from tqdm import tqdm
from opensearchpy import OpenSearch, helpers
from rank_bm25 import BM25Okapi

# 配置 Hugging Face 镜像
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"


# ======================
# 1. 本地 Embedding + 重排序模型初始化
# ======================
class LocalBGEEmbeddings:
    """自定义本地 BGE Embedding 类"""
    def __init__(self, device="cpu"):
        self.model = SentenceTransformer(
            model_name_or_path="./local_models/models--BAAI--bge-base-zh-v1.5/snapshots/f03589ceff5aac7111bd60cfc7d497ca17ecac65",
            device=device
        )
        self.query_prefix = "为这个句子生成表示以用于检索相关文档："

    def embed_query(self, text):
        text = text.strip()
        embeddings = self.model.encode(
            self.query_prefix + text,
            normalize_embeddings=True,
            batch_size=1,
            show_progress_bar=False
        )
        return embeddings.tolist()

    def embed_documents(self, texts, batch_size=32):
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


class LocalReranker:
    """自定义本地重排序类（使用BGE-Reranker）"""
    def __init__(self, model_name="BAAI/bge-reranker-large", device="cpu"):
        self.model = CrossEncoder(
            model_name_or_path="./local_models/models--BAAI--bge-reranker-v2-m3/snapshots/953dc6f6f85a1b2dbfca4c34a2796e7dde08d41e",
            device=device)
        self.max_length = 512  # 模型最大输入长度

    def rerank(self, query, candidates, top_k=3):
        """
        对候选文档进行重排序
        Args:
            query: 用户查询文本
            candidates: 混合检索返回的候选列表（每个元素含text字段）
            top_k: 重排序后返回的结果数量
        Returns:
            重排序后的文档列表（按相关性降序）
        """
        # 构造查询-文档对
        pairs = [(query, doc["text"]) for doc in candidates]
        # 生成相关性评分（越高越相关）
        scores = self.model.predict(pairs, show_progress_bar=False)
        # 按评分排序
        reranked = sorted(zip(candidates, scores), key=lambda x: x[1], reverse=True)
        # 返回Top-K结果
        return [{"doc_id": item[0]["doc_id"], "score": item[1], "text": item[0]["text"], "metadata": item[0]["metadata"]} for item in reranked[:top_k]]


# ======================
# 2. OpenSearch 客户端初始化
# ======================
def init_opensearch_client():
    load_dotenv()
    return OpenSearch(
        hosts=[{"host": "localhost", "port": 9200}],
        http_compress=True,
        use_ssl=False,
        verify_certs=False,
        timeout=30
    )


# ======================
# 3. 创建 OpenSearch 索引
# ======================
def create_opensearch_index(client: OpenSearch, index_name="local_rag_docs", embedding_dim=768):
    index_settings = {
        "settings": {
            "number_of_shards": 1,
            "number_of_replicas": 0,
            "knn": True,
            "analysis": {
                "analyzer": {
                    "ik_max_word": {"type": "custom", "tokenizer": "ik_max_word"}
                }
            }
        },
        "mappings": {
            "properties": {
                "text": {"type": "text", "analyzer": "ik_max_word"},
                "metadata": {"type": "object"},
                "embedding": {
                    "type": "knn_vector",
                    "dimension": embedding_dim,
                    "method": {"name": "hnsw", "space_type": "cosinesimil", "parameters": {"ef_construction": 128, "m": 16}}
                }
            }
        }
    }
    if not client.indices.exists(index=index_name):
        client.indices.create(index=index_name, body=index_settings)
        print(f"索引 {index_name} 创建成功")
    else:
        print(f"索引 {index_name} 已存在")


# ======================
# 4. 批量写入 OpenSearch
# ======================
def bulk_write_to_opensearch(client: OpenSearch, docs, embeddings, index_name="local_rag_docs"):
    actions = []
    for idx, (doc, embedding) in enumerate(zip(docs, embeddings)):
        metadata = {
            "file_path": doc.metadata.get("source", ""),
            "chunk_idx": idx,
            "total_chunks": len(docs)
        }
        actions.append({
            "_index": index_name,
            "_id": f"doc_{idx}",
            "_source": {"text": doc.page_content, "metadata": metadata, "embedding": embedding}
        })
    if actions:
        success, failed = helpers.bulk(client, actions)
        print(f"成功写入 {success} 条，失败 {failed} 条")
    else:
        print("无文档可写入")


# ======================
# 5. 混合检索（向量+BM25）→ 重排序
# ======================
def hybrid_search_with_rerank(
        client: OpenSearch,
        query: str,
        query_embedding: list,
        reranker: LocalReranker,
        index_name: str = "local_rag_docs",
        k_initial: int = 10,  # 混合检索召回数量（需大于最终top_k）
        k_final: int = 3,     # 重排序后返回数量
        alpha: float = 0.5
):
    """混合检索 + 重排序的完整流程"""
    # 1. 混合检索（召回更多候选）
    vector_search_body = {
        "size": k_initial,
        "query": {"knn": {"embedding": {"vector": query_embedding, "k": k_initial}}}
    }
    vector_response = client.search(index=index_name, body=vector_search_body)
    vector_hits = {hit["_id"]: hit for hit in vector_response["hits"]["hits"]}
    vector_scores = {hit["_id"]: hit["_score"] for hit in vector_response["hits"]["hits"]}

    bm25_search_body = {
        "size": k_initial,
        "query": {"match": {"text": query}}
    }
    bm25_response = client.search(index=index_name, body=bm25_search_body)
    bm25_hits = {hit["_id"]: hit for hit in bm25_response["hits"]["hits"]}
    bm25_scores = {hit["_id"]: hit["_score"] for hit in bm25_response["hits"]["hits"]}

    # 2. 归一化与融合
    all_ids = set(vector_scores.keys()).union(set(bm25_scores.keys()))
    vector_min, vector_max = (min(vector_scores.values()), max(vector_scores.values())) if vector_scores else (0, 1)
    bm25_min, bm25_max = (min(bm25_scores.values()), max(bm25_scores.values())) if bm25_scores else (0, 1)
    normalized_vector = {doc_id: (score - vector_min)/(vector_max - vector_min + 1e-8) for doc_id, score in vector_scores.items()}
    normalized_bm25 = {doc_id: (score - bm25_min)/(bm25_max - bm25_min + 1e-8) for doc_id, score in bm25_scores.items()}

    final_scores = {}
    for doc_id in all_ids:
        final_scores[doc_id] = alpha * normalized_vector.get(doc_id, 0) + (1 - alpha) * normalized_bm25.get(doc_id, 0)

    # 3. 混合检索结果（取k_initial条）
    sorted_ids = sorted(final_scores.keys(), key=lambda x: final_scores[x], reverse=True)[:k_initial]
    hybrid_candidates = []
    for doc_id in sorted_ids:
        hit = vector_hits.get(doc_id, bm25_hits.get(doc_id))
        hybrid_candidates.append({
            "doc_id": doc_id,
            "score": final_scores[doc_id],
            "text": hit["_source"]["text"],
            "metadata": hit["_source"]["metadata"]
        })

    # 4. 重排序
    reranked_results = reranker.rerank(query, hybrid_candidates, top_k=k_final)
    return reranked_results


# ======================
# 主流程
# ======================
if __name__ == "__main__":
    # 1. 初始化模型（Embedding + 重排序）
    device = "cuda" if torch.cuda.is_available() else "cpu"
    local_embeddings = LocalBGEEmbeddings(device=device)
    local_reranker = LocalReranker(model_name="BAAI/bge-reranker-large", device=device)  # 初始化重排序模型
    print(f"模型加载完成，运行设备：{device}")

    # 2. 加载并拆分文档
    loader = DirectoryLoader("../datas/", glob="*.txt", loader_cls=TextLoader, loader_kwargs={"encoding": "utf-8"})
    documents = loader.load()
    print(f"共加载 {len(documents)} 个文档")

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=500, chunk_overlap=50, separators=["\n\n", "\n", "。", "！", "？", "，", "、"]
    )
    docs = text_splitter.split_documents(documents)
    print(f"拆分后共 {len(docs)} 个文本块")

    # 3. 生成向量并写入 OpenSearch
    print("\n开始生成向量...")
    doc_texts = [doc.page_content for doc in docs]
    embeddings_list = local_embeddings.embed_documents(doc_texts, batch_size=32 if device == "cpu" else 64)
    print(f"向量生成完成，维度：{len(embeddings_list[0])}")

    os_client = init_opensearch_client()
    create_opensearch_index(os_client)
    bulk_write_to_opensearch(os_client, docs, embeddings_list)
    print("向量已存储到 OpenSearch")

    # 4. 混合检索 + 重排序测试
    query = "项目整体介绍了什么内容"
    query_embedding = local_embeddings.embed_query(query)
    print(f"\n=== 混合检索+重排序结果（query：{query}）===")

    # 执行带重排序的混合检索
    final_results = hybrid_search_with_rerank(
        client=os_client,
        query=query,
        query_embedding=query_embedding,
        reranker=local_reranker,
        k_initial=10,  # 先召回10条候选
        k_final=3,     # 重排序后返回3条
        alpha=0.5
    )

    # 输出结果
    for i, result in enumerate(final_results):
        print(f"{i + 1}. 重排序得分：{result['score']:.4f}")
        print(f"   文档ID：{result['doc_id']}")
        print(f"   内容：{result['text'][:100]}...\n")
```
