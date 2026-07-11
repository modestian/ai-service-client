---
title: "09. Opensearch向量存储与KNN 稠密向量检索"
confluence_page_id: 184582274
confluence_url: https://wiki.suncaper.net/pages/viewpage.action?pageId=184582274
version: 1
updated_at: 2026-07-07T16:26:58.649Z
---
## **本地安装Opensearch**

从 [OpenSearch官网](https://opensearch.org/downloads.html) 下载Windows版本压缩包，解压到本地（如 `D:\OpenSearch`）。

进入 `config` 目录，修改 `opensearch.yml`：


```text
network.host: 0.0.0.0
http.port: 9200
discovery.type: single-node
plugins.security.disabled: true  # 关闭安全验证（测试环境）
```


打开PowerShell，进入 `bin` 目录执行：


```text
.\opensearch.bat
```


访问 `http://localhost:9200`，看到节点信息JSON即成功。

1. **端口冲突**：若9200端口被占用，需修改 `opensearch.yml` 中的 `http.port`。
1. **性能优化**：建议分配至少4GB内存，可在 `config/jvm.options` 中调整 `-Xms` 和 `-Xmx` 参数（如 `-Xms4g -Xmx4g`）。
1. **安全配置**：生产环境需开启HTTPS和身份验证，参考 [OpenSearch安全文档](https://opensearch.org/docs/latest/security/configuration/)。

## **OpenSearch 核心架构概念**

OpenSearch 采用分布式架构，核心概念包括 **Index（索引）**、**Document（文档）** 和 **Node（节点）**，三者协同实现数据的存储、检索与扩展。

#### 1. **Index（索引）**

- **定义**：逻辑上的文档集合，类似关系型数据库中的“表”，用于存储具有相似结构的数据（如商品、日志）。
- **关键特性**：

  - **分片（Shard）**：索引数据自动拆分为多个分片（Primary Shard + Replica Shard），支持水平扩展和故障恢复。
  - **Mapping**：定义文档字段的存储类型（如文本、数值）和索引规则（如分词方式）。


- **示例**：电商平台的“商品索引”包含所有商品信息，每个商品作为一个文档存储。

#### 2. **Document（文档）**

- **定义**：数据的最小单元，以 **JSON 格式**存储，类似数据库中的“行”。
- **结构**：包含多个字段（Field），每个字段有明确的数据类型（如 `text`、`keyword`、`date`）。
-

**示例**：


```text
{
  "id": 123,
  "name": "联想拯救者Y7000P",
  "price": 7999,
  "category": "笔记本电脑",
  "create_time": "2026-02-26"
}
```


```text


```


#### 3. **Node（节点）**

- **定义**：单个服务器实例，是集群的基本组成单元，分为多种角色：

  - **Master-eligible Node**：负责集群管理（如分片分配、节点加入/退出）。
  - **Data Node**：存储数据并处理搜索/写入请求。
  - **Ingest Node**：预处理数据（如字段转换、过滤）。


- **集群机制**：多个节点组成集群，通过 **分片副本** 实现高可用（如一个分片的副本分布在不同节点）。

OpenSearch 提供标准化的 RESTful API，支持通过 HTTP 请求操作索引、文档和集群。以下是常用 API 测试示例（基于本地部署的 `http://localhost:9200`）：

## **索引管理**

**创建索引**：


```text
curl -X PUT "http://localhost:9200/products" -H "Content-Type: application/json" -d '{
  "settings": { "number_of_shards": 3, "number_of_replicas": 1 },
  "mappings": {
    "properties": {
      "name": { "type": "text" },
      "price": { "type": "float" },
      "category": { "type": "keyword" }
    }
  }
}'


```


**查看索引**：


```text
curl -X GET "http://localhost:9200/products"


```


**删除索引**：


```text
curl -X DELETE  "http://localhost:9200/products"


```


#### 2. **文档操作**

**插入文档**：


```text
curl -X POST "http://localhost:9200/products/_doc/1" -H "Content-Type: application/json" -d '{
  "name": "联想拯救者Y7000P",
  "price": 7999,
  "category": "笔记本电脑"
}'


```


**查询文档**：


```text
curl -X GET "http://localhost:9200/products/_doc/1"


```


**更新文档**：


```text
curl -X POST "http://localhost:9200/products/_update/1" -H "Content-Type: application/json" -d '{
  "doc": { "price": 7499 }
}'
```


#### 3. **搜索与聚合**

**全文搜索**：


```text
curl -X GET "http://localhost:9200/products/_search" -H "Content-Type: application/json" -d '{
  "query": { "match": { "name": "拯救者" } }
}'
```


**聚合分析**：


```text
curl -X GET "http://localhost:9200/products/_search" -H "Content-Type: application/json" -d '{
  "aggs": { "category_count": { "terms": { "field": "category" } } }
}'
```


## **Python 连接 Opensearch**

使用官方 `opensearch-py` 库可快速连接 OpenSearch 集群，支持 HTTP/HTTPS 协议及安全认证（如用户名密码、SSL 证书）。

pip install opensearch-py

#### **基础初始化（无安全认证）**

适用于测试环境（已禁用安全插件 `plugins.security.disabled: true`）：

### **安全认证配置（生产环境）**

生产环境需启用安全插件，支持 **用户名密码认证** 和 **SSL 证书验证**，以下是两种常见场景：

#### **场景 1：用户名密码认证（HTTPS 未验证证书）**

适用于内部测试或自签名证书场景：


```text
from opensearchpy import OpenSearch

# 初始化客户端
client = OpenSearch(
    hosts=[{'host': 'localhost', 'port': 9200}],  # 集群节点列表
    http_compress=True,  # 启用 HTTP 压缩
    use_ssl=False,       # 禁用 SSL（测试环境）
    verify_certs=False,  # 不验证证书
    ssl_assert_hostname=False,
    ssl_show_warn=False
)

# 测试连接
if client.ping():
    print("连接成功！")
else:
    print("连接失败")


```


#### **场景 2：****SSL 证书验证（生产环境推荐）**

需提供 **CA 根证书**（用于验证服务器证书），确保通信安全：


```text
from opensearchpy import OpenSearch

client = OpenSearch(
    hosts=[{'host': 'your-opensearch-host', 'port': 9200}],
    http_auth=('admin', 'YourStrongPassword'),
    use_ssl=True,
    verify_certs=True,  # 验证服务器证书
    ssl_ca_certs='/path/to/root-ca.pem',  # CA 根证书路径
    ssl_assert_hostname=True,  # 验证主机名
    ssl_show_warn=True
)
# 测试连接
if client.ping():
    print("连接成功！")
else:
    print("连接失败")


```


#### **场景 3：API Key 认证（替代用户名密码）**

若集群启用 API Key 认证，可通过 `api_key` 参数连接：


```text
client = OpenSearch(
    hosts=[{'host': 'your-opensearch-host', 'port': 9200}],
    api_key=('your-api-key-id', 'your-api-key-secret'),  # API Key ID 和 Secret
    use_ssl=True,
    verify_certs=True,
    ssl_ca_certs='/path/to/root-ca.pem'
)
```


### **关键配置说明**


| 参数 | 作用 |
| --- | --- |
| `http_auth` | 用户名密码认证（格式：`(user, password)`） |
| `api_key` | API Key 认证（格式：`(key_id, key_secret)`） |
| `use_ssl` | 是否启用 HTTPS（生产环境建议 `True`） |
| `verify_certs` | 是否验证服务器 SSL 证书（生产环境建议 `True`） |
| `ssl_ca_certs` | CA 根证书路径（用于验证服务器证书，需与集群配置一致） |
| `ssl_assert_hostname` | 是否验证证书中的主机名（防止中间人攻击，生产环境建议 `True`） |

### **常见问题与调试**

1. **连接超时**：检查集群地址、端口是否正确，网络是否可达（可通过 `curl [https://your-opensearch-host:9200](https://your-opensearch-host:9200)` 测试）。
1. **证书错误**：确保 `ssl_ca_certs` 路径正确，证书未过期，或临时设置 `verify_certs=False` 排查问题。
1. **权限不足**：确认用户名/密码或 API Key 具有操作索引的权限（可通过 OpenSearch Dashboards 验证）。

## **文本字段与 KNN 向量字段的映射**

#### **核心字段设计原则**

**文本字段（Text Fields）**

- **作用**：存储原始文本内容，用于全文检索和语义理解。
- **常见字段**：`content`（文本内容）、`title`（标题）、`source`（来源）、`metadata`（元数据）。
- **配置示例**：


```text
"content": {
  "type": "text",
  "analyzer": "ik_max_word"  // 中文分词器
},
"title": {
  "type": "text",
  "analyzer": "standard"
}


```


**KNN 向量字段（KNN Vector Fields）**

- **作用**：存储文本的稠密向量表示，用于相似性检索。
- **配置要求**：

  - 向量维度需与 Embedding 模型输出一致（如 BGE 模型为 768 维）。
  - 需指定 `knn` 参数启用近似最近邻搜索。


- **配置示例**：


```text
"embedding": {
  "type": "knn_vector",
  "dimension": 768,
  "method": {
    "name": "hnsw",
    "space_type": "l2",  // 距离度量方式（L2/余弦/内积）
    "parameters": {"ef_construction": 100, "m": 16}
  }
}
```


#### **映射模板示例**


```text
{
  "mappings": {
    "properties": {
      "content": { "type": "text", "analyzer": "ik_max_word" },
      "title": { "type": "text", "analyzer": "standard" },
      "source": { "type": "keyword" },
      "metadata": { "type": "object" },
      "embedding": {
        "type": "knn_vector",
        "dimension": 768,
        "method": {
          "name": "hnsw",
          "space_type": "cosinesimil",
          "parameters": {"ef_construction": 100, "m": 16}
        }
      }
    }
  }
}
```


## **文档批量入库与检索测试**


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
# 3. 创建 OpenSearch 索引（支持向量检索）
# ======================
def create_opensearch_index(client: OpenSearch, index_name="local_rag_docs", embedding_dim=768):
    """创建支持 KNN 向量检索的索引（BGE-base-zh-v1.5 输出维度为 768）"""
    index_settings = {
        "settings": {
            "number_of_shards": 1,
            "number_of_replicas": 0,
            "knn": True  # 启用向量检索
        },
        "mappings": {
            "properties": {
                "text": {  # 文本内容（支持全文检索）
                    "type": "text",
                    "analyzer": "ik_max_word"  # 需提前安装 IK 中文分词插件
                },
                "metadata": {  # 文档元数据（如文件路径）
                    "type": "object"
                },
                "embedding": {  # 向量字段
                    "type": "knn_vector",
                    "dimension": embedding_dim,
                    "method": {
                        "name": "hnsw",  # 高效近似最近邻算法
                        "space_type": "cosinesimil",  # 余弦相似度
                        "parameters": {"ef_construction": 128, "m": 16}
                    }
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
# 主流程：文档加载 → 向量生成 → OpenSearch 存储
# ======================
if __name__ == "__main__":
    # 1. 初始化本地 Embedding 模型
    device = "cuda" if torch.cuda.is_available() else "cpu"
    local_embeddings = LocalBGEEmbeddings(device=device)
    print(f"模型加载完成，运行设备：{device}")

    # 2. 加载并拆分文档
    loader = DirectoryLoader(
        "./data/",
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

    # 5. 测试检索（可选）
    query = "项目整体介绍了什么内容"
    query_embedding = local_embeddings.embed_query(query)
    search_body = {
        "query": {
            "knn": {
                "embedding": {
                    "vector": query_embedding,
                    "k": 3  # 返回前 3 个最相似文档
                }
            }
        }
    }
    response = os_client.search(index="local_rag_docs", body=search_body)
    print("\n=== 检索结果 ===")
    for i, hit in enumerate(response["hits"]["hits"]):
        print(f"{i+1}. 相似度：{hit['_score']:.4f}\n内容：{hit['_source']['text'][:100]}...\n")


```
