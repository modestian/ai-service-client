---
title: "08.  本地私有化调用 Embedding 模型批量生成稠密向量"
confluence_page_id: 184582273
confluence_url: https://wiki.suncaper.net/pages/viewpage.action?pageId=184582273
version: 1
updated_at: 2026-07-07T16:26:58.610Z
---
下载模型**bge-small-zh-v1.5**

先下载依赖

pip install huggingface_hub


```text
import os
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"  # 强制走国内镜像

from huggingface_hub import snapshot_download

model_dir = snapshot_download(
    "BAAI/bge-base-zh-v1.5",
    cache_dir="./local_models"
)
print("模型已下载到：", model_dir)
```


- **bge-small-zh-v1.5 核心定位**：轻量级中文检索专用 Embedding 模型，100MB 大小、384 维向量、速度极快；
- **核心优势**：低配设备友好、存储 / 推理成本低、通用检索效果够用；
- **关键使用要点**：查询文本必须加专用前缀、向量需归一化、批量大小设为 64（CPU）/128（GPU）；
- **适配建议**：通用 RAG 场景优先选它，复杂语义场景升级为 bge-base。

模型目录结构：

你的项目/

├── local_models/

│ └── bge-base-zh-v1.5/ # 这里放所有下载的文件

│ ├── config.json

│ ├── pytorch_model.bin

│ ├── sentence_bert_config.json

│ ├── tokenizer.json

│ ├── tokenizer_config.json

│ └── vocab.txt

└── your_script.py

使用

先下载依赖

pip install torch torchvision torchaudio huggingface_hub langchain langchain-huggingface sentence-transformers langchain-chroma chromadb


```text
import os
import torch
from langchain_huggingface import HuggingFaceEmbeddings

from sentence_transformers import SentenceTransformer
from langchain_chroma import Chroma
from langchain_community.document_loaders import TextLoader, DirectoryLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from tqdm import tqdm  # 进度条，可视化批量处理进度
import os
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
# embeddings = HuggingFaceEmbeddings(model_name='moka-ai/m3e-base')
# ======================
# 1. 本地 Embedding 模型初始化（核心：私有化部署）
# ======================
class LocalBGEEmbeddings:
    """自定义本地 BGE Embedding 类，适配 LangChain 接口"""

    def __init__(self, device="cpu"):
        """
        :param device: 运行设备（cpu/cuda，有GPU建议用cuda加速）
        """
        # 加载本地模型（首次运行会自动下载，后续直接加载本地文件）
        self.model = SentenceTransformer(
            model_name_or_path="./local_models/models--BAAI--bge-base-zh-v1.5/snapshots/f03589ceff5aac7111bd60cfc7d497ca17ecac65",
            device=device,
            # 可选：指定模型本地缓存路径（避免重复下载）
            cache_folder="./local_models"
        )
        # BGE 模型推荐的查询前缀（提升检索效果）
        self.query_prefix = "为这个句子生成表示以用于检索相关文档："

    def embed_query(self, text):
        """生成查询文本的向量（带BGE前缀）"""
        text = text.strip()
        # 拼接前缀，提升查询向量的检索精度
        embeddings = self.model.encode(
            self.query_prefix + text,
            normalize_embeddings=True,  # 归一化向量（必须，否则余弦相似度计算不准）
            batch_size=1,
            show_progress_bar=False
        )
        return embeddings.tolist()

    def embed_documents(self, texts, batch_size=32):
        """批量生成文档向量（核心优化：批量处理提升速度）"""
        # 清洗文本
        texts = [text.strip() for text in texts if text.strip()]
        if not texts:
            return []

        # 批量生成向量（tqdm 显示进度）
        embeddings = self.model.encode(
            texts,
            normalize_embeddings=True,
            batch_size=batch_size,  # 批量大小：CPU建议16-32，GPU建议64-128
            show_progress_bar=True,
            convert_to_numpy=True  # 用numpy提升效率
        )
        return embeddings.tolist()


# 初始化本地 Embedding 模型（有GPU则改为 device="cuda"）
device = "cuda" if torch.cuda.is_available() else "cpu"
local_embeddings = LocalBGEEmbeddings(
    device=device
)
print(f"模型加载完成，运行设备：{device}")

# ======================
# 2. 加载并拆分文档（支持单文件/多文件批量处理）
# ======================
# 方式1：加载单个文本文件
# loader = TextLoader("../data/deepseek.txt", encoding="utf-8")

# 方式2：加载目录下所有文本文件（批量处理）
loader = DirectoryLoader(
    "../data/",  # 文档目录
    glob="*.txt",  # 只处理txt文件
    loader_cls=TextLoader,
    loader_kwargs={"encoding": "utf-8"}
)
documents = loader.load()
print(f"共加载 {len(documents)} 个文档")

# 中文优化拆分器
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,  # 单块文本长度（根据模型适配，BGE建议256-512字符）
    chunk_overlap=50,
    separators=["\n\n", "\n", "。", "！", "？", "，", "、"]
)
docs = text_splitter.split_documents(documents)
print(f"文档拆分后共 {len(docs)} 个文本块")

# ======================
# 3. 批量生成稠密向量并存储到 Chroma（本地私有化存储）
# ======================
# 提取所有文本块内容（用于批量生成向量）
doc_texts = [doc.page_content for doc in docs]

# 批量生成向量（核心：本地计算，数据不出库）
print("\n开始批量生成稠密向量...")
embeddings_list = local_embeddings.embed_documents(
    doc_texts,
    batch_size=32 if device == "cpu" else 64  # 根据设备调整批量大小
)
print(f"向量生成完成，共生成 {len(embeddings_list)} 个向量，维度：{len(embeddings_list[0])}")

# 存储到本地 Chroma 向量库（私有化存储）
db = Chroma.from_documents(
    docs,
    local_embeddings,
    persist_directory="./local_chroma_db"  # 向量库本地存储路径
)
print("向量已存储到本地 Chroma 数据库")

# ======================
# 4. 测试本地向量检索（验证效果）
# ======================
query = "葡萄什么颜色"
# 生成查询向量（本地计算）
query_embedding = local_embeddings.embed_query(query)
# 语义检索
similar_docs = db.similarity_search_by_vector(query_embedding, k=3)

print("\n=== 本地检索结果 ===")
for i, doc in enumerate(similar_docs):
    print(f"{i + 1}. {doc.page_content}")
```
