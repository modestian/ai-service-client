# 独立 RAG 服务

本目录是最终 RAG 产物，与项目根目录的原客服程序完全分开。

## 目录

```text
rag/
├── api.py                  # 唯一 RAG API 入口
├── ingest_cli.py           # 唯一文档入库入口
├── data/                   # RAG 原始知识文件
├── infra/                  # OpenSearch + IK
├── tests/                  # RAG 测试
├── .env.example            # 最终配置示例
└── requirements.txt        # RAG 依赖
```

## 与原程序分别启动

原客服程序：

```powershell
python -m uvicorn api:app --host 127.0.0.1 --port 8000
```

独立 RAG：

```powershell
python -m uvicorn rag.api:app --host 127.0.0.1 --port 8001
```

两个服务不互相导入，也不共享会话内存；只共用项目根目录的 `.env` 和 Python 虚拟环境。

## 安装

```powershell
.\.venv\Scripts\Activate.ps1
python -m pip install -r rag/requirements.txt
```

参考 `rag/.env.example`，将所需配置写入项目根目录 `.env`。

## OpenSearch

宿主机 `9200` 被其他程序占用，因此最终配置固定映射到 `9201`：

```powershell
docker compose -f rag/infra/docker-compose.yml up -d --build
docker compose -f rag/infra/docker-compose.yml ps
```

OpenSearch 数据保存在 Docker Volume `infra_opensearch-data`，整理文件不会删除已有向量。

## 文档入库

只检查解析和分块：

```powershell
python -m rag.ingest_cli --dry-run "rag/data/桃园三结义.md"
```

调用百炼生成向量并写入 OpenSearch：

```powershell
python -m rag.ingest_cli "rag/data/桃园三结义.md"
```

若移动了文件但希望覆盖原文档 ID，可显式指定：

```powershell
python -m rag.ingest_cli "rag/data/桃园三结义.md" `
  --document-id doc_3c6688687a3e1546
```

## API

启动后访问：

```text
http://127.0.0.1:8001/docs
```

接口：

```text
GET  /api/rag/health       健康检查
POST /api/rag/search       只检索，返回原始 Chunk 和各类分数
POST /api/rag/answer       非流式最终回答，适合 Swagger
POST /api/rag/chat/stream  SSE 流式最终回答
```

`/api/rag/answer` 示例：

```json
{
  "query": "桃园三结义里结拜的三个人，顺序分别是什么？",
  "conversation_id": "demo_01",
  "history": []
}
```

## 严格拒答

默认启用程序级相关性门槛：

```env
RAG_STRICT_GROUNDING=1
RAG_MIN_VECTOR_SCORE=0.70
RAG_MIN_BM25_SCORE=0.60
```

候选 Chunk 的向量和 BM25 分数都未达到阈值时，直接返回固定拒答，不调用答案生成模型。

## 测试

```powershell
python -m unittest discover -s rag/tests -v
```
