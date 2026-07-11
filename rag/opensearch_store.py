from __future__ import annotations

from typing import Any
from urllib.parse import urlsplit

from rag.config import RagSettings
from rag.schemas import RetrievedChunk


class OpenSearchStore:
    def __init__(self, settings: RagSettings) -> None:
        self.settings = settings
        self._client: Any | None = None

    @property
    def client(self) -> Any:
        if self._client is None:
            try:
                from opensearchpy import OpenSearch
            except ImportError as exc:
                raise RuntimeError(
                    "缺少 opensearch-py，请先安装 requirements.txt"
                ) from exc

            parsed = urlsplit(self.settings.opensearch_url)
            if not parsed.hostname:
                raise RuntimeError("OPENSEARCH_URL 格式不正确")
            use_ssl = parsed.scheme == "https"
            self._client = OpenSearch(
                hosts=[
                    {
                        "host": parsed.hostname,
                        "port": parsed.port or (443 if use_ssl else 80),
                    }
                ],
                http_auth=(
                    self.settings.opensearch_user,
                    self.settings.opensearch_password,
                ),
                use_ssl=use_ssl,
                verify_certs=self.settings.opensearch_verify_certs,
                ssl_show_warn=False,
                timeout=30,
            )
        return self._client

    def ping(self) -> bool:
        return bool(self.client.ping())

    def ensure_index(self) -> None:
        if self.client.indices.exists(index=self.settings.index_name):
            return
        body = {
            "settings": {
                "index": {"knn": True},
                "analysis": {
                    "analyzer": {
                        "ik_smart_analyzer": {
                            "type": "custom",
                            "tokenizer": "ik_smart",
                        }
                    }
                },
            },
            "mappings": {
                "properties": {
                    "chunk_id": {"type": "keyword"},
                    "document_id": {"type": "keyword"},
                    "source_file": {"type": "keyword"},
                    "source_type": {"type": "keyword"},
                    "page_number": {"type": "integer"},
                    "chunk_index": {"type": "integer"},
                    "content_hash": {"type": "keyword"},
                    "text": {
                        "type": "text",
                        "analyzer": "ik_smart_analyzer",
                        "search_analyzer": "ik_smart_analyzer",
                    },
                    "embedding": {
                        "type": "knn_vector",
                        "dimension": self.settings.embedding_dimension,
                        "method": {
                            "name": "hnsw",
                            "space_type": "cosinesimil",
                            "engine": "lucene",
                        },
                    },
                }
            },
        }
        self.client.indices.create(index=self.settings.index_name, body=body)

    def delete_index(self) -> bool:
        if not self.client.indices.exists(index=self.settings.index_name):
            return False
        self.client.indices.delete(index=self.settings.index_name)
        return True

    def delete_document(self, document_id: str) -> int:
        response = self.client.delete_by_query(
            index=self.settings.index_name,
            body={"query": {"term": {"document_id": document_id}}},
            refresh=True,
            conflicts="proceed",
        )
        return int(response.get("deleted", 0))

    def bulk_index(self, documents: list[dict[str, Any]]) -> int:
        try:
            from opensearchpy.helpers import bulk
        except ImportError as exc:
            raise RuntimeError("缺少 opensearch-py") from exc
        actions = [
            {
                "_op_type": "index",
                "_index": self.settings.index_name,
                "_id": document["chunk_id"],
                "_source": document,
            }
            for document in documents
        ]
        success, _ = bulk(self.client, actions, chunk_size=100, refresh=True)
        return int(success)

    def vector_search(self, query_vector: list[float], k: int) -> list[RetrievedChunk]:
        body = {
            "size": k,
            "query": {"knn": {"embedding": {"vector": query_vector, "k": k}}},
            "_source": {"excludes": ["embedding"]},
        }
        response = self.client.search(index=self.settings.index_name, body=body)
        return [self._from_hit(hit, "vector") for hit in response["hits"]["hits"]]

    def bm25_search(self, query: str, k: int) -> list[RetrievedChunk]:
        body = {
            "size": k,
            "query": {"match": {"text": {"query": query}}},
            "_source": {"excludes": ["embedding"]},
        }
        response = self.client.search(index=self.settings.index_name, body=body)
        return [self._from_hit(hit, "bm25") for hit in response["hits"]["hits"]]

    @staticmethod
    def _from_hit(hit: dict[str, Any], mode: str) -> RetrievedChunk:
        source = hit.get("_source", {})
        score = float(hit.get("_score") or 0.0)
        return RetrievedChunk(
            chunk_id=str(source.get("chunk_id") or hit.get("_id", "")),
            document_id=str(source.get("document_id", "")),
            text=str(source.get("text", "")),
            source_file=str(source.get("source_file", "未知来源")),
            chunk_index=int(source.get("chunk_index", 0)),
            page_number=source.get("page_number"),
            vector_score=score if mode == "vector" else None,
            bm25_score=score if mode == "bm25" else None,
            metadata={
                key: value
                for key, value in source.items()
                if key not in {"embedding", "text"}
            },
        )
