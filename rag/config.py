from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


def _as_bool(value: str | None, default: bool = False) -> bool:
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class RagSettings:
    """Configuration shared by the indexing and retrieval paths."""

    enabled: bool = False
    opensearch_url: str = "https://localhost:9200"
    opensearch_user: str = "admin"
    opensearch_password: str = "MyStrongPassword123!"
    opensearch_verify_certs: bool = False
    index_name: str = "after_sales_kb_v1"
    embedding_model: str = "models/bge-base-zh-v1.5"
    embedding_dimension: int = 768
    reranker_model: str = "models/bge-reranker-v2-m3"
    device: str = "cpu"
    chunk_size: int = 500
    chunk_overlap: int = 50
    vector_top_k: int = 20
    bm25_top_k: int = 20
    fusion_top_k: int = 12
    rerank_top_k: int = 4
    rrf_k: int = 60
    enable_reranker: bool = True

    @classmethod
    def from_env(cls) -> "RagSettings":
        return cls(
            enabled=_as_bool(os.getenv("RAG_ENABLED"), False),
            opensearch_url=os.getenv("OPENSEARCH_URL", cls.opensearch_url).strip(),
            opensearch_user=os.getenv("OPENSEARCH_USER", cls.opensearch_user).strip(),
            opensearch_password=os.getenv(
                "OPENSEARCH_PASSWORD", cls.opensearch_password
            ).strip(),
            opensearch_verify_certs=_as_bool(
                os.getenv("OPENSEARCH_VERIFY_CERTS"), False
            ),
            index_name=os.getenv("RAG_INDEX_NAME", cls.index_name).strip(),
            embedding_model=os.getenv(
                "RAG_EMBEDDING_MODEL", cls.embedding_model
            ).strip(),
            embedding_dimension=int(
                os.getenv("RAG_EMBEDDING_DIMENSION", str(cls.embedding_dimension))
            ),
            reranker_model=os.getenv(
                "RAG_RERANKER_MODEL", cls.reranker_model
            ).strip(),
            device=os.getenv("RAG_DEVICE", cls.device).strip(),
            chunk_size=int(os.getenv("RAG_CHUNK_SIZE", str(cls.chunk_size))),
            chunk_overlap=int(
                os.getenv("RAG_CHUNK_OVERLAP", str(cls.chunk_overlap))
            ),
            vector_top_k=int(
                os.getenv("RAG_VECTOR_TOP_K", str(cls.vector_top_k))
            ),
            bm25_top_k=int(os.getenv("RAG_BM25_TOP_K", str(cls.bm25_top_k))),
            fusion_top_k=int(
                os.getenv("RAG_FUSION_TOP_K", str(cls.fusion_top_k))
            ),
            rerank_top_k=int(
                os.getenv("RAG_RERANK_TOP_K", str(cls.rerank_top_k))
            ),
            rrf_k=int(os.getenv("RAG_RRF_K", str(cls.rrf_k))),
            enable_reranker=_as_bool(os.getenv("RAG_ENABLE_RERANKER"), True),
        )

    def validate(self) -> None:
        if self.chunk_size <= 0:
            raise ValueError("RAG_CHUNK_SIZE 必须大于 0")
        if self.chunk_overlap < 0 or self.chunk_overlap >= self.chunk_size:
            raise ValueError("RAG_CHUNK_OVERLAP 必须大于等于 0 且小于 chunk_size")
        if self.embedding_dimension <= 0:
            raise ValueError("RAG_EMBEDDING_DIMENSION 必须大于 0")
        if min(self.vector_top_k, self.bm25_top_k, self.fusion_top_k) <= 0:
            raise ValueError("检索 Top-K 参数必须大于 0")

    def resolve_model_path(self, value: str, project_root: Path) -> str:
        path = Path(value)
        if path.is_absolute():
            return str(path)
        candidate = project_root / path
        return str(candidate) if candidate.exists() else value
