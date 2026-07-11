from __future__ import annotations

import os
from dataclasses import replace
from pathlib import Path

from rag.config import RagSettings
from rag.dashscope_embeddings import DashScopeEmbeddings
from rag.opensearch_store import OpenSearchStore
from rag.reranker import LocalBGEReranker
from rag.retrieval import HybridRetriever
from rag.schemas import RetrievalResult


def dashscope_rag_settings() -> RagSettings:
    """Build OpenSearch settings with the cloud embedding dimension."""
    base = RagSettings.from_env()
    settings = replace(
        base,
        embedding_model=os.getenv(
            "RAG_EMBEDDING_MODEL", "text-embedding-v4"
        ).strip(),
        embedding_dimension=int(os.getenv("RAG_EMBEDDING_DIMENSION", "1024")),
    )
    settings.validate()
    return settings


def build_dashscope_embeddings(settings: RagSettings) -> DashScopeEmbeddings:
    return DashScopeEmbeddings(
        api_key=os.getenv("DASHSCOPE_API_KEY", "").strip(),
        base_url=os.getenv(
            "DASHSCOPE_BASE_URL",
            "https://dashscope.aliyuncs.com/compatible-mode/v1",
        ).strip(),
        model=settings.embedding_model,
        dimensions=settings.embedding_dimension,
        batch_size=int(os.getenv("RAG_EMBEDDING_BATCH_SIZE", "10")),
    )


class DashScopeRagService:
    def __init__(self, retriever: HybridRetriever) -> None:
        self.retriever = retriever

    @classmethod
    def from_env(cls, project_root: Path) -> "DashScopeRagService":
        settings = dashscope_rag_settings()
        reranker = None
        if settings.enable_reranker:
            reranker = LocalBGEReranker(
                settings.resolve_model_path(settings.reranker_model, project_root),
                settings.device,
            )
        return cls(
            HybridRetriever(
                settings=settings,
                embeddings=build_dashscope_embeddings(settings),  # type: ignore[arg-type]
                store=OpenSearchStore(settings),
                reranker=reranker,
            )
        )

    def retrieve(self, query: str) -> RetrievalResult:
        return self.retriever.retrieve(query)
