from __future__ import annotations

from pathlib import Path

from rag.dashscope_service import build_dashscope_embeddings, dashscope_rag_settings
from rag.ingestion import DocumentIngestionPipeline
from rag.opensearch_store import OpenSearchStore


def build_dashscope_ingestion_pipeline(
    project_root: Path,
) -> DocumentIngestionPipeline:
    del project_root
    settings = dashscope_rag_settings()
    return DocumentIngestionPipeline(
        settings=settings,
        embeddings=build_dashscope_embeddings(settings),  # type: ignore[arg-type]
        store=OpenSearchStore(settings),
    )
