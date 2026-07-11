from __future__ import annotations

from collections.abc import Sequence

from rag.config import RagSettings
from rag.embeddings import LocalBGEEmbeddings
from rag.opensearch_store import OpenSearchStore
from rag.reranker import LocalBGEReranker
from rag.schemas import RetrievalResult, RetrievedChunk


def reciprocal_rank_fusion(
    result_lists: Sequence[Sequence[RetrievedChunk]],
    rrf_k: int = 60,
    limit: int | None = None,
) -> list[RetrievedChunk]:
    """Fuse result ranks without assuming comparable raw score ranges."""
    by_id: dict[str, RetrievedChunk] = {}
    for results in result_lists:
        for rank, item in enumerate(results, start=1):
            existing = by_id.get(item.chunk_id)
            if existing is None:
                existing = item
                by_id[item.chunk_id] = existing
            else:
                if item.vector_score is not None:
                    existing.vector_score = item.vector_score
                if item.bm25_score is not None:
                    existing.bm25_score = item.bm25_score
            existing.fusion_score += 1.0 / (rrf_k + rank)

    ranked = sorted(by_id.values(), key=lambda item: item.fusion_score, reverse=True)
    return ranked[:limit] if limit is not None else ranked


class HybridRetriever:
    def __init__(
        self,
        settings: RagSettings,
        embeddings: LocalBGEEmbeddings,
        store: OpenSearchStore,
        reranker: LocalBGEReranker | None = None,
    ) -> None:
        self.settings = settings
        self.embeddings = embeddings
        self.store = store
        self.reranker = reranker

    def retrieve(self, query: str) -> RetrievalResult:
        query = query.strip()
        if not query:
            return RetrievalResult(query=query, chunks=[], backend="opensearch")

        vector = self.embeddings.embed_query(query)
        if len(vector) != self.settings.embedding_dimension:
            raise RuntimeError(
                "Embedding 维度不匹配："
                f"模型输出 {len(vector)}，配置为 {self.settings.embedding_dimension}"
            )

        vector_hits = self.store.vector_search(vector, self.settings.vector_top_k)
        bm25_hits = self.store.bm25_search(query, self.settings.bm25_top_k)
        candidates = reciprocal_rank_fusion(
            [vector_hits, bm25_hits],
            rrf_k=self.settings.rrf_k,
            limit=self.settings.fusion_top_k,
        )
        if self.reranker is not None:
            candidates = self.reranker.rerank(
                query,
                candidates,
                self.settings.rerank_top_k,
            )
        else:
            candidates = candidates[: self.settings.rerank_top_k]
        return RetrievalResult(query=query, chunks=candidates, backend="opensearch")
