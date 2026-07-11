from __future__ import annotations

from typing import Any

from rag.schemas import RetrievedChunk


class LocalBGEReranker:
    """Lazy CrossEncoder wrapper for bge-reranker-v2-m3."""

    def __init__(self, model_name_or_path: str, device: str = "cpu") -> None:
        self.model_name_or_path = model_name_or_path
        self.device = device
        self._model: Any | None = None

    @property
    def model(self) -> Any:
        if self._model is None:
            try:
                from sentence_transformers import CrossEncoder
            except ImportError as exc:
                raise RuntimeError(
                    "缺少 sentence-transformers，无法加载重排序模型"
                ) from exc
            self._model = CrossEncoder(
                self.model_name_or_path,
                device=self.device,
                max_length=512,
            )
        return self._model

    def rerank(
        self,
        query: str,
        candidates: list[RetrievedChunk],
        top_k: int,
    ) -> list[RetrievedChunk]:
        if not candidates:
            return []
        pairs = [(query, chunk.text) for chunk in candidates]
        scores = self.model.predict(pairs, show_progress_bar=False)
        for chunk, score in zip(candidates, scores):
            chunk.rerank_score = float(score)
        return sorted(
            candidates,
            key=lambda item: item.rerank_score or float("-inf"),
            reverse=True,
        )[:top_k]
