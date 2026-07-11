from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any

from langchain_core.messages import AIMessageChunk

from rag.generation import PreparedAnswer, RagAnswerService
from rag.schemas import RetrievalResult, RetrievedChunk


@dataclass(frozen=True)
class StrictGroundingSettings:
    enabled: bool = True
    min_vector_score: float = 0.70
    min_bm25_score: float = 0.60
    refusal_message: str = "知识库中没有足够信息，无法可靠回答这个问题。"

    @classmethod
    def from_env(cls) -> "StrictGroundingSettings":
        enabled = os.getenv("RAG_STRICT_GROUNDING", "1").strip().lower()
        settings = cls(
            enabled=enabled in {"1", "true", "yes", "on"},
            min_vector_score=float(os.getenv("RAG_MIN_VECTOR_SCORE", "0.70")),
            min_bm25_score=float(os.getenv("RAG_MIN_BM25_SCORE", "0.60")),
            refusal_message=os.getenv(
                "RAG_REFUSAL_MESSAGE",
                cls.refusal_message,
            ).strip(),
        )
        settings.validate()
        return settings

    def validate(self) -> None:
        if not 0.0 <= self.min_vector_score <= 1.0:
            raise ValueError("RAG_MIN_VECTOR_SCORE 必须在 0 到 1 之间")
        if self.min_bm25_score < 0.0:
            raise ValueError("RAG_MIN_BM25_SCORE 不能小于 0")
        if not self.refusal_message:
            raise ValueError("RAG_REFUSAL_MESSAGE 不能为空")


class StrictGroundingRagService:
    """Apply a deterministic relevance gate after hybrid retrieval."""

    def __init__(self, base_service: Any, settings: StrictGroundingSettings) -> None:
        self.base_service = base_service
        self.settings = settings
        # Keep the attribute used by the existing health endpoint.
        self.retriever = base_service.retriever

    def retrieve(self, query: str) -> RetrievalResult:
        result = self.base_service.retrieve(query)
        if not self.settings.enabled:
            return result
        accepted = [chunk for chunk in result.chunks if self._accept(chunk)]
        return RetrievalResult(
            query=result.query,
            chunks=accepted,
            backend=f"{result.backend}-strict",
        )

    def _accept(self, chunk: RetrievedChunk) -> bool:
        vector_ok = (
            chunk.vector_score is not None
            and chunk.vector_score >= self.settings.min_vector_score
        )
        bm25_ok = (
            chunk.bm25_score is not None
            and chunk.bm25_score >= self.settings.min_bm25_score
        )
        return vector_ok or bm25_ok


class StrictRagAnswerService(RagAnswerService):
    """Return a fixed refusal without calling the answer LLM when no chunk passes."""

    def __init__(self, retriever: Any, llm: Any) -> None:
        super().__init__(retriever, llm)
        self.strict_settings = StrictGroundingSettings.from_env()

    def stream(self, prepared: PreparedAnswer) -> Any:
        if self.strict_settings.enabled and not prepared.retrieval.chunks:
            return iter(
                [AIMessageChunk(content=self.strict_settings.refusal_message)]
            )
        return super().stream(prepared)
