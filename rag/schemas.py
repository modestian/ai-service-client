from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class RetrievedChunk:
    chunk_id: str
    document_id: str
    text: str
    source_file: str
    chunk_index: int = 0
    page_number: int | None = None
    vector_score: float | None = None
    bm25_score: float | None = None
    fusion_score: float = 0.0
    rerank_score: float | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def score(self) -> float:
        if self.rerank_score is not None:
            return self.rerank_score
        return self.fusion_score

    def to_source(self) -> dict[str, Any]:
        return {
            "chunk_id": self.chunk_id,
            "document_id": self.document_id,
            "source_location": self.source_file,
            "page_number": self.page_number,
            "content": self.text,
            "score": round(float(self.score), 6),
        }


@dataclass
class RetrievalResult:
    query: str
    chunks: list[RetrievedChunk]
    backend: str

    @property
    def context(self) -> str:
        if not self.chunks:
            return "暂无相关知识库片段。"

        blocks: list[str] = []
        for index, chunk in enumerate(self.chunks, start=1):
            location = chunk.source_file
            if chunk.page_number is not None:
                location += f"，第 {chunk.page_number} 页"
            blocks.append(f"[{index}] 来源：{location}\n{chunk.text}")
        return "\n\n".join(blocks)

    @property
    def sources(self) -> list[dict[str, Any]]:
        return [chunk.to_source() for chunk in self.chunks]
