from __future__ import annotations

from typing import Protocol

from rag.schemas import RetrievalResult


class OpenSearchRagService(Protocol):
    """Minimal retrieval contract consumed by the answer-generation layer."""

    def retrieve(self, query: str) -> RetrievalResult:
        ...
