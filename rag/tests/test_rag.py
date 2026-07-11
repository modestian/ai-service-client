from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from rag.config import RagSettings
from rag.dashscope_embeddings import DashScopeEmbeddings
from rag.generation import PreparedAnswer
from rag.ingestion import DocumentIngestionPipeline, clean_text, stable_document_id
from rag.retrieval import reciprocal_rank_fusion
from rag.schemas import RetrievalResult, RetrievedChunk
from rag.strict_grounding import (
    StrictGroundingRagService,
    StrictGroundingSettings,
    StrictRagAnswerService,
)


class FakeEmbedding:
    def __init__(self, index: int, embedding: list[float]) -> None:
        self.index = index
        self.embedding = embedding


class FakeEmbeddingResponse:
    def __init__(self, data: list[FakeEmbedding]) -> None:
        self.data = data


class FakeEmbeddingEndpoint:
    def create(self, **kwargs: object) -> FakeEmbeddingResponse:
        texts = kwargs["input"]
        dimensions = int(kwargs["dimensions"])
        assert isinstance(texts, list)
        return FakeEmbeddingResponse(
            [
                FakeEmbedding(index, [float(index)] * dimensions)
                for index in range(len(texts))
            ]
        )


class FakeOpenAiClient:
    embeddings = FakeEmbeddingEndpoint()


class FakeDocumentEmbeddings:
    def embed_documents(self, texts: list[str], **_: object) -> list[list[float]]:
        return [[1.0, 0.0] for _ in texts]


class FakeStore:
    pass


class FakeRetrievalService:
    retriever = object()

    def __init__(self, chunks: list[RetrievedChunk]) -> None:
        self.chunks = chunks

    def retrieve(self, query: str) -> RetrievalResult:
        return RetrievalResult(query, self.chunks, "fake")


class FailingLlm:
    def stream(self, _: object) -> object:
        raise AssertionError("拒答时不应调用 LLM")


class StandaloneRagTests(unittest.TestCase):
    def test_dashscope_embeddings_preserve_batch_order(self) -> None:
        embeddings = DashScopeEmbeddings("sk-test", "https://example.test", dimensions=4)
        embeddings._client = FakeOpenAiClient()
        vectors = embeddings.embed_documents([f"text-{index}" for index in range(12)])
        self.assertEqual(len(vectors), 12)
        self.assertTrue(all(len(vector) == 4 for vector in vectors))

    def test_rrf_merges_duplicate_chunks(self) -> None:
        vector = [
            RetrievedChunk("a", "doc", "A", "a.md", vector_score=0.9),
            RetrievedChunk("b", "doc", "B", "a.md", vector_score=0.8),
        ]
        bm25 = [
            RetrievedChunk("b", "doc", "B", "a.md", bm25_score=8.0),
            RetrievedChunk("c", "doc", "C", "a.md", bm25_score=7.0),
        ]
        fused = reciprocal_rank_fusion([vector, bm25], rrf_k=60)
        self.assertEqual([item.chunk_id for item in fused], ["b", "a", "c"])

    def test_markdown_preparation_is_stable(self) -> None:
        pipeline = DocumentIngestionPipeline(
            RagSettings(chunk_size=20, chunk_overlap=5, embedding_dimension=2),
            FakeDocumentEmbeddings(),  # type: ignore[arg-type]
            FakeStore(),  # type: ignore[arg-type]
        )
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "知识.md"
            path.write_text("退款审核通过后，通常需要一到三个工作日到账。", encoding="utf-8")
            document_id, chunks = pipeline.prepare_document(path)
        self.assertEqual(document_id, stable_document_id(path))
        self.assertGreaterEqual(len(chunks), 1)
        self.assertEqual(chunks[0]["source_file"], "知识.md")
        self.assertEqual(clean_text("A  B\n\n\nC\x00"), "A B\n\nC")

    def test_strict_gate_filters_irrelevant_chunk(self) -> None:
        accepted = RetrievedChunk(
            "accepted", "doc", "相关", "source.md", vector_score=0.80
        )
        rejected = RetrievedChunk(
            "rejected", "doc", "无关", "source.md", vector_score=0.55
        )
        service = StrictGroundingRagService(
            FakeRetrievalService([accepted, rejected]),
            StrictGroundingSettings(),
        )
        result = service.retrieve("问题")
        self.assertEqual([chunk.chunk_id for chunk in result.chunks], ["accepted"])

    def test_strict_refusal_does_not_call_llm(self) -> None:
        service = StrictRagAnswerService(
            FakeRetrievalService([]),  # type: ignore[arg-type]
            FailingLlm(),  # type: ignore[arg-type]
        )
        prepared = PreparedAnswer(
            original_query="无关问题",
            search_query="无关问题",
            retrieval=RetrievalResult("无关问题", [], "fake-strict"),
            messages=[],
        )
        chunks = list(service.stream(prepared))
        self.assertIn("知识库中没有足够信息", chunks[0].content)


if __name__ == "__main__":
    unittest.main()
