from __future__ import annotations

import unittest

from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage

import rag.api as api_module
from rag.generation import PreparedAnswer
from rag.schemas import RetrievalResult, RetrievedChunk


class FakeLlm:
    def invoke(self, _: object) -> AIMessage:
        return AIMessage(content="刘备为兄，关羽次之，张飞为弟。[1]")


class FakeAnswerService:
    llm = FakeLlm()

    def prepare(self, query: str, history: list[dict[str, str]]) -> PreparedAnswer:
        del history
        chunk = RetrievedChunk(
            chunk_id="chunk-1",
            document_id="doc-1",
            text="刘备为兄，关羽次之，张飞为弟。",
            source_file="桃园三结义.md",
            vector_score=0.9,
            bm25_score=0.8,
            fusion_score=0.03,
        )
        return PreparedAnswer(
            original_query=query,
            search_query=query,
            retrieval=RetrievalResult(query, [chunk], "fake-strict"),
            messages=[],
        )


class RagApiTests(unittest.TestCase):
    def test_non_stream_answer_returns_answer_and_explicit_scores(self) -> None:
        previous = api_module._answer_service
        api_module._answer_service = FakeAnswerService()  # type: ignore[assignment]
        try:
            response = TestClient(api_module.app).post(
                "/api/rag/answer",
                json={"query": "结拜顺序是什么？", "history": []},
            )
        finally:
            api_module._answer_service = previous

        self.assertEqual(response.status_code, 200)
        body = response.json()
        self.assertIn("刘备为兄", body["answer"])
        self.assertEqual(body["sources"][0]["scores"]["vector"], 0.9)
        self.assertEqual(body["sources"][0]["scores"]["fusion_rrf"], 0.03)


if __name__ == "__main__":
    unittest.main()
