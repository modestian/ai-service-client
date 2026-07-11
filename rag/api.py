from __future__ import annotations

import json
import threading
import uuid
from collections.abc import Generator
from pathlib import Path
from typing import Any, Literal

from dotenv import load_dotenv
from fastapi import FastAPI
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from rag.dashscope_service import DashScopeRagService, dashscope_rag_settings
from rag.generation import RagAnswerService, build_chat_model, message_chunk_to_text
from rag.schemas import RetrievalResult, RetrievedChunk
from rag.strict_grounding import (
    StrictGroundingRagService,
    StrictGroundingSettings,
    StrictRagAnswerService,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
load_dotenv(PROJECT_ROOT / ".env", override=False)

app = FastAPI(
    title="独立 RAG 服务",
    description="百炼 Embedding、OpenSearch 混合检索、严格拒答与流式生成",
    version="1.0.0",
)


class HistoryMessage(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(min_length=1, max_length=8000)


class SearchRequest(BaseModel):
    query: str = Field(min_length=1, max_length=4000)


class ChatRequest(SearchRequest):
    conversation_id: str | None = None
    history: list[HistoryMessage] = Field(default_factory=list, max_length=20)


class AnswerResponse(BaseModel):
    query: str
    search_query: str
    answer: str
    backend: str
    sources: list[dict[str, Any]]


_retrieval_service: StrictGroundingRagService | None = None
_answer_service: StrictRagAnswerService | None = None
_runtime_lock = threading.RLock()


def get_retrieval_service() -> StrictGroundingRagService:
    global _retrieval_service
    if _retrieval_service is None:
        with _runtime_lock:
            if _retrieval_service is None:
                _retrieval_service = StrictGroundingRagService(
                    DashScopeRagService.from_env(PROJECT_ROOT),
                    StrictGroundingSettings.from_env(),
                )
    return _retrieval_service


def get_answer_service() -> StrictRagAnswerService:
    global _answer_service
    if _answer_service is None:
        with _runtime_lock:
            if _answer_service is None:
                _answer_service = StrictRagAnswerService(
                    get_retrieval_service(),
                    build_chat_model(streaming=True),
                )
    return _answer_service


def _serialize_chunk(chunk: RetrievedChunk) -> dict[str, Any]:
    raw_scores = [
        score
        for score in (chunk.rerank_score, chunk.vector_score, chunk.bm25_score)
        if score is not None
    ]
    return {
        "chunk_id": chunk.chunk_id,
        "document_id": chunk.document_id,
        "source_location": chunk.source_file,
        "page_number": chunk.page_number,
        "content": chunk.text,
        "relevance_score": round(max(raw_scores), 6) if raw_scores else None,
        "scores": {
            "vector": (
                round(chunk.vector_score, 6)
                if chunk.vector_score is not None
                else None
            ),
            "bm25": (
                round(chunk.bm25_score, 6)
                if chunk.bm25_score is not None
                else None
            ),
            "fusion_rrf": round(chunk.fusion_score, 6),
            "rerank": (
                round(chunk.rerank_score, 6)
                if chunk.rerank_score is not None
                else None
            ),
        },
    }


def _serialize_sources(result: RetrievalResult) -> list[dict[str, Any]]:
    return [_serialize_chunk(chunk) for chunk in result.chunks]


def encode_sse(event: str, data: dict[str, Any]) -> str:
    payload = json.dumps(data, ensure_ascii=False, separators=(",", ":"))
    return f"event: {event}\ndata: {payload}\n\n"


@app.get("/api/rag/health")
def health() -> dict[str, Any]:
    settings = dashscope_rag_settings()
    try:
        service = get_retrieval_service()
        connected = service.retriever.store.ping()
        index_exists = bool(
            connected
            and service.retriever.store.client.indices.exists(
                index=settings.index_name
            )
        )
    except Exception as exc:
        return {
            "status": "degraded",
            "opensearch_connected": False,
            "index": settings.index_name,
            "error": f"{type(exc).__name__}: {exc}",
        }
    return {
        "status": "ok" if connected and index_exists else "degraded",
        "opensearch_connected": connected,
        "index_exists": index_exists,
        "index": settings.index_name,
        "strict_grounding": StrictGroundingSettings.from_env().enabled,
    }


@app.post("/api/rag/search")
def search(payload: SearchRequest) -> dict[str, Any]:
    result = get_retrieval_service().retrieve(payload.query)
    return {
        "query": result.query,
        "backend": result.backend,
        "context": result.context,
        "sources": _serialize_sources(result),
    }


@app.post("/api/rag/answer", response_model=AnswerResponse)
def answer(payload: ChatRequest) -> AnswerResponse:
    service = get_answer_service()
    prepared = service.prepare(
        payload.query,
        [message.model_dump() for message in payload.history],
    )
    if not prepared.retrieval.chunks:
        answer_text = StrictGroundingSettings.from_env().refusal_message
    else:
        answer_text = message_chunk_to_text(
            service.llm.invoke(prepared.messages)
        ).strip()
    return AnswerResponse(
        query=prepared.original_query,
        search_query=prepared.search_query,
        answer=answer_text,
        backend=prepared.retrieval.backend,
        sources=_serialize_sources(prepared.retrieval),
    )


@app.post("/api/rag/chat/stream")
def chat_stream(payload: ChatRequest) -> StreamingResponse:
    conversation_id = payload.conversation_id or uuid.uuid4().hex

    def generate() -> Generator[str, None, None]:
        try:
            yield encode_sse("session", {"conversation_id": conversation_id})
            yield encode_sse("status", {"message": "正在检索知识库..."})
            service = get_answer_service()
            prepared = service.prepare(
                payload.query,
                [message.model_dump() for message in payload.history],
            )
            sources = _serialize_sources(prepared.retrieval)
            yield encode_sse(
                "sources",
                {"search_query": prepared.search_query, "items": sources},
            )
            chunks: list[str] = []
            for chunk in service.stream(prepared):
                text = message_chunk_to_text(chunk)
                if text:
                    chunks.append(text)
                    yield encode_sse("delta", {"content": text})
            yield encode_sse(
                "done",
                {"content": "".join(chunks).strip(), "sources": sources},
            )
        except Exception as exc:
            yield encode_sse(
                "error",
                {"message": f"{type(exc).__name__}: {exc}"},
            )

    return StreamingResponse(
        generate(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )
