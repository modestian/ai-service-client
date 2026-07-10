from __future__ import annotations

import json
import os
import re
import threading
import uuid
from collections.abc import Generator
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, field_validator

from app import (
    AuditLogger,
    CustomerServiceAgentRuntime,
    WorkOrderRateLimiter,
    build_llm,
    get_session_history,
)


PROJECT_ROOT = Path(__file__).resolve().parent
WEB_DIR = PROJECT_ROOT / "web"
SESSION_ID_RE = re.compile(r"^[A-Za-z0-9_-]{8,64}$")

app = FastAPI(
    title="AI 售后服务",
    description="支持多轮会话、工具调用和 SSE 流式输出的客服 API",
    version="3.0.0",
)

default_origins = "http://localhost:3000,http://localhost:5173,http://127.0.0.1:3000,http://127.0.0.1:5173"
allowed_origins = [item.strip() for item in os.getenv("CORS_ORIGINS", default_origins).split(",") if item.strip()]
app.add_middleware(
    CORSMiddleware,
    allow_origins=allowed_origins,
    allow_credentials=True,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["Content-Type", "Accept"],
)
app.mount("/static", StaticFiles(directory=WEB_DIR), name="static")


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=4000)
    session_id: str | None = None

    @field_validator("message")
    @classmethod
    def validate_message(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("消息不能为空")
        return value

    @field_validator("session_id")
    @classmethod
    def validate_session_id(cls, value: str | None) -> str | None:
        if value is not None and not SESSION_ID_RE.fullmatch(value):
            raise ValueError("session_id 格式不正确")
        return value


_runtime: CustomerServiceAgentRuntime | None = None
_runtime_lock = threading.Lock()
_session_locks: dict[str, threading.Lock] = {}
_session_locks_guard = threading.Lock()


def get_runtime() -> CustomerServiceAgentRuntime:
    global _runtime
    if _runtime is None:
        with _runtime_lock:
            if _runtime is None:
                _runtime = CustomerServiceAgentRuntime(
                    build_llm(),
                    AuditLogger(),
                    WorkOrderRateLimiter(max_calls=2, window_seconds=60),
                )
    return _runtime


def get_session_lock(session_id: str) -> threading.Lock:
    with _session_locks_guard:
        return _session_locks.setdefault(session_id, threading.Lock())


def encode_sse(event: str, data: dict[str, Any]) -> str:
    payload = json.dumps(data, ensure_ascii=False, separators=(",", ":"))
    return f"event: {event}\ndata: {payload}\n\n"


@app.get("/", include_in_schema=False)
def index() -> FileResponse:
    return FileResponse(WEB_DIR / "index.html")


@app.get("/api/health")
def health() -> dict[str, Any]:
    load_dotenv(override=False)
    api_key = os.getenv("DASHSCOPE_API_KEY", "").strip()
    configured = bool(api_key and not api_key.startswith("${"))
    return {"status": "ok", "model_configured": configured, "stream_protocol": "sse"}


@app.post("/api/chat/stream")
def chat_stream(payload: ChatRequest) -> StreamingResponse:
    session_id = payload.session_id or uuid.uuid4().hex
    session_lock = get_session_lock(session_id)

    def generate() -> Generator[str, None, None]:
        session_lock.acquire()
        completed = False
        final_text = ""
        try:
            yield encode_sse("session", {"session_id": session_id})
            yield encode_sse("status", {"message": "正在思考..."})
            runtime = get_runtime()
            history = get_session_history(session_id)
            previous_messages = list(history.messages)

            for item in runtime.stream_turn(payload.message, previous_messages, session_id):
                event = str(item.get("event", "message"))
                data = item.get("data", {})
                if event == "done":
                    completed = True
                    final_text = str(data.get("content", ""))
                yield encode_sse(event, data)

            if completed:
                history.add_user_message(payload.message)
                history.add_ai_message(final_text)
        except GeneratorExit:
            raise
        except Exception as exc:
            logger = _runtime.logger if _runtime is not None else AuditLogger()
            logger.write("API_ERROR", f"{type(exc).__name__}: {exc}")
            message = "服务暂时不可用，请稍后重试。"
            if isinstance(exc, RuntimeError):
                message = str(exc)
            yield encode_sse("error", {"message": message})
        finally:
            session_lock.release()

    return StreamingResponse(
        generate(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache, no-transform",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )
