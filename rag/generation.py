from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any

from dotenv import load_dotenv
from langchain_core.messages import BaseMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI

from rag.schemas import RetrievalResult
from rag.service import OpenSearchRagService


@dataclass(frozen=True)
class PreparedAnswer:
    original_query: str
    search_query: str
    retrieval: RetrievalResult
    messages: list[BaseMessage]


def build_chat_model(streaming: bool = True) -> ChatOpenAI:
    load_dotenv(override=False)
    api_key = os.getenv("DASHSCOPE_API_KEY", "").strip()
    if not api_key or api_key.startswith("${"):
        raise RuntimeError("请先设置 DASHSCOPE_API_KEY")
    return ChatOpenAI(
        api_key=api_key,
        base_url=os.getenv(
            "DASHSCOPE_BASE_URL",
            "https://dashscope.aliyuncs.com/compatible-mode/v1",
        ).strip(),
        model=os.getenv("DASHSCOPE_MODEL", "qwen-plus").strip(),
        temperature=float(os.getenv("DASHSCOPE_TEMPERATURE", "0.2")),
        streaming=streaming,
        timeout=float(os.getenv("DASHSCOPE_TIMEOUT", "60")),
        max_retries=int(os.getenv("DASHSCOPE_MAX_RETRIES", "1")),
    )


class RagAnswerService:
    """Query rewriting, retrieval and grounded answer generation."""

    def __init__(self, retriever: OpenSearchRagService, llm: ChatOpenAI) -> None:
        self.retriever = retriever
        self.llm = llm
        self.answer_prompt = ChatPromptTemplate.from_messages(
            [
                (
                    "system",
                    "你是可靠的知识库问答助手。只能依据提供的知识片段回答。"
                    "每个事实都要用 [1]、[2] 形式标注来源编号。"
                    "如果片段不足以回答，明确说‘知识库中没有足够信息’，不得编造。"
                    "回答使用简洁、自然的中文和 Markdown。",
                ),
                (
                    "human",
                    "知识片段：\n{context}\n\n"
                    "最近对话：\n{history}\n\n"
                    "用户问题：{query}",
                ),
            ]
        )
        self.rewrite_prompt = ChatPromptTemplate.from_messages(
            [
                (
                    "system",
                    "结合最近对话，把当前追问改写为可独立检索的问题。"
                    "保持原意，只输出改写后的问题，不要回答。",
                ),
                ("human", "最近对话：\n{history}\n\n当前问题：{query}"),
            ]
        )

    def prepare(self, query: str, history: list[dict[str, str]]) -> PreparedAnswer:
        query = query.strip()
        if not query:
            raise ValueError("问题不能为空")
        history_text = self._format_history(history)
        search_query = query
        if history:
            rewrite_chain = self.rewrite_prompt | self.llm | StrOutputParser()
            rewritten = rewrite_chain.invoke(
                {"history": history_text, "query": query}
            ).strip()
            if rewritten:
                search_query = rewritten

        retrieval = self.retriever.retrieve(search_query)
        messages = self.answer_prompt.invoke(
            {
                "context": retrieval.context,
                "history": history_text or "无",
                "query": query,
            }
        ).to_messages()
        return PreparedAnswer(
            original_query=query,
            search_query=search_query,
            retrieval=retrieval,
            messages=messages,
        )

    def stream(self, prepared: PreparedAnswer) -> Any:
        return self.llm.stream(prepared.messages)

    @staticmethod
    def _format_history(history: list[dict[str, str]]) -> str:
        lines: list[str] = []
        for item in history[-10:]:
            role = "用户" if item.get("role") == "user" else "助手"
            content = str(item.get("content", "")).strip()
            if content:
                lines.append(f"{role}：{content}")
        return "\n".join(lines)


def message_chunk_to_text(chunk: Any) -> str:
    content = getattr(chunk, "content", chunk)
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(
            item if isinstance(item, str) else str(item.get("text", ""))
            for item in content
            if isinstance(item, (str, dict))
        )
    return str(content) if content is not None else ""
