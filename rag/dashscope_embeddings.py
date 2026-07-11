from __future__ import annotations

from typing import Any


class DashScopeEmbeddings:
    """OpenAI-compatible embeddings backed by Alibaba Cloud Model Studio."""

    def __init__(
        self,
        api_key: str,
        base_url: str,
        model: str = "text-embedding-v4",
        dimensions: int = 1024,
        batch_size: int = 10,
    ) -> None:
        if not api_key or api_key.startswith("${"):
            raise RuntimeError("请先设置 DASHSCOPE_API_KEY")
        if dimensions <= 0:
            raise ValueError("Embedding dimensions 必须大于 0")
        if batch_size < 1 or batch_size > 10:
            raise ValueError("text-embedding-v4 每批最多输入 10 条文本")
        self.api_key = api_key
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.dimensions = dimensions
        self.batch_size = batch_size
        self._client: Any | None = None

    @property
    def client(self) -> Any:
        if self._client is None:
            from openai import OpenAI

            self._client = OpenAI(
                api_key=self.api_key,
                base_url=self.base_url,
                timeout=60.0,
                max_retries=2,
            )
        return self._client

    def embed_query(self, text: str) -> list[float]:
        text = text.strip()
        if not text:
            raise ValueError("查询文本不能为空")
        return self._embed_batch([text])[0]

    def embed_documents(
        self,
        texts: list[str],
        batch_size: int | None = None,
        show_progress: bool = True,
    ) -> list[list[float]]:
        del show_progress
        if not texts or any(not text.strip() for text in texts):
            raise ValueError("文档列表不能为空且不能包含空文本")
        size = batch_size or self.batch_size
        size = min(size, self.batch_size, 10)
        vectors: list[list[float]] = []
        for start in range(0, len(texts), size):
            batch = [text.strip() for text in texts[start : start + size]]
            vectors.extend(self._embed_batch(batch))
        return vectors

    def _embed_batch(self, texts: list[str]) -> list[list[float]]:
        response = self.client.embeddings.create(
            model=self.model,
            input=texts,
            dimensions=self.dimensions,
            encoding_format="float",
        )
        ordered = sorted(response.data, key=lambda item: item.index)
        vectors = [list(item.embedding) for item in ordered]
        if len(vectors) != len(texts):
            raise RuntimeError("百炼 Embedding 返回数量与输入数量不一致")
        if any(len(vector) != self.dimensions for vector in vectors):
            raise RuntimeError("百炼 Embedding 返回的向量维度与配置不一致")
        return vectors
