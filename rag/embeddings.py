from __future__ import annotations

from pathlib import Path
from typing import Any


class LocalBGEEmbeddings:
    """Lazy SentenceTransformer wrapper following the chapter-07 BGE recipe."""

    query_prefix = "为这个句子生成表示以用于检索相关文章："

    def __init__(self, model_name_or_path: str, device: str = "cpu") -> None:
        self.model_name_or_path = model_name_or_path
        self.device = device
        self._model: Any | None = None

    @property
    def model(self) -> Any:
        if self._model is None:
            try:
                from sentence_transformers import SentenceTransformer
            except ImportError as exc:
                raise RuntimeError(
                    "缺少 sentence-transformers，请先安装 requirements.txt"
                ) from exc

            model_path = Path(self.model_name_or_path)
            if model_path.is_absolute() and not model_path.exists():
                raise RuntimeError(f"Embedding 模型目录不存在：{model_path}")
            self._model = SentenceTransformer(
                self.model_name_or_path,
                device=self.device,
            )
        return self._model

    def embed_query(self, text: str) -> list[float]:
        text = text.strip()
        if not text:
            raise ValueError("查询文本不能为空")
        vector = self.model.encode(
            self.query_prefix + text,
            normalize_embeddings=True,
            batch_size=1,
            show_progress_bar=False,
            convert_to_numpy=True,
        )
        return vector.tolist()

    def embed_documents(
        self,
        texts: list[str],
        batch_size: int = 32,
        show_progress: bool = True,
    ) -> list[list[float]]:
        if not texts or any(not text.strip() for text in texts):
            raise ValueError("文档列表不能为空且不能包含空文本")
        vectors = self.model.encode(
            [text.strip() for text in texts],
            normalize_embeddings=True,
            batch_size=batch_size,
            show_progress_bar=show_progress,
            convert_to_numpy=True,
        )
        return vectors.tolist()
