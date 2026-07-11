from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from langchain_text_splitters import RecursiveCharacterTextSplitter

from rag.config import RagSettings
from rag.embeddings import LocalBGEEmbeddings
from rag.loaders import load_document
from rag.opensearch_store import OpenSearchStore


CHINESE_SEPARATORS = ["\n\n", "\n", "。", "！", "？", "；", "，", " ", ""]


@dataclass(frozen=True)
class IngestionReport:
    document_id: str
    source_file: str
    chunks: int
    deleted_old_chunks: int
    indexed_chunks: int


def clean_text(text: str) -> str:
    text = text.replace("\x00", "")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def stable_document_id(path: Path) -> str:
    digest = hashlib.sha256(str(path.resolve()).encode("utf-8")).hexdigest()[:16]
    return f"doc_{digest}"


class DocumentIngestionPipeline:
    def __init__(
        self,
        settings: RagSettings,
        embeddings: LocalBGEEmbeddings,
        store: OpenSearchStore,
    ) -> None:
        settings.validate()
        self.settings = settings
        self.embeddings = embeddings
        self.store = store
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=settings.chunk_size,
            chunk_overlap=settings.chunk_overlap,
            separators=CHINESE_SEPARATORS,
            length_function=len,
        )

    @classmethod
    def from_settings(
        cls,
        settings: RagSettings,
        project_root: Path,
    ) -> "DocumentIngestionPipeline":
        return cls(
            settings=settings,
            embeddings=LocalBGEEmbeddings(
                settings.resolve_model_path(settings.embedding_model, project_root),
                settings.device,
            ),
            store=OpenSearchStore(settings),
        )

    def prepare_document(
        self,
        path: Path,
        document_id: str | None = None,
    ) -> tuple[str, list[dict[str, Any]]]:
        path = path.resolve()
        document_id = document_id or stable_document_id(path)
        sections = load_document(path)
        prepared: list[dict[str, Any]] = []
        chunk_index = 0

        for section in sections:
            text = clean_text(section.text)
            if not text:
                continue
            for chunk in self.splitter.split_text(text):
                chunk = chunk.strip()
                if not chunk:
                    continue
                prepared.append(
                    {
                        "chunk_id": f"{document_id}_chunk_{chunk_index:04d}",
                        "document_id": document_id,
                        "source_file": path.name,
                        "source_type": path.suffix.lower().lstrip("."),
                        "page_number": section.page_number,
                        "chunk_index": chunk_index,
                        "content_hash": hashlib.sha256(
                            chunk.encode("utf-8")
                        ).hexdigest(),
                        "text": chunk,
                    }
                )
                chunk_index += 1

        if not prepared:
            raise RuntimeError(f"文档清洗和分块后没有有效内容：{path}")
        return document_id, prepared

    def ingest(self, path: Path, document_id: str | None = None) -> IngestionReport:
        path = path.resolve()
        document_id, documents = self.prepare_document(path, document_id)
        vectors = self.embeddings.embed_documents(
            [document["text"] for document in documents]
        )
        if len(vectors) != len(documents):
            raise RuntimeError("Embedding 返回数量与 Chunk 数量不一致")
        for document, vector in zip(documents, vectors):
            if len(vector) != self.settings.embedding_dimension:
                raise RuntimeError(
                    "Embedding 维度不匹配："
                    f"模型输出 {len(vector)}，配置为 {self.settings.embedding_dimension}"
                )
            document["embedding"] = vector

        # Finish parsing and embedding before replacing the searchable version.
        self.store.ensure_index()
        deleted = self.store.delete_document(document_id)
        indexed = self.store.bulk_index(documents)
        return IngestionReport(
            document_id=document_id,
            source_file=path.name,
            chunks=len(documents),
            deleted_old_chunks=deleted,
            indexed_chunks=indexed,
        )
