from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class LoadedSection:
    text: str
    page_number: int | None = None


def load_document(path: Path) -> list[LoadedSection]:
    """Load the document formats used by the chapter-07 indexing pipeline."""
    path = path.resolve()
    if not path.is_file():
        raise FileNotFoundError(f"文档不存在：{path}")

    suffix = path.suffix.lower()
    if suffix in {".md", ".txt"}:
        return [LoadedSection(_clean_decoding(path.read_text(encoding="utf-8-sig")))]
    if suffix == ".pdf":
        return _load_pdf(path)
    if suffix == ".docx":
        return _load_docx(path)
    raise ValueError(f"暂不支持的文档格式：{suffix}")


def _load_pdf(path: Path) -> list[LoadedSection]:
    try:
        from pypdf import PdfReader
    except ImportError as exc:
        raise RuntimeError("解析 PDF 需要安装 pypdf") from exc

    reader = PdfReader(str(path))
    sections: list[LoadedSection] = []
    for page_number, page in enumerate(reader.pages, start=1):
        text = _clean_decoding(page.extract_text() or "")
        if text.strip():
            sections.append(LoadedSection(text=text, page_number=page_number))
    if not sections:
        raise RuntimeError(
            "PDF 未提取到文本；扫描版或复杂排版 PDF 请先使用 MinerU 转为 Markdown"
        )
    return sections


def _load_docx(path: Path) -> list[LoadedSection]:
    try:
        from docx import Document
    except ImportError as exc:
        raise RuntimeError("解析 DOCX 需要安装 python-docx") from exc
    document = Document(str(path))
    text = "\n\n".join(
        paragraph.text.strip()
        for paragraph in document.paragraphs
        if paragraph.text.strip()
    )
    if not text:
        raise RuntimeError("DOCX 未提取到正文")
    return [LoadedSection(text=text)]


def _clean_decoding(text: str) -> str:
    return text.replace("\x00", "").replace("\r\n", "\n").replace("\r", "\n")
