from __future__ import annotations

import io
import unicodedata
from pathlib import Path

import docx
import fitz  # PyMuPDF

SUPPORTED_EXTENSIONS = {".txt", ".docx", ".pdf"}


def _normalize_text(text: str) -> str:
    """Normalize Unicode to NFC and line endings to '\\n' without removing content."""
    normalized = unicodedata.normalize("NFC", text)
    return normalized.replace("\r\n", "\n").replace("\r", "\n")


def _extract_txt(data: bytes) -> str:
    for encoding in ("utf-8-sig", "utf-8", "utf-16", "cp1258", "latin-1"):
        try:
            return _normalize_text(data.decode(encoding))
        except UnicodeDecodeError:
            continue
    return _normalize_text(data.decode("utf-8", errors="replace"))


def _extract_docx(data: bytes) -> str:
    stream = io.BytesIO(data)
    document = docx.Document(stream)
    parts: list[str] = [para.text for para in document.paragraphs]
    return _normalize_text("\n".join(parts))


def _extract_pdf(data: bytes) -> str:
    stream = io.BytesIO(data)
    pages: list[str] = []
    with fitz.open(stream=stream.getvalue(), filetype="pdf") as pdf_doc:
        for page in pdf_doc:
            pages.append(page.get_text("text"))
    return _normalize_text("\n".join(pages))


def extract_text_from_bytes(data: bytes, filename: str) -> str:
    """Extract raw text from .txt, .docx, or .pdf strictly in RAM without disk writes.

    Preserves the full original document text (including Table of Contents and References)
    so downstream offset indices remain intact.
    """
    ext = Path(filename).suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise ValueError(
            f"Unsupported file format '{ext or '<none>'}'. "
            f"Supported formats: {', '.join(sorted(SUPPORTED_EXTENSIONS))}."
        )

    if not data:
        return ""

    if ext == ".txt":
        return _extract_txt(data)
    if ext == ".docx":
        return _extract_docx(data)
    return _extract_pdf(data)


def extract_text_from_stream(stream: io.BytesIO, filename: str) -> str:
    """Extract raw text from an in-memory BytesIO stream without modifying stream content."""
    pos = stream.tell()
    try:
        stream.seek(0)
        data = stream.read()
    finally:
        stream.seek(pos)
    return extract_text_from_bytes(data, filename)
