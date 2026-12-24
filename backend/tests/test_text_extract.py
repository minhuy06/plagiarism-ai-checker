from __future__ import annotations

import io
from pathlib import Path

import docx
import fitz
import pytest

from backend.core.auth import generate_session_token, verify_session_token
from backend.core.config import Settings
from backend.engines.section_filter import apply_section_filter
from backend.engines.splitter import split_sentences
from backend.engines.text_extract import extract_text_from_bytes, extract_text_from_stream


def test_extract_txt_in_memory_utf8_vietnamese() -> None:
    content = (
        "MỤC LỤC\r\n"
        "1. Mở đầu ........ 1\r\n\r\n"
        "1. Mở đầu\r\n"
        "Hệ thống kiểm tra đạo văn tiếng Việt hoạt động cục bộ.\r\n"
    )
    stream = io.BytesIO(content.encode("utf-8"))
    extracted = extract_text_from_stream(stream, "sample.txt")

    assert "MỤC LỤC" in extracted
    assert "Hệ thống kiểm tra đạo văn tiếng Việt hoạt động cục bộ." in extracted
    assert "\r" not in extracted


def test_extract_docx_in_memory_preserves_toc_and_references() -> None:
    doc = docx.Document()
    doc.add_paragraph("MỤC LỤC")
    doc.add_paragraph("1. Tổng quan ............ 1")
    doc.add_paragraph("1. Tổng quan")
    doc.add_paragraph("PGS. TS. Trần Văn C. công bố nghiên cứu về học máy.")
    doc.add_paragraph("TÀI LIỆU THAM KHẢO")
    doc.add_paragraph("[1] Trần Văn C. (2025). Học máy cơ bản.")

    buffer = io.BytesIO()
    doc.save(buffer)
    buffer.seek(0)

    extracted = extract_text_from_stream(buffer, "paper.docx")
    assert "MỤC LỤC" in extracted
    assert "TÀI LIỆU THAM KHẢO" in extracted
    assert "PGS. TS. Trần Văn C." in extracted

    # End-to-end check: offsets stay valid after section filtering
    sentences = apply_section_filter(extracted, split_sentences(extracted))
    for s in sentences:
        assert extracted[s.start_idx : s.end_idx] == s.text
    assert any(s.skipped_reason == "toc" for s in sentences)
    assert any(s.skipped_reason == "references" for s in sentences)
    assert any(s.skipped_reason is None and "Trần Văn C." in s.text for s in sentences)


def test_extract_pdf_in_memory_with_pymupdf() -> None:
    pdf_doc = fitz.open()
    page = pdf_doc.new_page()
    page.insert_text(
        (72, 72),
        "Table of Contents\n"
        "1. Overview ............ 1\n\n"
        "1. Overview\n"
        "Local ONNX inference runs fast on CPU without PyTorch.\n\n"
        "References\n"
        "[1] Example Citation (2024).",
        fontsize=11,
    )
    pdf_bytes = pdf_doc.tobytes()
    pdf_doc.close()

    extracted = extract_text_from_bytes(pdf_bytes, "report.pdf")
    assert "Table of Contents" in extracted
    assert "Local ONNX inference runs fast on CPU without PyTorch." in extracted
    assert "References" in extracted

    sentences = apply_section_filter(extracted, split_sentences(extracted))
    for s in sentences:
        assert extracted[s.start_idx : s.end_idx] == s.text
    assert any(s.skipped_reason == "toc" for s in sentences)
    assert any(s.skipped_reason == "references" for s in sentences)


def test_extract_unsupported_extension_raises() -> None:
    with pytest.raises(ValueError, match="Unsupported file format"):
        extract_text_from_bytes(b"binary", "archive.zip")


def test_config_storage_dir_and_auth_token(tmp_path: Path) -> None:
    custom_storage = tmp_path / "portable_storage"
    settings = Settings(STORAGE_DIR=str(custom_storage))

    assert settings.storage_dir == custom_storage.resolve()
    assert settings.db_dir.is_dir()
    assert settings.corpus_dir.is_dir()
    assert settings.models_dir.is_dir()
    assert settings.models_archive_dir.is_dir()
    assert settings.logs_dir.is_dir()
    assert settings.database_url is not None
    assert settings.database_url.startswith("sqlite:///")

    token = generate_session_token()
    assert len(token) >= 32
    assert verify_session_token(token, token) is True
    assert verify_session_token("wrong", token) is False
    assert verify_session_token(None, token) is False
