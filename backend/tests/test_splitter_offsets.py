from __future__ import annotations

from backend.engines.language import detect_language, language_to_id
from backend.engines.section_filter import apply_section_filter
from backend.engines.splitter import split_sentences


def _assert_offset_integrity(raw_text: str, sentences) -> None:
    assert len(sentences) > 0
    prev_end = 0
    for expected_idx, s in enumerate(sentences):
        assert s.index == expected_idx
        assert 0 <= s.start_idx < s.end_idx <= len(raw_text)
        assert s.start_idx >= prev_end
        assert raw_text[s.start_idx : s.end_idx] == s.text
        assert s.text == s.text.strip()
        prev_end = s.end_idx


def test_vietnamese_academic_abbreviations_and_decimals() -> None:
    raw_text = (
        "2.1. Tổng quan nghiên cứu\n\n"
        "PGS. TS. Nguyễn Văn A. và ThS. Trần Thị B. đã thực hiện khảo sát tại TP. Hồ Chí Minh "
        "với độ chính xác 96.5% (xem Bảng 2.1. để biết chi tiết). "
        "Kết quả thực nghiệm năm 2024 cho thấy tốc độ xử lý tăng 2.4 lần! "
        "Liệu mô hình có hoạt động ổn định trên máy cấu hình thấp không?\n\n\n"
        "   Hệ thống vẫn chạy mượt mà với RAM 4GB.   "
    )

    sentences = split_sentences(raw_text)
    _assert_offset_integrity(raw_text, sentences)

    texts = [s.text for s in sentences]
    assert texts == [
        "2.1. Tổng quan nghiên cứu",
        (
            "PGS. TS. Nguyễn Văn A. và ThS. Trần Thị B. đã thực hiện khảo sát tại TP. Hồ Chí Minh "
            "với độ chính xác 96.5% (xem Bảng 2.1. để biết chi tiết)."
        ),
        "Kết quả thực nghiệm năm 2024 cho thấy tốc độ xử lý tăng 2.4 lần!",
        "Liệu mô hình có hoạt động ổn định trên máy cấu hình thấp không?",
        "Hệ thống vẫn chạy mượt mà với RAM 4GB.",
    ]
    assert detect_language(raw_text) == "vi"
    assert language_to_id("vi") == 1.0


def test_english_academic_abbreviations_and_decimals() -> None:
    raw_text = (
        "1.2. Experimental Setup\n\n"
        "The lightweight pipeline (e.g. LightGBM, i.e. gradient boosted trees) achieved 0.942 F1 "
        "on the benchmark dataset (Smith et al., 2023; Fig. 1. illustrates the curve). "
        "However, the false positive rate remained below 0.05!\n\n"
        "Dr. J. K. Miller confirmed these findings in Vol. 12, No. 3 of the journal. "
        "Further tests confirmed reproducibility."
    )

    sentences = split_sentences(raw_text)
    _assert_offset_integrity(raw_text, sentences)

    texts = [s.text for s in sentences]
    assert texts == [
        "1.2. Experimental Setup",
        (
            "The lightweight pipeline (e.g. LightGBM, i.e. gradient boosted trees) achieved 0.942 F1 "
            "on the benchmark dataset (Smith et al., 2023; Fig. 1. illustrates the curve)."
        ),
        "However, the false positive rate remained below 0.05!",
        "Dr. J. K. Miller confirmed these findings in Vol. 12, No. 3 of the journal.",
        "Further tests confirmed reproducibility.",
    ]
    assert detect_language(raw_text) == "en"
    assert language_to_id("en") == 0.0


def test_mixed_language_detection() -> None:
    mixed_text = (
        "Mô hình phát hiện AI hỗ trợ cả tiếng Việt và tiếng Anh với độ chính xác cao. "
        "This bilingual system is designed to work offline and protect user privacy with local ONNX models."
    )
    assert detect_language(mixed_text) == "mixed"
    assert language_to_id("mixed") == 0.5


def test_section_filter_vietnamese_toc_and_references_preserves_offsets() -> None:
    raw_text = (
        "MỤC LỤC\n"
        "1. Giới thiệu ...................... 1\n"
        "2.1. Phương pháp nghiên cứu ........ 4\n"
        "3. Kết luận ........................ 9\n\n\n"
        "1. Giới thiệu\n"
        "Trí tuệ nhân tạo đang tạo ra nhiều thay đổi lớn trong giáo dục đại học. "
        "Nghiên cứu này đánh giá hiệu quả của mô hình ONNX cục bộ.\n\n"
        "TÀI LIỆU THAM KHẢO\n"
        "[1] Nguyễn Văn A. (2024). Học máy ứng dụng. NXB Khoa học và Kỹ thuật.\n"
        "[2] Smith, J. et al. (2023). Lightweight AI Detection. Journal of NLP, 12(3), 45-60."
    )

    raw_sentences = split_sentences(raw_text)
    filtered = apply_section_filter(
        raw_text,
        raw_sentences,
        exclude_toc=True,
        exclude_references=True,
    )

    # Offset integrity must hold 100%, including for skipped sentences
    _assert_offset_integrity(raw_text, filtered)

    toc_sents = [s for s in filtered if s.skipped_reason == "toc"]
    body_sents = [s for s in filtered if s.skipped_reason is None]
    ref_sents = [s for s in filtered if s.skipped_reason == "references"]

    assert len(toc_sents) == 4
    assert toc_sents[0].text == "MỤC LỤC"
    assert any("2.1. Phương pháp nghiên cứu" in s.text for s in toc_sents)

    assert [s.text for s in body_sents] == [
        "1. Giới thiệu",
        "Trí tuệ nhân tạo đang tạo ra nhiều thay đổi lớn trong giáo dục đại học.",
        "Nghiên cứu này đánh giá hiệu quả của mô hình ONNX cục bộ.",
    ]

    assert len(ref_sents) >= 3
    assert ref_sents[0].text == "TÀI LIỆU THAM KHẢO"


def test_section_filter_english_toc_and_bibliography_toggle() -> None:
    raw_text = (
        "Table of Contents\n"
        "1. Introduction ............ 1\n"
        "2. Methodology ............. 3\n\n"
        "1. Introduction\n"
        "This paper evaluates local statistical features for bilingual AI text detection.\n\n"
        "References\n"
        "[1] Vaswani et al. (2017). Attention Is All You Need.\n"
        "[2] Ke et al. (2017). LightGBM: A Highly Efficient Gradient Boosting Decision Tree."
    )

    raw_sentences = split_sentences(raw_text)

    filtered_both = apply_section_filter(
        raw_text,
        raw_sentences,
        exclude_toc=True,
        exclude_references=True,
    )
    _assert_offset_integrity(raw_text, filtered_both)
    assert sum(1 for s in filtered_both if s.skipped_reason == "toc") == 3
    assert sum(1 for s in filtered_both if s.skipped_reason == "references") >= 3
    assert [s.text for s in filtered_both if s.skipped_reason is None] == [
        "1. Introduction",
        "This paper evaluates local statistical features for bilingual AI text detection.",
    ]

    # When both toggles are False, nothing should be skipped
    filtered_none = apply_section_filter(
        raw_text,
        raw_sentences,
        exclude_toc=False,
        exclude_references=False,
    )
    _assert_offset_integrity(raw_text, filtered_none)
    assert all(s.skipped_reason is None for s in filtered_none)
