from __future__ import annotations

import re
import unicodedata

from backend.engines.splitter import SentenceSpan

# Heading patterns for Table of Contents (VI & EN)
_TOC_HEADING_RE = re.compile(
    r"^(?:(?:\d+(?:\.\d+)*|[IVXLCDM]+)[.\s:-]*)?"
    r"(?:mục\s+lục|table\s+of\s+contents|contents|"
    r"danh\s+mục\s+(?:các\s+)?(?:bảng(?:\s+biểu)?|hình(?:\s+vẽ)?|từ\s+viết\s+tắt)|"
    r"list\s+of\s+(?:tables|figures|abbreviations))\s*:?$",
    re.IGNORECASE,
)

# Heading patterns for References / Bibliography (VI & EN)
_REF_HEADING_RE = re.compile(
    r"^(?:(?:\d+(?:\.\d+)*|[IVXLCDM]+)[.\s:-]*)?"
    r"(?:(?:danh\s+mục\s+|nguồn\s+)?tài\s+liệu\s+tham\s+khảo|"
    r"references|reference\s+list|bibliography|works\s+cited)\s*:?$",
    re.IGNORECASE,
)

# Heading pattern that ends a References section (e.g. Appendix / Phụ lục)
_POST_REF_HEADING_RE = re.compile(
    r"^(?:(?:\d+(?:\.\d+)*|[IVXLCDM]+)[.\s:-]*)?(?:phụ\s+lục|appendix|appendices)\b",
    re.IGNORECASE,
)

# Explicit TOC entry line with dot leaders and trailing page number:
# e.g. "1.1. Tổng quan nghiên cứu ............ 12" or "Chapter 1: Intro ... iv"
_TOC_DOT_LEADER_RE = re.compile(r"\.{3,}\s*(?:\d+|[ivxlcdm]+)\s*$", re.IGNORECASE)

# TOC entry line with tab/multi-space + trailing page number:
# e.g. "1.1. Cơ sở lý thuyết     12" or "Chương 1: Giới thiệu\t3"
_TOC_PAGE_NUM_ENTRY_RE = re.compile(
    r"^(?:(?:chương|phần|mục|chapter|section|part)\s+\S+|"
    r"(?:\d+(?:\.\d+)*|[IVXLCDM]+)[.\s:-]+\S+)"
    r".*?(?:\t|\s{2,})(?:\d{1,4}|[ivxlcdm]{1,6})\s*$",
    re.IGNORECASE,
)

# Line ending with a bare page number right after a short heading inside an active TOC block
_TOC_SIMPLE_ENTRY_RE = re.compile(r"^.{2,140}?\s+(?:\d{1,4}|[ivxlcdm]{1,6})\s*$", re.IGNORECASE)

# Body section start that exits an active TOC block when it has NO page number / dot leader
_BODY_SECTION_START_RE = re.compile(
    r"^(?:chương\s+\d+|phần\s+\d+|chapter\s+\d+|part\s+\d+|"
    r"\d+(?:\.\d+)*\.\s+\S+|"
    r"tóm\s+tắt|abstract|lời\s+mở\s+đầu|mở\s+đầu|giới\s+thiệu|introduction)\b",
    re.IGNORECASE,
)


def _normalize_line(line: str) -> str:
    return unicodedata.normalize("NFC", line).strip()


def _is_toc_entry_line(line: str, in_toc_block: bool) -> bool:
    if _TOC_DOT_LEADER_RE.search(line):
        return True
    if _TOC_PAGE_NUM_ENTRY_RE.match(line):
        return True
    if in_toc_block and _TOC_SIMPLE_ENTRY_RE.match(line) and not line.endswith((".", "!", "?")):
        return True
    return False


def _is_body_prose_line(line: str) -> bool:
    """Heuristic for a normal body paragraph line that should terminate a TOC block."""
    words = line.split()
    if len(words) >= 14 and line.endswith((".", "!", "?", "”", '"')):
        return True
    return False


def detect_skipped_regions(
    raw_text: str,
    *,
    exclude_toc: bool = True,
    exclude_references: bool = True,
) -> list[tuple[int, int, str]]:
    """Identify character ranges (start, end, reason) for TOC and References regions.

    Never modifies raw_text; all returned coordinates index directly into raw_text.
    """
    if not raw_text or (not exclude_toc and not exclude_references):
        return []

    regions: list[tuple[int, int, str]] = []
    in_toc = False
    in_references = False

    text_len = len(raw_text)
    line_start = 0

    while line_start < text_len:
        newline_idx = raw_text.find("\n", line_start)
        if newline_idx == -1:
            line_end = text_len
            next_line_start = text_len
        else:
            line_end = newline_idx
            next_line_start = newline_idx + 1

        line_clean = _normalize_line(raw_text[line_start:line_end])

        if not line_clean:
            line_start = next_line_start
            continue

        # Check References heading first (highest priority, also terminates TOC if active)
        if _REF_HEADING_RE.match(line_clean):
            in_toc = False
            in_references = True
            if exclude_references:
                regions.append((line_start, line_end, "references"))
            line_start = next_line_start
            continue

        # Check if an Appendix heading ends the References section
        if in_references and _POST_REF_HEADING_RE.match(line_clean):
            in_references = False

        if in_references:
            if exclude_references:
                regions.append((line_start, line_end, "references"))
            line_start = next_line_start
            continue

        # Check TOC heading
        if _TOC_HEADING_RE.match(line_clean):
            in_toc = True
            if exclude_toc:
                regions.append((line_start, line_end, "toc"))
            line_start = next_line_start
            continue

        # Standalone TOC entry line (even without explicit heading) or continuation inside TOC
        if _is_toc_entry_line(line_clean, in_toc_block=in_toc):
            in_toc = True
            if exclude_toc:
                regions.append((line_start, line_end, "toc"))
            line_start = next_line_start
            continue

        if in_toc:
            # Exit TOC block on body prose or a real body section heading without page numbers
            if _is_body_prose_line(line_clean) or _BODY_SECTION_START_RE.match(line_clean):
                in_toc = False
            else:
                # Short non-prose subtitle inside TOC (e.g. wrapped TOC line)
                if exclude_toc and len(line_clean.split()) <= 10 and not line_clean.endswith((".", "!", "?")):
                    regions.append((line_start, line_end, "toc"))
                else:
                    in_toc = False

        line_start = next_line_start

    return regions


def apply_section_filter(
    raw_text: str,
    sentences: list[SentenceSpan],
    *,
    exclude_toc: bool = True,
    exclude_references: bool = True,
) -> list[SentenceSpan]:
    """Tag SentenceSpan items falling inside TOC or References regions with skipped_reason.

    Preserves exact (start_idx, end_idx) offsets and text for every sentence.
    """
    if not sentences:
        return []

    regions = detect_skipped_regions(
        raw_text,
        exclude_toc=exclude_toc,
        exclude_references=exclude_references,
    )
    if not regions:
        return [
            SentenceSpan(
                index=s.index,
                text=s.text,
                start_idx=s.start_idx,
                end_idx=s.end_idx,
                skipped_reason=None,
            )
            for s in sentences
        ]

    annotated: list[SentenceSpan] = []
    region_idx = 0
    num_regions = len(regions)

    for s in sentences:
        while region_idx < num_regions and regions[region_idx][1] <= s.start_idx:
            region_idx += 1

        reason = None
        if region_idx < num_regions:
            reg_start, reg_end, reg_reason = regions[region_idx]
            if s.start_idx >= reg_start and s.end_idx <= reg_end:
                reason = reg_reason

        annotated.append(
            SentenceSpan(
                index=s.index,
                text=s.text,
                start_idx=s.start_idx,
                end_idx=s.end_idx,
                skipped_reason=reason,
            )
        )

    return annotated
