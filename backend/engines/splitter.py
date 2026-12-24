from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Literal

SkippedReason = Literal["toc", "references"] | None


@dataclass(slots=True)
class SentenceSpan:
    """A sentence with exact character offsets into the unmodified raw_text."""

    index: int
    text: str
    start_idx: int
    end_idx: int
    skipped_reason: SkippedReason = None


# Common Vietnamese & English academic/general abbreviations (without trailing dot)
_ABBREVIATIONS = frozenset(
    {
        # Vietnamese academic, administrative, and editorial abbreviations
        "ts",
        "ths",
        "pgs",
        "gs",
        "ks",
        "cn",
        "bs",
        "tp",
        "tx",
        "tt",
        "đh",
        "hv",
        "nxb",
        "tr",
        "vd",
        "vv",
        "v.v",
        "stt",
        "sđd",
        "tlđd",
        "ubnd",
        "xhcn",
        "chxhcn",
        "bộ",
        "số",
        # English academic and general abbreviations
        "e.g",
        "i.e",
        "etc",
        "vs",
        "al",
        "fig",
        "figs",
        "tab",
        "table",
        "eq",
        "eqs",
        "sec",
        "ch",
        "chap",
        "vol",
        "no",
        "nos",
        "pp",
        "p",
        "ed",
        "eds",
        "rev",
        "est",
        "approx",
        "dept",
        "univ",
        "inc",
        "ltd",
        "co",
        "corp",
        "dr",
        "mr",
        "mrs",
        "ms",
        "prof",
        "assoc",
        "asst",
        "sr",
        "jr",
        "st",
        "jan",
        "feb",
        "mar",
        "apr",
        "jun",
        "jul",
        "aug",
        "sep",
        "sept",
        "oct",
        "nov",
        "dec",
        "u.s",
        "u.k",
        "u.s.a",
        "ph.d",
        "m.sc",
        "b.sc",
        "a.m",
        "p.m",
    }
)

# Label words that frequently precede numbered references like "Fig. 1." or "Bảng 2.1."
_NUMBERED_LABEL_WORDS = frozenset(
    {
        "fig",
        "figs",
        "figure",
        "table",
        "tab",
        "eq",
        "equation",
        "sec",
        "section",
        "ch",
        "chap",
        "chapter",
        "no",
        "bảng",
        "hình",
        "biểu",
        "mục",
        "chương",
        "phần",
        "điều",
        "khoản",
        "phụ",
    }
)

# Match candidate sentence-ending punctuation followed by whitespace within a line
_BOUNDARY_RE = re.compile(r'([.!?…]+)(["\'”’)\]]*)(\s+)')

# Line-leading section/list numbers such as "1.", "2.1.", "2.1.3.", "I.", "II.", "A."
_LEADING_SECTION_NUM_RE = re.compile(
    r"^\s*(?:(?:\d+(?:\.\d+)*)|(?:[IVXLCDM]{1,5})|(?:[A-Z]))\.$"
)

# Dotted internal abbreviations like "e.g", "i.e", "U.S", "Ph.D", "v.v"
_INTERNAL_DOT_ABBREV_RE = re.compile(r"^[A-Za-zÀ-ỹ]{1,4}(?:\.[A-Za-zÀ-ỹ]{1,4})+$")

# Numeric token such as "1", "2.1", "3.14.2"
_NUMERIC_TOKEN_RE = re.compile(r"^\d+(?:\.\d+)*$")

# Single uppercase letter initial such as "A", "N", "Đ"
_SINGLE_INITIAL_RE = re.compile(r"^[A-ZĐ]$")


def _extract_prev_tokens(prefix: str) -> tuple[str, str]:
    """Return the last token (stripped of leading wrappers) and second-to-last token."""
    tokens = prefix.strip().split()
    if not tokens:
        return "", ""
    last = tokens[-1].lstrip("(\"'“‘[")
    prev = tokens[-2].strip("(\"'“‘[.,;:)") if len(tokens) >= 2 else ""
    return last, prev


def _should_split_at_boundary(line: str, match: re.Match[str]) -> bool:
    """Decide whether a punctuation+whitespace match is a real sentence boundary."""
    punct = match.group(1)
    closing = match.group(2)
    punct_start = match.start(1)
    after_ws_pos = match.end(3)

    # Multi-dot leaders in TOC lines (e.g. "1.1. Tổng quan ........ 5")
    if len(punct) >= 2 and set(punct) == {"."}:
        rest = line[after_ws_pos:].strip()
        if re.match(r"^\d+\b", rest):
            return False

    # Exclamation or question marks always terminate sentences
    if any(ch in punct for ch in ("!", "?")):
        return True

    # Ellipsis '…' or '...' only splits if followed by an uppercase sentence start
    if punct == "…" or len(punct) >= 2:
        rest = line[after_ws_pos:]
        return bool(rest and rest[0].isupper())

    # Single period '.' checks
    prefix_before_dot = line[:punct_start]
    prefix_with_dot = line[: punct_start + 1]
    rest = line[after_ws_pos:]

    # 1. Leading section / list number at start of line: "2.1. Tổng quan", "1. Introduction"
    if _LEADING_SECTION_NUM_RE.match(prefix_with_dot):
        return False

    last_token, prev_token = _extract_prev_tokens(prefix_before_dot)
    last_lower = last_token.lower()
    prev_lower = prev_token.lower()

    # 2. Known abbreviations (VI & EN): "TS.", "ThS.", "PGS.", "TP.", "Fig.", "e.g.", "i.e."
    if last_lower in _ABBREVIATIONS:
        # If there is a closing parenthesis after "et al." or "etc." followed by uppercase,
        # e.g., "(Smith et al.). Next sentence.", allow split.
        if closing and rest and rest[0].isupper():
            return True
        return False

    # 3. Multi-word abbreviation "et al."
    if last_lower == "al" and prev_lower == "et":
        if closing and rest and rest[0].isupper():
            return True
        return False

    # 4. Internal dotted abbreviations like "e.g.", "i.e.", "Ph.D.", "v.v."
    if _INTERNAL_DOT_ABBREV_RE.match(last_token):
        if closing and rest and rest[0].isupper():
            return True
        return False

    # 5. Numbered label references like "Fig. 1.", "Bảng 2.1.", "Hình 3.2."
    if _NUMERIC_TOKEN_RE.match(last_token):
        # Strip trailing dot from prev_token (e.g. "Fig." -> "fig")
        if prev_lower.rstrip(".") in _NUMBERED_LABEL_WORDS:
            if closing and rest and rest[0].isupper():
                return True
            return False

    # 6. Single uppercase initial like "Nguyễn Văn A. đã..." or "J. K. Rowling"
    if _SINGLE_INITIAL_RE.match(last_token) and not closing:
        return False

    return True


def split_sentences(raw_text: str) -> list[SentenceSpan]:
    """Split bilingual (VI/EN) text into SentenceSpan items with exact character offsets.

    Guarantees: raw_text[s.start_idx:s.end_idx] == s.text for every returned span.
    """
    if not raw_text:
        return []

    spans: list[SentenceSpan] = []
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

        line = raw_text[line_start:line_end]
        if line.strip():
            seg_start_rel = 0
            for match in _BOUNDARY_RE.finditer(line):
                if _should_split_at_boundary(line, match):
                    seg_end_rel = match.end(2)
                    segment = line[seg_start_rel:seg_end_rel]
                    leading_ws = len(segment) - len(segment.lstrip())
                    trailing_ws = len(segment) - len(segment.rstrip())
                    abs_start = line_start + seg_start_rel + leading_ws
                    abs_end = line_start + seg_end_rel - trailing_ws
                    if abs_start < abs_end:
                        spans.append(
                            SentenceSpan(
                                index=len(spans),
                                text=raw_text[abs_start:abs_end],
                                start_idx=abs_start,
                                end_idx=abs_end,
                            )
                        )
                    seg_start_rel = match.end(3)

            # Remaining text on the line
            tail = line[seg_start_rel:]
            if tail.strip():
                leading_ws = len(tail) - len(tail.lstrip())
                trailing_ws = len(tail) - len(tail.rstrip())
                abs_start = line_start + seg_start_rel + leading_ws
                abs_end = line_end - trailing_ws
                if abs_start < abs_end:
                    spans.append(
                        SentenceSpan(
                            index=len(spans),
                            text=raw_text[abs_start:abs_end],
                            start_idx=abs_start,
                            end_idx=abs_end,
                        )
                    )

        line_start = next_line_start

    return spans
