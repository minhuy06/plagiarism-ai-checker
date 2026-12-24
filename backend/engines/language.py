from __future__ import annotations

import re
import unicodedata
from typing import Literal

LanguageCode = Literal["vi", "en", "mixed"]

# Vietnamese-specific accented characters (including đ/Đ and tonal vowels)
_VI_DIACRITIC_RE = re.compile(
    r"[àáảãạăằắẳẵặâầấẩẫậđèéẻẽẹêềếểễệìíỉĩịòóỏõọôồốổỗộơờớởỡợùúủũụưừứửữựỳýỷỹỵ"
    r"ÀÁẢÃẠĂẰẮẲẴẶÂẦẤẨẪẬĐÈÉẺẼẸÊỀẾỂỄỆÌÍỈĨỊÒÓỎÕỌÔỒỐỔỖỘƠỜỚỞỠỢÙÚỦŨỤƯỪỨỬỮỰỲÝỶỸỴ]"
)

_WORD_RE = re.compile(r"[^\W\d_]+", re.UNICODE)

_VI_COMMON_WORDS = frozenset(
    {
        "và",
        "của",
        "là",
        "trong",
        "cho",
        "với",
        "được",
        "không",
        "các",
        "một",
        "những",
        "người",
        "từ",
        "này",
        "đó",
        "khi",
        "để",
        "về",
        "như",
        "tại",
        "theo",
        "trên",
        "đến",
        "bằng",
        "nhưng",
        "tuy",
        "nếu",
        "vì",
        "cũng",
        "đã",
        "đang",
        "sẽ",
        "rằng",
        "hơn",
        "nhiều",
        "có",
        "thể",
        "nhiên",
        "nghiên",
        "cứu",
    }
)

_EN_COMMON_WORDS = frozenset(
    {
        "the",
        "and",
        "of",
        "to",
        "in",
        "is",
        "that",
        "for",
        "it",
        "with",
        "as",
        "was",
        "on",
        "are",
        "be",
        "this",
        "by",
        "from",
        "or",
        "an",
        "have",
        "has",
        "not",
        "which",
        "their",
        "can",
        "will",
        "more",
        "also",
        "these",
        "those",
        "between",
        "however",
        "therefore",
        "furthermore",
        "moreover",
        "study",
        "results",
        "we",
        "they",
    }
)


def detect_language(text: str) -> LanguageCode:
    """Lightweight language detection for Vietnamese ('vi'), English ('en'), or 'mixed'."""
    if not text or not text.strip():
        return "en"

    normalized = unicodedata.normalize("NFC", text)
    words = _WORD_RE.findall(normalized)
    if not words:
        return "en"

    total_words = len(words)
    vi_diacritic_words = 0
    vi_stop_hits = 0
    en_stop_hits = 0

    for word in words:
        lower = word.lower()
        has_vi_diacritic = bool(_VI_DIACRITIC_RE.search(word))
        if has_vi_diacritic:
            vi_diacritic_words += 1
        if lower in _VI_COMMON_WORDS:
            vi_stop_hits += 1
        elif lower in _EN_COMMON_WORDS:
            en_stop_hits += 1

    vi_diacritic_ratio = vi_diacritic_words / total_words
    vi_signal = (vi_diacritic_words + vi_stop_hits * 0.5) / total_words
    en_signal = en_stop_hits / total_words

    has_strong_vi = vi_diacritic_ratio >= 0.06 or (vi_diacritic_words >= 2 and vi_signal >= 0.12)
    has_strong_en = en_stop_hits >= 2 and en_signal >= 0.08

    if has_strong_vi and has_strong_en:
        total_sig = vi_signal + en_signal
        vi_share = vi_signal / total_sig if total_sig > 0 else 0.5
        if 0.22 <= vi_share <= 0.78:
            return "mixed"
        return "vi" if vi_share > 0.78 else "en"

    if has_strong_vi or vi_diacritic_words >= 1 and en_stop_hits == 0:
        return "vi"

    return "en"


def language_to_id(lang: str) -> float:
    """Map language code to fixed SCHEMA_VERSION=1 numeric feature value."""
    if lang == "vi":
        return 1.0
    if lang == "mixed":
        return 0.5
    return 0.0
