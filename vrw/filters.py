"""Quality filters for clean / noisy / pair records. Each returns (keep, reason)."""
from __future__ import annotations

import difflib
import re
import zlib

from vrw.record import Record
from vrw.text import valid_syllable_ratio

try:  # rapidfuzz is a fast C implementation; pure-python fallback keeps tests portable
    from rapidfuzz.distance import Levenshtein as _Lev
except ImportError:  # pragma: no cover
    _Lev = None

CLEAN_MIN_WORDS, CLEAN_MAX_WORDS = 5, 300
NOISY_MIN_WORDS, NOISY_MAX_WORDS = 3, 200
MIN_VALID_RATIO = 0.97
PAIR_MIN_WORDS = 3          # pair targets may be short (place names, legal terms)
MIN_VALID_RATIO_PAIR = 0.90  # pair targets legitimately contain brands / English tokens
MIN_ALPHA_RATIO = 0.6
MAX_UPPER_TOKEN_RATIO = 0.30
MAX_CER = 0.35
LEN_RATIO = (0.7, 1.4)
NUMBER_CHANGE_KEEP_PCT = 5  # share of number-changing pairs deliberately kept

_HTML_RE = re.compile(r"</?[A-Za-z][^<>]{0,100}>|&(?:nbsp|amp|lt|gt|quot);")
_REPEAT_RE = re.compile(r"(.)\1{4,}")
_MT_RE = re.compile(r"\bSure\b|\bHere is\b|Dưới đây là bản dịch")
_DIGITS_RE = re.compile(r"\d+")
_BOILER_VERB_RE = re.compile(r"Với câu hỏi|giải đáp|trả lời|tư vấn")


def char_error_rate(a: str, b: str) -> float:
    """Levenshtein distance / max(len(a), len(b)); 0.0 for two empty strings."""
    m = max(len(a), len(b))
    if m == 0:
        return 0.0
    if _Lev is not None:
        return _Lev.distance(a, b) / m
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1] / m


def _words(s: str) -> list[str]:
    return s.split()


def _boilerplate(s: str) -> bool:
    head = s[:150]
    return ("như sau:" in head and bool(_BOILER_VERB_RE.search(head))) or \
        s.startswith("Bài viết được tư vấn chuyên môn")


def filter_clean(r: Record | str, min_words: int = CLEAN_MIN_WORDS,
                 min_valid_ratio: float = MIN_VALID_RATIO) -> tuple[bool, str]:
    """Quality rules for clean text (a Record, or a plain string for tgt checks)."""
    s = r if isinstance(r, str) else (r.text or "")
    n = len(_words(s))
    if n < min_words:
        return False, "too_short"
    if n > CLEAN_MAX_WORDS:
        return False, "too_long"
    if _HTML_RE.search(s) or "{{" in s:
        return False, "html_or_template"
    if _MT_RE.search(s):
        return False, "mt_artifact"
    if _boilerplate(s):
        return False, "boilerplate"
    if _REPEAT_RE.search(s):
        return False, "char_repeat"
    nonspace = [c for c in s if not c.isspace()]
    if not nonspace or sum(c.isalpha() for c in nonspace) / len(nonspace) < MIN_ALPHA_RATIO:
        return False, "low_alpha"
    toks = [t for t in _words(s) if any(c.isalpha() for c in t)]
    if toks and sum(t.isupper() and len(t) > 1 for t in toks) / len(toks) > MAX_UPPER_TOKEN_RATIO:
        return False, "too_many_caps"
    if valid_syllable_ratio(s) < min_valid_ratio:
        return False, "low_valid_ratio"
    return True, ""


def filter_noisy(r: Record) -> tuple[bool, str]:
    n = len(_words(r.text or ""))
    if n < NOISY_MIN_WORDS:
        return False, "too_short"
    if n > NOISY_MAX_WORDS:
        return False, "too_long"
    return True, ""


def _numbers_changed(src: str, tgt: str) -> bool:
    """True if tgt contains a digit string that src lacks (inserted/altered number)."""
    have = set(_DIGITS_RE.findall(src))
    return any(d not in have for d in _DIGITS_RE.findall(tgt))


def filter_pair(r: Record) -> tuple[bool, str]:
    src, tgt = r.src or "", r.tgt or ""
    ok, why = filter_clean(tgt, PAIR_MIN_WORDS, MIN_VALID_RATIO_PAIR)
    if not ok:
        return False, f"tgt_{why}"
    if src == tgt:
        return False, "identical"
    if char_error_rate(src, tgt) > MAX_CER:
        return False, "cer_too_high"
    if not tgt or not LEN_RATIO[0] <= len(src) / len(tgt) <= LEN_RATIO[1]:
        return False, "length_ratio"
    if _numbers_changed(src, tgt) and zlib.crc32(r.id.encode()) % 100 >= NUMBER_CHANGE_KEEP_PCT:
        return False, "number_change"
    return True, ""
