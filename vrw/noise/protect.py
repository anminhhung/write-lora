"""Tokenization into editable / protected tokens for noise injection.

A text is split into a lossless list of `Token`s (``detok(tokenize(t)) == t``). Protected kinds
(never touched by noise ops, except `term` by `term_corrupt`):

  url | email | phone | number | code | latin | term

Unprotected kinds: ``word`` (a Vietnamese-looking word), ``name`` (a capitalized word that is not
sentence-initial: likely a proper name; word-level ops skip it, so names are never misspelled, but
whole-sentence ops such as lowercasing / diacritic stripping apply), ``space``, ``punct``. Ops mark the
tokens they edit as ``Token(new_text, True, "noised")`` so a token is edited at most once.
"""
from __future__ import annotations

import functools
import re
from dataclasses import dataclass
from typing import Any, Iterable

from vrw.glossary import Term
from vrw.text import FOREIGN_WHITELIST, UNIT_WHITELIST, is_valid_syllable, strip_diacritics

PROTECTED_KINDS = ("url", "email", "phone", "number", "code", "latin", "term")


@dataclass(slots=True)
class Token:
    text: str
    protected: bool
    kind: str
    ref: Any = None  # the glossary Term for kind == "term"


# Same URL / email shapes as vrw.text._URL_RE, but trailing sentence punctuation is left out of
# the span ("vào https://viettel.vn." -> URL without the final dot).
_TRAIL = r"""(?=[.,;:!?)\]}"'”’…]*(?:\s|$))"""
_PIECE_RE = re.compile(
    rf"(?P<url>(?:https?://|www\.)\S+?{_TRAIL})"
    rf"|(?P<email>[\w.+-]+@[\w-]+(?:\.[\w-]+)+{_TRAIL})"
    r"|(?P<domain>[\w-]+(?:\.[\w-]+)*\.(?:vn|com|net|org|edu|gov|io|info|biz)(?![\w-]|\.[\w-]))"
    r"|(?P<phone>(?<![\w.,])(?:\+84|0)\d{2,3}(?:[ .-]?\d{3}){2}\d?(?![\w]|[.,]\d))"
    r"|(?P<number>\d\w*(?:[.,:/]\d\w*)*)"
    r"|(?P<word>\w+)"
    r"|(?P<space>\s+)"
    r"|(?P<punct>.)",
    re.S,
)


@functools.lru_cache(maxsize=200_000)
def word_kind(w: str) -> str:
    """Classify a \\w+ piece: code (has a digit) | latin (foreign/brand) | word (Vietnamese)."""
    if any(c.isdigit() for c in w) or "_" in w:
        return "code"
    if any(c.isupper() for c in w[1:]) and not w.isupper():
        return "latin"  # iPhone, eSIM, VNPay
    ascii_only = strip_diacritics(w) == w and w.isascii()
    if not ascii_only:
        return "word"
    low = w.lower()
    if len(w) >= 2 and w.isupper():
        return "latin"  # HPG, CTCP, BOT, TOP (ASCII acronyms; diacritic all-caps words stay words)
    if set(low) & set("fjwz") or low in FOREIGN_WHITELIST or low in UNIT_WHITELIST:
        return "latin"
    return "word" if is_valid_syllable(low) else "latin"


def _pieces(text: str) -> list[tuple[str, str]]:
    out = []
    for m in _PIECE_RE.finditer(text):
        kind = m.lastgroup
        s = m.group(0)
        if kind == "domain":  # bare domain (Shopee.vn, VnExpress.net) is a url span
            kind = "url"
        if kind == "word":
            kind = word_kind(s)
        out.append((s, kind))
    return out


def _norm_piece(s: str, kind: str) -> str:
    if kind == "space":
        return "\n" if "\n" in s else " "  # terms never span a line break
    return s.lower()


class TermIndex:
    """Glossary terms keyed by their lowercased piece sequence, for longest-match lookup."""

    def __init__(self, terms: Iterable[Term]):
        self.by_first: dict[str, list[tuple[int, tuple[str, ...], Term]]] = {}
        seen = set()
        for t in terms:
            if not t.variants or not t.term.strip():
                continue
            ps = _pieces(t.term)
            if any(k in ("url", "email", "phone", "number", "code") for _, k in ps):
                continue  # digits stay under absolute protection
            key = tuple(_norm_piece(s, k) for s, k in ps)
            if key in seen or ps[0][1] not in ("word", "latin"):
                continue
            seen.add(key)
            self.by_first.setdefault(key[0], []).append((len(key), key, t))
        for v in self.by_first.values():
            v.sort(key=lambda x: -x[0])

    def __bool__(self) -> bool:
        return bool(self.by_first)


def tokenize(text: str, index: TermIndex | None = None) -> list[Token]:
    ps = _pieces(text)
    out: list[Token] = []
    i, n = 0, len(ps)
    while i < n:
        s, kind = ps[i]
        if index and kind in ("word", "latin"):
            cands = index.by_first.get(s.lower())
            if cands:
                hit = None
                for L, key, term in cands:
                    if i + L <= n and all(_norm_piece(*ps[i + j]) == key[j] for j in range(1, L)) \
                            and all(ps[i + j][1] in ("word", "latin", "space", "punct") for j in range(L)):
                        hit = (L, term)
                        break
                if hit:
                    L, term = hit
                    out.append(Token("".join(p[0] for p in ps[i:i + L]), True, "term", term))
                    i += L
                    continue
        if kind == "word" and s[0].isupper() and not s.isupper() and not _sentence_start(out):
            kind = "name"
        out.append(Token(s, kind in PROTECTED_KINDS, kind))
        i += 1
    # share over plain words plus the words inside glossary terms ("Hộp Cơm Điện 2 Tầng Mocato")
    words = [w for t in out if t.kind in ("word", "name", "term") for w in t.text.split()
             if t.kind != "term" or word_kind(w) == "word"]
    last = next((t for t in reversed(out) if t.kind != "space"), None)
    ends_sentence = last is not None and last.kind == "punct" and last.text in ".!?…"
    if len(words) >= 3 and not ends_sentence \
            and sum(w[0].isupper() for w in words) >= TITLE_CASE_SHARE * len(words):
        # Title-Case unit (product title "Nồi Chiên Không Dầu ... Hàng Chính Hãng"): capitals carry
        # no name signal here, so these are ordinary words (brands are latin / glossary terms).
        # Units ending in . ! ? are prose (name-heavy news sentences keep their names protected).
        for t in out:
            if t.kind == "name":
                t.kind = "word"
    return out


TITLE_CASE_SHARE = 0.6


_OPENERS = set('.!?…:;"“‘\'(-–—•*[')


def _sentence_start(prev: list[Token]) -> bool:
    for t in reversed(prev):
        if t.kind == "space":
            if "\n" in t.text:
                return True
            continue
        return t.kind == "punct" and t.text in _OPENERS
    return True


def detok(tokens: list[Token]) -> str:
    return "".join(t.text for t in tokens)


def protected_spans(text: str, glossary: list[Term]) -> list[tuple[int, int, str]]:
    """(start, end, kind) for every protected span; kind in number|code|url|email|phone|latin|term."""
    spans, pos = [], 0
    for t in tokenize(text, TermIndex(glossary) if glossary else None):
        if t.protected:
            spans.append((pos, pos + len(t.text), t.kind))
        pos += len(t.text)
    return spans
