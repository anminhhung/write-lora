"""Exact + MinHash near-duplicate removal, and n-gram decontamination against test sets."""
from __future__ import annotations

import re
from concurrent.futures import ProcessPoolExecutor
from typing import Iterable, Literal

import numpy as np
from datasketch import MinHash, MinHashLSH

from vrw.record import Record
from vrw.text import strip_diacritics, tone_style_key

NUM_PERM = 128
SHINGLE_N = 5
_WORD_RE = re.compile(r"\w+")


def _key_text(r: Record, key: str) -> str:
    return (r.text if key == "text" else r.tgt) or ""


def _norm(s: str) -> str:
    return " ".join(strip_diacritics(s.lower()).split())


def _shingle_text(s: str) -> str:
    return " ".join(tone_style_key(s).split())


def shingles(s: str) -> set[bytes]:
    """Character 5-grams of the (already normalized) text, for every length."""
    return {s[i:i + SHINGLE_N].encode() for i in range(max(1, len(s) - SHINGLE_N + 1))}


def _signature(norm: str) -> np.ndarray:
    m = MinHash(num_perm=NUM_PERM, seed=1)
    m.update_batch(list(shingles(norm)))
    return m.hashvalues


def _signatures(norms: list[str], workers: int) -> list[np.ndarray]:
    if workers <= 1 or len(norms) < 2000:
        return [_signature(n) for n in norms]
    with ProcessPoolExecutor(workers) as ex:
        return list(ex.map(_signature, norms, chunksize=512))


def dedup_with_stats(records: Iterable[Record], key: Literal["text", "tgt"],
                     near_threshold: float = 0.8, workers: int = 1
                     ) -> tuple[list[Record], list[tuple[Record, str]]]:
    """Keep the first occurrence. Returns (kept, [(dropped, 'dedup_exact'|'dedup_near')])."""
    kept: list[Record] = []
    dropped: list[tuple[Record, str]] = []
    seen: set[str] = set()
    cand: list[tuple[Record, str]] = []
    for r in records:
        n = _norm(_key_text(r, key))
        if n in seen:
            dropped.append((r, "dedup_exact"))
        else:
            seen.add(n)
            cand.append((r, n))
    sigs = _signatures([_shingle_text(_key_text(r, key)) for r, _ in cand], workers)
    lsh = MinHashLSH(threshold=near_threshold, num_perm=NUM_PERM)
    for i, ((r, _), hv) in enumerate(zip(cand, sigs)):
        m = MinHash(num_perm=NUM_PERM, seed=1, hashvalues=hv, scheme="affine32")
        if lsh.query(m):
            dropped.append((r, "dedup_near"))
        else:
            lsh.insert(str(i), m, check_duplication=False)
            kept.append(r)
    return kept, dropped


def dedup(records: Iterable[Record], key: Literal["text", "tgt"],
          near_threshold: float = 0.8) -> list[Record]:
    return dedup_with_stats(records, key, near_threshold)[0]


def _ngrams(s: str, n: int) -> Iterable[tuple[str, ...]]:
    w = _WORD_RE.findall(tone_style_key(s))
    return (tuple(w[i:i + n]) for i in range(len(w) - n + 1))


def decontaminate(train: list[Record], tests: list[Record], n: int = 8) -> list[Record]:
    return decontaminate_with_stats(train, tests, n)[0]


def decontaminate_with_stats(train: list[Record], tests: list[Record], n: int = 8
                             ) -> tuple[list[Record], list[Record]]:
    bad: set[int] = set()
    full: set[str] = set()  # whole normalized test sentences (covers those shorter than n words)
    for t in tests:
        for s in (t.src, t.tgt, t.text):
            if s:
                bad.update(hash(g) for g in _ngrams(s, n))
                full.add(_shingle_text(s))
    kept, dropped = [], []
    for r in train:
        hit = (r.text or r.src or r.tgt or "") and _shingle_text(r.text or r.src or r.tgt or "") in full
        hit = hit or any(hash(g) in bad for s in (r.src, r.tgt, r.text) if s for g in _ngrams(s, n))
        (dropped if hit else kept).append(r)
    return kept, dropped
