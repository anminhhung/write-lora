"""Eval metrics for spelling-correction / rewrite outputs.

Everything is computed on `normalize_text(text)` (NFC, whitespace, old-style tone placement; case is KEPT,
ruling R41) so hoà/hòa differences are never counted but capitalisation errors are. Term matching alone
is case-insensitive (lowercased tone_style_key). cer/wer are unclipped (a long hypothesis can exceed 1).

Edit-level P/R/F0.5: gold edits = align_syllables(src, ref), pred edits = align_syllables(src, hyp)
(fold=False). A pred edit is a TP iff a gold edit has the same src_span and the same tgt_text.
Counts are micro-summed over samples. Edge cases: no pred edits -> precision 1.0 (vacuous);
no gold edits -> recall 1.0; both zero -> P=R=F=1.0. F0.5 = 1.25PR/(0.25P+R), 0 if denominator 0.

Alignment caveat: `_split_block` groups unequal blocks coarsely: an unequal-length replaced run (merge,
split, insertion/deletion mixed with substitutions) becomes ONE edit unless sub-groups with equal
concatenation are found. Such an edit counts as TP only if the hypothesis reproduces that whole
block exactly, so partially-right fixes inside a coarse block get no credit (F0.5 is pessimistic there),
and one wrong token inside a coarse block costs one FP + one FN rather than several.
"""
from __future__ import annotations

import logging
import re
from collections import Counter

from rapidfuzz.distance import Levenshtein

from vrw.eval.align import align_syllables
from vrw.text import normalize_text, tone_style_key

_DIGITS = re.compile(r"\d+")
_WORD = re.compile(r"\w+")


def _edit_keys(src: str, tgt: str) -> set:
    return {(e.src_span, e.tgt_text) for e in align_syllables(src, tgt)}


def sample_cer(hyp: str, ref: str) -> float:
    """Char error rate on already-keyed strings (distance / max(len(ref), 1))."""
    return Levenshtein.distance(hyp, ref) / max(len(ref), 1)


class _TermIndex:
    """Per-domain lookup: tokenised term (tuple of \\w+ tokens, keyed) -> number of word n-gram lengths."""

    def __init__(self, terms):
        self.terms = set()
        for t in terms:
            toks = tuple(_WORD.findall(tone_style_key(t.term)))
            if toks:
                self.terms.add(toks)
        self.lengths = sorted({len(t) for t in self.terms})

    def count(self, text_key: str) -> Counter:
        toks = _WORD.findall(text_key)
        c: Counter = Counter()
        for n in self.lengths:
            for i in range(len(toks) - n + 1):
                g = tuple(toks[i:i + n])
                if g in self.terms:
                    c[g] += 1
        return c


def score(srcs, hyps, refs, glossary=None, domains=None) -> dict:
    """Corpus metrics. `glossary`: {domain: [Term]} (use noise.inject.load_injector_glossary);
    `domains`: per-sample domain, required for term_accuracy (None -> term_accuracy None)."""
    assert len(srcs) == len(hyps) == len(refs)
    S = [normalize_text(x) for x in srcs]
    H = [normalize_text(x) for x in hyps]
    R = [normalize_text(x) for x in refs]
    tp = n_pred = n_gold = 0
    cd = cl = wd = wl = 0
    n_id = n_id_bad = n_exact = n_num = 0
    if glossary and domains is None:
        logging.warning("score(): glossary given without domains; term_accuracy will be None")
    idx = {d: _TermIndex(ts) for d, ts in (glossary or {}).items()} if domains is not None else {}
    t_total = t_hit = 0
    for i, (s, h, r) in enumerate(zip(S, H, R)):
        gold, pred = _edit_keys(s, r), _edit_keys(s, h)
        tp += len(gold & pred)
        n_pred += len(pred)
        n_gold += len(gold)
        cd += Levenshtein.distance(h, r)
        cl += len(r)
        hw, rw = h.split(), r.split()
        wd += Levenshtein.distance(hw, rw)
        wl += len(rw)
        n_exact += h == r
        if s == r:
            n_id += 1
            n_id_bad += h != r
        n_num += Counter(_DIGITS.findall(hyps[i])) == Counter(_DIGITS.findall(refs[i]))
        ti = idx.get(domains[i]) if domains is not None else None
        if ti is not None and ti.lengths:
            cr, ch = ti.count(r.lower()), ti.count(h.lower())
            for g, n in cr.items():
                t_total += n
                t_hit += min(n, ch.get(g, 0))
    n = len(S)
    p = tp / n_pred if n_pred else 1.0
    rc = tp / n_gold if n_gold else 1.0
    den = 0.25 * p + rc
    f05 = 1.25 * p * rc / den if den else 0.0
    return {
        "precision": p, "recall": rc, "f05": f05,
        "cer": cd / cl if cl else (0.0 if cd == 0 else 1.0),
        "wer": wd / wl if wl else (0.0 if wd == 0 else 1.0),
        "overcorrection_rate": n_id_bad / n_id if n_id else None,
        "term_accuracy": t_hit / t_total if t_total else None,
        "number_preservation": n_num / n if n else None,
        "exact_match": n_exact / n if n else None,
    }
