"""Mine {correct phrase: Counter(noisy form)} from real (noisy, correct) pairs."""
from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Iterable

from vrw.eval.align import align_syllables, strip_punct
from vrw.text import tone_style_key

MAX_SPAN = 3  # longest phrase (in syllables) on either side of a mined edit
MAX_EDIT_SHARE = 0.5  # skip pairs where more than this share of tokens differ (misaligned / junk)


def _norm(text: str) -> str:
    return " ".join(strip_punct(t) for t in text.lower().split())


def _count_source(pairs: Iterable[tuple[str, str]]) -> tuple[dict[str, Counter], int]:
    """Raw {key: Counter(noisy)} for one source + number of minable edits (the normalisation base).

    Only 1:1 token edits and whole merge/split edits (same letters, different spacing) are mined; other
    many-to-one blocks are never mined, so no sub-part of a block can leak in as a truncation artifact."""
    raw: dict[str, Counter] = defaultdict(Counter)
    total = 0
    for src, tgt in pairs:
        n = max(len(src.split()), len(tgt.split()))
        if not n:
            continue
        edits = align_syllables(src, tgt, fold=True)
        if len(edits) > max(2, MAX_EDIT_SHARE * n):
            continue
        for e in edits:
            if not e.src_text or not e.tgt_text:  # pure insertions/deletions carry no confusion
                continue
            ns, nt = e.src_span[1] - e.src_span[0], e.tgt_span[1] - e.tgt_span[0]
            noisy, key = _norm(e.src_text), _norm(e.tgt_text)
            if not (ns == nt == 1 or (max(ns, nt) <= MAX_SPAN and noisy.replace(" ", "") == key.replace(" ", ""))):
                continue
            if noisy and key and tone_style_key(noisy) != tone_style_key(key):
                raw[key][noisy] += 1
                total += 1
    return raw, total


def mine_confusions_multi(sources: dict[str, Iterable[tuple[str, str]]], min_count: int = 3,
                          max_forms: int = 20, scale: int = 10**6, common_min: int = 50,
                          ) -> dict[str, Counter]:
    """Per-source normalised confusion table: {key: Counter(noisy -> weighted score)}.

    Each source is scaled to equal total mass (`scale`), scores summed. Filters: summed raw count
    >= min_count; noisy forms that are common valid syllables (FREQ >= common_min) are kept only when
    seen (>= 2 times) in at least 2 sources; top `max_forms` per key by score."""
    per = {name: _count_source(p) for name, p in sources.items()}
    raw_sum: dict[str, Counter] = defaultdict(Counter)
    score: dict[str, Counter] = defaultdict(Counter)
    nsrc: dict[tuple[str, str], int] = Counter()
    for raw, total in per.values():
        for key, c in raw.items():
            for f, n in c.items():
                raw_sum[key][f] += n
                score[key][f] += n * scale / total
                nsrc[(key, f)] += n >= 2
    from vrw.noise.ops import FREQ
    out = {}
    for key, c in score.items():
        keep = [(f, sc) for f, sc in c.most_common()
                if raw_sum[key][f] >= min_count
                and not (FREQ.get(f, 0) >= common_min and nsrc[(key, f)] < 2)]
        top = Counter({f: max(1, round(sc)) for f, sc in keep[:max_forms]})
        if top:
            out[key] = top
    return out


def mine_confusions(pairs: Iterable[tuple[str, str]], min_count: int = 3,
                    max_forms: int = 20) -> dict[str, Counter]:
    """Single-source mining with raw counts (no normalisation / common-word filter)."""
    raw, _ = _count_source(pairs)
    out = {}
    for key, c in raw.items():
        top = Counter(dict([(f, n) for f, n in c.most_common() if n >= min_count][:max_forms]))
        if top:
            out[key] = top
    return out


def save_confusions(confusions: dict[str, Counter], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    data = {k: dict(v.most_common()) for k, v in sorted(confusions.items(), key=lambda kv: -sum(kv[1].values()))}
    path.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")


def load_confusions(path: str | Path) -> dict[str, Counter]:
    return {k: Counter(v) for k, v in json.loads(Path(path).read_text(encoding="utf-8")).items()}
