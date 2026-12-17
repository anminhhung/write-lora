"""Syllable-level alignment of a noisy string against its correction (shared by confusion mining and eval)."""
from __future__ import annotations

import re
from dataclasses import dataclass
from difflib import SequenceMatcher

_EDGE_PUNCT = re.compile(r"^[^\w]+|[^\w]+$")
MAX_GROUP = 4  # longest run of tokens considered when detecting a merge/split


@dataclass(frozen=True)
class Edit:
    src_span: tuple[int, int]  # token-index range [a, b) into src.split()
    tgt_span: tuple[int, int]  # token-index range into tgt.split()
    src_text: str
    tgt_text: str


def strip_punct(tok: str) -> str:
    """Strip leading/trailing punctuation ('không,' -> 'không'); all-punct tokens are kept as is."""
    return _EDGE_PUNCT.sub("", tok) or tok


def fold_token(tok: str) -> str:
    return strip_punct(tok).lower()


def _joined(toks: list[str]) -> str:
    return "".join(toks)


def _split_block(a: int, b: int, c: int, d: int, sk: list[str], tk: list[str]):
    """Split one non-equal block src[a:b] -> tgt[c:d] into edits.

    Greedily finds sub-groups whose concatenations are equal (merge `cuốinăm` <-> `cuối năm`, one edit);
    runs between them become 1:1 edits when same length, else a single edit."""
    out = []
    pa, pc = a, c  # start of pending unmatched run
    i, j = a, c
    while i < b and j < d:
        hit = None
        for tot in range(3, 2 * MAX_GROUP + 1):  # smallest group first, (1,1) excluded
            for x in range(1, MAX_GROUP + 1):
                y = tot - x
                if 1 <= y <= MAX_GROUP and (x, y) != (1, 1) and i + x <= b and j + y <= d \
                        and _joined(sk[i:i + x]) == _joined(tk[j:j + y]):
                    hit = (x, y)
                    break
            if hit:
                break
        if hit:
            out.extend(_flush(pa, i, pc, j))
            out.append((i, i + hit[0], j, j + hit[1]))
            i, j = i + hit[0], j + hit[1]
            pa, pc = i, j
        else:
            i, j = i + 1, j + 1  # advance in lockstep through the unmatched run
    out.extend(_flush(pa, b, pc, d))
    return out


def _flush(a: int, b: int, c: int, d: int):
    if a == b and c == d:
        return []
    if b - a == d - c:
        return [(a + k, a + k + 1, c + k, c + k + 1) for k in range(b - a)]
    return [(a, b, c, d)]


def align_syllables(src: str, tgt: str, fold: bool = False) -> list[Edit]:
    """Edits turning `src` into `tgt` over whitespace tokens. Spans index into src.split()/tgt.split().

    Matching is exact unless `fold` (lowercase + edge-punctuation stripped). Equal-size replaced runs
    give one edit per token; unequal runs (merges/splits) give one edit; adjacent non-equal opcodes
    are merged first. Edit texts always keep the original case/punctuation."""
    s, t = src.split(), tgt.split()
    sk, tk = ([fold_token(x) for x in s], [fold_token(x) for x in t]) if fold else (s, t)
    blocks: list[list[int]] = []
    for tag, a, b, c, d in SequenceMatcher(None, sk, tk, autojunk=False).get_opcodes():
        if tag == "equal":
            continue
        if blocks and blocks[-1][1] == a and blocks[-1][3] == c:
            blocks[-1][1], blocks[-1][3] = b, d
        else:
            blocks.append([a, b, c, d])
    edits = []
    for a, b, c, d in blocks:
        for x, y, z, w in (_split_block(a, b, c, d, sk, tk) if a < b and c < d else [(a, b, c, d)]):
            edits.append(Edit((x, y), (z, w), " ".join(s[x:y]), " ".join(t[z:w])))
    return edits
