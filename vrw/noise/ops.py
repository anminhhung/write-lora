"""Noise operations: ``op(tokens, rng, **params) -> tokens``.

Every op edits unprotected ``word`` tokens only (``term_corrupt`` is the only op that touches
``term`` tokens; the whole-sentence ops ``drop_diacritics_all`` / ``lower_strip_punct`` are
documented below). An op makes at most ONE edit per call and returns the *same list object*
when it could not edit anything, so callers can detect failure with ``new is tokens``.
Edited tokens become ``Token(new, True, "noised")`` and are not edited again.

All per-word candidate generation is cached (Vietnamese has only ~7k distinct syllables), so
ops are cheap enough for >2k sentences/sec.
"""
from __future__ import annotations

import functools
import unicodedata
from collections import Counter
from pathlib import Path
from random import Random

from vrw.noise.protect import PROTECTED_KINDS, Token, word_kind
from vrw.text import is_valid_syllable, strip_diacritics

NFC = functools.partial(unicodedata.normalize, "NFC")
NFD = functools.partial(unicodedata.normalize, "NFD")

HUYEN, SAC, HOI, NGA, NANG = "̀", "́", "̉", "̃", "̣"
TONE_CHARS = (HUYEN, SAC, HOI, NGA, NANG)


def _load_freq() -> dict[str, int]:
    p = Path(__file__).with_name("syllables.tsv")
    out = {}
    for line in p.read_text(encoding="utf-8").splitlines():
        if line and not line.startswith("#"):
            w, n = line.split("\t")
            out[w] = int(n)
    return out


FREQ = _load_freq()  # syllable -> count in a 240k-doc sample of data/clean (count >= 10)
ATTESTED = frozenset(FREQ)  # real syllables
FREQ_DAMP_C = 3000  # words more frequent than this are picked less often (see _freq_damp)
FREQ_DAMP_EXP = 0.8


def _freq_damp(w: str) -> float:
    """Source-word damping so ubiquitous words (là, và, có) do not dominate an op's edits:
    weight x (C / count)^0.8 for count > C (là: ~0.05). Each word's selection rate in the sentences
    that contain it stays near-uniform, but no single word dominates the op's total edits."""
    n = FREQ.get(w, 0)
    return 1.0 if n <= FREQ_DAMP_C else (FREQ_DAMP_C / n) ** FREQ_DAMP_EXP


# ----------------------------------------------------------------- helpers
def _case(w: str) -> str:
    if len(w) > 1 and w.isupper():
        return "upper"
    return "title" if w[:1].isupper() else "lower"


def _recase(w: str, case: str) -> str:
    if case == "upper":
        return w.upper()
    if case == "title":
        return w[:1].upper() + w[1:]
    return w


def _replace(tokens: list[Token], i: int, j: int, text: str) -> list[Token]:
    """Copy of tokens with tokens[i:j] replaced by one noised token."""
    return tokens[:i] + [Token(text, True, "noised")] + tokens[j:]


def _weighted_word_edit(tokens: list[Token], rng: Random, cands_fn) -> list[Token]:
    """Pick one (word token, candidate) pair, weighted, among all unprotected words.

    cands_fn(lowercase_word) -> tuple[(new_lowercase_word, weight), ...] (cached).
    """
    pool, total = [], 0.0
    for i, t in enumerate(tokens):
        if t.kind != "word":
            continue
        cands = cands_fn(t.text.lower())
        for new, w in cands:
            total += w
            pool.append((total, i, new))
    if not pool:
        return tokens
    r = rng.random() * total
    for acc, i, new in pool:
        if r < acc:
            break
    old = tokens[i].text
    return _replace(tokens, i, i + 1, NFC(_recase(new, _case(old))))


def _split_tone(w: str) -> tuple[str, str]:
    """NFD word -> (NFD without tone, tone char or '')."""
    tone = ""
    out = []
    for ch in w:
        if ch in TONE_CHARS:
            tone = ch
        else:
            out.append(ch)
    return "".join(out), tone


# ----------------------------------------------------------------- diacritics
@functools.lru_cache(maxsize=100_000)
def _drop_cands(w: str):
    s = strip_diacritics(w)
    return ((s, 1.0),) if s != w else ()


def drop_diacritics_word(tokens: list[Token], rng: Random, **_) -> list[Token]:
    """Strip all diacritics from one word ("được" -> "duoc")."""
    return _weighted_word_edit(tokens, rng, _drop_cands)


def drop_diacritics_all(tokens: list[Token], rng: Random, **_) -> list[Token]:
    """Strip diacritics from every word, including glossary terms.

    Terms are the one deliberate exception to "protected = untouched" outside term_corrupt: a
    sentence typed without diacritics keeps no diacritics on its terms either, and the stripped
    form is exactly the first glossary variant. number/code/latin/url/email/phone are untouched.
    """
    out, changed = [], False
    for t in tokens:
        if t.kind in ("word", "name", "noised", "term"):
            s = strip_diacritics(t.text)
            if s != t.text:
                out.append(Token(s, True, "noised"))
                changed = True
                continue
        out.append(t)
    return out if changed else tokens


# ----------------------------------------------------------------- tone confusion
NONWORD_W = 0.3  # weight factor for a valid-but-unattested outcome (sẵn -> sẳn is a classic error)
# tone classes, chosen PER EDIT (not per candidate, since hỏi/ngã syllables are rarer than sắc/nặng):
# hỏi<->ngã is the dominant Vietnamese tone error; sắc<->nặng is occasional; huyền<->ngã is not a
# real typing/LLM error and is not generated.
TONE_CLASS_P = {"hoi_nga": 0.85, "sac_nang": 0.15}
# sắc<->nặng on ubiquitous function words (có->cọ, một->mốt, các->cạc) is atypical and creates
# real-word ambiguity; they never take this class.
SAC_NANG_STOP = frozenset("""
là và có của một các được cho không người này đã với những để trong khi đến từ theo cũng nhiều
đó thì bị nếu số việc lại đi như mới vụ tại hiện bộ biết sau cách mọi rất tới hết thấy đây ấy
""".split())


def _set_tone(d: str, tone: str, new_tone: str) -> str:
    """Move to new_tone on the same vowel (keeps tone placement style). The tone is re-inserted
    after the vowel's other marks, since NFD orders dot-below before circumflex/horn (ộ = o+̣+̂)
    and a sắc placed before the circumflex would not compose (ó̂)."""
    p = d.index(tone)
    rest = d[:p] + d[p + 1:]
    q = p
    while q < len(rest) and unicodedata.combining(rest[q]):
        q += 1
    return NFC(rest[:q] + new_tone + rest[q:])


@functools.lru_cache(maxsize=100_000)
def _tone_class_cands(w: str, cls: str):
    if not is_valid_syllable(w):
        return ()
    d = NFD(w)
    tone = next((c for c in d if c in TONE_CHARS), "")
    pair = {HOI: NGA, NGA: HOI} if cls == "hoi_nga" else {SAC: NANG, NANG: SAC}
    if tone not in pair or (cls == "sac_nang" and w in SAC_NANG_STOP):
        return ()
    new = _set_tone(d, tone, pair[tone])
    if not is_valid_syllable(new):
        return ()
    if new in ATTESTED:
        return ((new, _freq_damp(w)),)
    if cls == "hoi_nga":  # only hỏi/ngã errors commonly yield non-words (sẵn -> sẳn)
        return ((new, NONWORD_W * _freq_damp(w)),)
    return ()


def _tone_hn(w: str):
    return _tone_class_cands(w, "hoi_nga")


def _tone_sn(w: str):
    return _tone_class_cands(w, "sac_nang")


def _tone_cands(w: str):
    """All tone candidates of a word (used to synthesize term variants)."""
    return _tone_hn(w) + tuple((n, wt * 0.2) for n, wt in _tone_sn(w))


def tone_confusion(tokens: list[Token], rng: Random, **_) -> list[Token]:
    """Swap the tone of one syllable. The class is drawn per edit (hỏi<->ngã 0.85, sắc<->nặng
    0.15; sắc/nặng falls back to hỏi/ngã, never the reverse), then a word with that class is
    picked (frequency-damped)."""
    if rng.random() < TONE_CLASS_P["hoi_nga"]:
        # no fallback to sắc/nặng: that would inflate its share in hỏi/ngã-poor sentences; the
        # injector then drops this op for the sentence and renormalizes the other ops
        return _weighted_word_edit(tokens, rng, _tone_hn)
    new = _weighted_word_edit(tokens, rng, _tone_sn)
    return new if new is not tokens else _weighted_word_edit(tokens, rng, _tone_hn)


# ----------------------------------------------------------------- dialect swap
_ONSETS = ("ngh", "ng", "nh", "ch", "tr", "gh", "gi", "kh", "ph", "th", "qu")
_ONSET_SWAPS = {  # onset -> ((new onset, weight), ...)
    "l": (("n", 0.2),), "n": (("l", 0.2),),
    "s": (("x", 0.2),), "x": (("s", 0.2),),
    "tr": (("ch", 0.2),), "ch": (("tr", 0.2),),
    "d": (("gi", 0.08), ("r", 0.08)), "gi": (("d", 0.1), ("r", 0.05)), "r": (("d", 0.1), ("gi", 0.05)),
}
# southern -n -> -ng and -t -> -c dominate; the hypercorrect directions are rarer
_CODA_SWAPS = (("ng", "n", 0.05), ("n", "ng", 0.1), ("c", "t", 0.06), ("t", "c", 0.1))


def _onset(base: str) -> str:
    for o in _ONSETS:
        if base.startswith(o):
            return o
    return base[0] if base and base[0] not in "aăâeêioôơuưy" else ""


@functools.lru_cache(maxsize=100_000)
def _dialect_cands(w: str):
    if not is_valid_syllable(w):
        return ()
    d = NFD(w)
    base = NFC(_split_tone(d)[0])
    on = _onset(base)
    rest = d[len(on):]
    out = []
    for new_on, wt in _ONSET_SWAPS.get(on, ()):
        if on == "gi" and not is_valid_syllable(NFC(new_on + rest)):
            new = new_on + d[1:]  # gì -> dì: the "i" is the vowel, keep it
        elif new_on == "gi" and rest[:1] == "i":
            new = "g" + rest  # dì -> gì, not giì
        else:
            new = new_on + rest
        out.append((NFC(new), wt))
    n_onset = len(out)
    for old_c, new_c, wt in _CODA_SWAPS:  # "-nh"/"-ch" end in h, so they never match n / c
        if d.endswith(old_c) and not (old_c == "n" and d.endswith("ng")):
            out.append((NFC(d[: -len(old_c)] + new_c), wt))
    # i<->y (lý/lí) is NOT generated: both spellings are accepted (R32).
    res = []
    damp = _freq_damp(w)
    for k, (n, wt) in enumerate(out):
        if n == w or not is_valid_syllable(n):
            continue
        if n in ATTESTED:
            res.append((n, wt * damp))
        elif k < n_onset:  # onset confusions (nàm, xống) are common even as non-words
            res.append((n, wt * NONWORD_W * damp))
    return tuple(res)


def dialect_swap(tokens: list[Token], rng: Random, **_) -> list[Token]:
    """Regional spelling confusion on one syllable, only where the result is a valid syllable:
    onset l<->n, s<->x, tr<->ch, d<->gi<->r; coda n<->ng, c<->t. Frequency-damped by source word."""
    return _weighted_word_edit(tokens, rng, _dialect_cands)


# ----------------------------------------------------------------- telex / vni leaks
_TELEX_MARK = {"â": "aa", "ă": "aw", "ê": "ee", "ô": "oo", "ơ": "ow", "ư": "uw", "đ": "dd"}
_TELEX_TONE = {SAC: "s", HUYEN: "f", HOI: "r", NGA: "x", NANG: "j"}
_VNI_MARK = {"â": "a6", "ă": "a8", "ê": "e6", "ô": "o6", "ơ": "o7", "ư": "u7", "đ": "d9"}
_VNI_TONE = {SAC: "1", HUYEN: "2", HOI: "3", NGA: "4", NANG: "5"}


def _leak_variants(w: str, marks: dict, tones: dict, uo: str):
    """Raw IME key sequences for a word whose IME 'did not fire'.

    (a) marks inline + tone key at the end      việt -> vieetj   / vie6t5
    (b) marks + tone key right after the vowels  việt -> vieejt   / vie65t
    (c) marks applied, only tone key leaked      việt -> viêtj    / viêt5
    VNI variant (a) is the "everything at the end" style: việt -> viet65.
    """
    d = NFD(w)
    base_d, tone = _split_tone(d)
    base = NFC(base_d)
    if base == strip_diacritics(base) and not tone:
        return ()
    key = tones.get(tone, "")
    vowels = "aeiouy"
    if marks is _TELEX_MARK:
        keys = base.replace("ươ", uo)
        keys = "".join(marks.get(c, c) for c in keys)
        last_v = max(i for i, c in enumerate(keys) if c in vowels or c == "w") if any(
            c in vowels for c in keys) else len(keys) - 1
        a = keys + key
        b = keys[: last_v + 1] + key + keys[last_v + 1:]
    else:
        plain = strip_diacritics(base)
        mk = "".join(marks[c][1] for c in base if c in marks)
        last_v = max((i for i, c in enumerate(plain) if c in vowels), default=len(plain) - 1)
        a = plain + mk + key  # viet65
        b = plain[: last_v + 1] + mk + key + plain[last_v + 1:]  # vie65t
    out = [(a, 0.45), (b, 0.35)]
    if tone and base != strip_diacritics(base):
        out.append((base + key, 0.2))
    seen, res = set(), []
    for v, wt in out:
        if v not in seen and v != w:
            seen.add(v)
            res.append((v, wt))
    return tuple(res)


@functools.lru_cache(maxsize=100_000)
def _telex_cands(w: str):
    return _leak_variants(w, _TELEX_MARK, _TELEX_TONE, "uow")


@functools.lru_cache(maxsize=100_000)
def _vni_cands(w: str):
    return _leak_variants(w, _VNI_MARK, _VNI_TONE, "ươ")


def telex_leak(tokens: list[Token], rng: Random, **_) -> list[Token]:
    """Telex keystrokes left in one word: việt -> vieetj | vieejt | viêtj."""
    return _weighted_word_edit(tokens, rng, _telex_cands)


def vni_leak(tokens: list[Token], rng: Random, **_) -> list[Token]:
    """VNI keystrokes left in one word: việt -> viet65 | vie65t | viêt5."""
    return _weighted_word_edit(tokens, rng, _vni_cands)


# ----------------------------------------------------------------- keyboard typo
_ROWS = ["qwertyuiop", "asdfghjkl", "zxcvbnm"]
_ADJ: dict[str, str] = {}
for _r, _row in enumerate(_ROWS):  # staggered rows: above = (c, c+1), below = (c-1, c)
    for _c, _ch in enumerate(_row):
        _near = [(_r, _c - 1), (_r, _c + 1), (_r - 1, _c), (_r - 1, _c + 1), (_r + 1, _c - 1), (_r + 1, _c)]
        _ADJ[_ch] = "".join(_ROWS[r][c] for r, c in _near if 0 <= r < 3 and 0 <= c < len(_ROWS[r]))


def keyboard_typo(tokens: list[Token], rng: Random, **_) -> list[Token]:
    """One QWERTY slip on an ASCII letter of one word: adjacent key, swap, drop or double."""
    idx = [i for i, t in enumerate(tokens) if t.kind == "word" and len(t.text) >= 2
           and any("a" <= c.lower() <= "z" for c in t.text)]
    if not idx:
        return tokens
    i = rng.choice(idx)
    w = tokens[i].text
    pos = [k for k, c in enumerate(w) if "a" <= c.lower() <= "z"]
    k = rng.choice(pos)
    c = w[k]
    r = rng.random()
    if r < 0.4:
        n = rng.choice(_ADJ[c.lower()])
        new = w[:k] + (n.upper() if c.isupper() else n) + w[k + 1:]
    elif r < 0.6 and k + 1 < len(w) and w[k + 1] != c and "a" <= w[k + 1].lower() <= "z":
        new = w[:k] + w[k + 1] + c + w[k + 2:]
    elif r < 0.8 and len(w) >= 3:
        new = w[:k] + w[k + 1:]
    else:
        new = w[:k] + c + w[k:]
    return _replace(tokens, i, i + 1, NFC(new)) if new != w else tokens


# ----------------------------------------------------------------- phrase tables
def _table(d: dict[str, list[str]]) -> dict[tuple[str, ...], tuple[tuple[str, float], ...]]:
    return {tuple(k.split()): tuple((v, 1.0) for v in vs) for k, vs in d.items()}


# chat / teencode abbreviations (clean -> noisy)
TEENCODE_SEED = {
    "không": ["k", "ko", "hok", "khum", "kh", "hông"], "được": ["dc", "đc", "đk", "dk"],
    "rồi": ["r", "ròi", "rùi"], "gì": ["j", "zì"], "biết": ["bít", "bik", "bit"],
    "vậy": ["v", "z", "zậy"], "với": ["vs", "zới"], "mình": ["mk", "mik", "mềnh"],
    "bạn": ["bn", "bợn"], "thế nào": ["ntn"], "tài khoản": ["tk"], "chuyển khoản": ["ck"],
    "anh": ["a"], "em": ["e"], "chị": ["c"], "yêu": ["iu"], "thương": ["thw"], "quá": ["wá", "qá"],
    "trước": ["trc"], "người": ["ng", "ngừi"], "nhiều": ["nhìu"], "luôn": ["lun"], "vâng": ["vg"],
    "cảm ơn": ["cmơn", "camon"], "xin lỗi": ["xl"], "thôi": ["thui"],
    "bây giờ": ["bh", "bjo"], "hôm nay": ["hnay"], "hôm qua": ["hqua"], "chưa": ["chx"],
    "trả lời": ["tl", "rep"], "nhắn tin": ["ib", "nt"], "điện thoại": ["đt", "dt"],
    "số điện thoại": ["sđt", "sdt"], "thông tin": ["tt"], "khách hàng": ["kh"], "sản phẩm": ["sp"],
    "chồng": ["ck"], "vợ": ["vk"], "gửi": ["gủi"], "ạ": ["ak", "a"], "nhé": ["nhá", "nha"],
    "giờ": ["h", "jờ"], "đi": ["đii"], "học": ["hok"], "trời": ["trùi"], "lắm": ["lém"],
    "muốn": ["mún"], "nữa": ["nũa"], "cũng": ["cũg", "cug"], "những": ["nhg"], "như": ["nhu"],
}

# subtle real-word / spelling confusions (clean -> noisy) typical of careful writers and LLMs
CONFUSION_SEED = {
    "sẽ": ["sẻ"], "chia sẻ": ["chia sẽ"], "nghĩ": ["nghỉ"], "nghỉ": ["nghĩ"], "lẽ": ["lẻ"], "vẽ": ["vẻ"],
    "cũng": ["củng"], "những": ["nhửng"], "mãi": ["mải"], "đã": ["đả"], "kỹ": ["kỷ"], "dữ liệu": ["giữ liệu"],
    "giữ": ["dữ"], "rõ ràng": ["rõ dàng"], "xử lý": ["sử lý"], "sử dụng": ["xử dụng"], "sắp xếp": ["sắp sếp"],
    "trân trọng": ["chân trọng"], "chẩn đoán": ["chuẩn đoán"], "sáp nhập": ["sát nhập"],
    "vô hình trung": ["vô hình chung"], "bổ sung": ["bổ xung"], "chính xác": ["chính sác"],
    "suy nghĩ": ["suy nghỉ"], "trách nhiệm": ["chách nhiệm"], "giành": ["dành"], "dành": ["giành"],
    "xuất": ["suất"], "suất": ["xuất"], "sơ suất": ["sơ xuất"], "sẵn sàng": ["sẳn sàng"],
    "kỷ niệm": ["kỹ niệm"], "lãng phí": ["lãn phí"], "chậm trễ": ["chậm chễ"],
    "giản dị": ["dản dị"], "dập dềnh": ["giập giềnh"], "năng lực": ["lăng lực"], "nỗ lực": ["nổ lực"],
    "lỗi": ["lổi"], "hỗ trợ": ["hổ trợ"], "mỗi": ["mổi"], "vững chắc": ["vững chắt"],
    "bàng quang": ["bàng quan"], "tham quan": ["thăm quan"], "yêu cầu": ["iêu cầu"],
    "triển khai": ["chiển khai"], "khuyến khích": ["khuyếch khích"], "xán lạn": ["sáng lạn"],
    "nổi tiếng": ["nỗi tiếng"], "nỗi": ["nổi"], "tuổi": ["tuỗi"], "cải thiện": ["cải thiệng"],
}


class PhraseTable(dict):
    """{tuple(words): ((noisy, weight), ...)} with cached max key length / first words."""

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.maxlen = max((len(k) for k in self), default=0)
        self.firsts = frozenset(k[0] for k in self)


def build_table(d: dict, plausible: bool = False) -> PhraseTable:
    """{clean phrase: list|Counter of noisy forms} -> {tuple(words): ((noisy, weight), ...)}."""
    out = {}
    for k, vs in d.items():
        items = vs.items() if isinstance(vs, Counter | dict) else ((v, 1.0) for v in vs)
        cand = tuple((v, float(c)) for v, c in items
                     if v and v != k and (not plausible or all(is_valid_syllable(x) for x in v.lower().split())))
        if cand:
            out[tuple(k.lower().split())] = cand
    return PhraseTable(out)


def _phrase_edit(tokens: list[Token], rng: Random, table: PhraseTable) -> list[Token]:
    if not table:
        return tokens
    if not isinstance(table, PhraseTable):
        table = PhraseTable(table)
    maxlen, firsts = table.maxlen, table.firsts
    hits = []
    n = len(tokens)
    for i, t in enumerate(tokens):
        if t.kind != "word":
            continue
        w0 = t.text.lower()
        if w0 not in firsts:
            continue
        words, j = [w0], i
        while True:
            key = tuple(words)
            if key in table:
                hits.append((i, j + 1, key))
            if len(words) >= maxlen or j + 2 >= n or tokens[j + 1].text != " " \
                    or tokens[j + 2].kind != "word":
                break
            j += 2
            words.append(tokens[j].text.lower())
    if not hits:
        return tokens
    i, j, key = rng.choice(hits)
    cands = table[key]
    total = sum(w for _, w in cands)
    r, acc = rng.random() * total, 0.0
    for new, w in cands:
        acc += w
        if r < acc:
            break
    old = tokens[i].text
    return _replace(tokens, i, j, NFC(_recase(new, _case(old))))


_TEEN_TABLE = build_table(TEENCODE_SEED)
_CONF_TABLE = build_table(CONFUSION_SEED, plausible=True)
_ALL_TABLE = PhraseTable({**_TEEN_TABLE, **{k: _TEEN_TABLE.get(k, ()) + v for k, v in _CONF_TABLE.items()}})
SEED_TABLES = {"teencode": _TEEN_TABLE, "confusion": _CONF_TABLE, "all": _ALL_TABLE}


@functools.lru_cache(maxsize=100_000)
def _teen_char_cands(w: str):
    """Letter-level chat spellings: ph->f, qu->w, final ch->k (phải->fải, thích->thík). gi->j is
    left to the table (gì->j, giờ->jờ): "jảm", "já" for giảm/giá read as junk in review."""
    if not is_valid_syllable(w):
        return ()
    out = []
    if w.startswith("ph"):
        out.append("f" + w[2:])
    if w.startswith("qu"):
        out.append("w" + w[2:])
    if w.endswith("ch") and len(w) > 2:
        out.append(w[:-2] + "k")
    return tuple((o, 1.0) for o in out)


def teencode(tokens: list[Token], rng: Random, table: dict | None = None, char_rate: float = 0.25,
             **_) -> list[Token]:
    """Chat abbreviation of one word/phrase from the teencode table (không->ko, thế nào->ntn);
    with prob char_rate (or when no table entry matches) a letter-level spelling (phải->fải)."""
    if rng.random() >= char_rate:
        new = _phrase_edit(tokens, rng, table if table is not None else _TEEN_TABLE)
        if new is not tokens:
            return new
    return _weighted_word_edit(tokens, rng, _teen_char_cands)


def confusion_mined(tokens: list[Token], rng: Random, table: dict | None = None, **_) -> list[Token]:
    """Replace one word/phrase by a confusion observed in real noisy data (Task 8 table), or by
    the seed confusion list when no mined table is given. `table` is prepared by the injector."""
    return _phrase_edit(tokens, rng, table if table is not None else _CONF_TABLE)


# ----------------------------------------------------------------- spacing
@functools.lru_cache(maxsize=100_000)
def _split_points(w: str):
    out = []
    for k in range(1, len(w)):
        a, b = w[:k], w[k:]
        if is_valid_syllable(a) and is_valid_syllable(b) and b[0] in "aăâeêioôơuưyàáảãạằắẳẵặầấẩẫậèéẻẽẹềếểễệìíỉĩịòóỏõọồốổỗộờớởỡợùúủũụừứửữựỳýỷỹỵ":
            out.append(k)
    return tuple(out)


def space_error(tokens: list[Token], rng: Random, merge: float = 0.6, split: float = 0.25,
                punct: float = 0.15, **_) -> list[Token]:
    """One spacing error: merge two syllables (thành phố -> thànhphố), split a syllable into two
    valid syllables (khoảng -> kho ảng, người -> ngư ời), or a space glitch around punctuation
    (đó, anh -> đó,anh | đó , anh)."""
    modes = [(m, w) for m, w in (("merge", merge), ("split", split), ("punct", punct)) if w > 0]
    order = []
    while modes:  # weighted order without replacement: fall through when a mode has no target
        tot = sum(w for _, w in modes)
        r, acc = rng.random() * tot, 0.0
        for k, (m, w) in enumerate(modes):
            acc += w
            if r < acc:
                order.append(modes.pop(k)[0])
                break
    n = len(tokens)
    for mode in order:
        if mode == "merge":
            c = [i for i in range(n - 2) if tokens[i].kind == "word" and tokens[i + 1].text == " "
                 and tokens[i + 2].kind == "word"]
            if c:
                i = rng.choice(c)
                return _replace(tokens, i, i + 3, tokens[i].text + tokens[i + 2].text)
        elif mode == "split":
            c = [(i, k) for i, t in enumerate(tokens) if t.kind == "word"
                 for k in _split_points(t.text.lower())]
            if c:
                i, k = rng.choice(c)
                w = tokens[i].text
                return _replace(tokens, i, i + 1, w[:k] + " " + w[k:])
        else:
            c = [i for i in range(1, n - 2) if tokens[i].kind == "punct" and tokens[i].text in ",.;:"
                 and tokens[i - 1].kind in ("word", "noised") and tokens[i + 1].text == " "
                 and tokens[i + 2].kind == "word"]
            if c:
                i = rng.choice(c)
                if rng.random() < 0.5:
                    return tokens[:i] + [Token(tokens[i].text, True, "noised")] + tokens[i + 2:]
                return tokens[:i] + [Token(" " + tokens[i].text, True, "noised")] + tokens[i + 1:]
    return tokens


# ----------------------------------------------------------------- ASR formatting
STRIP_PUNCT = set('.,!?;:…"“”‘’\'()[]{}«»')


def _glued_to_protected(tokens: list[Token], k: int) -> bool:
    """Punctuation glued (no space) on both sides, inside a chain of punctuation, to tokens of
    which at least one is protected (latin/code/...) or ALL-CAPS."""
    def neighbour(step):
        j = k + step
        while 0 <= j < len(tokens) and tokens[j].kind == "punct":
            j += step
        if not 0 <= j < len(tokens) or tokens[j].kind == "space":
            return None
        return tokens[j]
    a, b = neighbour(-1), neighbour(1)
    if a is None or b is None:
        return False
    return any(x.kind in PROTECTED_KINDS or (len(x.text) > 1 and x.text.isupper()) for x in (a, b))


def lower_strip_punct(tokens: list[Token], rng: Random, **_) -> list[Token]:
    """ASR-style: lowercase words and drop sentence punctuation; newlines are kept.

    code/latin (and every other protected kind) keep their case; glossary terms are lowercased
    only when the canonical term itself is lowercase (sentence-initial "Gói cước" -> "gói cước").
    Symbols that carry meaning (%, /, -, +, &) are kept.
    """
    out: list[Token] = []
    for k, t in enumerate(tokens):
        if t.kind == "punct" and t.text in STRIP_PUNCT and _glued_to_protected(tokens, k):
            out.append(t)  # TP.HCM, Co.,Ltd, W32.Dashfer stay intact
            continue
        if (t.kind == "punct" and t.text in STRIP_PUNCT) or (t.kind == "noised" and t.text.strip() in STRIP_PUNCT):
            # "đầu...Vì" -> "đầu vì": dropping glued punctuation must not glue the words
            if out and out[-1].kind != "space" and k + 1 < len(tokens) and tokens[k + 1].kind != "space" \
                    and not (tokens[k + 1].kind == "punct" and tokens[k + 1].text in STRIP_PUNCT):
                out.append(Token(" ", False, "space"))
            continue
        if t.kind in ("word", "name", "noised") and not any(
                0 <= j < len(tokens) and tokens[j].kind == "punct" and _glued_to_protected(tokens, j)
                for j in (k - 1, k + 1)):  # "Co" in "Co.,Ltd" keeps its case
            t = Token(t.text.lower(), t.protected, t.kind, t.ref)
        elif t.kind == "term" and t.ref is not None and t.ref.term == t.ref.term.lower():
            t = Token(t.text.lower(), True, "term", t.ref)
        if t.kind == "space" and out and out[-1].kind == "space":
            if "\n" in t.text and "\n" not in out[-1].text:
                out[-1] = t
            continue
        out.append(t)
    while out and out[0].kind == "space" and "\n" not in out[0].text:
        out.pop(0)
    while out and out[-1].kind == "space" and "\n" not in out[-1].text:
        out.pop()
    return out if [t.text for t in out] != [t.text for t in tokens] else tokens


# ----------------------------------------------------------------- glossary terms
@functools.lru_cache(maxsize=50_000)
def _plausible_variants(term: str, variants: tuple[str, ...], phonetic: bool = False
                        ) -> tuple[tuple[str, float], ...]:
    """Variants a fluent writer / LLM / ASR could produce.

    Glossary variants qualify when every word that differs from the term is a real (attested)
    syllable and the variant is not just the diacritic-stripped term (this drops char-level
    junk such as "xuất huyt", "giị ứng"). With `phonetic` (ASR), a Latin term may also take a
    Vietnamized spelling made of valid syllables (eSIM -> ê xim). Added to them: one-word tone / dialect variants
    synthesized with the same rules as tone_confusion / dialect_swap (tuyến giáp -> tuyến ráp),
    so terms whose glossary variants are all junk can still be corrupted plausibly.
    Returns (variant, weight): glossary variants 1.0; synthesized ones carry the op's own
    candidate weight (hỏi/ngã up to 1.0, dialect <= 0.2, sắc/nặng <= 0.016, non-words x0.3),
    so "Bộ"->"Bố" or "doanh"->"roanh" stay rare.
    """
    tw = set(term.lower().split())
    stripped = strip_diacritics(term)
    out = []
    for v in variants:
        if v == stripped and stripped != term:
            continue
        diff = [x for x in v.lower().split() if x not in tw]
        if not diff or any(strip_diacritics(x).startswith("gii") for x in diff):
            continue
        if all(x in ATTESTED for x in diff):
            out.append((v, 1.0))
        elif phonetic and any(word_kind(x) == "latin" for x in term.split()) \
                and all(is_valid_syllable(x) for x in diff):
            out.append((v, 1.0))
    words = term.split(" ")
    for i, w in enumerate(words):
        if word_kind(w) != "word":
            continue  # never vietnamize brand/latin parts here
        for new, wt in _tone_cands(w.lower()) + _dialect_cands(w.lower()):
            out.append((" ".join(words[:i] + [_recase(new, _case(w))] + words[i + 1:]), wt))
    best: dict[str, float] = {}
    for v, wt in out:
        if v != term:
            best[v] = max(best.get(v, 0.0), wt)
    return tuple(best.items())


def _term_case(span: str, term: str, variant: str) -> str:
    """Carry the casing of the matched span over to the variant (the glossary may list
    "Gọng Kính" while the text says "Gọng kính")."""
    if span == term:
        return variant
    sw, tw, vw = span.split(" "), term.split(" "), variant.split(" ")
    if len(sw) == len(tw) == len(vw):
        out = []
        for s_, t_, v_ in zip(sw, tw, vw):
            if v_.lower() == t_.lower():
                out.append(s_)  # unchanged word: exactly as in the text
            elif _case(t_) in ("lower", "title") and _case(s_) in ("lower", "title", "upper") \
                    and v_[1:] == v_[1:].lower():
                out.append(_recase(v_.lower(), _case(s_)))
            else:
                out.append(v_)  # mixed-case brand words keep the variant's own casing
        return " ".join(out)
    if span == term.lower():
        return variant.lower()
    if span[:1].isupper() and variant[:1].islower():
        return variant[:1].upper() + variant[1:]
    return variant


def term_corrupt(tokens: list[Token], rng: Random, plausible: bool = False, phonetic: bool = False,
                 **_) -> list[Token]:
    """Replace one glossary term by one of its variants (the only op allowed to touch terms).
    plausible: only real-word variants (see _plausible_variants); phonetic: also Vietnamized
    spellings of Latin terms (ASR)."""
    cands = []
    for i, t in enumerate(tokens):
        if t.kind == "term" and t.ref is not None:
            vs = tuple((v, 1.0) for v in t.ref.variants)
            if plausible:
                vs = _plausible_variants(t.ref.term, tuple(t.ref.variants), phonetic)
            if vs:
                cands.append((i, vs))
    if not cands:
        return tokens
    i, vs = rng.choice(cands)
    t = tokens[i]
    v = rng.choices([x for x, _ in vs], [w for _, w in vs])[0]
    return _replace(tokens, i, i + 1, NFC(_term_case(t.text, t.ref.term, v)))


OPS = {f.__name__: f for f in (drop_diacritics_word, drop_diacritics_all, tone_confusion, telex_leak, vni_leak,
                               dialect_swap, keyboard_typo, teencode, space_error, lower_strip_punct,
                               term_corrupt, confusion_mined)}
