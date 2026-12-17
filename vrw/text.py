"""Vietnamese text utilities: normalization, syllable validation, segmentation."""
from __future__ import annotations

import html
import re
import unicodedata

# ---------------------------------------------------------------- tone marks
# combining: huyền, sắc, hỏi, ngã, nặng
TONE_MARKS = {"̀", "́", "̉", "̃", "̣"}
_SHARP_OR_HEAVY = {"́", "̣"}
VOWELS = set("aăâeêioôơuưy")


def _split_tone(syl: str) -> tuple[str, list[str], bool]:
    """Return (NFC base without tone marks, tone marks found, all tones sit on vowels)."""
    out, tones, on_vowel = [], [], True
    for ch in unicodedata.normalize("NFD", syl):
        if ch in TONE_MARKS:
            tones.append(ch)
            base = unicodedata.normalize("NFC", "".join(out))
            if not base or base[-1].lower() not in VOWELS:
                on_vowel = False
        else:
            out.append(ch)
    return unicodedata.normalize("NFC", "".join(out)), tones, on_vowel


# ---------------------------------------------------------------- syllable grammar
ONSETS = sorted(
    "b c ch d đ g gh gi h k kh l m n ng ngh nh p ph qu r s t th tr v x".split(),
    key=len, reverse=True,
) + [""]

RHYMES = set("""
a e ê i o ô ơ u ư y ia ua ưa oa oe uê uy uya uơ
ai ao au ay âu ây eo êu iu oi ôi ơi ui ưi ưu iêu yêu uôi ươi ươu oai oay oao oeo uây uyu
am an ang anh ap at ac ach
ăm ăn ăng ăp ăt ăc
âm ân âng âp ât âc
em en eng ep et ec
êm ên ênh êp êt êch
im in inh ip it ich
om on ong op ot oc oong ooc
ôm ôn ông ôp ôt ôc
ơm ơn ơp ơt
um un ung up ut uc
ưm ưn ưng ưt ưc
iêm iên iêng iêp iêt iêc
yêm yên yêt
uôm uôn uông uôt uôc
ươm ươn ương ươp ươt ươc
oam oan oang oanh oap oat oac oach
oăm oăn oăng oăt oăc
oen oet
uân uâng uât
uênh uêch
uyn uynh uyt uych uyên uyêt uyp
ăk
""".split())

_STOP_CODAS = ("p", "t", "c", "ch")
_FRONT = ("i", "e", "ê")  # gh/ngh only before these; c/g/ng never before these


def _onset_ok(onset: str, rhyme: str) -> bool:
    if onset in ("gh", "ngh"):
        return rhyme.startswith(_FRONT)
    if onset == "k":
        return rhyme.startswith(_FRONT + ("y",))
    if onset in ("c", "g", "ng"):
        return not rhyme.startswith(_FRONT + ("y",))
    if onset == "qu":
        return bool(rhyme) and not rhyme.startswith(("u", "o"))
    return True


def is_valid_syllable(tok: str) -> bool:
    if not tok:
        return False
    base, tones, on_vowel = _split_tone(tok.lower())
    if len(tones) > 1 or not on_vowel or not re.fullmatch(r"[a-zăâđêôơư]+", base):
        return False
    for onset in ONSETS:
        if not base.startswith(onset):
            continue
        rhyme = base[len(onset):]
        # "gi" + rhyme absorbs the rhyme's leading i: gì, gìn, giếng
        # "qu" + rhyme may share the onglide u: quỳnh = qu + uynh
        cands = [rhyme] + (["i" + rhyme] if onset == "gi" else []) \
            + (["u" + rhyme] if onset == "qu" else [])
        for r in cands:
            if r in RHYMES and (onset == "gi" or _onset_ok(onset, rhyme)):
                if tones and r.endswith(_STOP_CODAS) and tones[0] not in _SHARP_OR_HEAVY:
                    continue
                return True
    return False


# ---------------------------------------------------------------- ratio
FOREIGN_WHITELIST = set("""
vitamin virus video internet online offline email app web website ok covid test show game
top marketing fan camera city metro model mobile mini cabin galaxy league tour trailer acid
axit uric gen gout kali natri polyp oxy oxi laser type beta omega botox calo yoga robot amidan
heroin dengue pylori purin biotin logic logo gas vali balo tivi kaki tote nylon python radar
diesel code token sale seal gym lag note iphone youtube telecom visa load login
""".split())
# units / abbreviations without vowels that are legitimately written in Vietnamese text
UNIT_WHITELIST = set("""
mg mcg kg km cm mm nm ml dl gr hz khz mhz ghz kb mb gb tb ms ppm hp mr dr st spp vn http https www
""".split())
_TOKEN_RE = re.compile(r"[^\W_]+")
_URL_RE = re.compile(r"(?:https?://|www\.)\S+|\S+@\S+\.\S+")
_VIET_CONS_RUN = {"ch", "gh", "kh", "ng", "ngh", "nh", "ph", "th", "tr", "dd"}  # dd = telex đ
_TELEX_RE = re.compile(r"aa|ee|oo|dd|aw|ow|uw|[aeiouy][sfrxj]$")
_TELEX_SUBS = [("dd", "đ"), ("uow", "ươ"), ("aa", "â"), ("aw", "ă"), ("ee", "ê"), ("oo", "ô"),
               ("ow", "ơ"), ("uw", "ư")]
_TELEX_TONES = {"s": "\u0301", "f": "\u0300", "r": "\u0309", "x": "\u0303", "j": "\u0323"}


def _is_telex(low: str) -> bool:
    """True if a raw telex key sequence decodes to a valid syllable (vieetj -> việt)."""
    if not _TELEX_RE.search(low):
        return False
    tone = ""
    if low[-1] in _TELEX_TONES and len(low) > 1:
        low, tone = low[:-1], _TELEX_TONES[low[-1]]
    for a, b in _TELEX_SUBS:
        low = low.replace(a, b)
    if tone:
        i = max((k for k, c in enumerate(low) if c in VOWELS), default=-1)
        if i < 0:
            return False
        low = low[:i + 1] + tone + low[i + 1:]
    return is_valid_syllable(unicodedata.normalize("NFC", low))
_SENT_START = set('.!?…\n:;-–—•*"“”\'([')


def _is_foreign(tok: str, initial: bool = False) -> bool:
    """True if tok should be left out of the ratio. `initial` = sentence-initial token."""
    low = tok.lower()
    if any(c.isdigit() for c in tok) or (len(tok) >= 2 and tok.isupper()):
        return True
    if any(c.isupper() for c in tok[1:]) or low in FOREIGN_WHITELIST or low in UNIT_WHITELIST:
        return True
    plain_invalid = strip_diacritics(tok) == tok and not is_valid_syllable(tok)
    # Undiacritized non-syllables are foreign unless they look like noise:
    #  - telex input that decodes to a syllable (vieetj, ddepj, ddaau), lowercase or
    #    sentence-initial (so English "container", "zoom" are not mistaken for telex),
    #  - vowelless tokens (dc, mk, ntn, tks), except whitelisted units,
    #  - capitalized tokens only count as proper nouns (Sony, Biden) mid-sentence or if
    #    len>=4; sentence-initial short ones (Ko, Dc) count as invalid.
    # Otherwise excluded: f/j/w/z, >7 letters (amoxicillin), non-Vietnamese consonant runs.
    if plain_invalid and (tok.islower() or initial) and _is_telex(low):
        return False
    if set(low) & set("fjwz"):
        return True
    if len(tok) == 1:
        return not is_valid_syllable(tok)  # single letters: units, labels, "vitamin C"
    if plain_invalid:
        if not re.search(r"[aeiouy]", low):
            return False
        if tok[0].isupper() and (not initial or len(tok) >= 4):
            return True
        runs = re.findall(r"[^aeiouy]{2,}", low)
        return len(tok) > 7 or any(r not in _VIET_CONS_RUN for r in runs)
    return False


def valid_syllable_ratio(s: str) -> float:
    """Share of countable tokens that are valid Vietnamese syllables.

    URLs/emails are dropped first. Excluded (not counted): tokens with digits, ALL-CAPS
    (len>=2), internal capitals (eSIM), FOREIGN_WHITELIST/UNIT_WHITELIST, f/j/w/z, single
    non-syllable letters, and the foreign rule in _is_foreign. Teencode/telex (ko, dc,
    vieetj) is counted as invalid. Returns 0.0 when nothing is countable.
    """
    s = _URL_RE.sub(" ", s)
    ok = n = 0
    for m in _TOKEN_RE.finditer(s):
        prev = s[:m.start()].rstrip(" \t")
        if _is_foreign(m.group(0), initial=not prev or prev[-1] in _SENT_START):
            continue
        n += 1
        ok += is_valid_syllable(m.group(0))
    return ok / n if n else 0.0


# ---------------------------------------------------------------- normalization
_INVISIBLE_RE = re.compile(r"[​-‏⁠-⁤﻿­]")
_OLD_STYLE_PAIRS = {("o", "a"), ("o", "e"), ("u", "y")}
_WORD_RE = re.compile(r"[^\W\d_]+")
_UP = "A-ZÀ-ỸĐ"
_LOW = "a-zà-ỹđ"


def _old_style_word(m: re.Match) -> str:
    w = m.group(0)
    chars = [_split_tone(c) for c in w]  # per char: (base, tones, _)
    if len(chars) < 2:
        return w
    (b1, t1, _), (b2, t2, _) = chars[-2], chars[-1]
    if (b1.lower(), b2.lower()) not in _OLD_STYLE_PAIRS or t1 or not t2:
        return w
    if b2.lower() == "y" and len(chars) >= 3 and chars[-3][0].lower() == "q":
        return w  # quý: u belongs to the onset, tone on y is correct
    if any(t for _, t, _ in chars[:-2]):
        return w
    head = "".join(b + "".join(t) for b, t, _ in chars[:-2])
    return unicodedata.normalize("NFC", head + b1 + t2[0] + b2)


def normalize_text(s: str) -> str:
    s = unicodedata.normalize("NFC", html.unescape(s)).replace("\r\n", "\n").replace("\r", "\n")
    s = _INVISIBLE_RE.sub("", s)
    s = "".join(c if c in "\n\t" or unicodedata.category(c) != "Cc" else "" for c in s)
    s = re.sub(r"[ \t  -  　]+", " ", s)
    s = re.sub(r" *\n *", "\n", s)
    s = re.sub(r"\n{3,}", "\n\n", s).strip()
    # mask URLs/emails so punctuation and tone passes don't touch them
    urls: list[str] = []
    s = _URL_RE.sub(lambda m: urls.append(m.group(0)) or f"\ue000{len(urls) - 1}\ue001", s)
    # glued punctuation: "không?Cảm" -> "không? Cảm"; "." / ":" only lower->Upper so
    # numbers (3.5, v1.2), domains (google.com) and abbreviations (TP.HCM) are kept.
    s = re.sub(rf"([?!;,])(?=[{_UP}{_LOW}])", r"\1 ", s)
    s = re.sub(rf"(?<=[{_LOW}])([.:])(?=[{_UP}][{_LOW}])", r"\1 ", s)
    s = _WORD_RE.sub(_old_style_word, s)
    return re.sub("\ue000(\\d+)\ue001", lambda m: urls[int(m.group(1))], s)


def strip_diacritics(s: str) -> str:
    s = s.replace("đ", "d").replace("Đ", "D")
    s = "".join(c for c in unicodedata.normalize("NFD", s) if unicodedata.category(c) != "Mn")
    return unicodedata.normalize("NFC", s)


def tone_style_key(s: str) -> str:
    return normalize_text(s).lower()


# ---------------------------------------------------------------- segmentation
_SENT_END_RE = re.compile(r"(?<=[.!?…])\s+|\n")


def _units(s: str) -> list[str]:
    """Split into sentences, each keeping its trailing separator (space or newline)."""
    out, pos = [], 0
    for m in _SENT_END_RE.finditer(s):
        out.append(s[pos:m.end()])
        pos = m.end()
    if pos < len(s):
        out.append(s[pos:])
    return out


def segment(s: str, max_words: int = 120) -> list[str]:
    """Greedily pack whole sentences into segments of <= max_words words.

    Newlines inside a segment are preserved. A single sentence longer than max_words
    is hard-split on word boundaries (the only case where a sentence is cut).
    """
    segs, cur, n = [], "", 0
    for u in _units(s):
        k = len(u.split())
        if n and n + k > max_words:
            segs.append(cur)
            cur, n = "", 0
        if k > max_words:
            words = u.split()
            for i in range(0, len(words), max_words):
                segs.append(" ".join(words[i:i + max_words]))
            continue
        cur, n = cur + u, n + k
    if cur:
        segs.append(cur)
    return [x.strip() for x in segs if x.strip()]
