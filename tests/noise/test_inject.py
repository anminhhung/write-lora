import re
import statistics

import pytest

from vrw.glossary import Term
from vrw.noise.inject import NoiseInjector

from .conftest import PROFILES

ALL = ["llm", "chat", "asr", "nodiac"]
SENT = "Gói V120 giá 120.000đ, gọi 0912345678 hoặc vào https://viettel.vn"


@pytest.mark.parametrize("p", ALL)
def test_protected_spans_untouched(glossary, p):
    n_ok = 0
    for seed in range(200):
        s = NoiseInjector(PROFILES, glossary, None, seed).inject(SENT, "telecom", p)
        if s is None:
            continue
        n_ok += 1
        src = re.sub(r"[.,!?;:…]+(\s|$)", r"\1", s.src) if p == "asr" else s.src
        for w in ("V120", "120.000đ", "0912345678", "https://viettel.vn"):
            assert w in src, (p, seed, s.src)
        assert s.tgt == SENT
    assert n_ok >= 180


@pytest.mark.parametrize("p", ALL)
def test_latin_tokens_protected(glossary, p):
    text = "Khách hỏi về iPhone 15 Pro Max có hỗ trợ eSIM không, và chỉ số HbA1c của tôi là bao nhiêu."
    for seed in range(200):
        s = NoiseInjector(PROFILES, glossary, None, seed).inject(text, "telecom", p)
        if s is None:
            continue
        for w in ("iPhone 15 Pro Max", "eSIM", "HbA1c"):
            assert w in s.src, (p, seed, s.src)


def test_latin_term_only_changed_by_term_corrupt():
    # asr may Vietnamize a Latin glossary term (eSIM -> ê xim); llm keeps only real-word variants
    gl = {"telecom": [Term("eSIM", "telecom", "dịch vụ", ["ê xim"], "seed")]}
    changed = 0
    for seed in range(200):
        s = NoiseInjector(PROFILES, gl, None, seed).inject("Máy này có hỗ trợ eSIM không", "telecom", "asr")
        if s is not None and "eSIM" not in s.src:
            changed += 1
            assert "term_corrupt" in s.ops and "ê xim" in s.src
    assert changed > 0
    for seed in range(100):
        s = NoiseInjector(PROFILES, gl, None, seed).inject("Máy này có hỗ trợ eSIM không", "telecom", "llm")
        assert s is None or "eSIM" in s.src


@pytest.mark.parametrize("p", ALL)
def test_deterministic(glossary, news, p):
    a = NoiseInjector(PROFILES, glossary, None, 7)
    b = NoiseInjector(PROFILES, glossary, None, 7)
    for t in news[:50]:
        sa, sb = a.inject(t, "chung", p), b.inject(t, "chung", p)
        assert (sa and sa.src) == (sb and sb.src)


def test_llm_profile_density(glossary, news):
    inj = NoiseInjector(PROFILES, glossary, None, 42)
    edits = [s.n_edits for t in news if (s := inj.inject(t, "chung", "llm")) is not None]
    assert len(edits) >= 480
    assert 1 <= statistics.median(edits) <= 3


@pytest.mark.parametrize("p,lo,hi", [("chat", 0.06, 0.22), ("asr", 0.04, 0.17)])
def test_token_rate_density(glossary, news, p, lo, hi):
    inj = NoiseInjector(PROFILES, glossary, None, 42)
    rates = [s.n_edits / len(t.split()) for t in news if (s := inj.inject(t, "chung", p)) is not None]
    assert lo <= statistics.mean(rates) <= hi


@pytest.mark.parametrize("p", ALL)
def test_src_differs_from_tgt(glossary, news, p):
    inj = NoiseInjector(PROFILES, glossary, None, 3)
    for t in news[:100] + ["Ok.", SENT]:
        s = inj.inject(t, "chung", p)
        if s is not None:
            assert s.src != s.tgt and s.tgt == t and s.n_edits >= 1 and s.ops


def test_unchangeable_text_dropped(glossary):
    inj = NoiseInjector(PROFILES, glossary, None, 0)
    assert inj.inject("V120 0912345678", "telecom", "llm") is None


def test_newlines_kept(glossary):
    t = "Dòng một có chữ.\nDòng hai cũng vậy.\n- Gạch đầu dòng thứ ba"
    for p in ALL:
        for seed in range(30):
            s = NoiseInjector(PROFILES, glossary, None, seed).inject(t, "chung", p)
            if s is not None:
                assert s.src.count("\n") == 2, (p, s.src)


def test_per_call_seed(glossary):
    inj = NoiseInjector(PROFILES, glossary, None, 0)
    t = "Hôm nay trời rất đẹp và chúng tôi đi chơi ở công viên"
    assert inj.inject(t, "chung", "chat", seed=5).src == inj.inject(t, "chung", "chat", seed=5).src
