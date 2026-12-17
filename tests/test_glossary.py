import json
import random

from vrw.glossary import (Term, build_glossary, extract_vifinqa_companies, load_tsv, mine_candidates,
                          save_tsv, vietnamize_latin, make_variants)


def test_vifinqa_company_extract():
    text = "Lợi nhuận của Công ty Cổ phần Điện Gia Lai (GEG) năm 2020 là bao nhiêu?"
    got = extract_vifinqa_companies(text)
    assert ("GEG", "ticker") in got
    assert ("Công ty Cổ phần Điện Gia Lai", "company") in got
    got2 = dict(extract_vifinqa_companies("Lãi của công ty mẹ CTCP Hàng không Vietjet (VJC) là bao nhiêu?"))
    assert "CTCP Hàng không Vietjet" in got2 and "VJC" in got2


def test_vietnamize_latin():
    assert vietnamize_latin("amoxicillin") == "a mô xi xi lin"
    t = make_variants("amoxicillin", seed=42)
    assert "a mô xi xi lin" in t and len(t) <= 6 and "amoxicillin" not in t
    assert len(set(t)) == len(t)


def test_variants_differ_dedupe_cap():
    for term in ["tăng huyết áp", "Vietcombank", "chuyển mạng giữ số", "eSIM", "HbA1c"]:
        v = make_variants(term, seed=1)
        assert term not in v and len(v) == len(set(v)) <= 6
    assert "tang huyet ap" in make_variants("tăng huyết áp", seed=1)
    assert make_variants("tăng huyết áp", seed=1) == make_variants("tăng huyết áp", seed=1)


def test_tsv_roundtrip(tmp_path):
    ts = [Term("tăng huyết áp", "y_te", "bệnh lý", ["tang huyet ap", "tăng huyết áp"[::-1]], "seed"),
          Term("5G", "telecom", "dịch vụ", [], "seed")]
    p = tmp_path / "y.tsv"
    save_tsv(p, ts)
    assert load_tsv(p) == ts


def test_candidates_rank_domain_terms():
    fillers = ["đau đầu", "uống thuốc", "khám bệnh", "ăn mặn", "mệt mỏi", "tập thể dục", "đo mỗi sáng"]
    pre = ["Bệnh nhân bị", "Ông ấy mắc", "Chị đang điều trị", "Anh vừa phát hiện", "Em có"]
    dom = [f"{pre[i % 5]} tăng huyết áp, {fillers[i % 7]} và {fillers[(i * 3 + 1) % 7]}." for i in range(60)]
    gen = [f"Hôm nay trời đẹp, tôi đi chơi cùng bạn bè số {i % 9} ở công viên." for i in range(100)]
    top = [t for t, _ in mine_candidates(dom, gen, top_k=50, min_df=5)]
    assert "tăng huyết áp" in top[:10]


def test_build_glossary_telecom_seed(tmp_path):
    ts = build_glossary("telecom", tmp_path, tmp_path)
    terms = {t.term for t in ts}
    assert len(ts) >= 40 and {"eSIM", "Viettel", "chuyển mạng giữ số"} <= terms
    assert all(t.domain == "telecom" and t.source == "seed" for t in ts)


def test_build_glossary_ignores_noisy_kind_records(tmp_path):
    from vrw.record import Record, write_jsonl
    rows = [Record(id=f"x{i}", source="noisy_src", domain="tai_chinh", kind="noisy",
                   text="vay thế chấp lãi suất ưu đãi") for i in range(20)]
    write_jsonl(tmp_path / "noisy_src.jsonl", rows)
    ts = build_glossary("tai_chinh", tmp_path, tmp_path)
    assert not any(t.source == "tfidf" for t in ts)
    assert any(t.term == "Vietcombank" for t in ts)


def test_variants_drop_real_words():
    from collections import Counter

    from vrw.glossary import Known
    known = Known(terms={"itel"}, syllables={"dày", "dầy", "chuộc", "váy", "vay"},
                  phrases=Counter({("quảng", "trị"): 5}))
    assert "Dày" not in make_variants("Giày", known=known)
    assert "Chuộc" not in make_variants("Chuột", known=known)
    assert "quảng trị" not in make_variants("quản trị", known=known)
    assert "Itel" not in make_variants("Intel", known=known)
    assert "Vay" not in make_variants("Váy", known=known)
    assert "quan tri" in make_variants("quản trị", known=known)
    assert make_variants("MB") == [] or "MB" not in make_variants("MB")
    assert make_variants("HPG") == [] or all(v != "HPG" for v in make_variants("HPG"))


def test_junk_phrase_filters():
    from vrw.glossary import _stop_phrase
    for g in [("dụng", "của", "thuốc"), ("sức", "khỏe", "tổng"), ("lê", "văn"), ("hà", "nội"),
              ("mấy", "trăm", "tỷ"), ("tâm", "anh", "tp"), ("so", "với", "hôm")]:
        assert _stop_phrase(g), g
    for g in [("tăng", "huyết", "áp"), ("tổng", "dư", "nợ"), ("phạm", "vi")]:
        assert not _stop_phrase(g), g
