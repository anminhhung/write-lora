from pathlib import Path

from vrw.registry import load_registry

DOMAINS = {"chung", "y_te", "tai_chinh", "kinh_te", "sales", "cskh", "telecom", "phap_ly"}
KINDS = {"pair", "clean", "noisy", "asr", "lexicon", "eval"}
CFG = Path(__file__).resolve().parent.parent / "configs" / "datasets.yaml"


def test_registry_loads_all():
    assert len(load_registry(CFG)) == 26


def test_registry_fields_valid():
    for name, s in load_registry(CFG).items():
        assert set(s.kind) <= KINDS and s.kind, name
        doms = set(s.domain.values()) if isinstance(s.domain, dict) else {s.domain}
        assert doms <= DOMAINS, name
        lic = s.license.lower()
        if any(t in lic for t in ("nc", "nd", "unknown")):
            assert s.commercial_ok is False, name
        assert s.commercial_ok == (lic in {"apache-2.0", "mit", "cc-by-4.0", "cc-by-sa-4.0"})


def test_vsec_is_eval_only():
    assert load_registry(CFG)["vsec"].kind == ["eval"]


def test_special_rows():
    r = load_registry(CFG)
    assert r["coung21"].max_rows == 150000
    assert r["vi_healthcare"].gated and r["bkai_news"].gated
    assert r["namsyntax_news"].domain["5"] == "y_te"
    assert r["asr_corr"].columns == {"src": "src_whisper", "tgt": "gt"}


def test_noisy_only_and_faq_sources_removed():
    r = load_registry(CFG)
    for n in ("csconda", "visfd", "uts_bank", "viocd", "viettel_faq"):
        assert n not in r
    assert not any(s.kind == ["noisy"] for s in r.values())


def test_new_pair_sources():
    r = load_registry(CFG)
    new = ["tourmii_errors", "iamhieu_spell", "votrongtinh_spell", "owennn_diacritics", "ducbinh31",
           "teencode_216k", "devnguyen_address", "devnguyen_bizname"]
    assert all(r[n].kind == ["pair"] for n in new)
    assert r["owennn_diacritics"].splits == ["train", "validation", "test"]
    assert r["tourmii_errors"].max_rows == 600000 and r["tourmii_errors"].columns["error_type"] == "type"
    assert r["devnguyen_bizname"].domain == "kinh_te" and r["owennn_diacritics"].domain == "phap_ly"
