import json
import random
import re
from collections import Counter
from pathlib import Path

import pytest

from tests.sft.conftest import ROOT, make_cfg
from vrw.sft.mix import (SYSTEM_PROMPT, ContamChecker, build_mix, is_paragraph, render_chatml,
                         report, to_messages, write_splits)

TOKENIZER = ROOT / "ckpt" / "minicpm5-tokenizer"
GROUP_TARGETS = {"pair_general": 0.35 / 0.95, "synthetic_domain": 0.40 / 0.95, "identity": 0.20 / 0.95}


def test_split_keys(splits):
    assert {"train", "dev", "test_identity", "test_vsec", "test_asr", "test_owennn"} <= set(splits)
    for d in ("y_te", "chung", "kinh_te", "sales", "phap_ly", "tai_chinh"):
        assert f"test_{d}" in splits
    assert not any(k in splits for k in ("test_cskh", "test_telecom"))  # no clean text there
    assert len(splits["train"]) == 1200
    assert len(splits["test_y_te"]) == 20 and len(splits["test_identity"]) == 40
    assert len(splits["test_vsec"]) == 30 and len(splits["test_owennn"]) == 25
    # pair dev (coung21 + owennn dev) is in dev, next to domain dev samples
    assert Counter(r.source for r in splits["dev"])["coung21"] == 40


def test_mix_ratios(splits):
    c = Counter(r.meta["group"] for r in splits["train"])
    n = len(splits["train"])
    assert set(c) == set(GROUP_TARGETS)  # asr_real has no data -> renormalized away
    for g, share in GROUP_TARGETS.items():
        assert abs(c[g] / n - share) <= 0.02, (g, c[g] / n, share)


def test_pair_source_caps(splits):
    pairs = [r for r in splits["train"] if r.meta["group"] == "pair_general"]
    c = Counter(r.source for r in pairs)
    assert c["teencode_216k"] <= 0.12 * len(pairs) + 1
    assert c["shynbui"] <= 0.08 * len(pairs) + 1
    assert all(v <= 0.25 * len(pairs) + 1 for v in c.values())
    assert c["owennn_diacritics"] == 40  # take_all
    assert not {"vsec", "asr_corr"} & set(c)  # eval-only sources never in train
    assert all(r.meta.get("orig_split") == "train" for r in pairs)


def test_identity_share(splits):
    tr = splits["train"]
    share = sum(r.src == r.tgt for r in tr) / len(tr)
    assert abs(share - 0.20) <= 0.02, share
    assert all(r.src == r.tgt for r in splits["test_identity"])
    assert all(r.src != r.tgt for r in tr if r.meta["group"] != "identity")


def test_identity_spread_and_disjoint_from_synthetic(splits):
    tr = splits["train"]
    ident = Counter(r.domain for r in tr if r.meta["group"] == "identity")
    syn = Counter(r.domain for r in tr if r.meta["group"] == "synthetic_domain")
    assert set(ident) == set(syn)  # identity spread across the synthetic domains
    used_syn = {r.meta["orig_id"] for r in tr if r.meta["group"] == "synthetic_domain"}
    used_id = {r.meta["orig_id"] for r in tr if r.meta["group"] == "identity"}
    assert not used_syn & used_id


def test_synthetic_reuse_limits(splits):
    syn = [r for r in splits["train"] if r.meta["group"] == "synthetic_domain"
           and not r.meta.get("paragraph_upsample")]  # R14 paragraph upsampling is extra reuse
    uses = Counter(r.meta["orig_id"] for r in syn)
    for r in syn:
        assert uses[r.meta["orig_id"]] <= (5 if r.domain == "tai_chinh" else 2)  # R38
    assert {r.meta["profile"] for r in syn} == {"llm", "chat", "asr", "nodiac"}
    assert len({r.id for r in splits["train"]}) == len(splits["train"])
    syn_all = [r for r in splits["train"] if r.meta["group"] == "synthetic_domain"]
    assert len({(r.src, r.tgt) for r in syn_all}) == len(syn_all)  # reuse never repeats a noised form


def test_paragraph_share(splits):
    tr = splits["train"]
    assert sum(is_paragraph(r.tgt) for r in tr) / len(tr) >= 0.08


def test_no_doc_leak(splits):
    train_docs = {r.meta["doc_id"] for r in splits["train"]}
    held = {r.meta["doc_id"] for k, v in splits.items() if k != "train" for r in v}
    assert not train_docs & held
    for k in ("test_tai_chinh", "test_sales"):  # held-out docs are whole docs of the domain
        assert splits[k]


def test_no_ngram_leak(splits):
    tests = [r for k, v in splits.items() if k.startswith("test_") for r in v]
    chk = ContamChecker(tests, n=8)
    assert not [r.id for r in splits["train"] if chk.hit(r.src, r.tgt)]


def test_small_domain_doc_cap(splits, clean_dir):
    docs = {json.loads(l)["meta"]["doc_id"] for l in (clean_dir / "vifinqa.jsonl").open()}
    held = {r.meta["doc_id"] for k, v in splits.items() if k != "train" for r in v if r.domain == "tai_chinh"}
    assert held and len(held) <= 0.20 * len(docs)
    # dev is carved before test_identity, so the small domain still gets its dev samples
    assert len([r for r in splits["dev"] if r.domain == "tai_chinh"]) == 3


def test_reproducible(clean_dir, glossary_dir, splits):
    again = build_mix(make_cfg(clean_dir, glossary_dir), seed=42)
    assert [(r.id, r.src) for r in again["train"]] == [(r.id, r.src) for r in splits["train"]]
    other = build_mix(make_cfg(clean_dir, glossary_dir), seed=7)
    assert [r.id for r in other["train"]] != [r.id for r in splits["train"]]


def test_messages_format(splits):
    rng = random.Random(0)
    tagged = 0
    for r in splits["train"]:
        m = to_messages(r, rng)["messages"]
        assert [x["role"] for x in m] == ["system", "user", "assistant"]
        assert m[0]["content"] == SYSTEM_PROMPT
        assert m[2]["content"] == r.tgt
        if m[1]["content"].startswith("[domain: "):
            tagged += 1
            assert m[1]["content"] == f"[domain: {r.domain}]\n{r.src}"
        else:
            assert m[1]["content"] == r.src
    assert abs(tagged / len(splits["train"]) - 0.7) <= 0.04


def test_system_prompt_verbatim():
    assert SYSTEM_PROMPT == ("Bạn là công cụ sửa lỗi chính tả và chuẩn hoá thuật ngữ tiếng Việt. "
                             "Chỉ trả về văn bản đã sửa, không giải thích. Giữ nguyên nghĩa, số liệu, tên riêng.")


def _think_contents(s):
    return [x.strip() for x in re.findall(r"<think>(.*?)</think>", s, flags=re.S)]


def test_chat_template_render(splits):
    rng = random.Random(1)
    sample = [r for r in splits["train"] if is_paragraph(r.tgt)][:5] + splits["train"][:20]
    for r in sample:
        s = render_chatml(to_messages(r, rng)["messages"])
        assert all(c == "" for c in _think_contents(s))
    if not (TOKENIZER / "tokenizer.json").exists():
        pytest.skip("tokenizer files not downloaded")
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(str(TOKENIZER))
    for r in sample:
        m = to_messages(r, rng)["messages"]
        s = tok.apply_chat_template(m, tokenize=False, enable_thinking=False)
        assert _think_contents(s) and all(c == "" for c in _think_contents(s))
        assert s == render_chatml(m)  # our length filter renders exactly what training renders
        assert s.rstrip().endswith(r.tgt + "<|im_end|>")
    # the length filter's count == tokens the trainer sees for the (longest) tagged form
    from vrw.sft.mix import TokenCounter

    tc = TokenCounter(str(TOKENIZER))
    for r in sample:
        m = to_messages(r, random.Random(0), tag_dropout=0.0)["messages"]
        ids = tok.apply_chat_template(m, tokenize=True, enable_thinking=False)["input_ids"]
        assert tc.one(r.src, r.tgt, r.domain) == len(ids)


def test_token_filter(clean_dir, glossary_dir):
    sp = build_mix(make_cfg(clean_dir, glossary_dir, max_tokens=150), seed=42)
    assert sp["train"] and all(r.meta["n_tokens"] <= 150 for r in sp["train"])
    assert all(r.meta["n_tokens"] <= 150 for k, v in sp.items() for r in v if k.startswith("test_y"))


def test_commercial_only(clean_dir, glossary_dir):
    sp = build_mix(make_cfg(clean_dir, glossary_dir, commercial_only=True), seed=42)
    assert sp["train"] and not [r for r in sp["train"] + sp["dev"] if not r.commercial_ok]
    assert "tai_chinh" not in {r.domain for r in sp["train"]}  # only non-commercial text there


def test_report_and_write(splits, built, tmp_path):
    rep = report(splits, built[1])
    assert rep["train"]["n"] == 1200
    assert set(rep["train"]["by_group"]) == set(GROUP_TARGETS)
    assert rep["renormalizations"]
    syn_lines = [x for x in rep["renormalizations"] if x.startswith("synthetic ") and ":" in x]
    assert syn_lines and all("planned" in x and "actual" in x for x in syn_lines if "nominal" in x)
    out = tmp_path / "sft"
    write_splits(splits, out, tmp_path / "reports", seed=42, info=built[1])
    assert (out / "train.jsonl").exists() and (out / "test_vsec.jsonl").exists()
    row = json.loads((out / "train.jsonl").open().readline())
    assert row["messages"][0]["content"] == SYSTEM_PROMPT
    hashes = (out / "test_hashes.txt").read_text().splitlines()
    assert len(hashes) == sum(len(v) for k, v in splits.items() if k.startswith("test_"))
    card = (tmp_path / "reports" / "data_card.md").read_text(encoding="utf-8")
    assert "asr_real" in card and "identity" in card
    with pytest.raises(FileExistsError):  # frozen test sets
        write_splits(splits, out, tmp_path / "reports", seed=42, info=built[1])


def test_frozen_tests_reused(clean_dir, glossary_dir, splits, built, tmp_path):
    from vrw.sft.mix import load_frozen_tests

    out = tmp_path / "sft"
    write_splits(splits, out, tmp_path / "reports", seed=42, info=built[1])
    frozen = load_frozen_tests(out)
    sp = build_mix(make_cfg(clean_dir, glossary_dir), seed=3, frozen_tests=frozen)
    assert [r.id for r in sp["test_y_te"]] == [r.id for r in splits["test_y_te"]]
    held = {r.meta["doc_id"] for k, v in sp.items() if k != "train" for r in v}
    assert not {r.meta["doc_id"] for r in sp["train"]} & held


def test_cli_build_sft_freezes_tests(clean_dir, glossary_dir, tmp_path):
    import dataclasses

    import yaml

    from vrw.cli import main

    cfg = make_cfg(clean_dir, glossary_dir)
    cfg.paths["reports"] = str(tmp_path / "reports")
    conf = tmp_path / "mix.yaml"
    conf.write_text(yaml.safe_dump({k: v for k, v in dataclasses.asdict(cfg).items() if k != "commercial_only"},
                                   allow_unicode=True), encoding="utf-8")
    out = tmp_path / "sft"
    assert main(["build-sft", "--config", str(conf), "--out", str(out)]) == 0
    before = {p.name: p.read_bytes() for p in out.glob("test_*")}
    assert "test_hashes.txt" in before and (tmp_path / "reports" / "data_card.md").exists()
    # second run with another seed: tests reused byte-for-byte, train rebuilt around them
    assert main(["build-sft", "--config", str(conf), "--out", str(out), "--seed", "5", "--commercial-only"]) == 0
    assert {p.name: p.read_bytes() for p in out.glob("test_*")} == before
    rows = [json.loads(l) for l in (out / "train.jsonl").open()]
    assert rows and all(r["commercial_ok"] for r in rows)
    test_docs = {json.loads(l)["meta"]["doc_id"] for p in out.glob("test_*.jsonl") for l in p.open()}
    assert not {r["meta"]["doc_id"] for r in rows} & test_docs


def test_cli_refuses_when_hashes_missing(clean_dir, glossary_dir, splits, built, tmp_path, capsys):
    import dataclasses

    import yaml

    from vrw.cli import main

    out = tmp_path / "sft"
    write_splits(splits, out, tmp_path / "reports", seed=42, info=built[1])
    (out / "test_hashes.txt").unlink()
    cfg = make_cfg(clean_dir, glossary_dir)
    cfg.paths["reports"] = str(tmp_path / "reports")
    conf = tmp_path / "mix.yaml"
    conf.write_text(yaml.safe_dump({k: v for k, v in dataclasses.asdict(cfg).items() if k != "commercial_only"},
                                   allow_unicode=True), encoding="utf-8")
    assert main(["build-sft", "--config", str(conf), "--out", str(out)]) == 1
    assert "test_hashes.txt" in capsys.readouterr().out


def test_dev_decontaminated_against_tests(splits):
    tests = [r for k, v in splits.items() if k.startswith("test_") for r in v]
    chk = ContamChecker(tests, n=8)
    assert not [r.id for r in splits["dev"] if chk.hit(r.src, r.tgt)]


def test_reuse_uses_distinct_profiles(clean_dir, glossary_dir):
    cfg = make_cfg(clean_dir, glossary_dir)
    cfg.max_reuse = {"default": 2, "tai_chinh": 5}
    sp = build_mix(cfg, seed=42)
    syn = [r for r in sp["train"] if r.meta["group"] == "synthetic_domain" and not r.meta.get("paragraph_upsample")]
    by = {}
    for r in syn:
        by.setdefault(r.meta["orig_id"], []).append(r.meta["profile"])
    multi = [v for v in by.values() if len(v) > 1]
    assert multi, "fixture should force reuse"
    assert all(len(set(v)) == len(v) for v in multi if len(v) <= 4)
    assert all(v <= (5 if r.domain == "tai_chinh" else 2) for r in syn for v in [len(by[r.meta["orig_id"]])])
