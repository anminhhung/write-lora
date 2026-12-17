import json

from vrw.eval.run import eval_preds, evaluate_preds


def _row(test, i, src, hyp, ref):
    return {"test": test, "id": f"{test}:{i}", "domain": "chung", "src": src, "hyp": hyp, "ref": ref}


def test_unk_refs_skipped_and_counted():
    rows = [_row("test_asr", 0, "toi di hoc", "tôi đi học", "tôi đi học"),
            _row("test_asr", 1, "abc", "xyz", "<unk> thì có người trực rồi"),
            _row("test_vsec", 0, "a b", "a b", "a b")]
    res, worst = evaluate_preds(rows)
    assert res["test_asr"]["n"] == 1 and res["test_asr"]["n_skipped_unk"] == 1
    assert res["test_asr"]["exact_match"] == 1.0  # the <unk> row (a wrong hyp) did not count
    assert res["test_vsec"]["n_skipped_unk"] == 0
    assert all("<unk>" not in w["ref"] for w in worst)


def test_all_unk_test_set(tmp_path):
    rows = [_row("test_asr", 0, "a", "a", "<unk> a")]
    p = tmp_path / "p.preds.jsonl"
    p.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    res = eval_preds(p, "r", tmp_path, glossary_dir=None)
    assert res["test_asr"] == {"n": 0, "n_skipped_unk": 1, "by_domain": {}}
    assert json.loads((tmp_path / "r.json").read_text())["test_asr"]["n_skipped_unk"] == 1
