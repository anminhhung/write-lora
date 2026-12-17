from vrw.eval.metrics import score
from vrw.glossary import Term


def test_perfect():
    r = score(["chiện khum thể"], ["chuyện không thể"], ["chuyện không thể"])
    assert r["f05"] == 1.0 and r["exact_match"] == 1.0 and r["cer"] == 0.0 and r["wer"] == 0.0


def test_overcorrection_rate():
    srcs = ["xin chào các bạn", "tôi đi học"]
    r = score(srcs, ["xin chào các bạn", "tôi đi học rồi"], srcs)
    assert r["overcorrection_rate"] == 0.5


def test_overcorrection_none_without_identity_samples():
    assert score(["a b"], ["a c"], ["a c"])["overcorrection_rate"] is None


def test_number_preservation():
    assert score(["5 mg"], ["50 mg"], ["5 mg"])["number_preservation"] == 0.0
    assert score(["5 mg"], ["5 mg"], ["5 mg"])["number_preservation"] == 1.0


def test_metric_ignores_tone_style():
    r = score(["hoa binh"], ["hoà bình"], ["hòa bình"])
    assert r["exact_match"] == 1.0 and r["cer"] == 0.0


def test_f05_partial():
    r = score(["a b c d"], ["x b z d"], ["x b y d"])
    assert r["precision"] == 0.5 and r["recall"] == 0.5 and abs(r["f05"] - 0.5) < 1e-9


def test_identity_predictor_edge_cases():
    r = score(["a b"], ["a b"], ["a c"])
    assert r["recall"] == 0.0 and r["f05"] == 0.0 and r["precision"] == 1.0
    r = score(["a b"], ["a b"], ["a b"])
    assert (r["precision"], r["recall"], r["f05"]) == (1.0, 1.0, 1.0)


def test_term_accuracy():
    g = {"y_te": [Term("tăng huyết áp", "y_te", "x", [], "seed"), Term("insulin", "y_te", "x", [], "seed")]}
    r = score(["x", "x"], ["bị tăng huyết áp", "dùng insulin"],
              ["bị Tăng huyết áp.", "dùng insulin"], glossary=g, domains=["y_te", "y_te"])
    assert r["term_accuracy"] == 1.0
    r = score(["x"], ["bị tăng huyết ấp"], ["bị tăng huyết áp"], glossary=g, domains=["y_te"])
    assert r["term_accuracy"] == 0.0
    assert score(["x"], ["a"], ["a"], glossary=g, domains=["y_te"])["term_accuracy"] is None
    assert score(["x"], ["a"], ["a"])["term_accuracy"] is None


def test_run_eval_and_eval_preds(tmp_path):
    import json
    from vrw.cli import main
    from vrw.eval.run import run_eval
    d = tmp_path / "sft"
    d.mkdir()
    sysm = {"role": "system", "content": "s"}
    with open(d / "test_x.jsonl", "w", encoding="utf-8") as f:
        for i in range(70):
            f.write(json.dumps({"id": str(i), "domain": "chung", "src": f"chiện {i}", "tgt": f"chuyện {i}",
                                "messages": [sysm, {"role": "user", "content": f"chiện {i}"},
                                             {"role": "assistant", "content": f"chuyện {i}"}]}) + "\n")
    sizes = []
    refs = {f"chiện {i}": f"chuyện {i}" for i in range(70)}

    def oracle(items):
        sizes.append(len(items))
        assert all(m["role"] != "assistant" for it in items for m in it["messages"])
        return [refs[it["src"]] for it in items]

    out = tmp_path / "o"
    res = run_eval(oracle, d, out, run_name="r", glossary_dir=None)
    assert sizes == [64, 6] and res["test_x"]["f05"] == 1.0 and res["test_x"]["n"] == 70
    for ext in ("json", "worst.jsonl", "preds.jsonl"):
        assert (out / f"r.{ext}").exists()
    res2 = run_eval(oracle, d, out, limit=5, run_name="lim", glossary_dir=None)
    assert res2["test_x"]["n"] == 5
    assert main(["eval-preds", "--preds", str(out / "r.preds.jsonl"), "--run-name", "r2",
                 "--out", str(out), "--glossary", "none"]) == 0
    assert json.loads((out / "r2.json").read_text())["test_x"]["f05"] == 1.0


def test_capitalisation_counts():
    r = score(["tôi đi hoc"], ["Tôi đi học"], ["tôi đi học"])
    assert r["exact_match"] == 0.0 and r["precision"] == 0.5 and r["recall"] == 1.0
    assert score(["x"], ["hoà"], ["hòa"])["exact_match"] == 1.0
