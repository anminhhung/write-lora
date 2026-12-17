from vrw.record import Record, read_jsonl, write_jsonl


def test_record_roundtrip(tmp_path):
    recs = [
        Record(id="a1", source="vsec", domain="chung", kind="pair", text=None,
               src="toi di hoc", tgt="tôi đi học", license="cc-by-4.0", commercial_ok=True,
               meta={"split": "test", "n": 1}),
        Record(id="b2", source="news", domain="kinh_te", kind="clean", text="Giá vàng\ntăng.",
               src=None, tgt=None, license="unknown", commercial_ok=False, meta={}),
    ]
    p = tmp_path / "sub" / "x.jsonl"
    write_jsonl(p, iter(recs))
    assert "tôi đi học" in p.read_text(encoding="utf-8")  # not ascii-escaped
    assert list(read_jsonl(p)) == recs
