import shutil
from collections import namedtuple
from pathlib import Path

import httpx
import pyarrow.parquet as pq
import pytest
from huggingface_hub.errors import GatedRepoError

from vrw import fetch
from vrw.fetch import DiskSpaceError, check_disk, fetch_dataset
from vrw.registry import DatasetSpec, load_registry


def make_spec(**kw):
    d = dict(name="x", source="hf", hf_id="o/x", configs=[], splits=["train"], files=None,
             kind=["pair"], domain="chung", columns={"src": "a", "tgt": "b"}, max_rows=None,
             license="mit", gated=False, commercial_ok=True)
    d.update(kw)
    return DatasetSpec(**d)


def test_check_disk_raises(monkeypatch):
    U = namedtuple("U", "total used free")
    monkeypatch.setattr(shutil, "disk_usage", lambda p: U(100 << 30, 95 << 30, 5 << 30))
    with pytest.raises(DiskSpaceError):
        check_disk(min_free_gb=10)


def test_gated_returns_status(monkeypatch, tmp_path):
    monkeypatch.setattr(fetch, "check_disk", lambda *a, **k: None)

    def boom(*a, **k):
        raise GatedRepoError("gated", response=httpx.Response(403, request=httpx.Request("GET", "https://hf.co")))

    monkeypatch.setattr(fetch, "_resolve", lambda spec, token: [("default", "train")])
    monkeypatch.setattr(fetch, "_iter_rows", boom)
    r = fetch_dataset(make_spec(gated=True), tmp_path, token=None)
    assert r.status == "gated"


def test_skip_asr_and_web(tmp_path):
    assert fetch_dataset(make_spec(kind=["asr"]), tmp_path, None).status == "skipped"
    assert fetch_dataset(make_spec(source="web", hf_id=None), tmp_path, None).status == "skipped"


def _rows(n):
    return [{"a": f"a{i}", "b": f"b{i}", "audio": b"zz", "other": i} for i in range(n)]


def test_max_rows_sampling(monkeypatch, tmp_path):
    import random

    monkeypatch.setattr(fetch, "check_disk", lambda *a, **k: None)
    monkeypatch.setattr(fetch, "_resolve", lambda spec, token: [("default", "train")])
    seen = []

    def fake_iter(spec, cfg, split, token, seed, max_rows):
        seen.append((seed, max_rows))
        return iter(random.Random(seed).sample(_rows(1000), max_rows))  # honours seed

    monkeypatch.setattr(fetch, "_iter_rows", fake_iter)
    spec = make_spec(max_rows=100)
    r1 = fetch_dataset(spec, tmp_path / "1", None, seed=1)
    fetch_dataset(spec, tmp_path / "2", None, seed=1)
    fetch_dataset(spec, tmp_path / "3", None, seed=2)
    t = [pq.read_table(tmp_path / f"{i}/x/default__train.parquet") for i in "123"]
    assert r1.status == "ok" and r1.rows == 100 == t[0].num_rows
    assert t[0].column_names == ["a", "b"]  # only registry columns
    assert t[0].equals(t[1])  # same seed -> identical
    assert not t[0].equals(t[2])  # different seed -> different
    assert seen == [(1, 100), (1, 100), (2, 100)]  # seed and max_rows passed through


@pytest.mark.network
def test_fetch_vsec_real(tmp_path):
    spec = load_registry()["vsec"]
    r = fetch_dataset(spec, tmp_path, fetch.load_token())
    assert r.status == "ok" and r.rows == 9341


def test_sample_parquet_files_uniform_over_sorted_shards(tmp_path):
    import pyarrow as pa

    # label-sorted fake dataset in 2 shards (what streaming shuffle handles badly)
    labels = [i // 500 for i in range(2000)]  # 4 labels, sorted
    paths = []
    for k, sl in enumerate((slice(0, 1000), slice(1000, 2000))):
        p = tmp_path / f"train-0000{k}-of-00002.parquet"
        pq.write_table(pa.table({"text": [f"t{i}" for i in range(2000)][sl], "label": labels[sl], "x": [0] * 1000}), p)
        paths.append(p)
    rows = fetch._sample_parquet_files(paths, ["text", "label"], 400, seed=42)
    assert len(rows) == 400 and set(rows[0]) == {"text", "label"}
    assert {r["label"] for r in rows} == {0, 1, 2, 3}
    assert all(60 < sum(r["label"] == k for r in rows) < 140 for k in range(4))
    assert rows == fetch._sample_parquet_files(paths, ["text", "label"], 400, seed=42)


def test_registry_sample_mode():
    reg = load_registry()
    assert reg["namsyntax_news"].sample_mode == "download" and reg["bkai_news"].sample_mode == "stream"
