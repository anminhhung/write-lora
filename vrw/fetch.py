"""Fetch stage: download raw datasets listed in the registry into data/raw/."""
from __future__ import annotations

import json
import os
import shutil
from dataclasses import asdict, dataclass
from itertools import islice
from pathlib import Path
from typing import Iterator, Literal

import pyarrow as pa
import pyarrow.parquet as pq
from huggingface_hub.errors import GatedRepoError, RepositoryNotFoundError

from vrw.registry import DatasetSpec, load_registry


class DiskSpaceError(RuntimeError):
    pass


@dataclass
class FetchResult:
    name: str
    status: Literal["ok", "gated", "error", "skipped"]
    rows: int
    path: Path | None
    message: str


def check_disk(min_free_gb: float = 10, path: str = "/") -> None:
    free = shutil.disk_usage(path).free / (1 << 30)
    if free < min_free_gb:
        raise DiskSpaceError(f"only {free:.1f} GB free on {path}, need >= {min_free_gb}")


def load_token(env_path: str | Path = ".env") -> str | None:
    """Read HF_TOKEN from a simple KEY=VALUE file (falls back to the environment)."""
    p = Path(env_path)
    if p.exists():
        for line in p.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line.startswith("HF_TOKEN="):
                return line.split("=", 1)[1].strip().strip("'\"") or None
    return os.environ.get("HF_TOKEN")


def _resolve(spec: DatasetSpec, token: str | None) -> list[tuple[str, str]]:
    """(config, split) pairs to download."""
    from datasets import get_dataset_config_names, get_dataset_split_names

    configs = spec.configs
    if not configs:
        try:
            configs = get_dataset_config_names(spec.hf_id, token=token) or ["default"]
        except Exception:
            configs = ["default"]
    pairs = []
    for c in configs:
        splits = spec.splits or get_dataset_split_names(spec.hf_id, c, token=token)
        pairs += [(c, s) for s in splits]
    return pairs


def _iter_rows(spec: DatasetSpec, config: str, split: str, token: str | None,
               seed: int, max_rows: int | None) -> Iterator[dict]:
    from datasets import load_dataset

    cfg = None if config == "default" else config
    ds = load_dataset(spec.hf_id, cfg, split=split, streaming=True, token=token)
    if ds.features:  # drop unused (e.g. audio) columns before any decoding
        keep = [c for c in dict.fromkeys(spec.columns.values()) if c in ds.features]
        if keep:
            ds = ds.select_columns(keep)
    if max_rows:
        ds = ds.shuffle(seed=seed, buffer_size=10_000).take(max_rows)
    return iter(ds)


def _project(rows, spec: DatasetSpec) -> list[dict]:
    keep = list(dict.fromkeys(spec.columns.values()))
    return [{k: r[k] for k in keep if k in r} for r in rows]


def _sample_parquet_files(paths: list[Path], columns: list[str], max_rows: int, seed: int) -> list[dict]:
    """Uniform sample of max_rows rows over the concatenation of parquet files (row-index sampling)."""
    import random

    counts = [pq.ParquetFile(p).metadata.num_rows for p in paths]
    total = sum(counts)
    picks = sorted(random.Random(seed).sample(range(total), min(max_rows, total)))
    out, start, j = [], 0, 0
    for p, n in zip(paths, counts):
        local = []
        while j < len(picks) and picks[j] < start + n:
            local.append(picks[j] - start)
            j += 1
        if local:
            cols = [c for c in columns if c in pq.ParquetFile(p).schema_arrow.names]
            out += pq.read_table(p, columns=cols).take(local).to_pylist()
        start += n
    return out


def _download_sample(spec: DatasetSpec, split: str, token, seed: int, tmp: Path) -> list[dict]:
    """Download every parquet shard of `split`, sample uniformly, delete the shards."""
    from huggingface_hub import HfApi, hf_hub_download

    files = [f for f in HfApi(token=token).list_repo_files(spec.hf_id, repo_type="dataset")
             if f.endswith(".parquet")]
    mine = [f for f in files if Path(f).name.startswith(split) or f"/{split}/" in f] or files
    keep = list(dict.fromkeys(spec.columns.values()))
    try:
        check_disk(10)
        paths = [Path(hf_hub_download(spec.hf_id, f, repo_type="dataset", token=token, cache_dir=str(tmp)))
                 for f in sorted(mine)]
        return _sample_parquet_files(paths, keep, spec.max_rows, seed)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def _write(rows: list[dict], keep: list[str], dest: Path) -> int:
    if not rows or not any(rows[0]):
        raise ValueError(f"no registry columns {keep} found in data")
    dest.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pylist(rows), dest)
    return len(rows)


def _file_rows(path: Path) -> list[dict]:
    if path.suffix == ".parquet":
        return pq.read_table(path).to_pylist()
    if path.suffix in (".jsonl", ".json"):
        with open(path, encoding="utf-8") as f:
            return [json.loads(l) for l in f if l.strip()]
    if path.suffix == ".csv":
        import csv
        with open(path, encoding="utf-8", newline="") as f:
            return list(csv.DictReader(f))
    raise ValueError(f"unsupported file type {path}")


def _fetch_files(spec: DatasetSpec, out: Path, token, seed) -> tuple[int, Path]:
    import random
    from huggingface_hub import hf_hub_download

    cache = out / ".hfcache"
    keep = list(dict.fromkeys(spec.columns.values()))
    total = 0
    try:
        for fn in spec.files:
            local = hf_hub_download(spec.hf_id, fn, repo_type="dataset", token=token,
                                    cache_dir=str(cache))
            rows = _file_rows(Path(local))
            if spec.max_rows and len(rows) > spec.max_rows:
                rows = random.Random(seed).sample(rows, spec.max_rows)
            total += _write(_project(rows, spec), keep, out / f"default__{Path(fn).stem}.parquet")
    finally:
        shutil.rmtree(cache, ignore_errors=True)
    return total, out


def fetch_dataset(spec: DatasetSpec, out_dir: Path, token: str | None, seed: int = 42) -> FetchResult:
    out_dir = Path(out_dir)
    if "asr" in spec.kind:
        return FetchResult(spec.name, "skipped", 0, None, "audio – run ASR off-server")
    if spec.source == "web":
        return FetchResult(spec.name, "skipped", 0, None, "web source – not fetched here")
    out = out_dir / spec.name
    try:
        check_disk(10)
        keep = list(dict.fromkeys(spec.columns.values()))
        if spec.files:
            total, _ = _fetch_files(spec, out, token, seed)
        else:
            total = 0
            for config, split in _resolve(spec, token):
                check_disk(10)
                if spec.sample_mode == "download" and spec.max_rows:
                    rows = _download_sample(spec, split, token, seed, out_dir / ".dl_tmp" / spec.name)
                    total += _write(_project(rows, spec), keep, out / f"{config}__{split}.parquet")
                    continue
                it = _iter_rows(spec, config, split, token, seed, spec.max_rows)
                if spec.max_rows:
                    it = islice(it, spec.max_rows)
                total += _write(_project(it, spec), keep, out / f"{config}__{split}.parquet")
        return FetchResult(spec.name, "ok", total, out, "")
    except GatedRepoError as e:
        return FetchResult(spec.name, "gated", 0, None, f"gated: {e}"[:300])
    except DiskSpaceError as e:
        return FetchResult(spec.name, "error", 0, None, f"disk: {e}")
    except RepositoryNotFoundError as e:
        return FetchResult(spec.name, "error", 0, None, f"not found: {e}"[:300])
    except Exception as e:  # one dataset failing must not stop the others
        return FetchResult(spec.name, "error", 0, None, f"{type(e).__name__}: {e}"[:300])


def fetch_all(out_dir: str | Path = "data/raw", only: list[str] | None = None,
              registry_path: str = "configs/datasets.yaml", seed: int = 42,
              token: str | None = None) -> list[FetchResult]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    token = token or load_token()
    specs = load_registry(registry_path)
    names = only or list(specs)
    results = []
    for n in names:
        if n not in specs:
            results.append(FetchResult(n, "error", 0, None, "unknown dataset"))
            continue
        r = fetch_dataset(specs[n], out_dir, token, seed)
        print(f"{r.name}: {r.status} rows={r.rows} {r.message}", flush=True)
        results.append(r)
    mp = out_dir / "manifest.json"
    entries = {r.name: {**asdict(r), "path": str(r.path) if r.path else None} for r in results}
    if only and mp.exists():  # partial run: keep earlier entries
        old = {e["name"]: e for e in json.loads(mp.read_text(encoding="utf-8"))}
        entries = {**old, **entries}
    mp.write_text(json.dumps(list(entries.values()), ensure_ascii=False, indent=2), encoding="utf-8")
    return results
