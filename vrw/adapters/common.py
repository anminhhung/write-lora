"""Shared helpers for source adapters."""
from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Iterator

import pyarrow.parquet as pq

from vrw.record import Record
from vrw.registry import DatasetSpec
from vrw.text import normalize_text, segment

MAX_SEGS_PER_DOC = 3     # long documents: keep a random <=3 segments (diversity + disk)
PARAGRAPH_P = 0.10       # share of 300-word chunks kept whole as "paragraph"
SEG_WORDS, PARA_WORDS = 120, 300


def iter_rows(raw_dir: Path, only: str | None = None) -> Iterator[tuple[str, int, dict]]:
    """Yield (split, row_index, row) for every parquet/jsonl file in raw_dir.

    Files are named ``<config>__<split>.<ext>``; files are read in sorted order and the row
    index restarts per file. `only` keeps files whose name contains it.
    """
    raw_dir = Path(raw_dir)
    for f in sorted(raw_dir.glob("*.parquet")) + sorted(raw_dir.glob("*.jsonl")):
        if only and only not in f.name:
            continue
        split = f.stem.split("__", 1)[-1]
        if f.suffix == ".parquet":
            i = 0
            for batch in pq.ParquetFile(f).iter_batches(batch_size=2000):
                for row in batch.to_pylist():
                    yield split, i, row
                    i += 1
        else:
            with f.open(encoding="utf-8") as fh:
                for i, line in enumerate(l for l in fh if l.strip()):
                    yield split, i, json.loads(line)


def n_files(raw_dir: Path) -> int:
    raw_dir = Path(raw_dir)
    return len(list(raw_dir.glob("*.parquet"))) + len(list(raw_dir.glob("*.jsonl")))


def default_doc_id(spec: DatasetSpec, raw_dir: Path, split: str, idx: int, multi: bool | None = None) -> str:
    multi = n_files(raw_dir) > 1 if multi is None else multi
    return f"{spec.name}:{split}:{idx}" if multi else f"{spec.name}:{idx}"


def domain_for(spec: DatasetSpec, label=None) -> str:
    if isinstance(spec.domain, dict):
        return spec.domain.get(str(label), spec.domain["*"])
    return spec.domain


def make(spec: DatasetSpec, doc_id: str, seg_idx: int, kind: str, domain: str, *, text=None, src=None,
         tgt=None, granularity: str = "segment", **meta) -> Record:
    return Record(
        id=f"{spec.name}:{doc_id}:{seg_idx}", source=spec.name, domain=domain, kind=kind,
        text=text, src=src, tgt=tgt, license=spec.license, commercial_ok=spec.commercial_ok,
        meta={"doc_id": doc_id, "granularity": granularity, **meta},
    )


def split_units(text: str, rng: random.Random, max_segs: int | None = MAX_SEGS_PER_DOC
                ) -> list[tuple[str, str]]:
    """Cut a document into (text, granularity) units.

    The document is first cut into <=300-word chunks; each chunk is kept whole as a
    "paragraph" with probability PARAGRAPH_P, otherwise cut into <=120-word segments.
    If max_segs is set, a random subset (original order kept) is returned.
    """
    units: list[tuple[str, str]] = []
    for chunk in segment(text, PARA_WORDS):
        if len(chunk.split()) > SEG_WORDS and rng.random() < PARAGRAPH_P:
            units.append((chunk, "paragraph"))
        else:
            units += [(s, "segment") for s in segment(chunk, SEG_WORDS)]
    if max_segs and len(units) > max_segs:
        keep = sorted(rng.sample(range(len(units)), max_segs))
        units = [units[i] for i in keep]
    return units


def doc_rng(spec: DatasetSpec, doc_id: str) -> random.Random:
    return random.Random(f"{spec.name}|{doc_id}")  # str seeds are deterministic across runs


def clean_doc_records(spec: DatasetSpec, doc_id: str, texts: list[tuple[str, dict]], domain: str,
                      kind: str = "clean", max_segs: int | None = MAX_SEGS_PER_DOC,
                      normalize=None, post=None) -> Iterator[Record]:
    """texts = [(raw_text, extra_meta)]; segments of all texts share doc_id, running seg index.

    normalize(raw, extra) -> str replaces normalize_text; post(unit) -> str is applied per segment
    (empty result drops the segment).
    """
    rng = doc_rng(spec, doc_id)
    k = 0
    for raw, extra in texts:
        t = normalize(raw or "", extra) if normalize else normalize_text(raw or "")
        if not t:
            continue
        for u, gran in split_units(t, rng, max_segs):
            if post:
                u = post(u)
                if not u:
                    continue
            yield make(spec, doc_id, k, kind, domain, text=u, granularity=gran, **extra)
            k += 1
