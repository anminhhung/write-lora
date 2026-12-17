"""Dataset registry: loads configs/datasets.yaml into DatasetSpec objects."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import yaml

DOMAINS = {"chung", "y_te", "tai_chinh", "kinh_te", "sales", "cskh", "telecom", "phap_ly"}
KINDS = {"pair", "clean", "noisy", "asr", "lexicon", "eval"}
COMMERCIAL_LICENSES = {"apache-2.0", "mit", "cc-by-4.0", "cc-by-sa-4.0"}


@dataclass
class DatasetSpec:
    name: str
    source: Literal["hf", "web"]
    hf_id: str | None
    configs: list[str]
    splits: list[str]
    files: list[str] | None
    kind: list[str]
    domain: str | dict[str, str]
    columns: dict[str, str]
    max_rows: int | None
    license: str
    gated: bool
    commercial_ok: bool
    url: str | None = None
    sample_mode: str = "stream"  # "stream" (shuffle buffer) | "download" (uniform over all parquet shards)


def is_commercial_ok(license: str) -> bool:
    return license.strip().lower() in COMMERCIAL_LICENSES


def _domains(d) -> set[str]:
    return set(d.values()) if isinstance(d, dict) else {d}


def load_registry(path: str | Path = "configs/datasets.yaml") -> dict[str, DatasetSpec]:
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    out: dict[str, DatasetSpec] = {}
    for name, d in raw.items():
        if name in out:
            raise ValueError(f"duplicate dataset {name}")
        kind = list(d["kind"])
        if not kind or not set(kind) <= KINDS:
            raise ValueError(f"{name}: bad kind {kind}")
        if not _domains(d["domain"]) <= DOMAINS:
            raise ValueError(f"{name}: bad domain {d['domain']}")
        source = d.get("source", "hf")
        if source not in ("hf", "web"):
            raise ValueError(f"{name}: bad source {source}")
        if source == "hf" and not d.get("hf_id"):
            raise ValueError(f"{name}: hf source needs hf_id")
        sample_mode = d.get("sample_mode", "stream")
        if sample_mode not in ("stream", "download"):
            raise ValueError(f"{name}: bad sample_mode {sample_mode}")
        lic = str(d["license"])
        out[name] = DatasetSpec(
            name=name,
            source=source,
            hf_id=d.get("hf_id"),
            configs=list(d.get("configs") or []),
            splits=list(d.get("splits") or []),
            files=list(d["files"]) if d.get("files") else None,
            kind=kind,
            domain=d["domain"],
            columns=dict(d.get("columns") or {}),
            max_rows=d.get("max_rows"),
            license=lic,
            gated=bool(d.get("gated", False)),
            commercial_ok=is_commercial_ok(lic),
            url=d.get("url"),
            sample_mode=sample_mode,
        )
    return out
