"""Shared record type + JSONL IO used by every pipeline stage."""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Iterable, Iterator, Literal


@dataclass
class Record:
    id: str
    source: str
    domain: str
    kind: Literal["pair", "clean", "noisy"]
    text: str | None = None
    src: str | None = None
    tgt: str | None = None
    license: str = "unknown"
    commercial_ok: bool = False
    meta: dict = field(default_factory=dict)


def write_jsonl(path: str | Path, records: Iterable[Record]) -> int:
    """Write records as UTF-8 JSONL (no ASCII escaping). Returns number written."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with path.open("w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(asdict(r), ensure_ascii=False) + "\n")
            n += 1
    return n


def read_jsonl(path: str | Path) -> Iterator[Record]:
    with Path(path).open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield Record(**json.loads(line))
