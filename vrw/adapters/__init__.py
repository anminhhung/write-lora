"""Source adapters: raw dataset dir -> Iterator[Record]. ADAPTERS maps registry name -> adapter."""
from __future__ import annotations

from pathlib import Path
from typing import Callable, Iterator

from vrw.adapters import finance, medical, news, pairs, sales
from vrw.record import Record
from vrw.registry import DatasetSpec

Adapter = Callable[[DatasetSpec, Path], Iterator[Record]]

ADAPTERS: dict[str, Adapter] = {}
for _m in (pairs, news, medical, finance, sales):
    ADAPTERS.update(_m.ADAPTERS)
