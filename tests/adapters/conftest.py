import json
from collections import defaultdict
from pathlib import Path

import pytest

from vrw.registry import load_registry

FIX = Path(__file__).parent.parent / "fixtures"
REG = load_registry()


def fixture_rows(name):
    return [json.loads(l) for l in (FIX / f"{name}.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]


@pytest.fixture
def adapt(tmp_path):
    """adapt(name, rows=None) -> list[Record] using the fixture (or given rows) as the raw dir."""
    from vrw.adapters import ADAPTERS

    def run(name, rows=None):
        rows = fixture_rows(name) if rows is None else rows
        by = defaultdict(list)
        for r in rows:
            by[r.get("_split", "train")].append(r)
        import shutil
        d = tmp_path / name
        shutil.rmtree(d, ignore_errors=True)
        d.mkdir()
        for sp, rs in by.items():
            (d / f"default__{sp}.jsonl").write_text(
                "\n".join(json.dumps(r, ensure_ascii=False) for r in rs), encoding="utf-8")
        return list(ADAPTERS[name](REG[name], d))

    return run
