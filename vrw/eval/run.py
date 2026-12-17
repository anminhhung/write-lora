"""Eval runner: predict on frozen test sets, save raw preds, compute metrics + worst samples."""
from __future__ import annotations

import json
import logging
from collections import defaultdict
from pathlib import Path
from typing import Callable

from vrw.eval.metrics import sample_cer, score
from vrw.text import normalize_text

CHUNK = 64
N_WORST = 50
UNK = "<unk>"


def _read(path: Path, limit: int | None) -> list[dict]:
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
                if limit and len(rows) >= limit:
                    break
    return rows


def _resolve(test_dir: Path, names: list[str] | None) -> dict[str, Path]:
    if names is None:
        return {p.stem: p for p in sorted(test_dir.glob("test_*.jsonl"))}
    out = {}
    for n in names:
        stem = n if n == "dev" or n.startswith("test_") else f"test_{n}"
        p = test_dir / f"{stem}.jsonl"
        if not p.exists():
            raise FileNotFoundError(p)
        out[stem] = p
    return out


def _load_glossary(glossary_dir):
    if glossary_dir is None:
        return None
    if not Path(glossary_dir).exists():
        logging.warning("glossary dir %s missing; term_accuracy will be None", glossary_dir)
        return None
    from vrw.noise.inject import load_injector_glossary
    return load_injector_glossary(glossary_dir)


def evaluate_preds(rows: list[dict], glossary=None) -> tuple[dict, list[dict]]:
    """rows: {test, id, domain, src, hyp, ref}. Returns ({test: {...metrics, n, n_skipped_unk, by_domain}}, worst).

    Rows whose ref contains "<unk>" are skipped (R42); `n` counts scored rows only."""
    by_test: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        by_test[r["test"]].append(r)

    def sc(rs):
        return score([r["src"] for r in rs], [r["hyp"] for r in rs], [r["ref"] for r in rs],
                     glossary=glossary, domains=[r["domain"] for r in rs])

    result, worst = {}, []
    for t, rs_all in by_test.items():
        # R42: refs with a literal "<unk>" (ASR transcripts) are unscorable -> excluded and counted.
        rs = [r for r in rs_all if UNK not in r["ref"]]
        if not rs:
            result[t] = {"n": 0, "n_skipped_unk": len(rs_all), "by_domain": {}}
            continue
        m = sc(rs)
        m["n"] = len(rs)
        m["n_skipped_unk"] = len(rs_all) - len(rs)
        by_dom: dict[str, list[dict]] = defaultdict(list)
        for r in rs:
            by_dom[r["domain"]].append(r)
        m["by_domain"] = {d: {**sc(x), "n": len(x)} for d, x in sorted(by_dom.items())}
        result[t] = m
        scored = sorted(((sample_cer(normalize_text(r["hyp"]), normalize_text(r["ref"])), r) for r in rs),
                        key=lambda x: -x[0])
        worst += [{"test": t, "id": r["id"], "domain": r["domain"], "cer": c,
                   "src": r["src"], "hyp": r["hyp"], "ref": r["ref"]} for c, r in scored[:N_WORST]]
    return result, worst


def _write(out: Path, run_name: str, rows: list[dict], glossary) -> dict:
    result, worst = evaluate_preds(rows, glossary)
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{run_name}.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    with open(out / f"{run_name}.worst.jsonl", "w", encoding="utf-8") as f:
        for w in worst:
            f.write(json.dumps(w, ensure_ascii=False) + "\n")
    return result


def run_eval(predict_fn: Callable[[list[dict]], list[str]], test_dir: Path, out: Path,
             test_names: list[str] | None = None, limit: int | None = None,
             run_name: str = "run", glossary_dir: str | Path | None = "data/glossary") -> dict:
    """`out` is the output directory (e.g. outputs/eval); writes <run_name>.{json,worst.jsonl,preds.jsonl}.
    predict_fn gets chunks of <=64 dicts {id, messages (no assistant turn), src, domain}."""
    test_dir, out = Path(test_dir), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for name, path in _resolve(test_dir, test_names).items():
        recs = _read(path, limit)
        for i in range(0, len(recs), CHUNK):
            chunk = recs[i:i + CHUNK]
            items = [{"id": r["id"], "messages": [m for m in r["messages"] if m["role"] != "assistant"],
                      "src": r["src"], "domain": r["domain"]} for r in chunk]
            hyps = predict_fn(items)
            if len(hyps) != len(items):
                raise ValueError(f"predict_fn returned {len(hyps)} outputs for {len(items)} inputs")
            for r, h in zip(chunk, hyps):
                rows.append({"test": name, "id": r["id"], "domain": r["domain"], "src": r["src"],
                             "hyp": h, "ref": r["tgt"]})
    with open(out / f"{run_name}.preds.jsonl", "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    return _write(out, run_name, rows, _load_glossary(glossary_dir))


def eval_preds(preds: Path, run_name: str, out: Path = Path("outputs/eval"),
               glossary_dir: str | Path | None = "data/glossary") -> dict:
    rows = _read(Path(preds), None)
    return _write(Path(out), run_name, rows, _load_glossary(glossary_dir))
