"""CLI: python -m vrw.cli fetch|adapt [--only a,b] | peek <name> -n N | clean | glossary | noise-demo | confusions
| build-sft [--commercial-only] [--force-tests]"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

from vrw import fetch


def adapt(raw: str, out: str, only: list[str] | None = None) -> int:
    from vrw.adapters import ADAPTERS
    from vrw.record import write_jsonl
    from vrw.registry import load_registry

    reg = load_registry()
    rc = 0
    for name in only or list(ADAPTERS):
        d = Path(raw) / name
        if name not in ADAPTERS or name not in reg or not d.exists():
            print(f"{name}: skipped (no adapter or no raw data)")
            rc = 1 if only else rc
            continue
        n = write_jsonl(Path(out) / f"{name}.jsonl", ADAPTERS[name](reg[name], d))
        print(f"{name}: {n} records", flush=True)
    return rc


def peek(interim: str, name: str, n: int, seed: int) -> int:
    path = Path(interim) / f"{name}.jsonl"
    lines = path.read_text(encoding="utf-8").splitlines()
    for line in random.Random(seed).sample(lines, min(n, len(lines))):
        r = json.loads(line)
        meta = {k: v for k, v in r["meta"].items() if k != "entities"}
        print(f"--- {r['id']} [{r['kind']}/{r['domain']}] {meta}")
        for k in ("text", "src", "tgt"):
            if r[k] is not None:
                print(f"{k}: {r[k]}")
    return 0


def clean(interim: str, out: str, reports: str, workers: int, dropped_dir: str | None = None) -> int:
    """interim/*.jsonl -> clean/*.jsonl: filters, cross-source dedup per domain, decontamination."""
    import time
    from collections import Counter, defaultdict

    from vrw.dedup import decontaminate_with_stats, dedup_with_stats
    from vrw.filters import filter_clean, filter_noisy, filter_pair
    from vrw.record import read_jsonl, write_jsonl
    from vrw.registry import load_registry

    t0 = time.time()
    order = [n for n in load_registry() if (Path(interim) / f"{n}.jsonl").exists()]
    stats = {n: {"in": 0, "out": 0, "dropped": Counter()} for n in order}
    dropped_log: dict[str, list] = defaultdict(list)  # source -> [(reason, record)] (sampled)

    def drop(r, reason):
        stats[r.source]["dropped"][reason] += 1
        if len(dropped_log[(r.source, reason)]) < 30:
            dropped_log[(r.source, reason)].append(r)

    tests, survivors = [], []
    for n in order:
        for r in read_jsonl(Path(interim) / f"{n}.jsonl"):
            stats[n]["in"] += 1
            if r.meta.get("split") == "test":  # eval sources pass through untouched
                tests.append(r)
                continue
            ok, why = {"clean": lambda x: filter_clean(x), "noisy": filter_noisy,
                       "pair": filter_pair}[r.kind](r)
            if ok:
                survivors.append(r)
            else:
                drop(r, why)
        print(f"{n}: loaded+filtered ({time.time() - t0:.0f}s)", flush=True)

    groups = defaultdict(list)  # (domain, key) -> records in registry order
    for r in survivors:
        groups[(r.domain, "tgt" if r.kind == "pair" else "text")].append(r)
    deduped = set()
    for (dom, key), rs in sorted(groups.items()):
        kept, dropped = dedup_with_stats(rs, key, workers=workers)
        for r, why in dropped:
            drop(r, why)
        deduped.update(id(r) for r in kept)
        print(f"dedup {dom}/{key}: {len(rs)} -> {len(kept)} ({time.time() - t0:.0f}s)", flush=True)
    survivors = [r for r in survivors if id(r) in deduped]  # keeps registry order

    survivors, hit = decontaminate_with_stats(survivors, tests)
    for r in hit:
        drop(r, "decontam")

    by_src = defaultdict(list)
    for r in survivors:
        by_src[r.source].append(r)
    for r in tests:
        by_src[r.source].append(r)
    by_dom = Counter()
    for n in order:
        stats[n]["out"] = write_jsonl(Path(out) / f"{n}.jsonl", by_src[n])
        for r in by_src[n]:
            by_dom[r.domain] += 1
    rep = {n: {"in": s["in"], "out": s["out"], "dropped": dict(s["dropped"]),
               "loss_pct": round(100 * (1 - s["out"] / s["in"]), 1) if s["in"] else 0.0}
           for n, s in stats.items()}
    rp = Path(reports)
    rp.mkdir(parents=True, exist_ok=True)
    (rp / "filter_stats.json").write_text(
        json.dumps({"sources": rep, "domain_out": dict(by_dom), "seconds": round(time.time() - t0)},
                   ensure_ascii=False, indent=2), encoding="utf-8")
    if dropped_dir:  # up to 30 examples per (source, reason), for manual review
        d = Path(dropped_dir)
        d.mkdir(parents=True, exist_ok=True)
        for old in d.glob("*.jsonl"):  # drop stale samples from earlier runs / removed sources
            old.unlink()
        for (src, reason), rs in dropped_log.items():
            write_jsonl(d / f"{src}.{reason}.jsonl", rs)
    print(f"done in {time.time() - t0:.0f}s", flush=True)
    return 0


def noise_demo(clean_dir: str, glossary_dir: str, profiles: str, profile: str, n: int, seed: int,
               max_words: int) -> int:
    """Print n noised samples from data/clean (kind=clean records) for eyeballing."""
    from vrw.noise.inject import NoiseInjector, load_injector_glossary
    from vrw.text import _units

    rng = random.Random(seed)
    files = sorted(Path(clean_dir).glob("*.jsonl"))
    pool = []
    for f in files:  # reservoir of up to 4n candidate texts per clean source
        res, seen = [], 0
        with f.open(encoding="utf-8") as fh:
            for line in fh:
                if '"kind": "clean"' not in line:
                    continue
                seen += 1
                if len(res) < 4 * n:
                    res.append(line)
                elif (j := rng.randrange(seen)) < 4 * n:
                    res[j] = line
        pool.extend(res)
    rng.shuffle(pool)
    inj = NoiseInjector(profiles, load_injector_glossary(glossary_dir), None, seed)
    shown = 0
    for line in pool:
        if shown >= n:
            break
        r = json.loads(line)
        text, words = "", 0
        for u in _units(r["text"]):  # keep samples short enough to read
            if words and words + len(u.split()) > max_words:
                break
            text, words = text + u, words + len(u.split())
        text = text.strip()
        s = inj.inject(text, r["domain"], profile)
        if s is None:
            continue
        shown += 1
        print(f"--- [{r['domain']}/{r['source']}] n_edits={s.n_edits} ops={','.join(s.ops)}")
        print(f"tgt: {s.tgt}")
        print(f"src: {s.src}")
    return 0


# real-error pair sources for confusion mining (R34): excludes synthetic generators and test/dev sets
CONFUSION_SOURCES = ["vilexnorm", "coung21", "teencode_216k", "votrongtinh_spell"]


def confusions(clean_dir: str, sources: list[str], out: str, report: str, min_count: int, top: int) -> int:
    from vrw.noise.confusions import mine_confusions_multi, save_confusions
    from vrw.record import read_jsonl

    def pairs(name):
        n = 0
        for r in read_jsonl(Path(clean_dir) / f"{name}.jsonl"):
            if r.kind == "pair" and r.meta.get("split") not in ("test", "dev") and r.src and r.tgt:
                n += 1
                yield r.src, r.tgt
        print(f"{name}: {n} train pairs", flush=True)

    conf = mine_confusions_multi({n: pairs(n) for n in sources}, min_count=min_count)
    save_confusions(conf, out)
    flat = sorted(((sum(c.values()), k, c) for k, c in conf.items()), reverse=True)
    lines = [f"# Top {top} mined confusions ({len(conf)} keys, min_count={min_count})", "",
             "| # | correct | noisy forms (count) | total |", "|--|--|--|--|"]
    for i, (tot, k, c) in enumerate(flat[:top], 1):
        lines.append(f"| {i} | {k} | {', '.join(f'{f} ({n})' for f, n in c.most_common(6))} | {tot} |")
    Path(report).parent.mkdir(parents=True, exist_ok=True)
    Path(report).write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"{len(conf)} keys -> {out}; top {top} -> {report}")
    return 0


def build_sft(config: str, seed: int, commercial_only: bool, force_tests: bool, out: str | None) -> int:
    """data/clean -> data/sft/{train,dev,test_*}.jsonl + test_hashes.txt + data/reports/data_card.md.
    Existing test files are frozen: they are reused (doc hold-out + decontamination) unless --force-tests."""
    from vrw.sft.mix import (MixConfig, build_mix_with_stats, load_frozen_tests, verify_test_hashes,
                             write_splits)

    cfg = MixConfig.from_yaml(config)
    cfg.commercial_only = commercial_only
    out_dir = Path(out or cfg.paths["out"])
    frozen = None
    if list(out_dir.glob("test_*.jsonl")) and not force_tests:
        if not verify_test_hashes(out_dir):
            print(f"frozen test sets in {out_dir} are missing or do not match test_hashes.txt; "
                  f"refusing to continue (restore them, or regenerate with --force-tests before any baseline)")
            return 1
        frozen = load_frozen_tests(out_dir)
        print(f"reusing {len(frozen)} frozen test sets from {out_dir}")
    splits, info = build_mix_with_stats(cfg, seed, frozen_tests=frozen)
    rep = write_splits(splits, out_dir, cfg.paths["reports"], seed, info, force_tests=force_tests,
                       tag_dropout=cfg.tag_dropout)
    for name, d in rep["splits"].items():
        print(f"{name}: {d['n']}")
    print(f"data card -> {Path(cfg.paths['reports']) / 'data_card.md'}")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="vrw")
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("fetch")
    f.add_argument("--only", default=None, help="comma-separated dataset names")
    f.add_argument("--out", default="data/raw")
    ad = sub.add_parser("adapt")
    ad.add_argument("--only", default=None, help="comma-separated dataset names")
    ad.add_argument("--raw", default="data/raw")
    ad.add_argument("--out", default="data/interim")
    pk = sub.add_parser("peek")
    pk.add_argument("name")
    pk.add_argument("-n", type=int, default=20)
    pk.add_argument("--seed", type=int, default=42)
    pk.add_argument("--interim", default="data/interim")
    cl = sub.add_parser("clean")
    cl.add_argument("--interim", default="data/interim")
    cl.add_argument("--out", default="data/clean")
    cl.add_argument("--reports", default="data/reports")
    cl.add_argument("--workers", type=int, default=12)
    cl.add_argument("--dropped-dir", default="data/reports/dropped_samples")
    gl = sub.add_parser("glossary")
    gl.add_argument("--clean", default="data/clean")
    gl.add_argument("--lexicon", default="data/raw")
    gl.add_argument("--out", default="data/glossary")
    gl.add_argument("--only", default=None, help="comma-separated domains")
    nd = sub.add_parser("noise-demo")
    nd.add_argument("--n", type=int, default=50)
    nd.add_argument("--profile", default="llm")
    nd.add_argument("--seed", type=int, default=42)
    nd.add_argument("--max-words", type=int, default=40)
    nd.add_argument("--clean", default="data/clean")
    nd.add_argument("--glossary", default="data/glossary")
    nd.add_argument("--profiles", default="configs/noise_profiles.yaml")
    cf = sub.add_parser("confusions")
    cf.add_argument("--clean", default="data/clean")
    cf.add_argument("--sources", default=",".join(CONFUSION_SOURCES))
    cf.add_argument("--out", default="data/pairs/confusions.json")
    cf.add_argument("--report", default="data/reports/confusions_top.md")
    cf.add_argument("--min-count", type=int, default=3)
    cf.add_argument("--top", type=int, default=50)
    bs = sub.add_parser("build-sft")
    bs.add_argument("--config", default="configs/mix.yaml")
    bs.add_argument("--seed", type=int, default=42)
    bs.add_argument("--commercial-only", action="store_true")
    bs.add_argument("--force-tests", action="store_true", help="regenerate frozen test sets (only before baselines)")
    bs.add_argument("--out", default=None, help="default: paths.out in the config")
    ev = sub.add_parser("eval-preds", help="recompute eval metrics from a saved preds.jsonl (no model)")
    ev.add_argument("--preds", required=True)
    ev.add_argument("--run-name", required=True)
    ev.add_argument("--out", default="outputs/eval")
    ev.add_argument("--glossary", default="data/glossary")
    a = ap.parse_args(argv)
    if a.cmd == "eval-preds":
        from vrw.eval.run import eval_preds
        res = eval_preds(Path(a.preds), a.run_name, Path(a.out), a.glossary)
        for t, m in res.items():
            print(t, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in m.items() if k != "by_domain"})
        return 0
    if a.cmd == "build-sft":
        return build_sft(a.config, a.seed, a.commercial_only, a.force_tests, a.out)
    if a.cmd == "confusions":
        return confusions(a.clean, [x for x in a.sources.split(",") if x], a.out, a.report, a.min_count, a.top)
    if a.cmd == "noise-demo":
        return noise_demo(a.clean, a.glossary, a.profiles, a.profile, a.n, a.seed, a.max_words)
    if a.cmd == "glossary":
        from vrw import glossary
        return glossary.run(a.clean, a.lexicon, a.out, [x for x in a.only.split(",") if x] if a.only else None)
    if a.cmd == "adapt":
        return adapt(a.raw, a.out, [x for x in a.only.split(",") if x] if a.only else None)
    if a.cmd == "peek":
        return peek(a.interim, a.name, a.n, a.seed)
    if a.cmd == "clean":
        return clean(a.interim, a.out, a.reports, a.workers, a.dropped_dir)
    if a.cmd == "fetch":
        only = [x for x in a.only.split(",") if x] if a.only else None
        res = fetch.fetch_all(a.out, only)
        return 0 if all(r.status != "error" for r in res) else 1
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
