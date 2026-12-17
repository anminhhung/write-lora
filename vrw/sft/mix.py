"""SFT mix builder: doc-level hold-out splits, group/domain mix, noise injection, decontamination,
chat-format rendering and the data card (Task 11; configs/mix.yaml)."""
from __future__ import annotations

import hashlib
import json
import math
import random
import re
import time
import unicodedata
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Callable, Iterator

import yaml

from vrw.glossary import DOMAINS
from vrw.record import Record, read_jsonl

SYSTEM_PROMPT = ("Bạn là công cụ sửa lỗi chính tả và chuẩn hoá thuật ngữ tiếng Việt. "
                 "Chỉ trả về văn bản đã sửa, không giải thích. Giữ nguyên nghĩa, số liệu, tên riêng.")
GROUPS = ("pair_general", "asr_real", "synthetic_domain", "identity")
PARAGRAPH_WORDS = 120


# ------------------------------------------------------------------------------------ config
@dataclass
class MixConfig:
    total_train: int
    groups: dict
    pair_sources: dict
    domain_shares: dict
    max_reuse: dict
    holdout: dict
    fixed_tests: dict
    pair_dev_sources: list
    paths: dict
    asr_sources: list = field(default_factory=list)
    profiles: dict | None = None
    paragraph_share: float = 0.10
    tag_dropout: float = 0.3
    max_tokens: int = 1024
    decontam_ngram: int = 8
    pool_cap: int = 150000
    commercial_only: bool = False

    @classmethod
    def from_yaml(cls, path: str | Path) -> "MixConfig":
        d = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
        names = {f.name for f in fields(cls)}
        unknown = set(d) - names
        if unknown:
            raise ValueError(f"unknown mix.yaml keys: {sorted(unknown)}")
        return cls(**d)


# ------------------------------------------------------------------------------------ helpers
def is_paragraph(text: str) -> bool:
    """R14 paragraph sample: contains a newline or has more than 120 words."""
    return "\n" in text or len(text.split()) > PARAGRAPH_WORDS


def sample_seed(*parts) -> int:
    return int(hashlib.sha256(":".join(map(str, parts)).encode()).hexdigest()[:16], 16)


def waterfill(total: int, weights: dict[str, float], caps: dict[str, float]) -> dict[str, int]:
    """Split `total` proportionally to weights, each key capped; overflow goes to the others.
    Integer result (largest remainder); sums to min(total, sum(caps))."""
    caps = {k: max(0, int(min(caps[k], 2**62))) for k in weights}
    active = {k for k, w in weights.items() if w > 0 and caps[k] > 0}
    share: dict[str, float] = {k: 0.0 for k in weights}
    remaining = float(total)
    while active and remaining > 0:
        w_sum = sum(weights[k] for k in active)
        over = {k for k in active if remaining * weights[k] / w_sum >= caps[k]}
        if not over:
            for k in active:
                share[k] = remaining * weights[k] / w_sum
            break
        for k in over:
            share[k] = caps[k]
            remaining -= caps[k]
        active -= over
    out = {k: min(int(v), caps[k]) for k, v in share.items()}
    short = min(total, sum(caps.values())) - sum(out.values())
    order = sorted(weights, key=lambda k: (-(share[k] - int(share[k])), -weights[k], k))
    while short > 0:
        moved = False
        for k in order:
            if short and out[k] < caps[k] and weights[k] > 0:
                out[k] += 1
                short -= 1
                moved = True
        if not moved:
            break
    return out


def fill(total: int, weights: dict[str, float], caps: dict[str, float],
         produce: Callable[[str, int], list], first: dict[str, int] | None = None) -> dict[str, list]:
    """Draw `total` items from per-key producers in proportion to weights. A producer that returns
    fewer than asked is exhausted; its shortfall is redistributed over the remaining keys."""
    got: dict[str, list] = {k: [] for k in weights}
    dead: set[str] = set()
    plan = first
    while True:
        need = total - sum(len(v) for v in got.values())
        live = {k: w for k, w in weights.items() if k not in dead and w > 0 and caps[k] - len(got[k]) > 0}
        if need <= 0 or not live:
            return got
        alloc = plan or waterfill(need, live, {k: caps[k] - len(got[k]) for k in live})
        plan = None
        for k, n in alloc.items():
            if n > 0 and k in live:
                out = produce(k, n)
                got[k].extend(out)
                if len(out) < n:
                    dead.add(k)


# ------------------------------------------------------------------------------------ decontam
def _fold_table() -> dict[int, str]:
    tab = {ord("đ"): "d", ord("Đ"): "d"}
    for cp in range(0xC0, 0x1EFF + 1):
        c = chr(cp)
        base = "".join(x for x in unicodedata.normalize("NFD", c) if unicodedata.category(x) != "Mn")
        if base != c and len(base) == 1:
            tab[cp] = base.lower()
    return tab


_FOLD = _fold_table()
_W_RE = re.compile(r"\w+")


def fold_words(s: str) -> list[str]:
    """Lowercase, diacritic-free word list (so tone style / missing diacritics still match)."""
    return _W_RE.findall(unicodedata.normalize("NFC", s).translate(_FOLD).lower())


class ContamChecker:
    """Train-vs-test leakage: any shared word n-gram (diacritic-folded) or full-text equality,
    on any of src/tgt/text (equivalent to vrw.dedup.decontaminate_with_stats, but incremental)."""

    def __init__(self, tests: list[Record], n: int = 8):
        self.n = n
        self.grams: set[int] = set()
        self.full: set[str] = set()
        for t in tests:
            for s in (t.src, t.tgt, t.text):
                if s:
                    self.add(s)

    def add(self, s: str) -> None:
        w = fold_words(s)
        self.full.add(" ".join(w))
        self.grams.update(hash(tuple(w[i:i + self.n])) for i in range(len(w) - self.n + 1))

    def hit(self, *texts: str | None) -> bool:
        for s in texts:
            if not s:
                continue
            w = fold_words(s)
            if " ".join(w) in self.full:
                return True
            if any(hash(tuple(w[i:i + self.n])) in self.grams for i in range(len(w) - self.n + 1)):
                return True
        return False


# ------------------------------------------------------------------------------------ chat format
def to_messages(r: Record, rng: random.Random, tag_dropout: float = 0.3) -> dict:
    """Global Constraints chat format; the domain tag is dropped with probability tag_dropout."""
    user = r.src if rng.random() < tag_dropout else f"[domain: {r.domain}]\n{r.src}"
    return {"messages": [{"role": "system", "content": SYSTEM_PROMPT},
                         {"role": "user", "content": user},
                         {"role": "assistant", "content": r.tgt}]}


def render_chatml(messages: list[dict]) -> str:
    """Exactly what MiniCPM5's chat_template.jinja renders for system/user/assistant with
    enable_thinking=False (empty think block before the answer); verified in tests."""
    out = ["<s>"]
    for m in messages:
        if m["role"] == "assistant":
            out.append(f"<|im_start|>assistant\n<think>\n\n</think>\n\n{m['content'].lstrip(chr(10))}<|im_end|>\n")
        else:
            out.append(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n")
    return "".join(out)


def _render(src: str, tgt: str, domain: str) -> str:  # tagged = longest form, used for the length cap
    return render_chatml([{"role": "system", "content": SYSTEM_PROMPT},
                          {"role": "user", "content": f"[domain: {domain}]\n{src}"},
                          {"role": "assistant", "content": tgt}])


class TokenCounter:
    """Token length of the full rendered sample. Uses tokenizer.json (exact) or, without a
    tokenizer (unit tests only), a chars/3 estimate."""

    def __init__(self, tokenizer_dir: str | None):
        self.tok = None
        if tokenizer_dir:
            from tokenizers import Tokenizer
            p = Path(tokenizer_dir) / "tokenizer.json"
            if not p.exists():
                raise FileNotFoundError(f"{p} missing: hf download openbmb/MiniCPM5-15B-A2.5B "
                                        f"--include 'tokenizer*' --local-dir {tokenizer_dir}")
            self.tok = Tokenizer.from_file(str(p))

    def one(self, src: str, tgt: str, domain: str) -> int:
        s = _render(src, tgt, domain)
        return len(self.tok.encode(s, add_special_tokens=False).ids) if self.tok else len(s) // 3

    def many(self, items: list[tuple[str, str, str]]) -> list[int]:
        ss = [_render(*x) for x in items]
        if not self.tok:
            return [len(s) // 3 for s in ss]
        return [len(e.ids) for e in self.tok.encode_batch(ss, add_special_tokens=False)]


# ------------------------------------------------------------------------------------ loading
@dataclass
class Pools:
    pair_train: dict[str, list[Record]]
    pair_dev: list[Record]
    fixed_tests: dict[str, list[Record]]
    clean: dict[str, list[Record]]  # domain -> clean records (all licenses)


def load_pools(cfg: MixConfig) -> Pools:
    include = set(cfg.pair_sources.get("include") or [])
    fixed = {src: name for name, src in cfg.fixed_tests.items()}
    pair_train, clean = defaultdict(list), defaultdict(list)
    pair_dev, tests = [], defaultdict(list)
    for f in sorted(Path(cfg.paths["clean"]).glob("*.jsonl")):
        for r in read_jsonl(f):
            r.meta.pop("entities", None)
            split = r.meta.get("split")
            if r.kind == "clean" and r.text:
                if split not in ("test", "dev"):
                    clean[r.domain].append(r)
            elif r.kind == "pair" and r.src and r.tgt:
                if split == "test":
                    if r.source in fixed:
                        tests[fixed[r.source]].append(r)
                elif split == "dev":
                    if r.source in cfg.pair_dev_sources:
                        pair_dev.append(r)
                elif r.source in include and r.src != r.tgt:  # identity group is clean text only
                    pair_train[r.source].append(r)
    return Pools(dict(pair_train), pair_dev, dict(tests), dict(clean))


# ------------------------------------------------------------------------------------ holdout
class DocStream:
    """Held-out docs of one domain, consumed in a seeded random order (doc-level split, R11)."""

    def __init__(self, records: list[Record], rng: random.Random, max_frac: float, per_doc: int,
                 frozen_docs: set[str]):
        self.by_doc: dict[str, list[Record]] = defaultdict(list)
        for r in records:
            self.by_doc[r.meta["doc_id"]].append(r)
        docs = sorted(self.by_doc)
        rng.shuffle(docs)
        self.rng = rng
        self.budget = int(max_frac * len(docs))
        self.used = {d for d in docs if d in frozen_docs}
        self.docs = [d for d in docs if d not in frozen_docs]
        self.pos = 0
        self.per_doc = per_doc

    def take(self, n: int, make: Callable[[Record], Record | None],
             keep: Callable[[Record], bool] = lambda r: True) -> list[Record]:
        out: list[Record] = []
        while len(out) < n and self.pos < len(self.docs) and len(self.used) < self.budget:
            d = self.docs[self.pos]
            self.pos += 1
            self.used.add(d)
            recs = self.by_doc[d]
            for r in self.rng.sample(recs, min(self.per_doc, len(recs))):
                if len(out) < n and keep(r) and (s := make(r)) is not None:
                    out.append(s)
        return out


# ------------------------------------------------------------------------------------ builder
class _Builder:
    def __init__(self, cfg: MixConfig, seed: int, frozen: dict[str, list[Record]] | None):
        from vrw.noise.confusions import load_confusions
        from vrw.noise.inject import NoiseInjector, load_injector_glossary

        self.cfg, self.seed, self.frozen = cfg, seed, frozen or {}
        p = cfg.paths
        conf = load_confusions(p["confusions"]) if p.get("confusions") else None
        self.inj = NoiseInjector(p["profiles"], load_injector_glossary(p["glossary"]), confusions=conf, seed=seed)
        prof = cfg.profiles or {k: v["share"] for k, v in self.inj.profiles.items() if v.get("share")}
        self.prof_names, self.prof_w = list(prof), list(prof.values())
        self.tokens = TokenCounter(p.get("tokenizer"))
        self.info: dict = {"seed": seed, "commercial_only": cfg.commercial_only, "profiles": prof,
                           "renormalizations": [], "drops": Counter(), "frozen_tests": bool(frozen)}

    def rng(self, *tag) -> random.Random:
        return random.Random(sample_seed(self.seed, *tag))

    def ok_license(self, r: Record) -> bool:
        return r.commercial_ok or not self.cfg.commercial_only

    # ---- sample makers (return None = rejected, caller draws another record)
    def _finish(self, out: Record) -> Record | None:
        n = self.tokens.one(out.src, out.tgt, out.domain)
        if n > self.cfg.max_tokens:
            self.info["drops"]["too_long"] += 1
            return None
        out.meta["n_tokens"] = n
        return out

    def _base_meta(self, r: Record, group: str) -> dict:
        return {"group": group, "orig_id": r.id, "doc_id": r.meta.get("doc_id", r.id),
                "granularity": r.meta.get("granularity", "segment")}

    def _profile_order(self, rid: str, tag: str) -> list[str]:
        """Per-record weighted permutation of the profiles (draws without replacement in proportion
        to the shares): reuse k of a record gets the k-th profile, so reuses differ in profile while
        the first use is still distributed by the configured shares (R38)."""
        rng = random.Random(sample_seed(self.seed, rid, tag, "profiles"))
        keys = sorted(((rng.random() ** (1.0 / w), n) for n, w in zip(self.prof_names, self.prof_w) if w > 0),
                      reverse=True)
        return [n for _, n in keys]

    def noised(self, r: Record, tag: str, k: int = 0) -> Record | None:
        s = sample_seed(self.seed, r.id, tag, k)
        order = self._profile_order(r.id, tag)
        profile = order[k % len(order)]
        ns = self.inj.inject(r.text, r.domain, profile, seed=s)
        if ns is None:
            self.info["drops"]["inject_none"] += 1
            return None
        meta = self._base_meta(r, "synthetic_domain") | {"profile": profile, "n_edits": ns.n_edits,
                                                         "ops": sorted(set(ns.ops))}
        return self._finish(Record(f"{r.id}|{tag}{k}", r.source, r.domain, "pair", src=ns.src, tgt=ns.tgt,
                                   license=r.license, commercial_ok=r.commercial_ok, meta=meta))

    def identity(self, r: Record, tag: str) -> Record | None:
        meta = self._base_meta(r, "identity") | {"profile": "identity", "n_edits": 0}
        return self._finish(Record(f"{r.id}|{tag}", r.source, r.domain, "pair", src=r.text, tgt=r.text,
                                   license=r.license, commercial_ok=r.commercial_ok, meta=meta))

    def pair(self, r: Record, group: str, k: int = 0) -> Record | None:
        from vrw.eval.align import align_syllables

        meta = self._base_meta(r, group) | {"profile": "pair", "n_edits": len(align_syllables(r.src, r.tgt))}
        for key in ("orig_split", "error_type", "difficulty"):
            if key in r.meta:
                meta[key] = r.meta[key]
        return self._finish(Record(f"{r.id}|p{k}", r.source, r.domain, "pair", src=r.src, tgt=r.tgt,
                                   license=r.license, commercial_ok=r.commercial_ok, meta=meta))

    # ---- mix arithmetic
    def group_targets(self, have_data: dict[str, bool]) -> dict[str, int]:
        g = self.cfg.groups
        present = {k: v for k, v in g.items() if have_data.get(k)}
        for k in g:
            if k not in present and g[k] > 0:
                self.info["renormalizations"].append(
                    f"group {k} ({g[k]:.0%}) has no data -> renormalized proportionally over "
                    f"{', '.join(present)} (R7)")
        tot = sum(present.values())
        shares = {k: v / tot for k, v in present.items()}
        self.info["group_shares"] = shares
        return waterfill(self.cfg.total_train, shares, {k: self.cfg.total_train for k in shares})

    def domain_shares(self, present: list[str]) -> dict[str, float]:
        ds = self.cfg.domain_shares
        miss = [d for d in ds if d not in present and ds[d] > 0]
        msg = (f"synthetic domains without (license-ok) clean text: {', '.join(miss)} "
               f"({sum(ds[d] for d in miss)} of {sum(ds.values())} points) -> renormalized over "
               f"{', '.join(present)}")
        if miss and msg not in self.info["renormalizations"]:
            self.info["renormalizations"].append(msg)
        tot = sum(ds.get(d, 0) for d in present)
        return {d: ds.get(d, 0) / tot for d in present if ds.get(d, 0) > 0}

    # ---- stages
    def holdout(self) -> tuple[dict[str, list[Record]], list[Record], set[str]]:
        cfg, ho = self.cfg, self.cfg.holdout
        clean = self.pools.clean
        present = [d for d in DOMAINS if clean.get(d)]
        frozen_docs = {r.meta.get("doc_id") for v in self.frozen.values() for r in v}
        self.streams = {d: DocStream(clean[d], self.rng("holdout", d), ho["max_doc_frac"],
                                     ho["max_records_per_doc"], frozen_docs) for d in present}
        tests: dict[str, list[Record]] = {}
        if self.frozen:
            tests = {k: v for k, v in self.frozen.items()}
        else:
            for name, recs in sorted(self.pools.fixed_tests.items()):
                tests[f"test_{name}"] = [self._fixed(r) for r in recs]
            for d in present:
                n = ho.get("per_domain", {}).get(d, {}).get("test", ho["test_per_domain"])
                tests[f"test_{d}"] = self.streams[d].take(n, lambda r: self.noised(r, "test"))
        # dev before test_identity: small domains (tai_chinh) must keep their dev share
        # dev candidates are decontaminated against the tests (8-gram + full text) like train
        test_chk = ContamChecker([r for v in tests.values() for r in v], self.cfg.decontam_ngram)

        def dev_ok(r: Record) -> bool:
            if not self.ok_license(r):
                return False
            if test_chk.hit(r.text):
                self.info["drops"]["dev_decontam"] += 1
                return False
            return True

        id_share = self.info["group_shares"].get("identity", 0.0)
        dev: list[Record] = []
        for d in present:
            n = ho.get("per_domain", {}).get(d, {}).get("dev", ho["dev_per_domain"])
            n_id = round(n * id_share)
            dev += self.streams[d].take(n_id, lambda r: self.identity(r, "dev_id"), dev_ok)
            dev += self.streams[d].take(n - n_id, lambda r: self.noised(r, "dev"), dev_ok)
        if not self.frozen:
            w = self.domain_shares(present)
            got = fill(ho["test_identity"], w, {d: math.inf for d in w},
                       lambda d, n: self.streams[d].take(n, lambda r: self.identity(r, "test_id")))
            tests["test_identity"] = [r for d in w for r in got[d]]
        dev += [x for r in self.pools.pair_dev if self.ok_license(r) and (x := self.pair(r, "pair_dev"))]
        # final pass against every test set (test_identity is carved after dev when not frozen)
        test_chk = ContamChecker([r for v in tests.values() for r in v], self.cfg.decontam_ngram)
        kept = [r for r in dev if not test_chk.hit(r.src, r.tgt)]
        self.info["drops"]["dev_decontam"] += len(dev) - len(kept)
        dev = kept
        held = frozen_docs | {doc for s in self.streams.values() for doc in s.used}
        self.info["holdout"] = {d: {"docs": len(set(r.meta["doc_id"] for r in clean[d])),
                                    "held_docs": len(s.used), "budget": s.budget}
                                for d, s in self.streams.items()}
        return tests, dev, held

    def _fixed(self, r: Record) -> Record:
        meta = self._base_meta(r, "fixed_test") | {"profile": "pair", "orig_split": "test"}
        meta["n_tokens"] = self.tokens.one(r.src, r.tgt, r.domain)
        return Record(f"{r.id}|t", r.source, r.domain, "pair", src=r.src, tgt=r.tgt, license=r.license,
                      commercial_ok=r.commercial_ok, meta=meta)

    def pair_group(self, total: int) -> list[Record]:
        ps = self.cfg.pair_sources
        pools = {s: [r for r in rs if self.ok_license(r)] for s, rs in sorted(self.pools.pair_train.items())}
        pools = {s: rs for s, rs in pools.items() if rs}
        ups = ps.get("upsample") or {}
        gens: dict[str, Iterator[Record]] = {}

        def gen(s):
            rs = list(pools[s])
            self.rng("pairs", s).shuffle(rs)
            for k in range(ups.get(s, 1)):
                for r in rs:
                    if self.chk.hit(r.src, r.tgt):
                        self.info["drops"]["decontam"] += 1
                        continue
                    if (x := self.pair(r, "pair_general", k)) is not None:
                        yield x

        for s in pools:
            gens[s] = gen(s)
        produce = lambda s, n: [x for _, x in zip(range(n), gens[s])]
        out: dict[str, list] = defaultdict(list)
        for s in ps.get("take_all") or []:
            if s in pools:
                out[s] = list(gens.pop(s))
        rest = {s: 1.0 for s in gens}
        caps = {s: min(len(pools[s]) * ups.get(s, 1),
                       int(ps.get("caps", {}).get(s, ps["cap_default"]) * total)) for s in rest}
        got = fill(total - sum(len(v) for v in out.values()), rest, caps, produce)
        for s, v in got.items():
            out[s].extend(v)
        self.info["pair_plan"] = {s: {"available": len(pools[s]), "cap": caps.get(s, "take_all"),
                                      "taken": len(out[s])} for s in pools}
        return [r for s in sorted(out) for r in out[s]]

    def domain_pool(self, d: str, held: set[str], q: float) -> list[Record]:
        """Train candidates of a domain: not held out, license ok, paragraph-upsampled order,
        decontaminated, identity render <= max_tokens."""
        rs = [r for r in self.pools.clean[d] if r.meta.get("doc_id") not in held and self.ok_license(r)]
        rng = self.rng("pool", d)
        para = [r for r in rs if r.meta.get("granularity") == "paragraph" or is_paragraph(r.text)]
        plain = [r for r in rs if not (r.meta.get("granularity") == "paragraph" or is_paragraph(r.text))]
        rng.shuffle(para)
        rng.shuffle(plain)
        if rs and len(para) / len(rs) < q:  # R14: interleave so every prefix has ~q paragraphs
            order, i, j = [], 0, 0
            while i < len(para) or j < len(plain):
                if i < len(para) and (j >= len(plain) or rng.random() < q):
                    order.append(para[i])
                    i += 1
                else:
                    order.append(plain[j])
                    j += 1
            self.info.setdefault("paragraph_upsampled", []).append(d)
        else:
            order = para + plain
            rng.shuffle(order)
        order = order[:self.cfg.pool_cap]
        keep = [r for r in order if not self.chk.hit(r.text)]
        self.info["drops"]["decontam"] += len(order) - len(keep)
        lens = self.tokens.many([(r.text, r.text, r.domain) for r in keep])
        out = [r for r, n in zip(keep, lens) if n <= self.cfg.max_tokens]
        self.info["drops"]["too_long"] += len(keep) - len(out)
        return out

    def clean_groups(self, n_syn: int, n_id: int, held: set[str], para_in_pairs: int) -> tuple[list, list]:
        present = [d for d in DOMAINS if self.pools.clean.get(d)
                   and any(self.ok_license(r) for r in self.pools.clean[d])]
        shares = self.domain_shares(present)
        q = max(0.0, (self.cfg.paragraph_share * self.cfg.total_train - para_in_pairs) / max(1, n_syn + n_id))
        self.info["paragraph_target_in_clean"] = round(q, 4)
        pools = {d: self.domain_pool(d, held, q) for d in shares}
        reuse = {d: self.cfg.max_reuse.get(d, self.cfg.max_reuse.get("default", 1)) for d in shares}
        ratio = n_id / n_syn if n_syn else 0.0
        # capacity in synthetic samples: x_d * ratio identity records + x_d / R_d synthetic records <= N_d
        cap = {d: int(len(pools[d]) / (ratio + 1 / reuse[d])) for d in shares}
        x = waterfill(n_syn, shares, cap)
        i = waterfill(n_id, {d: max(x[d], 1e-9) for d in shares},
                      {d: len(pools[d]) - math.ceil(x[d] / reuse[d]) for d in shares})
        ident = [x_ for d in shares for r in pools[d][:i[d]] if (x_ := self.identity(r, "id")) is not None]
        gens = {}

        self.seen_syn: set[tuple[str, str]] = set()  # reuse must give a new noised form

        def gen(d):
            syn_pool = pools[d][i[d]:]
            for k in range(reuse[d]):
                for r in syn_pool:
                    if (s := self.noised(r, "syn", k)) is not None and self._new_syn(s):
                        yield s

        for d in shares:
            gens[d] = gen(d)
        got = fill(n_syn, shares, {d: math.inf for d in shares},
                   lambda d, n: [s for _, s in zip(range(n), gens[d])], first=x)
        self._upsample_paragraphs(got, ident, pools, i, para_in_pairs)
        syn = [r for d in shares for r in got[d]]
        for d in shares:
            nominal = round(shares[d] * n_syn)
            n_id_d = sum(r.domain == d for r in ident)
            if x[d] < nominal:
                self.info["renormalizations"].append(
                    f"synthetic {d}: capacity-limited ({len(pools[d])} train records, reuse <= {reuse[d]}): "
                    f"nominal {nominal} synthetic -> planned {x[d]} / actual {len(got[d])} synthetic, "
                    f"planned {i[d]} / actual {n_id_d} identity; leftover renormalized to other domains")
            elif len(got[d]) > nominal:
                self.info["renormalizations"].append(
                    f"synthetic {d}: receives leftover: nominal {nominal} synthetic -> planned {x[d]} / "
                    f"actual {len(got[d])} synthetic, planned {i[d]} / actual {n_id_d} identity")
        self.info["synthetic_plan"] = {
            d: {"share_nominal": round(shares[d], 4), "pool": len(pools[d]), "reuse_max": reuse[d],
                "planned": x[d], "synthetic": len(got[d]), "identity": sum(r.domain == d for r in ident)}
            for d in shares}
        return syn, ident

    def _new_syn(self, s: Record) -> bool:
        key = (s.src, s.tgt)
        if key in self.seen_syn:
            self.info["drops"]["dup_noised"] += 1
            return False
        self.seen_syn.add(key)
        return True

    def _upsample_paragraphs(self, got: dict[str, list[Record]], ident: list[Record],
                             pools: dict[str, list[Record]], n_ident: dict[str, int], para_in_pairs: int,
                             max_extra: int = 5) -> None:
        """R14 fallback when paragraph records are too rare: replace non-paragraph synthetic samples
        of a domain by extra noised copies (new seed/profile) of that domain's synthetic-pool
        paragraph records, keeping group and domain counts unchanged."""
        n_total = self.cfg.total_train
        have = para_in_pairs + sum(is_paragraph(r.tgt) for r in ident) + \
            sum(is_paragraph(r.tgt) for v in got.values() for r in v)
        need = math.ceil(self.cfg.paragraph_share * n_total) - have
        if need <= 0:
            return
        cands = {d: [r for r in pools[d][n_ident[d]:] if is_paragraph(r.text)] for d in got}
        slots = {d: [j for j, r in enumerate(v) if not is_paragraph(r.tgt)] for d, v in got.items()}
        k = {d: 0 for d in got}
        done = 0
        live = [d for d in got if cands[d] and slots[d]]
        while need > done and live:
            for d in list(live):
                if need <= done:
                    break
                if not slots[d] or k[d] >= max_extra * len(cands[d]):
                    live.remove(d)
                    continue
                r = cands[d][k[d] % len(cands[d])]
                s = self.noised(r, "para", k[d] // len(cands[d]))
                k[d] += 1
                if s is not None and self._new_syn(s):
                    s.meta["paragraph_upsample"] = True
                    j = slots[d].pop()
                    self.seen_syn.discard((got[d][j].src, got[d][j].tgt))
                    got[d][j] = s
                    done += 1
        self.info["paragraph_upsample_replaced"] = done

    def run(self) -> dict[str, list[Record]]:
        t0 = time.time()
        self.pools = load_pools(self.cfg)
        print(f"[mix] loaded pools ({time.time() - t0:.0f}s)", flush=True)
        have = {"pair_general": any(any(self.ok_license(r) for r in v) for v in self.pools.pair_train.values()),
                "asr_real": bool(self.cfg.asr_sources), "synthetic_domain": bool(self.pools.clean),
                "identity": bool(self.pools.clean)}
        tgt = self.group_targets(have)
        tests, dev, held = self.holdout()
        print(f"[mix] holdout done: {sum(map(len, tests.values()))} test, {len(dev)} dev "
              f"({time.time() - t0:.0f}s)", flush=True)
        self.chk = ContamChecker([r for v in tests.values() for r in v] + dev, self.cfg.decontam_ngram)
        pairs = self.pair_group(tgt.get("pair_general", 0))
        print(f"[mix] pair_general {len(pairs)} ({time.time() - t0:.0f}s)", flush=True)
        para_pairs = sum(is_paragraph(r.tgt) for r in pairs)
        syn, ident = self.clean_groups(tgt.get("synthetic_domain", 0), tgt.get("identity", 0), held, para_pairs)
        print(f"[mix] synthetic {len(syn)}, identity {len(ident)} ({time.time() - t0:.0f}s)", flush=True)
        train = pairs + syn + ident
        self.rng("train-order").shuffle(train)
        self.info["group_targets"] = tgt
        self.info["drops"] = dict(self.info["drops"])
        self.info["seconds"] = round(time.time() - t0)
        return {"train": train, "dev": dev, **dict(sorted(tests.items()))}


def build_mix_with_stats(cfg: MixConfig, seed: int, frozen_tests: dict[str, list[Record]] | None = None
                         ) -> tuple[dict[str, list[Record]], dict]:
    b = _Builder(cfg, seed, frozen_tests)
    splits = b.run()
    return splits, b.info


def build_mix(cfg: MixConfig, seed: int, frozen_tests: dict[str, list[Record]] | None = None
              ) -> dict[str, list[Record]]:
    """Keys: train, dev, test_<domain>, test_identity, test_<fixed eval set>."""
    return build_mix_with_stats(cfg, seed, frozen_tests)[0]


# ------------------------------------------------------------------------------------ report
def _hist(values: list[float], edges: list[float]) -> dict[str, int]:
    out = {}
    lo = None
    for e in edges:
        lab = f"<={e}" if lo is None else f"{lo + 1}-{e}"
        out[lab] = sum((lo is None or v > lo) and v <= e for v in values)
        lo = e
    out[f">{edges[-1]}"] = sum(v > edges[-1] for v in values)
    return out


def _pct(vals: list[int], p: float) -> int:
    s = sorted(vals)
    return s[min(len(s) - 1, int(p * len(s)))] if s else 0


def report(splits: dict[str, list[Record]], info: dict | None = None) -> dict:
    info = info or {}
    rep: dict = {"renormalizations": info.get("renormalizations", []), "info": info, "splits": {}}
    for name, rs in splits.items():
        toks = [r.meta.get("n_tokens", 0) for r in rs]
        d = {"n": len(rs),
             "by_group": dict(Counter(r.meta.get("group") for r in rs).most_common()),
             "by_source": dict(Counter(r.source for r in rs).most_common()),
             "by_domain": dict(Counter(r.domain for r in rs).most_common()),
             "by_profile": dict(Counter(r.meta.get("profile") for r in rs).most_common()),
             "by_license": dict(Counter(f"{r.license} (commercial_ok={r.commercial_ok})" for r in rs).most_common()),
             "identity_share": round(sum(r.src == r.tgt for r in rs) / len(rs), 4) if rs else 0,
             "paragraph_share": round(sum(is_paragraph(r.tgt) for r in rs) / len(rs), 4) if rs else 0,
             "tag_share": info.get("tagged", {}).get(name),
             "tokens": {"mean": round(sum(toks) / len(toks), 1) if toks else 0, "p50": _pct(toks, .5),
                        "p95": _pct(toks, .95), "max": max(toks, default=0)}}
        if name in ("train", "dev"):
            d["len_words_hist"] = _hist([len(r.tgt.split()) for r in rs], [5, 10, 20, 40, 80, 120, 200, 300])
            d["n_edits_hist"] = _hist([r.meta.get("n_edits", 0) for r in rs], [0, 1, 2, 3, 5, 10, 20])
            d["tokens_hist"] = _hist(toks, [128, 256, 512, 768, 1024])
            d["by_group_source"] = dict(Counter(f"{r.meta.get('group')}/{r.source}" for r in rs).most_common())
            d["by_group_domain"] = dict(Counter(f"{r.meta.get('group')}/{r.domain}" for r in rs).most_common())
        rep["splits"][name] = d
    rep["train"] = rep["splits"].get("train", {})
    return rep


def _table(d: dict, total: int | None = None, head: str = "key") -> list[str]:
    lines = [f"| {head} | n | % |", "|--|--:|--:|"]
    tot = total or sum(v for v in d.values() if isinstance(v, (int, float))) or 1
    for k, v in d.items():
        lines.append(f"| {k} | {v} | {100 * v / tot:.1f} |")
    return lines + [""]


def render_card(rep: dict) -> str:
    info = rep.get("info", {})
    tr = rep["splits"].get("train", {})
    L = ["# SFT data card", "",
         f"seed={info.get('seed')} commercial_only={info.get('commercial_only')} "
         f"frozen_tests_reused={info.get('frozen_tests')} build_seconds={info.get('seconds')}", "",
         "## Splits", "", "| split | n | identity share | paragraph share | tag share | tokens mean/p95/max |",
         "|--|--:|--:|--:|--:|--|"]
    for name, d in rep["splits"].items():
        t = d["tokens"]
        L.append(f"| {name} | {d['n']} | {d['identity_share']:.3f} | {d['paragraph_share']:.3f} | "
                 f"{d['tag_share'] if d['tag_share'] is not None else '-'} | {t['mean']}/{t['p95']}/{t['max']} |")
    L += ["", "## Renormalizations applied", ""] + [f"- {x}" for x in rep["renormalizations"]] + [""]
    L += ["## Group shares (train)", "", "target after renormalization: " +
          ", ".join(f"{k} {v:.4f}" for k, v in info.get("group_shares", {}).items()), ""]
    L += _table(tr.get("by_group", {}), tr.get("n"), "group")
    for key, head in (("by_group_source", "group/source"), ("by_group_domain", "group/domain"),
                      ("by_profile", "profile"), ("by_license", "license"),
                      ("len_words_hist", "tgt words"), ("n_edits_hist", "n_edits"),
                      ("tokens_hist", "tokens (tagged render)")):
        L += [f"## Train {head}", ""] + _table(tr.get(key, {}), tr.get("n"), head)
    L += ["## Pair sources plan", "", "| source | available | cap | taken |", "|--|--:|--:|--:|"]
    for s, p in info.get("pair_plan", {}).items():
        L.append(f"| {s} | {p['available']} | {p['cap']} | {p['taken']} |")
    L += ["", "## Synthetic / identity per domain", "",
          "| domain | share nominal | train pool | reuse max | planned syn | synthetic | identity |",
          "|--|--:|--:|--:|--:|--:|--:|"]
    for d, p in info.get("synthetic_plan", {}).items():
        L.append(f"| {d} | {p['share_nominal']} | {p['pool']} | {p['reuse_max']} | {p['planned']} | "
                 f"{p['synthetic']} | {p['identity']} |")
    L += ["", f"profiles: {info.get('profiles')}; paragraph target inside clean groups: "
          f"{info.get('paragraph_target_in_clean')}; upsampled in: {info.get('paragraph_upsampled', [])}", "",
          "## Hold-out (doc-level)", "", "| domain | docs | held-out docs | budget (max 20%) |", "|--|--:|--:|--:|"]
    for d, h in info.get("holdout", {}).items():
        L.append(f"| {d} | {h['docs']} | {h['held_docs']} | {h['budget']} |")
    L += ["", f"drops: {info.get('drops')}", "", "## Dev / test composition", ""]
    for name, d in rep["splits"].items():
        if name != "train":
            L.append(f"- **{name}** ({d['n']}): domains {d['by_domain']}; sources {d['by_source']}; "
                     f"profiles {d['by_profile']}")
    return "\n".join(L) + "\n"


# ------------------------------------------------------------------------------------ io
def _row(r: Record, rng: random.Random, tag_dropout: float) -> tuple[dict, bool]:
    m = to_messages(r, rng, tag_dropout)
    return asdict(r) | m, m["messages"][1]["content"].startswith("[domain: ")


def write_splits(splits: dict[str, list[Record]], out: str | Path, reports: str | Path, seed: int,
                 info: dict | None = None, force_tests: bool = False, tag_dropout: float = 0.3) -> dict:
    """data/sft/{train,dev,test_*}.jsonl (+ messages), test_hashes.txt, data_card.{md,json}.
    Test files are frozen: refuses to overwrite them unless force_tests (or they were reused)."""
    out, reports = Path(out), Path(reports)
    info = dict(info or {})
    reuse = info.get("frozen_tests", False)
    existing = sorted(out.glob("test_*.jsonl"))
    if existing and not reuse and not force_tests:
        raise FileExistsError(f"frozen test sets exist in {out} ({len(existing)} files); pass --force-tests")
    out.mkdir(parents=True, exist_ok=True)
    if force_tests and not reuse:
        for p in existing:
            p.unlink()
    info["tagged"] = {}
    for name, rs in splits.items():
        if name.startswith("test_") and reuse:
            continue
        rng = random.Random(sample_seed(seed, "messages", name))
        n_tag = 0
        with (out / f"{name}.jsonl").open("w", encoding="utf-8") as f:
            for r in rs:
                row, tagged = _row(r, rng, tag_dropout)
                n_tag += tagged
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        info["tagged"][name] = round(n_tag / len(rs), 4) if rs else 0
    if not reuse:
        with (out / "test_hashes.txt").open("w", encoding="utf-8") as f:
            for name, rs in splits.items():
                if name.startswith("test_"):
                    for r in rs:
                        f.write(f"{hashlib.sha256(r.src.encode()).hexdigest()}\t{name}\t{r.id}\n")
    rep = report(splits, info)
    reports.mkdir(parents=True, exist_ok=True)
    (reports / "data_card.md").write_text(render_card(rep), encoding="utf-8")
    (reports / "data_card.json").write_text(json.dumps(rep, ensure_ascii=False, indent=1, default=str),
                                            encoding="utf-8")
    return rep


def load_frozen_tests(out: str | Path) -> dict[str, list[Record]]:
    names = {f.name for f in fields(Record)}
    tests = {}
    for p in sorted(Path(out).glob("test_*.jsonl")):
        with p.open(encoding="utf-8") as f:
            tests[p.stem] = [Record(**{k: v for k, v in json.loads(l).items() if k in names}) for l in f if l.strip()]
    return tests


def verify_test_hashes(out: str | Path) -> bool:
    """True iff every frozen test src still matches test_hashes.txt."""
    p = Path(out, "test_hashes.txt")
    if not p.exists():
        return False
    want = p.read_text(encoding="utf-8").splitlines()
    have = [f"{hashlib.sha256(r.src.encode()).hexdigest()}\t{n}\t{r.id}"
            for n, rs in load_frozen_tests(out).items() for r in rs]
    return sorted(want) == sorted(have)
