"""Profile-based noise injection: clean text -> NoisedSample(src=noisy, tgt=clean)."""
from __future__ import annotations

import random
import unicodedata
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import yaml

from vrw.glossary import DOMAINS, Term, load_tsv
from vrw.noise import ops as O
from vrw.noise.protect import TermIndex, Token, detok, tokenize
from vrw.text import _units

TFIDF_DOMAINS = {"y_te", "phap_ly"}  # R29: tfidf terms are only clean enough here
WORDLIKE = ("word", "name", "term", "latin", "code", "noised")


@dataclass
class NoisedSample:
    src: str
    tgt: str
    ops: list[str]
    n_edits: int


def load_injector_glossary(glossary_dir: str | Path) -> dict[str, list[Term]]:
    """<domain>.tsv for every domain; tfidf terms only for y_te / phap_ly (R29).
    *.candidates.tsv and tai_chinh.en_names.tsv are never loaded."""
    out = {}
    for d in DOMAINS:
        p = Path(glossary_dir) / f"{d}.tsv"
        if p.exists():
            out[d] = [t for t in load_tsv(p) if t.source != "tfidf" or d in TFIDF_DOMAINS]
    return out


class NoiseInjector:
    def __init__(self, profiles_path: str | Path, glossary: dict[str, list[Term]],
                 confusions: dict[str, Counter] | None = None, seed: int = 42):
        self.profiles = yaml.safe_load(Path(profiles_path).read_text(encoding="utf-8"))
        for name, p in self.profiles.items():
            for op in list(p.get("ops") or {}) + list(p.get("always") or []):
                if op not in O.OPS:
                    raise ValueError(f"profile {name}: unknown op {op}")
        self.rng = random.Random(seed)
        general = glossary.get("chung", [])
        self.index = {d: TermIndex(ts + (general if d != "chung" else [])) for d, ts in glossary.items()}
        self.default_index = TermIndex(general)
        if confusions:
            mined = {pl: O.build_table(confusions, plausible=pl) for pl in (True, False)}
            # `all` (chat) = seed teencode/confusions + mined; `confusion` (llm) = mined only
            self.tables = {("confusion", pl): mined[pl] for pl in (True, False)}
            for pl in (True, False):
                seed = O.SEED_TABLES["confusion" if pl else "all"]
                self.tables[("all", pl)] = O.PhraseTable(
                    {k: seed.get(k, ()) + mined[pl].get(k, ()) for k in set(seed) | set(mined[pl])})
        else:
            self.tables = {(k, pl): O.SEED_TABLES[k] for k in ("confusion", "all") for pl in (True, False)}
        self.tables[("teencode", False)] = self.tables[("teencode", True)] = O.SEED_TABLES["teencode"]

    # ------------------------------------------------------------------ density
    def _n_edits(self, dens: dict, n_words: int, rng: random.Random) -> int:
        if n_words == 0 or "none" in dens:
            return 0
        if "per_sentence" in dens:
            vals, wts = dens["per_sentence"]
            k = rng.choices(vals, wts)[0]
            return min(k, max(1, (n_words + 3) // 4))
        lo, hi = dens["token_rate"]
        x = rng.uniform(lo, hi) * n_words
        return int(x) + (rng.random() < x - int(x))

    def _op_params(self, name: str, spec: dict) -> dict:
        params = dict(spec.get("params") or {})
        if name in ("confusion_mined", "teencode"):
            key = params.pop("table", "confusion" if name == "confusion_mined" else "teencode")
            params["table"] = self.tables[(key, bool(params.pop("plausible", False)))]
        return params

    def _noise_unit(self, tokens: list[Token], k: int, op_specs: dict, rng: random.Random,
                    used: list[str]) -> tuple[list[Token], int]:
        live = {n: s for n, s in op_specs.items() if s.get("weight", 0) > 0}
        edits = 0
        while edits < k and live:
            names = list(live)
            name = rng.choices(names, [live[n]["weight"] for n in names])[0]
            new = O.OPS[name](tokens, rng, **self._op_params(name, live[name]))
            if new is tokens:
                del live[name]  # nothing left for this op in this sentence
                continue
            tokens = new
            edits += 1
            used.append(name)
        return tokens, edits

    def _once(self, text: str, domain: str, prof: dict, rng: random.Random) -> NoisedSample:
        index = self.index.get(domain, self.default_index)
        dens = prof.get("density") or {"none": True}
        op_specs = prof.get("ops") or {}
        units = [tokenize(u, index) for u in _units(text)]
        n_words = [sum(t.kind in WORDLIKE for t in u) for u in units]
        ks = [self._n_edits(dens, n, rng) for n in n_words]
        if op_specs and sum(ks) == 0 and any(n_words):  # every noised text gets >= 1 edit
            ks[rng.choice([i for i, n in enumerate(n_words) if n])] = 1
        used: list[str] = []
        total = 0
        out: list[Token] = []
        for toks, k in zip(units, ks):
            if k:
                toks, e = self._noise_unit(toks, k, op_specs, rng, used)
                total += e
            out.extend(toks)
        for name in prof.get("always") or []:
            new = O.OPS[name](out, rng)
            if new is not out:
                used.append(name)
                if name == "drop_diacritics_all":  # one edit per changed word
                    total += sum(t.kind == "noised" for t in new) - sum(t.kind == "noised" for t in out)
                out = new
        src = unicodedata.normalize("NFC", detok(out))
        return NoisedSample(src, text, used, total)

    def inject(self, text: str, domain: str, profile: str, seed: int | None = None) -> NoisedSample | None:
        """Noise `text` (already normalized clean text) with `profile`.

        Uses the injector's own RNG stream, or Random(seed) when `seed` is given (per-sample
        reproducibility). Retries up to 3 times when src == tgt (or no edit counted), then
        returns None (the sample is dropped).
        """
        rng = random.Random(seed) if seed is not None else self.rng
        prof = self.profiles[profile]
        for _ in range(4):
            s = self._once(text, domain, prof, rng)
            if s.src != text and s.n_edits >= 1:
                return s
        return None
