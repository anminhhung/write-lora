"""Tokenizer fertility (tokens per whitespace word) on clean Vietnamese text (y_te + chung).

    python scripts/tokenizer_fertility.py --n 10000 [--tokenizers name=path ...] [--out FILE]
    python scripts/tokenizer_fertility.py --tokenizers qwen4=ckpt/Qwen4-35B-A3B-FP8 \
        --out outputs/reports/fertility_qwen4.json

Default tokenizers: Qwen4 (ckpt/Qwen4-35B-A3B-FP8), MiniCPM5 (ckpt/MiniCPM5-15B-A2.5B) and Qwen3.5-4B
(/home/ubuntu/workspace/models/Qwen3.5-4B); missing paths are skipped and listed in the output.
Tokenizers exposing `tokenize_segment` (Qwen4's reference tiktoken tokenizer) are measured the way the chat
encoder tokenizes message text (control tokens disallowed).
"""
from __future__ import annotations

import argparse
import json
import random
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULTS = {
    "qwen4": str(ROOT / "ckpt/Qwen4-35B-A3B-FP8"),
    "minicpm5": str(ROOT / "ckpt/MiniCPM5-15B-A2.5B"),
    "qwen3.5-4b": "/home/ubuntu/workspace/models/Qwen3.5-4B",
}


def load_texts(clean_dir: Path, domains: set[str], n: int, seed: int) -> list[dict]:
    pool = []
    for p in sorted(clean_dir.glob("*.jsonl")):
        with open(p, encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                if r.get("kind") == "clean" and r.get("domain") in domains and r.get("text"):
                    pool.append({"domain": r["domain"], "text": r["text"]})
    rng = random.Random(seed)
    per = {d: [x for x in pool if x["domain"] == d] for d in sorted(domains)}
    out = []
    for d, xs in per.items():  # equal split across domains
        out += rng.sample(xs, min(len(xs), n // len(per)))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--clean_dir", default=str(ROOT / "data/clean"))
    ap.add_argument("--domains", default="y_te,chung")
    ap.add_argument("--tokenizers", nargs="*", default=None, help="name=path pairs (overrides defaults)")
    ap.add_argument("--out", default=str(ROOT / "outputs/reports/fertility.json"))
    a = ap.parse_args()

    from transformers import AutoTokenizer

    toks = dict(t.split("=", 1) for t in a.tokenizers) if a.tokenizers else DEFAULTS
    texts = load_texts(Path(a.clean_dir), set(a.domains.split(",")), a.n, a.seed)
    words = [len(t["text"].split()) for t in texts]
    result = {"n_texts": len(texts), "n_words": sum(words), "domains": a.domains, "seed": a.seed,
              "tokenizers": {}, "skipped": {}}
    for name, path in toks.items():
        if not Path(path).exists():
            result["skipped"][name] = f"not found: {path}"
            continue
        tok = AutoTokenizer.from_pretrained(path, trust_remote_code=True)
        if hasattr(tok, "tokenize_segment"):
            ids = [tok.tokenize_segment(t["text"], allow_special=False) for t in texts]
        else:
            ids = tok([t["text"] for t in texts], add_special_tokens=False).input_ids
        lens = [len(x) for x in ids]
        per_dom = {}
        for d in sorted(set(t["domain"] for t in texts)):
            ix = [i for i, t in enumerate(texts) if t["domain"] == d]
            per_dom[d] = round(sum(lens[i] for i in ix) / sum(words[i] for i in ix), 4)
        result["tokenizers"][name] = {
            "path": path, "vocab_size": len(tok),
            "tokens_per_word": round(sum(lens) / sum(words), 4),
            "median_text_tokens_per_word": round(statistics.median(l / w for l, w in zip(lens, words) if w), 4),
            "by_domain": per_dom,
            "chars_per_token": round(sum(len(t["text"]) for t in texts) / sum(lens), 3),
        }
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
