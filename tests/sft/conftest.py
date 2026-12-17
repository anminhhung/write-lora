"""Synthetic data/clean fixture covering every mix group: pair sources (train/dev/test splits,
caps, upsample, take_all), clean text in 6 domains (multi-record docs, paragraphs, a small
tai_chinh), eval-only test sources and non-commercial licenses."""
import random
from pathlib import Path

import pytest

from vrw.record import Record, read_jsonl, write_jsonl
from vrw.text import strip_diacritics

ROOT = Path(__file__).resolve().parents[2]
NEWS = ROOT / "tests" / "fixtures" / "news_sentences_500.txt"

CLEAN = {  # source -> (domain, n_docs, license, commercial_ok)
    "vihealthcorpus": ("y_te", 260, "apache-2.0", True),
    "bkai_news": ("chung", 260, "apache-2.0", True),
    "namsyntax_news": ("kinh_te", 170, "apache-2.0", True),
    "ecom_alpaca": ("sales", 140, "unknown", False),
    "law_src": ("phap_ly", 120, "cc-by-4.0", True),
    "vifinqa": ("tai_chinh", 60, "unknown", False),
}
PAIRS = {  # source -> (n_train, n_dev, n_test, license, commercial_ok)
    "vilexnorm": (90, 0, 0, "unknown", False),
    "coung21": (300, 40, 0, "mit", True),
    "teencode_216k": (250, 0, 0, "unknown", False),
    "shynbui": (250, 0, 0, "apache-2.0", True),
    "tourmii_errors": (250, 0, 0, "apache-2.0", True),
    "iamhieu_spell": (250, 0, 0, "unknown", False),
    "owennn_diacritics": (40, 20, 25, "cc-by-4.0", True),
    "devnguyen_bizname": (60, 0, 0, "unknown", False),
    "vsec": (0, 0, 30, "cc-by-nc-nd-4.0", False),
    "asr_corr": (0, 0, 20, "unknown", False),
}


class Gen:
    """Random Vietnamese-looking sentences from the news vocabulary (unique 8-grams)."""

    def __init__(self, seed=0):
        words = NEWS.read_text(encoding="utf-8").split()
        self.vocab = sorted({w.strip(".,:;!?\"()“”").lower() for w in words} - {""})
        self.rng = random.Random(seed)

    def sentence(self, lo=6, hi=16):
        ws = self.rng.choices(self.vocab, k=self.rng.randint(lo, hi))
        return (" ".join(ws).capitalize() + ".")

    def text(self, n_sent):
        return " ".join(self.sentence() for _ in range(n_sent))

    def noisy(self, s):
        ws = s.split()
        for i in self.rng.sample(range(len(ws)), max(1, len(ws) // 4)):
            ws[i] = strip_diacritics(ws[i])
        out = " ".join(ws)
        return out if out != s else out + " ."


@pytest.fixture(scope="session")
def clean_dir(tmp_path_factory):
    d = tmp_path_factory.mktemp("clean")
    g = Gen(1)
    for src, (dom, n_docs, lic, ok) in CLEAN.items():
        recs = []
        for di in range(n_docs):
            for si in range(g.rng.choice([1, 1, 2, 3])):
                if g.rng.random() < 0.03:  # rare paragraph records (natural share << 8%)
                    text, gran = g.text(2) + "\n" + g.text(2), "paragraph"
                else:
                    text, gran = g.text(g.rng.randint(1, 3)), "segment"
                recs.append(Record(f"{src}:{di}:{si}", src, dom, "clean", text=text, license=lic,
                                   commercial_ok=ok, meta={"doc_id": f"{src}:{di}", "granularity": gran}))
        write_jsonl(d / f"{src}.jsonl", recs)
    for src, (ntr, ndev, nte, lic, ok) in PAIRS.items():
        recs = []
        dom = "phap_ly" if src == "owennn_diacritics" else "chung"
        for split, n in (("train", ntr), ("dev", ndev), ("test", nte)):
            for i in range(n):
                tgt = g.sentence(4, 14)
                meta = {"doc_id": f"{src}:{split}:{i}", "granularity": "segment", "orig_split": split}
                if split != "train":
                    meta["split"] = split
                recs.append(Record(f"{src}:{split}:{i}", src, dom, "pair", src=g.noisy(tgt), tgt=tgt,
                                   license=lic, commercial_ok=ok, meta=meta))
        if src == "vsec":  # a dev pair that leaks a test sentence: must be dropped from dev
            leak = recs[0]
            coung = list(read_jsonl(d / "coung21.jsonl"))
            coung.append(Record("coung21:dev:leak", "coung21", "chung", "pair", src=leak.src, tgt=leak.tgt,
                                license="mit", commercial_ok=True,
                                meta={"doc_id": "coung21:dev:leak", "granularity": "segment", "split": "dev"}))
            write_jsonl(d / "coung21.jsonl", coung)
        write_jsonl(d / f"{src}.jsonl", recs)
    return d


@pytest.fixture(scope="session")
def glossary_dir(tmp_path_factory):
    d = tmp_path_factory.mktemp("glossary")
    (d / "y_te.tsv").write_text("term\tdomain\tcategory\tvariants\tsource\n"
                                "tăng huyết áp\ty_te\tbệnh lý\ttang huyet ap|tăng huyếc áp\tseed\n",
                                encoding="utf-8")
    return d


def make_cfg(clean_dir, glossary_dir, out=None, **over):
    from vrw.sft.mix import MixConfig

    cfg = MixConfig.from_yaml(ROOT / "configs" / "mix.yaml")
    cfg.total_train = 1200
    cfg.holdout.update(test_per_domain=20, dev_per_domain=10, test_identity=40,
                       per_domain={"tai_chinh": {"test": 6, "dev": 3}})
    cfg.pool_cap = 100000
    cfg.paths.update(clean=str(clean_dir), glossary=str(glossary_dir), confusions=None, tokenizer=None,
                     out=str(out) if out else None)
    for k, v in over.items():
        setattr(cfg, k, v)
    return cfg


@pytest.fixture(scope="session")
def built(clean_dir, glossary_dir):
    from vrw.sft.mix import build_mix_with_stats

    return build_mix_with_stats(make_cfg(clean_dir, glossary_dir), seed=42)


@pytest.fixture(scope="session")
def splits(built):
    return built[0]
