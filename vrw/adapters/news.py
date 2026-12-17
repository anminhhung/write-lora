"""News sources (clean, domain by label)."""
from __future__ import annotations

import re
from pathlib import Path

from vrw.adapters.common import clean_doc_records, default_doc_id, domain_for, iter_rows, n_files

_SOURCE_TAIL = re.compile(r"\s*[-–]\s*VnExpress\s*$")


def namsyntax_news(spec, raw_dir):
    multi = n_files(raw_dir) > 1
    for split, i, row in iter_rows(raw_dir):
        doc = default_doc_id(spec, raw_dir, split, i, multi)
        yield from clean_doc_records(spec, doc, [(row[spec.columns["text"]], {"label": row.get("label")})],
                                     domain_for(spec, row.get("label")))


def bkai_news(spec, raw_dir):
    for split, i, row in iter_rows(raw_dir):
        doc = str(row["id"])
        sapo = _SOURCE_TAIL.sub("", row.get("sapo") or "")  # "... - VnExpress" credit line
        text = "\n".join(p for p in (row.get("title"), sapo, row.get("content")) if p and p.strip())
        yield from clean_doc_records(spec, doc, [(text, {"label": row["label"]})], domain_for(spec, row["label"]))


ADAPTERS = {"namsyntax_news": namsyntax_news, "bkai_news": bkai_news}
