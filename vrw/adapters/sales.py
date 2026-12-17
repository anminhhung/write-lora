"""E-commerce sources (clean, domain sales)."""
from __future__ import annotations

from itertools import islice

from vrw.adapters.common import clean_doc_records, default_doc_id, iter_rows, n_files


def ecom_ner(spec, raw_dir):
    seen: dict[str, str] = {}
    for split, i, row in iter_rows(raw_dir):
        if row.get("quality", "clean") != "clean":
            continue
        doc = row.get("id") or default_doc_id(spec, raw_dir, split, i)
        text = row[spec.columns["text"]]
        if doc in seen:
            if seen[doc] == text:
                continue  # exact duplicate row (same id, same text)
            doc = f"{doc}#{split}:{i}"
        seen[doc] = text
        entities = [dict(e) for e in (row.get("entities") or [])]
        yield from clean_doc_records(spec, doc, [(row[spec.columns["text"]], {"entities": entities,
                                                                              "orig_split": split})],
                                     "sales", max_segs=None)


def ecom_alpaca(spec, raw_dir):
    def gen():
        multi = n_files(raw_dir) > 1
        for split, i, row in iter_rows(raw_dir):
            doc = default_doc_id(spec, raw_dir, split, i, multi)
            yield from clean_doc_records(spec, doc, [(row[spec.columns["text"]], {})], "sales")
    yield from islice(gen(), spec.max_rows)


ADAPTERS = {"ecom_ner": ecom_ner, "ecom_alpaca": ecom_alpaca}
