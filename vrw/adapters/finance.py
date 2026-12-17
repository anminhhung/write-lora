"""Finance: ViFinQA questions (company names + tickers) as clean tai_chinh text."""
from __future__ import annotations

from vrw.adapters.common import clean_doc_records, default_doc_id, iter_rows, n_files


def vifinqa(spec, raw_dir):
    multi = n_files(raw_dir) > 1
    for split, i, row in iter_rows(raw_dir):
        doc = default_doc_id(spec, raw_dir, split, i, multi)
        yield from clean_doc_records(spec, doc, [(row[spec.columns["question"]], {})], "tai_chinh", max_segs=None)


ADAPTERS = {"vifinqa": vifinqa}
