import re

import pytest

from vrw.adapters import ADAPTERS
from vrw.registry import load_registry
from vrw.text import normalize_text
from tests.adapters.conftest import fixture_rows

REG = load_registry()

PAIR = {"vsec": 4, "vilexnorm": 4, "shynbui": 4, "asr_corr": 4, "tourmii_errors": 4, "iamhieu_spell": 4,
        "votrongtinh_spell": 4, "ducbinh31": 4, "teencode_216k": 4, "devnguyen_address": 4,
        "devnguyen_bizname": 4}
# registry name -> (src column, tgt column) of the fixture rows
NEW_PAIR_COLS = {"tourmii_errors": ("noisy", "gt"), "iamhieu_spell": ("source", "target"),
                 "votrongtinh_spell": ("error_sentence", "correct_sentence"),
                 "owennn_diacritics": ("input", "target"), "ducbinh31": ("input", "output"),
                 "teencode_216k": ("error_text", "correct_text"), "devnguyen_address": ("input", "output"),
                 "devnguyen_bizname": ("input", "output")}


def check_common(recs, name):
    spec = REG[name]
    ids = [r.id for r in recs]
    assert len(ids) == len(set(ids))
    for r in recs:
        assert r.source == name and r.license == spec.license and r.commercial_ok == spec.commercial_ok
        assert r.meta["doc_id"] and r.meta["granularity"] in ("segment", "paragraph")
        assert r.id.startswith(f"{name}:{r.meta['doc_id']}:")
        for s in (r.text, r.src, r.tgt):
            assert s is None or s == normalize_text(s)


def test_all_fetched_have_adapters():
    for n in ["vsec", "vilexnorm", "coung21", "shynbui", "asr_corr", *NEW_PAIR_COLS,
              "vifinqa", "namsyntax_news", "bkai_news", "vi_healthcare", "dqdung_medqa", "hungnm_medqa",
              "vihealthcorpus", "vietent", "ecom_ner", "ecom_alpaca"]:
        assert n in ADAPTERS
    assert "stock_symbols" not in ADAPTERS


@pytest.mark.parametrize("name,n", PAIR.items())
def test_pairs(adapt, name, n):
    recs = adapt(name)
    assert len(recs) == n
    check_common(recs, name)
    assert all(r.kind == "pair" and r.domain == REG[name].domain and r.src and r.tgt and r.text is None for r in recs)


def test_eval_sets_marked_test(adapt):
    for n in ("vsec", "asr_corr"):
        assert all(r.meta["split"] == "test" for r in adapt(n))


def test_shynbui_direction(adapt):
    rows = fixture_rows("shynbui")
    recs = adapt("shynbui")
    assert recs[0].src == normalize_text(rows[0]["error_text"])
    assert recs[0].tgt == normalize_text(rows[0]["text"])


def test_vilexnorm_string_columns(adapt):
    rows = fixture_rows("vilexnorm")
    r = adapt("vilexnorm")[0]
    assert r.src == normalize_text(rows[0]["original"]) and r.tgt == normalize_text(rows[0]["normalized"])


def test_coung21_split(adapt):
    recs = adapt("coung21")
    check_common(recs, "coung21")
    assert len(recs) == 5
    assert sorted(str(r.meta.get("split")) for r in recs) == ["None"] * 3 + ["dev"] * 2  # small test -> all kept


def test_coung21_dev_sample_3000(adapt):
    rows = [{"source": f"cau loi {i}", "target": f"câu lỗi {i}", "_split": "test"} for i in range(5000)]
    recs = adapt("coung21", rows)
    assert len(recs) == 3000 and all(r.meta["split"] == "dev" for r in recs)
    again = adapt("coung21", rows)  # deterministic
    assert [r.id for r in recs] == [r.id for r in again]


@pytest.mark.parametrize("name", NEW_PAIR_COLS)
def test_new_pair_direction_and_ids(adapt, name):
    rows = fixture_rows(name)
    recs = adapt(name)
    check_common(recs, name)
    assert len(recs) == len(rows) and all(r.kind == "pair" for r in recs)
    s, t_ = NEW_PAIR_COLS[name]
    by_split = {}
    for row in rows:
        sp = row.get("_split", "train")
        k = by_split.get(sp, 0)
        by_split[sp] = k + 1
        r = next(x for x in recs if x.meta["doc_id"] == f"{name}:{sp}:{k}")
        assert r.src == normalize_text(row[s]) and r.tgt == normalize_text(row[t_])


@pytest.mark.parametrize("name,col", [("tourmii_errors", "type"), ("votrongtinh_spell", "label")])
def test_error_type_meta(adapt, name, col):
    rows, recs = fixture_rows(name), adapt(name)
    assert [r.meta["error_type"] for r in recs] == [row[col] for row in rows]


def test_owennn_splits(adapt):
    recs = adapt("owennn_diacritics")
    check_common(recs, "owennn_diacritics")
    assert all(r.domain == "phap_ly" and r.meta["difficulty"] for r in recs)
    by = {}
    for r in recs:
        by.setdefault(r.meta["orig_split"], set()).add(r.meta.get("split"))
    assert by == {"train": {None}, "validation": {"dev"}, "test": {"test"}}
    assert {r.meta["doc_id"] for r in recs} >= {"owennn_diacritics:test:0", "owennn_diacritics:validation:0"}


def test_vifinqa(adapt):
    recs = adapt("vifinqa")
    check_common(recs, "vifinqa")
    assert len(recs) == 4 and all(r.kind == "clean" and r.domain == "tai_chinh" for r in recs)


def test_namsyntax_label_map(adapt):
    base = fixture_rows("namsyntax_news")[0]
    for label, dom in [(5, "y_te"), (2, "kinh_te"), (4, "kinh_te"), (8, "phap_ly"), (6, "chung")]:
        recs = adapt("namsyntax_news", [{**base, "label": label}])
        assert recs and all(r.domain == dom and r.kind == "clean" for r in recs)


def test_bkai_label_map_and_doc_id(adapt):
    base = fixture_rows("bkai_news")[0]
    for label, dom in [("Kinh doanh", "kinh_te"), ("Sức khỏe", "y_te"), ("Pháp luật", "phap_ly"), ("Xe", "chung")]:
        recs = adapt("bkai_news", [{**base, "label": label}])
        assert all(r.domain == dom for r in recs)
        assert all(r.meta["doc_id"] == str(base["id"]) for r in recs)


def test_news_segments_share_doc_id(adapt):
    long = " ".join(["Đây là một câu khá dài để kiểm tra việc cắt đoạn."] * 120)
    recs = adapt("namsyntax_news", [{"text": long, "label": 0}, {"text": long, "label": 0}])
    assert len({r.meta["doc_id"] for r in recs}) == 2
    assert len(recs) > 2
    for r in recs:
        if r.meta["granularity"] == "segment":
            assert len(r.text.split()) <= 120
        else:
            assert len(r.text.split()) <= 300


def test_paragraph_share_about_ten_percent(adapt):
    para = " ".join(["Một câu bình thường trong bài báo."] * 30)  # 180 words
    rows = [{"text": para, "label": 0} for _ in range(400)]
    recs = adapt("namsyntax_news", rows)
    share = sum(r.meta["granularity"] == "paragraph" for r in recs) / len(recs)
    assert 0.03 < share < 0.25


def test_medqa_glue_fix(adapt):
    row = {"question": "Xin hỏi bác sĩngón chân đau rát kèm nóng khi bó bột 24 ngày có sao không?Mình rất lo lắng.",
           "answer": "Chào bạn, Bạn nên đi khám."}
    recs = adapt("dqdung_medqa", [row])
    q = [r for r in recs if r.meta["role"] == "question"]
    assert len(q) == 1
    assert "bác sĩ ngón chân" in q[0].text and "không? Mình" in q[0].text


def test_medqa_greeting_dropped_and_two_records(adapt):
    row = {"question": "Chào bác sĩ,\nRăng cháu bị đau nhiều ngày nay.", "answer": "Chào bạn,\nĐể trả lời câu hỏi, bạn nên đi khám."}
    recs = adapt("hungnm_medqa", [row])
    assert {r.meta["role"] for r in recs} == {"question", "answer"}
    assert all(r.kind == "clean" and r.domain == "y_te" for r in recs)
    assert not any(re.match(r"Chào (bạn|bác sĩ)", r.text) for r in recs)
    assert any("Răng cháu bị đau" in r.text for r in recs) and any("Để trả lời" in r.text for r in recs)
    assert len({r.meta["doc_id"] for r in recs}) == 1


@pytest.mark.parametrize("name", ["dqdung_medqa", "hungnm_medqa"])
def test_medqa_fixture(adapt, name):
    recs = adapt(name)
    check_common(recs, name)
    assert all(r.domain == "y_te" for r in recs)


def test_vi_healthcare(adapt):
    recs = adapt("vi_healthcare")
    check_common(recs, "vi_healthcare")
    urls = {r["url"] for r in fixture_rows("vi_healthcare")}
    assert {r.meta["doc_id"].split("#")[0] for r in recs} <= urls
    assert all(r.kind == "clean" and r.domain == "y_te" for r in recs)


def test_vihealthcorpus(adapt):
    recs = adapt("vihealthcorpus")
    check_common(recs, "vihealthcorpus")
    assert recs and all(r.domain == "y_te" and r.kind == "clean" for r in recs)


def test_vietent(adapt):
    rows = fixture_rows("vietent")
    recs = adapt("vietent")
    check_common(recs, "vietent")
    assert len(recs) == 4 and recs[0].meta["term"] == rows[0]["term"] and recs[0].meta["group"] == rows[0]["group"]
    assert recs[0].kind == "clean" and recs[0].domain == "y_te"


def test_ecom_ner(adapt):
    rows = fixture_rows("ecom_ner")
    recs = adapt("ecom_ner")
    check_common(recs, "ecom_ner")
    assert len(recs) == 4 and all(r.kind == "clean" and r.domain == "sales" for r in recs)
    by_doc = {r.meta["doc_id"]: r for r in recs}
    for row in rows:
        assert by_doc[row["id"]].meta["entities"] == row["entities"]


def test_ecom_ner_skips_non_clean(adapt):
    row = {**fixture_rows("ecom_ner")[0], "quality": "noisy"}
    assert adapt("ecom_ner", [row]) == []


def test_ecom_alpaca(adapt):
    recs = adapt("ecom_alpaca")
    check_common(recs, "ecom_alpaca")
    assert all(r.kind == "clean" and r.domain == "sales" for r in recs)


def test_deterministic(adapt):
    a = [r.id for r in adapt("bkai_news")]
    assert a == [r.id for r in adapt("bkai_news")]


def test_vi_healthcare_qa_rows_sharing_url_get_unique_ids(adapt):
    url = "https://vnexpress.net/tu-van-x"
    rows = [{"url": url, "title": f"Câu hỏi số {i} về bệnh gì vậy bác sĩ?", "content": f"Trả lời số {i} cho bạn nhé.",
             "_split": "medical_qa"} for i in range(2)]
    rows.append({"url": "https://www.vinmec.com/a", "title": "t", "content": "Nội dung bài viết thứ nhất khá dài.",
                 "_split": "vinmec_article_content"})
    recs = adapt("vi_healthcare", rows)
    ids = [r.id for r in recs]
    assert len(ids) == len(set(ids))
    assert len({r.meta["doc_id"] for r in recs if r.meta["role"] in ("question", "answer")}) == 2
    assert [r.meta["doc_id"] for r in recs if r.meta["role"] == "body"] == ["https://www.vinmec.com/a"]


def test_ecom_ner_duplicate_rows(adapt):
    row = fixture_rows("ecom_ner")[0]
    other = {**row, "text": row["text"] + " mới"}
    recs = adapt("ecom_ner", [row, dict(row), other])
    ids = [r.id for r in recs]
    assert len(ids) == len(set(ids)) == 2  # exact duplicate skipped, same-id-different-text kept uniquely


def _one(adapt, name, q, a=None, role="question"):
    recs = adapt(name, [{"question": q, "answer": a or "Bạn nên đi khám nhé."}])
    return [r.text for r in recs if r.meta["role"] == role]


def test_medical_boilerplate_answer_intros(adapt):
    for ans in ("Để trả lời câu hỏi trên, bác sĩ xin giải đáp như sau:\nMàu da do melanin quyết định.",
                "Chào bạn, Với câu hỏi “Da đen có sao không?”, bác sĩ giải đáp như sau: Màu da do melanin quyết định.",
                "bác sĩ xin giải đáp như sau: Màu da do melanin quyết định."):
        t = " ".join(_one(adapt, "hungnm_medqa", "Da đen có sao không?", ans, "answer"))
        assert t.startswith("Màu da do melanin") and "giải đáp" not in t and "Chào" not in t


def test_medical_credit_headers_removed(adapt):
    q = _one(adapt, "dqdung_medqa", "Em đau bụng mấy ngày nay. Em cảm ơn bác sĩ. Nguyễn Thị Hương Mai(1994) Trả lời "
             "Được giải đáp bởiBác sĩ Lê Thu Phương- Khoa Nhi, Bệnh viện Đa khoa Quốc tế Vinmec Hải Phòng.")
    assert q == ["Em đau bụng mấy ngày nay."]
    a = _one(adapt, "hungnm_medqa", "Hỏi gì đó?", "Bạn nên theo dõi thêm.\nĐược giải đáp bởi Ths. Bs Nguyễn Thành Long - Chuyên gia", "answer")
    assert a == ["Bạn nên theo dõi thêm."]


def test_vinmec_credit_removed(adapt):
    rows = [{"url": "u1", "title": "t", "_split": "vinmec_article_content",
             "content": "Bài viết được tư vấn chuyên môn bởi Bác sĩ Nguyễn Văn Huy - Bác sĩ Hồi sức cấp cứu -\nKhoa Hồi sức - "
                        "Bệnh viện Đa khoa Quốc tế Vinmec Hạ Long\n.\nMáy thở đem lại nhiều lợi ích quan trọng."},
            {"url": "u2", "title": "t", "_split": "vinmec_article_content",
             "content": "Nội dung video được tư vấn chuyên môn bởi Bác sĩ Lê Hồng, Bệnh viện ĐKQT Vinmec Times City\nDưa hấu rất tốt."}]
    texts = [r.text for r in adapt("vi_healthcare", rows)]
    assert texts == ["Máy thở đem lại nhiều lợi ích quan trọng.", "Dưa hấu rất tốt."]
    vh = adapt("vihealthcorpus", [{"content": "Bài viết được tư vấn chuyên môn bởi ThS.BS Vũ Tấn Phúc - Khoa Nội, Bệnh viện Đa khoa Quốc tế Vinmec Phú Quốc. Viêm gan B là bệnh truyền nhiễm."}])
    assert [r.text for r in vh] == ["Viêm gan B là bệnh truyền nhiễm."]


def test_medical_greetings(adapt):
    for g, rest in (("Chào cô!", "Cô nên đi khám sớm."), ("Chào anh,", "Anh nên đi khám sớm."),
                    ("Chào em\n", "Em nên đi khám sớm."), ("Xin chào bác sĩ,", "Em bị đau đầu.")):
        assert _one(adapt, "hungnm_medqa", "x y z?", f"{g} {rest}", "answer") == [rest]
    assert _one(adapt, "hungnm_medqa", "x y z?", "Chào bạn bè thân mến, hôm nay trời đẹp.", "answer")[0].startswith("Chào bạn bè")
    assert _one(adapt, "hungnm_medqa", "chào em, em bị đau đầu", "ok nhé.")[0] == "Em bị đau đầu"


def test_medical_question_signoff(adapt):
    assert _one(adapt, "dqdung_medqa", "Em bị đau bụng có sao không? Cảm ơn bác sĩ.") == ["Em bị đau bụng có sao không?"]
    assert _one(adapt, "dqdung_medqa", "Em bị đau bụng có sao không? Em cảm ơn.") == ["Em bị đau bụng có sao không?"]
    # sign-off kept in answers
    assert "cảm ơn" in _one(adapt, "dqdung_medqa", "Hỏi gì đó nhỉ?", "Bạn nên nghỉ. Cảm ơn bạn đã hỏi.", "answer")[0].lower()


def test_medical_capitalises_segment_start(adapt):
    assert _one(adapt, "dqdung_medqa", "em bị đau bụng có sao không?") == ["Em bị đau bụng có sao không?"]


def test_medical_intro_variants(adapt):
    cases = [
        "Bác sĩ xin được giải đáp câu hỏi: “Trật khớp có sao không?” như sau: Trật khớp là do chấn thương.",
        "Với câu hỏi “Trật khớp có sao không?”, xin được giải đáp như sau: Trật khớp là do chấn thương.",
        "Với câu hỏi “Trật khớp có sao không?” như sau: Trật khớp là do chấn thương.",
        "Với câu hỏi: “Trật khớp có sao không?” của bạn, Trật khớp là do chấn thương.",
        "Bác sĩ xin giải đáp thắc mắc “Trật khớp có sao không?” của bạn như sau:\nTrật khớp là do chấn thương.",
        "Để trả lời câu hỏi của bạn, bác sĩ xin được trả lời như sau: Trật khớp là do chấn thương.",
    ]
    for c in cases:
        assert _one(adapt, "dqdung_medqa", "Hỏi gì đó nhỉ?", c, "answer") == ["Trật khớp là do chấn thương."], c
    keep = "Để trả lời chính xác nhất bác sĩ cần bạn cung cấp thêm thông tin."
    assert _one(adapt, "dqdung_medqa", "Hỏi gì đó nhỉ?", keep, "answer") == [keep]


def test_medical_credit_regression_keeps_content():
    from vrw.adapters.medical import medical_clean
    a = "Bệnh nhân cần được tư vấn chuyên môn trước khi dùng thuốc. Hãy uống đủ nước."
    assert medical_clean(a, "answer") == a
    b = "Bạn nên được tư vấn chuyên môn kỹ hơn nhé. Bạn có thể đến Bệnh viện Chợ Rẫy để khám. Chúc bạn khỏe."
    assert medical_clean(b, "answer") == b


def test_credit_line_with_dotted_abbrev_and_flat_form():
    from vrw.adapters.medical import medical_clean
    t = "Bài viết được tư vấn chuyên môn bởi ThS.BS Nguyễn Anh Duy Tùng – Trung tâm Thông tin Y khoa, Bệnh viện Đa khoa Tâm Anh TP.HCM.\nMục lục"
    assert medical_clean(t) == "Mục lục"
    f = "Bài viết được tư vấn chuyên môn bởi Thạc sĩ, Bác sĩ A - Khoa Nhi - Bệnh viện Đa khoa Quốc tế Vinmec Times City. Viêm bàng quang là bệnh phổ biến."
    assert medical_clean(f) == "Viêm bàng quang là bệnh phổ biến."


def test_credit_after_newline_plus_space():
    from vrw.adapters.medical import medical_clean
    t = "Đau đầu nguy hiểm.\n Bài viết được tư vấn chuyên môn bởi ThS.BS Nguyễn Anh Duy Tùng – Trung tâm Y khoa, Bệnh viện Đa khoa Tâm Anh TP.HCM.\n Mục lục"
    assert medical_clean(t) == "Đau đầu nguy hiểm.\nMục lục"
