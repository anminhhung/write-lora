import random
import unicodedata

from vrw.noise import ops
from vrw.noise.protect import detok, tokenize
from vrw.text import is_valid_syllable


def _run(op, text, seeds=range(200), **kw):
    return {detok(op(tokenize(text), random.Random(s), **kw)) for s in seeds}


def test_ops_individual():
    assert _run(ops.telex_leak, "việt") <= {"vieetj", "vieejt", "viêtj"}
    assert len(_run(ops.telex_leak, "việt")) >= 2
    assert "no lắng" in _run(ops.dialect_swap, "lo lắng")
    assert detok(ops.drop_diacritics_all(tokenize("Đường phố"), random.Random(0))) == "Duong pho"


def test_tone_confusion_valid_nfc():
    outs = _run(ops.tone_confusion, "Cảm ơn bạn đã hỗ trợ")
    assert "Cảm ơn bạn đã hổ trợ" in outs or "Cãm ơn bạn đã hỗ trợ" in outs
    for o in outs:
        assert o == unicodedata.normalize("NFC", o)
        assert all(is_valid_syllable(w) for w in o.split())
        assert sum(a != b for a, b in zip(o.split(), "Cảm ơn bạn đã hỗ trợ".split())) <= 1


def test_dialect_swap_only_valid():
    for o in _run(ops.dialect_swap, "trường học nắng chiều xinh rất đẹp"):
        assert all(is_valid_syllable(w) for w in o.split()), o


def test_vni_leak():
    assert _run(ops.vni_leak, "việt") <= {"vie65t", "viet65", "viêt5", "vie6t5"}


def test_keyboard_typo_ascii_only():
    for o in _run(ops.keyboard_typo, "đường"):
        assert "đ" in o and "ư" in o and "ờ" in o
    assert _run(ops.keyboard_typo, "ươ") == {"ươ"}


def test_teencode_and_case():
    outs = _run(ops.teencode, "Không được")
    assert outs & {"K được", "Ko được", "Không dc", "Không đc", "Hok được", "Khum được"}


def test_protected_untouched_by_ops():
    text = "gọi 0912345678 về V120 iPhone"
    for op in (ops.drop_diacritics_word, ops.tone_confusion, ops.dialect_swap, ops.keyboard_typo,
               ops.telex_leak, ops.space_error, ops.lower_strip_punct, ops.drop_diacritics_all):
        for o in _run(op, text, seeds=range(50)):
            for w in ("0912345678", "V120", "iPhone"):
                assert w in o, (op.__name__, o)


def test_tone_confusion_composes_with_vowel_marks():
    # NFD puts dot-below before the circumflex/horn: một -> mốt must compose, never "mó̂t"
    for w in ("một", "hiện", "việc", "được", "lộ"):
        for o in _run(ops.tone_confusion, w):
            assert not any(unicodedata.combining(c) for c in o), (w, o)
    assert "đốc" in _run(ops.tone_confusion, "độc", seeds=range(500))


def test_names_not_edited_by_word_ops():
    text = "Hôm qua anh Nguyễn Thái Hưng ở Hà Nội."
    for op in (ops.tone_confusion, ops.dialect_swap, ops.drop_diacritics_word, ops.keyboard_typo, ops.telex_leak):
        for o in _run(op, text, seeds=range(50)):
            assert "Nguyễn Thái Hưng" in o and "Hà Nội" in o, (op.__name__, o)


def test_lower_strip_punct_no_glue():
    t = detok(ops.lower_strip_punct(tokenize('Đau đầu...Vì thế, uống "thuốc" V120 (eSIM).'), random.Random(0)))
    assert t == "đau đầu vì thế uống thuốc V120 eSIM"


def test_term_corrupt_case_and_plausible():
    from vrw.glossary import Term
    from vrw.noise.protect import TermIndex
    gl = [Term("Gọng Kính", "sales", "x", ["Gọn Kính", "Gọng Kíh"], "ecom_ner"),
          Term("dị ứng", "y_te", "x", ["di ung", "giị ứng", "rị ứng"], "vietent")]
    idx = TermIndex(gl)
    outs = {detok(ops.term_corrupt(tokenize("Mua gọng kính và trị dị ứng", idx), random.Random(s), plausible=True))
            for s in range(100)}
    assert "Mua gọn kính và trị dị ứng" in outs
    assert not any("giị" in o or "di ung" in o or "Kíh" in o or "Kính" in o for o in outs), outs


def test_tone_class_shares_per_edit():
    # few hỏi/ngã syllables among many sắc/nặng ones: hỏi<->ngã must still be ~85% of edits
    text = "Tôi thấy họ học tốt, mặc áo đẹp, đọc sách và hiểu rõ"
    cls = {"hn": 0, "sn": 0}
    for s in range(400):
        o = detok(ops.tone_confusion(tokenize(text), random.Random(s)))
        changed = [b for a, b in zip(text.split(), o.split()) if a != b]
        if changed:
            cls["hn" if any(c in unicodedata.normalize("NFD", changed[0]) for c in "\u0309\u0303") else "sn"] += 1
    assert cls["hn"] / sum(cls.values()) >= 0.8, cls


def test_no_huyen_nga_no_function_word_sac_nang_no_iy():
    for w in ("là", "và", "đồ", "có", "một", "các", "bị"):
        assert _run(ops.tone_confusion, w) == {w}, w
    assert _run(ops.dialect_swap, "lý") <= {"lý", "ný"}
    assert "lí" not in _run(ops.dialect_swap, "kỹ thuật lý do")


def test_dialect_swap_not_dominated_by_frequent_word():
    from collections import Counter
    c = Counter()
    text = "Đây là nơi người dân sống lâu năm và làm nghề nông"
    for s in range(1000):
        o = detok(ops.dialect_swap(tokenize(text), random.Random(s)))
        c.update(a for a, b in zip(text.split(), o.split()) if a != b)
    assert c["là"] / sum(c.values()) < 0.15, c.most_common(5)


def test_lower_strip_punct_keeps_abbreviations_and_domains():
    t = detok(ops.lower_strip_punct(tokenize("Mua ở Shopee.vn, đọc VnExpress.net tại TP.HCM. Công ty ABC Co.,Ltd."),
                                    random.Random(0)))
    assert t == "mua ở Shopee.vn đọc VnExpress.net tại TP.HCM công ty ABC Co.,Ltd", t


def test_title_case_product_title_editable():
    text = "Nồi Chiên Không Dầu Philips HD9280 Hàng Chính Hãng Bảo Hành Toàn Quốc"
    edited = set()
    for s in range(100):
        o = detok(ops.dialect_swap(tokenize(text), random.Random(s)))
        edited.update(i for i, (a, b) in enumerate(zip(text.split(), o.split())) if a != b)
    assert edited - {0}
