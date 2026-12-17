import unicodedata

import pytest

from vrw.text import (
    is_valid_syllable,
    normalize_text,
    segment,
    strip_diacritics,
    tone_style_key,
    valid_syllable_ratio,
)


def test_tone_placement_old_style():
    assert normalize_text("hoà thuận, thuỷ lợi, khoẻ") == "hòa thuận, thủy lợi, khỏe"
    assert normalize_text("hoàn thành thuyền") == "hoàn thành thuyền"


def test_tone_placement_edge_cases():
    assert normalize_text("Hoá đơn quý, HOÀ, khoắng, hoài") == "Hóa đơn quý, HÒA, khoắng, hoài"


def test_normalize_is_nfc_and_strips_invisibles():
    nfd = unicodedata.normalize("NFD", "tiếng Việt")
    assert normalize_text(nfd + "​\x07 ") == "tiếng Việt"
    assert normalize_text("a  \t b \n\n c") == "a b\n\nc"


def test_fix_glued_punct():
    assert normalize_text("có sao không?Cảm ơn") == "có sao không? Cảm ơn"
    assert normalize_text("3.5 triệu, v1.2") == "3.5 triệu, v1.2"


def test_glued_punct_leaves_urls_and_abbrevs():
    assert normalize_text("xem google.com và TP.HCM") == "xem google.com và TP.HCM"


def test_valid_syllable():
    for t in ["nghiêng", "quốc", "giữa", "khuỷu", "đẹp", "ngóc"]:
        assert is_valid_syllable(t), t
    for t in ["ddaau", "vieetj", "kũg", "sátng", "mảjg", "ngãc"]:
        assert not is_valid_syllable(t), t


def test_valid_syllable_more():
    for t in ["gì", "gìn", "quý", "khuya", "thuở", "Nguyễn", "Quỳnh", "tuýp", "Đắk", "hòa", "hoà", "ghế", "kỹ", "xoong"]:
        assert is_valid_syllable(t), t
    for t in ["ghă", "ka", "ce", "ngi", "qu", "quo", "hoàà", "ác̃", "", "abc"]:
        assert not is_valid_syllable(t), t


def test_valid_ratio_ignores_foreign():
    assert valid_syllable_ratio("Uống amoxicillin 500mg, kiểm tra HbA1c và eSIM") == 1.0


def test_valid_ratio_counts_typos():
    # 4 countable tokens, "ddaau" (telex typo) is counted as invalid
    assert valid_syllable_ratio("tôi bị ddaau đầu") == pytest.approx(0.75)
    assert valid_syllable_ratio("500mg HbA1c") == 0.0  # nothing countable


def test_segment_keeps_newlines():
    text = "- Một hai ba bốn năm sáu bảy tám chín mười mười một mười hai mười ba.\n" \
           "- Hai ba bốn năm sáu bảy tám chín mười mười một mười."
    assert len(text.split()) == 30
    segs = segment(text)
    assert segs == [text]
    assert "\n" in segs[0]

    sent = " ".join(["từ"] * 19) + "."
    long = " ".join([sent] * 15)  # 300 words, 20-word sentences
    segs = segment(long)
    assert len(segs) > 1
    assert all(len(s.split()) <= 120 for s in segs)
    assert " ".join(" ".join(segs).split()) == " ".join(long.split())
    assert all(s.endswith(".") for s in segs)  # never cut mid-sentence


def test_segment_overlong_sentence_is_hard_split():
    words = ["chữ"] * 250
    segs = segment(" ".join(words), max_words=100)
    assert [len(s.split()) for s in segs] == [100, 100, 50]


def test_strip_diacritics_and_tone_key():
    assert strip_diacritics("Đường phố Hà Nội") == "Duong pho Ha Noi"
    assert tone_style_key("Hoà THUỶ") == tone_style_key("hòa thủy") == "hòa thủy"


def test_normalize_leaves_urls_and_emails_untouched():
    for s in ["xem https://viettel.vn/goi-cuoc?ma=V120&ky=30N nhé",
              "https://x.vn/a?b=Cd,Ef",
              "link https://vn.com/Hoà?x=1;Y và www.abc.vn/thuỷ?a=1,b=2",
              "gửi về cskh.hoà@mail.vn,cảm ơn"]:
        out = normalize_text(s)
        for tok in s.split():
            if "://" in tok or tok.startswith("www.") or "@" in tok:
                assert tok.split(",cảm")[0] in out, (s, out)
    assert normalize_text("xem https://a.vn/x?y=1 nhé?Cảm ơn") == "xem https://a.vn/x?y=1 nhé? Cảm ơn"


def test_valid_ratio_counts_teencode_and_telex():
    assert valid_syllable_ratio("mk vs bn đi chơi") < 0.97
    assert valid_syllable_ratio("Ko biết") < 1
    assert valid_syllable_ratio("Dc thì đi") < 1
    assert valid_syllable_ratio("tks bn nha") < 0.97
    assert valid_syllable_ratio("hôm nay vieetj nam ddepj quá") < 0.97
    assert valid_syllable_ratio("Ddaau quá") < 1
    # foreign proper nouns, units, URLs stay excluded
    assert valid_syllable_ratio("Ông Biden gặp Sony, uống 5 mg/ngày, xem https://abc.vn") == 1.0
    assert valid_syllable_ratio("Sony ra mắt máy mới") == 1.0


def test_normalize_unescapes_html_entities():
    assert normalize_text("Dolce&amp; Gabbana &quot;Nhất&quot;") == 'Dolce& Gabbana "Nhất"'
