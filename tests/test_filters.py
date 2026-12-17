import json
from pathlib import Path

from vrw.filters import char_error_rate, filter_clean, filter_noisy, filter_pair
from vrw.record import Record


def pair(src, tgt, id="x:1"):
    return Record(id=id, source="t", domain="chung", kind="pair", src=src, tgt=tgt)


def clean(text):
    return Record(id="c", source="t", domain="chung", kind="clean", text=text)


def test_cer():
    assert abs(char_error_rate("abc", "abd") - 1 / 3) < 1e-6
    assert char_error_rate("", "") == 0.0


def test_reject_heavy_shynbui():
    # tests/fixtures/shynbui.jsonl line 1 has CER 0.19 (< 0.35), so use a ShynBui-style heavy garble
    src = "tgô qwa vẹc thụchen kắc kê hcạh nảy dều ap dnug"
    tgt = "Thông qua việc thực hiện các kế hoạch này đều áp dụng."
    ok, why = filter_pair(pair(src, tgt))
    assert not ok and why == "cer_too_high"


def test_keep_vsec_like_pair():
    src = "Rất dễ hiểu nhầm về chức năng và vai trò của hai cơ quan này là mọt, nhưng thực tế không phải như vậy."
    tgt = "Rất dễ hiểu nhầm về chức năng và vai trò của hai cơ quan này là một, nhưng thực tế không phải như vậy."
    assert filter_pair(pair(src, tgt)) == (True, "")


def test_reject_mt_artifact():
    ok, why = filter_clean(clean("Sure, đây là bản dịch của câu văn mà bạn đã yêu cầu hôm qua."))
    assert not ok and why == "mt_artifact"
    assert not filter_clean(clean("Dưới đây là bản dịch của đoạn văn bạn gửi cho tôi nhé."))[0]


def test_clean_rules():
    assert filter_clean(clean("Hôm nay trời nắng đẹp và chúng tôi đi chơi công viên."))[0]
    assert filter_clean(clean("Hôm nay trời"))[1] == "too_short"
    assert filter_clean(clean("Hôm nay <b>trời</b> nắng đẹp và chúng tôi đi chơi."))[1] == "html_or_template"
    assert filter_clean(clean("Hôm nay trời nắng đẹp quááááá và chúng tôi đi chơi."))[1] == "char_repeat"
    assert filter_clean(clean("Hôm nay trời nắng đẹp và chúng tôi đi chơi ko dc nữa."))[1] == "low_valid_ratio"
    assert filter_clean(clean("Với câu hỏi của bạn, chúng tôi xin trả lời như sau: bạn nên đi khám sớm."))[1] == "boilerplate"
    assert filter_clean(clean("Bài viết được tư vấn chuyên môn bởi bác sĩ về các bệnh thường gặp."))[1] == "boilerplate"


def test_number_change_rejected():
    ok, why = filter_pair(pair("Công ty có 120 nhân viên làm việc tại đây rồi.", "Công ty có 125 nhân viên làm việc tại đây rồi."))
    assert not ok and why in ("number_change", "cer_too_high")
    assert filter_pair(pair("Công ty có 120 nhân viên làm việc tại dây rồi.", "Công ty có 120 nhân viên làm việc tại đây rồi."))[0]


def test_noisy_length_only():
    r = Record(id="n", source="t", domain="cskh", kind="noisy", text="ko dc ạ shop oi")
    assert filter_noisy(r)[0]
    assert filter_noisy(Record(id="n", source="t", domain="cskh", kind="noisy", text="ok ạ"))[1] == "too_short"


def test_pair_tgt_tolerates_brand_tokens():
    tgt = "Hôm nay trời nắng đẹp và chúng tôi đi chơi công viên tesla key fob"  # valid ratio ~0.92
    assert filter_pair(pair(tgt.replace("chúng tôi", "chúg tôi"), tgt)) == (True, "")


def test_pair_tgt_min_three_words():
    assert filter_pair(pair("Xa Yen Bai", "Xã Yên Bài")) == (True, "")
    assert filter_pair(pair("Xa Yen", "Xã Yên"))[1] == "tgt_too_short"


def test_clean_text_keeps_strict_ratio():
    s = "Hôm nay trời nắng đẹp và chúng tôi đi chơi công viên tesla key fob"
    assert filter_clean(clean(s))[1] == "low_valid_ratio"
