from vrw.dedup import decontaminate, dedup
from vrw.record import Record


def rec(i, text, kind="clean", split=None):
    r = Record(id=str(i), source="t", domain="chung", kind=kind)
    if kind == "pair":
        r.src, r.tgt = text + " x", text
    else:
        r.text = text
    if split:
        r.meta["split"] = split
    return r


A = "Hôm nay chúng tôi đi tham quan bảo tàng lịch sử quốc gia cùng với các bạn học sinh trong lớp mười hai"


def test_dedup_exact_ignores_case_and_diacritics():
    out = dedup([rec(1, A), rec(2, A.upper()), rec(3, "Hom nay " + A[8:])], key="text")
    assert [r.id for r in out] == ["1"]


def test_dedup_near():
    # 20 words, ONE mid-sentence word differs
    w = "một hai ba bốn năm sáu bảy tám chín mười mười_một mười_hai mười_ba mười_bốn mười_lăm mười_sáu mười_bảy mười_tám mười_chín hai_mươi".split()
    w2 = list(w); w2[10] = "khác"
    out = dedup([rec(1, " ".join(w)), rec(2, " ".join(w2))], key="text")
    assert [r.id for r in out] == ["1"]


def test_dedup_keeps_distinct():
    out = dedup([rec(1, A), rec(2, "Giá cổ phiếu ngân hàng tăng mạnh trong phiên giao dịch sáng nay do dòng tiền đổ vào")], key="text")
    assert len(out) == 2


def test_dedup_pair_on_tgt():
    out = dedup([rec(1, A, "pair"), rec(2, A, "pair")], key="tgt")
    assert [r.id for r in out] == ["1"]


def test_decontaminate():
    vsec = Record(id="v", source="vsec", domain="chung", kind="pair", src=A + " sai", tgt=A, meta={"split": "test"})
    train = [rec(1, "Tin tức: " + A + " và kết thúc."), rec(2, "Giá cổ phiếu ngân hàng tăng mạnh trong phiên giao dịch sáng nay do dòng tiền")]
    assert [r.id for r in decontaminate(train, [vsec])] == ["2"]


def test_decontaminate_short_sentence():
    vsec = Record(id="v", source="vsec", domain="chung", kind="pair", src="Tôi đi học nhé", tgt="Tôi đi học nhé.", meta={"split": "test"})
    train = [rec(1, "tôi đi học nhé."), rec(2, "Tôi đi chợ nhé")]
    assert [r.id for r in decontaminate(train, [vsec])] == ["2"]
