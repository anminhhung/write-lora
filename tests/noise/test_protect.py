from vrw.glossary import Term
from vrw.noise.protect import protected_spans, tokenize, detok


def _kinds(text, gl=()):
    return {text[a:b]: k for a, b, k in protected_spans(text, list(gl))}


def test_spans_kinds():
    t = "Gói V120 giá 120.000đ, gọi 0912345678 hoặc vào https://viettel.vn hay email a.b@x.com nhé"
    k = _kinds(t)
    assert k["V120"] == "code"
    assert k["120.000đ"] == "number"
    assert k["0912345678"] == "phone"
    assert k["https://viettel.vn"] == "url"
    assert k["a.b@x.com"] == "email"
    assert "Gói" not in k and "nhé" not in k


def test_latin_and_terms():
    gl = [Term("gói cước", "telecom", "g", ["goi cuoc"], "seed")]
    k = _kinds("Mua iPhone 15 Pro Max có eSIM, đo HbA1c, Gói cước rẻ", gl)
    for w in ("iPhone", "Pro", "Max", "eSIM"):
        assert k[w] == "latin", w
    assert k["HbA1c"] == "code" and k["15"] == "number"
    assert k["Gói cước"] == "term"
    assert "Mua" not in k and "rẻ" not in k


def test_tokenize_roundtrip():
    t = "Dòng 1: giá 3,5%.\n- Ý 2 tại www.abc.vn  và (x)…"
    assert detok(tokenize(t)) == t


def test_names_and_sentence_start():
    toks = tokenize("Lan gặp Minh. Sau đó\nAnh về")
    kinds = {t.text: t.kind for t in toks if t.kind not in ("space", "punct")}
    assert kinds["Minh"] == "name" and kinds["Lan"] == "word" and kinds["Sau"] == "word"
    assert kinds["Anh"] == "word"


def test_bare_domains_are_url():
    k = _kinds("Mua trên Shopee.vn hoặc đọc VnExpress.net, ở TP.HCM")
    assert k["Shopee.vn"] == "url" and k["VnExpress.net"] == "url"
    assert "TP.HCM" not in k and k["TP"] == "latin" and k["HCM"] == "latin"
