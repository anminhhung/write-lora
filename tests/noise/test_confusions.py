from collections import Counter

from vrw.noise.confusions import load_confusions, mine_confusions, save_confusions


def test_mine_counts():
    pairs = [("tôi dc đi", "tôi được đi")] * 3
    assert mine_confusions(pairs)["được"]["dc"] == 3


def test_min_count_and_punct_and_case():
    pairs = [("Khum, biết", "Không, biết"), ("khum biết", "không biết"), ("khum.", "không."),
             ("xyz ạ", "abc ạ")]
    c = mine_confusions(pairs)
    assert c["không"] == Counter({"khum": 3})
    assert "abc" not in c


def test_drops_tone_style_only_and_caps():
    pairs = [("hoà bình", "hòa bình")] * 5
    assert mine_confusions(pairs) == {}
    many = [(f"a{i} x", "b x") for i in range(30) for _ in range(3)]
    assert len(mine_confusions(many, max_forms=20)["b"]) == 20


def test_merge_split_keys():
    c = mine_confusions([("cuốinăm", "cuối năm")] * 3)
    assert c["cuối năm"]["cuốinăm"] == 3


def test_roundtrip(tmp_path):
    c = {"được": Counter({"dc": 3, "đc": 5})}
    save_confusions(c, tmp_path / "c.json")
    assert load_confusions(tmp_path / "c.json") == c


def test_per_source_normalisation():
    from vrw.noise.confusions import mine_confusions_multi
    big = [("tôi dc đi", "tôi được đi")] * 1000
    small = [("nhà tkể", "nhà thể")] * 10
    c = mine_confusions_multi({"big": iter(big), "small": iter(small)})
    assert c["được"]["dc"] == c["thể"]["tkể"] == 10**6  # equal mass per source despite 100x size


def test_many_to_one_subpart_not_mined():
    from vrw.noise.confusions import mine_confusions_multi
    pairs = [("cô ty lớn", "công ty lớn")] * 5  # 1:1 -> mined
    blocks = [("xin cô abc yêu", "xin công ty bán hàng yêu")] * 5  # 3 vs 2 block, unequal -> skipped
    c = mine_confusions_multi({"a": iter(pairs + blocks)}, min_count=3)
    assert "bán hàng" not in c and "công ty" not in c
    assert mine_confusions(blocks) == {}


def test_common_word_needs_two_sources():
    from vrw.noise.confusions import mine_confusions_multi
    p = [("cô ty", "công ty")] * 5  # "cô" is a common valid syllable
    assert "công" not in mine_confusions_multi({"a": iter(p)})
    assert mine_confusions_multi({"a": iter(p), "b": iter(p)})["công"]["cô"] > 0
