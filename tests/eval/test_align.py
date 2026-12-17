from vrw.eval.align import Edit, align_syllables


def pairs(es):
    return [(e.src_text, e.tgt_text) for e in es]


def test_align_simple():
    es = align_syllables("chiện khum thể", "chuyện không thể")
    assert pairs(es) == [("chiện", "chuyện"), ("khum", "không")]
    assert es[0].src_span == (0, 1) and es[1].tgt_span == (1, 2)


def test_align_identical():
    assert align_syllables("xin chào", "xin chào") == []


def test_align_merge_is_one_edit():
    es = align_syllables("hết cuốinăm rồi", "hết cuối năm rồi")
    assert es == [Edit((1, 2), (1, 3), "cuốinăm", "cuối năm")]


def test_align_split_is_one_edit():
    es = align_syllables("hết cuối năm rồi", "hết cuốinăm rồi")
    assert pairs(es) == [("cuối năm", "cuốinăm")]
    assert es[0].src_span == (1, 3) and es[0].tgt_span == (1, 2)


def test_align_merge_next_to_substitution():
    es = align_syllables("cuốinăm khum", "cuối năm không")
    assert pairs(es) == [("cuốinăm", "cuối năm"), ("khum", "không")]


def test_align_case_preserved_and_fold():
    assert pairs(align_syllables("Hà nội", "Hà Nội")) == [("nội", "Nội")]
    assert align_syllables("Hà nội", "Hà Nội", fold=True) == []


def test_align_insert_delete():
    assert pairs(align_syllables("tôi đi học", "tôi đã đi học")) == [("", "đã")]
    assert pairs(align_syllables("tôi đã đi học", "tôi đi học")) == [("đã", "")]
