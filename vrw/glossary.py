"""Per-domain terminology lists (term + typical wrong variants) for noise injection / eval.

Sources: lexicons (VietENT, stock_symbols, ViFinQA, ecom_ner, hand-written seeds) plus TF-IDF
candidates mined from domain text vs. general text. Noisy-only datasets are never mined.
"""
from __future__ import annotations

import functools
import math
import random
import re
import unicodedata
import zlib
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path

from vrw.record import read_jsonl
from vrw.text import is_valid_syllable, strip_diacritics

DOMAINS = ["y_te", "tai_chinh", "kinh_te", "sales", "phap_ly", "cskh", "telecom", "chung"]
MAX_TFIDF = 300
MAX_VARIANTS = 6
MINING_POOL = {"sales": "sales/ecom_ner"}  # product titles are cleaner than generated descriptions
TEXT_CAP = 40000  # docs sampled per domain for mining


@dataclass
class Term:
    term: str
    domain: str
    group: str
    variants: list[str]
    source: str


# ------------------------------------------------------------------ seeds
_SEEDS: dict[str, dict[str, list[str]]] = {
    "telecom": {
        "dịch vụ": ["gói cước", "data", "4G", "5G", "eSIM", "SIM", "roaming", "chuyển mạng giữ số", "OTP",
                    "nạp tiền", "thuê bao", "trả trước", "trả sau", "cước phí", "tin nhắn", "cuộc gọi",
                    "hotline", "tổng đài", "băng thông", "wifi", "cáp quang", "internet", "data roaming",
                    "đăng ký gói", "gia hạn gói", "hủy gói", "tài khoản chính", "tài khoản khuyến mãi",
                    "dung lượng data", "tốc độ mạng", "sóng yếu", "mất sóng", "đổi SIM", "khóa SIM",
                    "mở khóa SIM", "đăng ký thông tin thuê bao", "gọi quốc tế", "truyền hình", "thẻ cào",
                    "mã thẻ nạp", "ứng ra", "dịch vụ giá trị gia tăng", "nhắn tin SMS", "cước data"],
        "nhà mạng": ["Viettel", "Vinaphone", "MobiFone", "Vietnamobile", "Gmobile", "iTel", "Reddi", "VNPT",
                     "FPT Telecom", "My Viettel", "My VNPT"],
    },
    "cskh": {
        "dịch vụ": ["chăm sóc khách hàng", "tổng đài viên", "khiếu nại", "phản hồi", "hoàn tiền", "hoàn trả",
                    "đổi trả", "bảo hành", "mã đơn hàng", "mã vận đơn", "phiếu hỗ trợ", "hỗ trợ kỹ thuật",
                    "yêu cầu hỗ trợ", "thời gian xử lý", "giờ làm việc", "đường dây nóng", "email hỗ trợ",
                    "xác nhận đơn hàng", "hủy đơn hàng", "thông tin liên hệ", "mức độ hài lòng",
                    "đánh giá dịch vụ", "tư vấn viên", "giải quyết khiếu nại", "bồi thường", "liên hệ lại",
                    "tiếp nhận yêu cầu", "chính sách đổi trả", "chính sách bảo hành", "phí vận chuyển",
                    "thanh toán khi nhận hàng", "tài khoản khách hàng", "quên mật khẩu", "xác thực OTP",
                    "mã giảm giá", "điểm tích lũy", "thành viên VIP", "gói bảo hiểm"],
    },
    "phap_ly": {
        "văn bản": ["Nghị định", "Thông tư", "Bộ luật", "Luật", "Nghị quyết", "Quyết định", "Pháp lệnh",
                    "Hiến pháp", "Bộ luật Dân sự", "Bộ luật Hình sự", "Bộ luật Lao động",
                    "Bộ luật Tố tụng dân sự", "Bộ luật Tố tụng hình sự", "Luật Doanh nghiệp", "Luật Đất đai",
                    "Luật Giao thông đường bộ", "Luật Hôn nhân và Gia đình", "Luật Đầu tư", "Luật Thuế",
                    "Luật Xử lý vi phạm hành chính", "Công văn", "Chỉ thị"],
        "thuật ngữ": ["bản án", "khởi kiện", "khởi tố", "truy tố", "tạm giam", "tạm giữ", "bị can", "bị cáo",
                      "nguyên đơn", "bị đơn", "người bị hại", "luật sư", "thẩm phán", "kiểm sát viên",
                      "viện kiểm sát", "tòa án nhân dân", "hợp đồng", "tranh chấp", "thừa kế", "di chúc",
                      "ly hôn", "quyền nuôi con", "tài sản chung", "xử phạt vi phạm hành chính", "tình tiết giảm nhẹ",
                      "tình tiết tăng nặng", "thời hiệu", "án treo", "cải tạo không giam giữ", "bồi thường thiệt hại",
                      "giấy chứng nhận quyền sử dụng đất", "sổ đỏ", "sổ hồng", "công chứng", "chứng thực",
                      "thi hành án", "kháng cáo", "kháng nghị", "giám đốc thẩm", "tái thẩm", "phúc thẩm",
                      "sơ thẩm", "trách nhiệm hình sự", "năng lực hành vi dân sự"],
    },
    "kinh_te": {
        "thuật ngữ": ["GDP", "lạm phát", "CPI", "tăng trưởng kinh tế", "xuất khẩu", "nhập khẩu", "thặng dư thương mại",
                      "thâm hụt ngân sách", "ngân sách nhà nước", "chính sách tiền tệ", "chính sách tài khóa",
                      "tỷ giá", "dự trữ ngoại hối", "đầu tư trực tiếp nước ngoài", "FDI", "doanh nghiệp nhỏ và vừa",
                      "thị trường bất động sản", "trái phiếu doanh nghiệp", "tổng cục thống kê", "Ngân hàng Nhà nước",
                      "Bộ Tài chính", "Bộ Kế hoạch và Đầu tư", "kim ngạch xuất khẩu", "chỉ số giá tiêu dùng",
                      "an sinh xã hội", "thị trường lao động", "tỷ lệ thất nghiệp", "chuỗi cung ứng", "đầu tư công",
                      "giải ngân vốn", "thuế giá trị gia tăng", "thuế thu nhập doanh nghiệp", "PMI"],
    },
    "tai_chinh": {
        "ngân hàng": ["Vietcombank", "BIDV", "Techcombank", "VPBank", "MB", "ACB", "Agribank", "VietinBank",
                      "Sacombank", "TPBank", "HDBank", "SHB", "VIB", "MSB", "OCB", "SeABank", "LPBank", "Eximbank",
                      "SCB", "Nam A Bank", "Bac A Bank", "ABBank", "Kienlongbank", "PVcomBank", "Vietbank",
                      "BaoVietBank", "NCB", "Ngân hàng Nhà nước", "Ngân hàng Thương mại Cổ phần"],
        "thuật ngữ": ["lãi suất", "cổ phiếu", "trái phiếu", "cổ tức", "vốn hóa", "thanh khoản", "chứng khoán",
                      "tiền gửi tiết kiệm", "thẻ tín dụng", "thẻ ghi nợ", "chuyển khoản", "sao kê", "số dư",
                      "khoản vay", "nợ xấu", "thế chấp", "lợi nhuận sau thuế", "doanh thu thuần", "tổng tài sản",
                      "vốn chủ sở hữu", "VN-Index", "HOSE", "HNX", "UPCoM", "ROE", "ROA", "EPS"],
    },
    "sales": {
        "thuật ngữ": ["freeship", "flash sale", "voucher", "combo", "chính hãng", "bảo hành", "giao hàng",
                      "đặt hàng", "giỏ hàng", "mã giảm giá", "khuyến mãi", "hàng order", "hàng sale",
                      "thanh toán khi nhận hàng", "COD", "Shopee", "Lazada", "Tiki", "Sendo", "TikTok Shop"],
    },
}


def seed_terms(domain: str) -> list[tuple[str, str]]:
    return [(t, g) for g, ts in _SEEDS.get(domain, {}).items() for t in ts]


# ------------------------------------------------------------------ variants
_ONSET_SWAPS = [("ch", "tr"), ("tr", "ch"), ("s", "x"), ("x", "s"), ("d", "gi"), ("gi", "d"), ("r", "d"),
                ("d", "r"), ("l", "n"), ("n", "l"), ("gi", "r")]
_CODA_SWAPS = [("ng", "n"), ("n", "ng"), ("c", "t"), ("t", "c")]
_VOWELS = "aeiouy"
_DIGRAPH_ONSET = {"ch", "ph", "th", "sh", "nh", "kh", "tr", "gh", "ng", "qu", "gi"}
_CODA_MAP = {"b": "p", "d": "t", "g": "c", "k": "c", "f": "p", "s": "t", "v": "p", "x": "c", "z": "t",
             "l": "n", "r": "", "h": "", "j": "t", "w": "", "q": "c"}
_LATIN_RE = re.compile(r"[A-Za-z]+")


def _onset_vn(on: str, nxt: str) -> str:
    if on in ("c",) and nxt[:1] in ("e", "i", "y"):
        return "x"
    if on == "k":
        return "k" if nxt[:1] in ("e", "i", "y") else "c"
    return {"s": "x", "ss": "x", "sh": "s", "f": "ph", "z": "d", "j": "d", "w": "v", "d": "đ", "q": "qu",
            "ck": "c", "cc": "c"}.get(on, on)


def _syllabify(w: str) -> list[tuple[str, str, str]]:
    """Split a lowercase Latin word into (onset, nucleus, coda) triples; doubled letters collapse."""
    w = re.sub(r"([b-df-hj-np-tv-z])\1+", r"\1", w)
    groups = [(m.group(0), m.start(), m.end()) for m in re.finditer(r"[aeiouy]+", w)]
    if not groups:
        return []
    out = []
    prev_end = 0
    for i, (nuc, s, e) in enumerate(groups):
        cons_before = w[prev_end:s]
        next_s = groups[i + 1][1] if i + 1 < len(groups) else len(w)
        between = w[e:next_s]
        if i + 1 < len(groups):
            if len(between) >= 2 and between[:2] not in _DIGRAPH_ONSET and not (
                    len(between) == 2 and between[1] in "lr" and between[0] in "bcgpt"):
                coda, nxt_on = between[0], between[1:]
            elif len(between) >= 3:
                coda, nxt_on = between[0], between[1:]
            else:
                coda, nxt_on = "", between
        else:
            coda, nxt_on = between, ""
        onset = cons_before if i == 0 else out_on
        out.append((onset, nuc, coda))
        out_on = nxt_on
        prev_end = next_s
    return out


def vietnamize_latin(word: str) -> str:
    """'amoxicillin' -> 'a mô xi xi lin' (rule-based syllable transliteration)."""
    w = word.lower()
    sy = _syllabify(w)
    parts = []
    for i, (on, nuc, coda) in enumerate(sy):
        nuc_vn = nuc.replace("y", "i")
        if not coda and nuc_vn == "o":
            nuc_vn = "ô"
        elif not coda and nuc_vn == "e":
            nuc_vn = "ê"
        c_vn = ""
        if coda:
            c_vn = coda if coda in ("ch", "ng", "nh", "c", "m", "n", "p", "t") else "".join(
                _CODA_MAP.get(ch, ch) for ch in coda)
            c_vn = c_vn[:2]
        parts.append(_onset_vn(on, nuc_vn) + nuc_vn + c_vn)
    return " ".join(parts)


def _is_latin_token(tok: str) -> bool:
    return bool(re.fullmatch(r"[A-Za-z][A-Za-z0-9\-]*", tok)) and not is_valid_syllable(tok)


def _recase(orig: str, new: str) -> str:
    if orig.isupper() and len(orig) > 1:
        return new.upper()
    if orig[:1].isupper():
        return new[:1].upper() + new[1:]
    return new


def _split_syl(low: str):
    for on in ("ngh", "ng", "gh", "gi", "ch", "kh", "nh", "ph", "th", "tr", "qu", "b", "c", "d", "đ", "g", "h",
               "k", "l", "m", "n", "p", "r", "s", "t", "v", "x"):
        if low.startswith(on):
            return on, low[len(on):]
    return "", low


def _homophones(syl: str) -> list[str]:
    low = syl.lower()
    outs: list[str] = []
    on, rest = _split_syl(low)
    for a, b in _ONSET_SWAPS:
        if on == a:
            outs.append(b + rest)
    for a, b in _CODA_SWAPS:  # coda swap on the base letters (tone marks sit on vowels)
        if rest.endswith(a) and not (a == "n" and rest.endswith("ng")):
            outs.append(on + rest[: -len(a)] + b)
    nfd = unicodedata.normalize("NFD", low)
    if "̉" in nfd:
        outs.append(unicodedata.normalize("NFC", nfd.replace("̉", "̃")))
    if "̃" in nfd:
        outs.append(unicodedata.normalize("NFC", nfd.replace("̃", "̉")))
    return [_recase(syl, o) for o in outs if o != low and is_valid_syllable(o)]


def _edit1(tok: str, rng: random.Random) -> list[str]:
    outs = []
    if len(tok) >= 5:
        i = rng.randrange(1, len(tok) - 1)
        outs.append(tok[:i] + tok[i + 1:])
        j = rng.randrange(1, len(tok) - 2)
        outs.append(tok[:j] + tok[j + 1] + tok[j] + tok[j + 2:])
        k = rng.randrange(1, len(tok) - 1)
        outs.append(tok[:k] + tok[k] + tok[k:])
    return outs


@dataclass
class Known:
    """Words/phrases a variant must not collide with (a variant that is a real word is not an error)."""
    terms: set = field(default_factory=set)       # lowercase terms + candidates of all domains
    syllables: set = field(default_factory=set)   # common syllables/tokens in clean data (count >= 50)
    phrases: Counter = field(default_factory=Counter)  # occurrence counts of multi-token variant phrases


def _all_variants(term: str, seed: int = 42) -> list[str]:
    """Ordered candidate variants (unfiltered, uncapped), all different from the term."""
    rng = random.Random(seed ^ zlib.crc32(term.encode("utf-8")))
    cands: list[str] = []
    stripped = strip_diacritics(term)
    if stripped != term and len(term) > 3 and not term.isascii():
        cands.append(stripped)
    toks = term.split()
    latin_idx = [i for i, t in enumerate(toks) if len(t) >= 4 and t.isalpha() and _is_latin_token(t)]
    if latin_idx:  # Vietnamized pronunciation of the Latin token(s), rest unchanged
        cands.append(" ".join(vietnamize_latin(t) if i in latin_idx else t for i, t in enumerate(toks)))
    homo = []
    for i, t in enumerate(toks):
        if is_valid_syllable(t):
            homo += [" ".join(toks[:i] + [h] + toks[i + 1:]) for h in _homophones(t)]
    rng.shuffle(homo)
    cands += homo[:6]
    typo = []
    for i, t in enumerate(toks):
        if t.isalpha() and not (is_valid_syllable(t) and len(t) < 5):
            typo += [" ".join(toks[:i] + [e] + toks[i + 1:]) for e in _edit1(t, rng)]
    rng.shuffle(typo)
    cands += typo[:4]
    seen, out = {term, term.lower()}, []
    for c in cands:
        if c.strip() and c not in seen and c.lower() not in seen:
            seen.add(c)
            seen.add(c.lower())
            out.append(c)
    return out


def _is_known_variant(v: str, term: str, known: Known) -> bool:
    toks = tuple(v.lower().split())
    if " ".join(toks) in known.terms:
        return True
    if len(toks) == 1:
        return len(term.split()) == 1 and toks[0] in known.syllables or toks[0] in known.terms
    return known.phrases.get(toks, 0) >= 3


def make_variants(term: str, seed: int = 42, known: Known | None = None) -> list[str]:
    vs = _all_variants(term, seed)
    if known is not None:
        vs = [v for v in vs if not _is_known_variant(v, term, known)]
    return vs[:MAX_VARIANTS]


# ------------------------------------------------------------------ tsv
def save_tsv(path: str | Path, terms: list[Term]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        f.write("term\tdomain\tgroup\tvariants\tsource\n")
        for t in terms:
            f.write("\t".join([t.term, t.domain, t.group, "|".join(t.variants), t.source]) + "\n")


def load_tsv(path: str | Path) -> list[Term]:
    lines = Path(path).read_text(encoding="utf-8").split("\n")
    out = []
    for line in lines[1:]:
        if not line:
            continue
        term, domain, group, variants, source = line.split("\t")
        out.append(Term(term, domain, group, variants.split("|") if variants else [], source))
    return out


def save_candidates(path: str | Path, cands: list[tuple[str, float]]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        f.write("term\tscore\n")
        for t, s in cands:
            f.write(f"{t}\t{s:.4f}\n")


# ------------------------------------------------------------------ lexicon extraction
_COMPANY_RE = re.compile(
    r"((?:CTCP|Công ty Cổ phần|Công ty cổ phần|Tập đoàn)(?:\s+[^\s(),;:?]+){1,8}?)\s*\(([A-Z]{3})\)")


def extract_vifinqa_companies(text: str) -> list[tuple[str, str]]:
    """-> [(term, group)] with group 'company' / 'ticker'."""
    out = []
    for m in _COMPANY_RE.finditer(text):
        out.append((m.group(1).strip(), "company"))
        out.append((m.group(2), "ticker"))
    return out


_CO_SUFFIX = re.compile(r"\s+(?:Joint Stock Company|Joint Stock Co\.?|Corporation|Corp\.?|JSC|Company|Co\.,? Ltd\.?|"
                        r"Group|Holdings?)$", re.I)


def _stock_names(lexicon_dir: Path) -> list[str]:
    import pyarrow.parquet as pq
    out = []
    for p in sorted((lexicon_dir / "stock_symbols").glob("*.parquet")):
        for n in pq.read_table(p).column("name").to_pylist():
            n = _CO_SUFFIX.sub("", (n or "").strip())
            if len(n) >= 3 and re.search(r"[A-Za-z]{2}", n) and len(n.split()) <= 4:
                out.append(n)
    return out


def _vietent_terms(clean_dir: Path) -> list[tuple[str, str]]:
    p = clean_dir / "vietent.jsonl"
    if not p.exists():
        return []
    first: dict[str, tuple[str, str]] = {}
    for r in read_jsonl(p):
        key = r.meta.get("term")
        if not key or key in first:
            continue
        m = re.search(re.escape(key), r.text or "", re.I)
        first[key] = (m.group(0) if m else key.lower(), r.meta.get("group", ""))
    return list(first.values())


def _ecom_terms(clean_dir: Path) -> list[tuple[str, str]]:
    p = clean_dir / "ecom_ner.jsonl"
    if not p.exists():
        return []
    cnt: dict[tuple[str, str], Counter] = defaultdict(Counter)
    for r in read_jsonl(p):
        for e in r.meta.get("entities", []):
            if e["label"] in ("BRAND", "MODEL", "PRODUCT_TYPE") and e["text"].strip():
                cnt[(e["label"], e["text"].strip().lower())][e["text"].strip()] += 1
    out = []
    for (lab, low), surf in cnt.items():
        n = sum(surf.values())
        if len(low) < 2 or (lab == "MODEL" and n < 2) or (lab == "PRODUCT_TYPE" and n < 2):
            continue
        out.append((surf.most_common(1)[0][0], {"BRAND": "thương hiệu", "MODEL": "mẫu mã",
                                                 "PRODUCT_TYPE": "loại sản phẩm"}[lab]))
    return out


def lexicon_terms(domain: str, clean_dir: Path, lexicon_dir: Path) -> list[tuple[str, str, str]]:
    """-> [(term, group, source)] before dedupe."""
    out: list[tuple[str, str, str]] = []
    if domain == "y_te":
        out += [(t, g, "vietent") for t, g in _vietent_terms(clean_dir)]
    elif domain == "tai_chinh":
        out += [(n, "công ty", "stock_symbols") for n in _stock_names(lexicon_dir)]
        p = clean_dir / "vifinqa.jsonl"
        if p.exists():
            for r in read_jsonl(p):
                out += [(t, g, "vifinqa") for t, g in extract_vifinqa_companies(r.text or "")]
    elif domain == "sales":
        out += [(t, g, "ecom_ner") for t, g in _ecom_terms(clean_dir)]
    out += [(t, g, "seed") for t, g in seed_terms(domain)]
    return out


# ------------------------------------------------------------------ TF-IDF mining
STOP = set("""và hoặc là có được các những một của cho trong với khi để này đó thì mà bị ở tại từ đã sẽ đang
cũng như nhưng nếu vì do theo về sau trước rất còn lại đến ra vào lên không chưa nên cả mỗi mọi hơn nhất
bằng qua nó họ tôi anh chị em ông bà người việc cái con năm tháng ngày giờ phút hay hoặc tuy dù song bạn giúp thể nhiều điều khác thường làm tùy cần mình xin vậy ơn kê
được dễ thêm mới các tất sẽ rồi ạ nhé vâng dạ""".split())
_CHUNK_SPLIT = re.compile(r"[,.;:!?()\[\]{}\"“”‘’\n/|…\-–—*#<>=+]+|\d+")
_WORD = re.compile(r"[^\W\d_]+")


def _chunks(text: str):
    for ch in _CHUNK_SPLIT.split(text.lower()):
        toks = _WORD.findall(ch)
        if toks:
            yield toks


def _doc_ngrams(text: str, n: int, allowed: set | None = None) -> set:
    out = set()
    for toks in _chunks(text):
        for i in range(len(toks) - n + 1):
            g = tuple(toks[i:i + n])
            if allowed is None or g[:-1] in allowed:
                out.add(g)
    return out


BOUND = set("""dụng trị tra thao của và với so giữa các những này đó cho về là được bị có không đã sẽ đang rất hơn
nhất cụ hôm đây vậy mấy nhiều ít nào gì sao thế lên xuống ra vào số cựu trên mức tính trừ nhóm cùng đưa khiến
đạt ước siêu cực tương""".split())
_BOUND_LAST_ONLY = {"tổng", "phải", "gây", "hành", "thành", "việc", "vụ", "tỷ", "nhân", "tăng", "giảm", "lệch", "dưỡng",
                    "chống", "cao", "gần", "tình", "trú", "tìm", "hiện", "định"}
_INNER_BAD = {"và", "hoặc", "của", "với", "cho", "trong", "khi", "để", "là", "thì", "mà", "bởi", "vì"}
_BAD_INSIDE = [("bao", "nhiêu"), ("mấy",), ("so", "với"), ("giữa",), ("tp",), ("về",), ("chính", "hãng"),
               ("cao", "cấp"), ("tiện", "lợi"), ("tương", "thích"), ("cảnh", "sát", "tìm"), ("cảnh", "sát", "phát"),
               ("cảnh", "sát", "xác"), ("đẹp",), ("xinh",), ("hot",)]
SURNAMES = set("nguyễn trần lê phạm hoàng huỳnh phan vũ võ đặng bùi đỗ hồ ngô dương lý trịnh đinh".split())
_MIDDLE = set("văn thị hữu đức minh quang thanh ngọc xuân kim thu hồng anh công đình bá".split())
PROVINCES = [p.split() for p in """hà nội|hồ chí minh|sài gòn|tp|hải phòng|đà nẵng|cần thơ|an giang|bà rịa|vũng tàu|bắc giang|
bắc kạn|bạc liêu|bắc ninh|bến tre|bình định|bình dương|bình phước|bình thuận|cà mau|cao bằng|đắk lắk|đắk nông|
điện biên|đồng nai|đồng tháp|gia lai|hà giang|hà nam|hà tĩnh|hải dương|hậu giang|hòa bình|hưng yên|khánh hòa|
kiên giang|kon tum|lai châu|lâm đồng|lạng sơn|lào cai|long an|nam định|nghệ an|ninh bình|ninh thuận|phú thọ|
phú yên|quảng bình|quảng nam|quảng ngãi|quảng ninh|quảng trị|sóc trăng|sơn la|tây ninh|thái bình|thái nguyên|
thanh hóa|thừa thiên huế|tiền giang|trà vinh|tuyên quang|vĩnh long|vĩnh phúc|yên bái|huế|nha trang""".replace("\n", "").split("|")]


def _contains(g: tuple, sub: list | tuple) -> bool:
    n = len(sub)
    return any(tuple(g[i:i + n]) == tuple(sub) for i in range(len(g) - n + 1))


def _stop_phrase(g: tuple) -> bool:
    """True for phrases that are not clean terminology: stop/bound edges, names, places, generic quantifiers."""
    if g[0] in STOP or g[-1] in STOP or all(t in STOP for t in g):
        return True
    if g[0] in BOUND or (g[-1] in BOUND or g[-1] in _BOUND_LAST_ONLY):
        return True
    if any(_contains(g, b) for b in _BAD_INSIDE) or any(t in _INNER_BAD for t in g[1:-1]):
        return True
    if any(t.isascii() and len(t) <= 3 and not is_valid_syllable(t) for t in g):
        return True  # ticker-like codes
    if g[0] in SURNAMES and len(g) >= 2 and g[1] in _MIDDLE:
        return True
    return any(_contains(g, pv) for pv in PROVINCES)


def mine_candidates(domain_texts: list[str], general_texts: list[str], top_k: int = 2000,
                    min_df: int = 5, max_n: int = 5, proper_filter: bool = True) -> list[tuple[str, float]]:
    """TF-IDF style ranking of 1-4 syllable n-grams: log(1+df_domain) * idf_general. Apriori-pruned
    (5-grams are only used to detect truncated fragments);
    shorter n-grams are dropped when a longer candidate covers >=70% of their occurrences."""
    nd, ng = len(domain_texts), len(general_texts)
    if not nd:
        return []
    df: dict[int, Counter] = {}
    keep: set = set()
    for n in range(1, max_n + 1):
        c: Counter = Counter()
        for t in domain_texts:
            c.update(_doc_ngrams(t, n, keep if n > 1 else None))
        c = Counter({g: v for g, v in c.items() if v >= min_df})
        df[n] = c
        keep = set(c)
        if not keep:
            break
    bound_l, bound_r = set(), set()  # syllables that (almost) always occur glued to a neighbour: "nhiêu" <- "bao"
    for (a, b), v in df.get(2, {}).items():
        if a not in STOP and v >= 0.8 * df[1].get((b,), 1 << 30):
            bound_l.add(b)
        if b not in STOP and v >= 0.8 * df[1].get((a,), 1 << 30):
            bound_r.add(a)
    allg = {g for c in df.values() for g in c}
    gdf: Counter = Counter()
    by_n = defaultdict(set)
    for g in allg:
        by_n[len(g)].add(g)
    for t in general_texts:
        for n, gs in by_n.items():
            gdf.update(_doc_ngrams(t, n) & gs)
    allc = {g: v for c in df.values() for g, v in c.items()}
    cand = {g: v for g, v in allc.items() if not _stop_phrase(g) and g[0] not in bound_l and g[-1] not in bound_r}
    dead = set()
    for g, v in allc.items():  # n=5 and stop-edged phrases act only as fragment killers
        if len(g) > 1:
            thr = 0.7 if not (g[0] in STOP or g[-1] in STOP) else 0.9
            for sub in (g[:-1], g[1:]):
                if sub in cand and v >= thr * cand[sub]:
                    dead.add(sub)
    scored = []
    for g, v in cand.items():
        if g in dead or len(g) > 4:
            continue
        if ng and gdf.get(g, 0) / ng > (v / nd) / 5:  # must be >=5x more frequent in domain than in general
            continue
        idf = math.log((ng + 1) / (gdf.get(g, 0) + 1))
        s = math.log(1 + v) * idf
        if s > 0:
            scored.append((" ".join(g), s))
    scored.sort(key=lambda x: (-x[1], x[0]))
    if proper_filter:
        scored = _drop_proper_nouns(scored[: top_k * 3], domain_texts)
    return scored[:top_k]


def _drop_proper_nouns(scored: list[tuple[str, float]], texts: list[str]) -> list[tuple[str, float]]:
    """Drop phrases whose tokens are capitalised in >=60% of their mid-chunk occurrences (names, places)."""
    cands = {tuple(t.split()): [0, 0] for t, _ in scored}  # [total, capitalised]
    first: dict[str, set] = defaultdict(set)
    for g in cands:
        first[g[0]].add(len(g))
    for text in texts:
        for ch in _CHUNK_SPLIT.split(text):
            raw = _WORD.findall(ch)
            low = [w.lower() for w in raw]
            for i in range(1, len(low)):
                for n in first.get(low[i], ()):
                    g = tuple(low[i:i + n])
                    if g in cands:
                        cands[g][0] += 1
                        cands[g][1] += all(w[:1].isupper() for w in raw[i:i + n])
    return [(t, sc) for t, sc in scored
            if cands[tuple(t.split())][0] < 3 or cands[tuple(t.split())][1] < 0.6 * cands[tuple(t.split())][0]]


def _passes_filters(term: str) -> bool:
    toks = term.split()
    if not 2 <= len(toks) <= 4 or toks[0] in STOP or toks[-1] in STOP:
        return False
    return all(is_valid_syllable(t) or re.fullmatch(r"[a-z]+", t) for t in toks)


# ------------------------------------------------------------------ build
@functools.lru_cache(maxsize=4)
def _collect_texts(clean_dir: str) -> dict[str, list[str]]:
    rng = random.Random(42)
    seen: dict[str, int] = defaultdict(int)
    res: dict[str, list[str]] = defaultdict(list)
    for p in sorted(Path(clean_dir).glob("*.jsonl")):
        for r in read_jsonl(p):
            txt = r.text if r.kind == "clean" else r.tgt
            if not txt:
                continue
            for d in (r.domain, f"{r.domain}/{r.source}"):  # per-source pools allow focused mining
                seen[d] += 1
                if len(res[d]) < TEXT_CAP:
                    res[d].append(txt)
                else:
                    j = rng.randrange(seen[d])
                    if j < TEXT_CAP:
                        res[d][j] = txt
    return res


def _scan_vocab(clean_dir: Path, phrases: set, min_syl: int = 50) -> tuple[set, Counter]:
    """One pass over data/clean : common syllables + counts of given phrases."""
    syl: Counter = Counter()
    first: dict[str, set] = defaultdict(set)
    for g in phrases:
        first[g[0]].add(len(g))
    pc: Counter = Counter()
    for p in sorted(clean_dir.glob("*.jsonl")):
        for r in read_jsonl(p):
            txt = r.text if r.kind == "clean" else r.tgt
            if not txt:
                continue
            for toks in _chunks(txt):
                syl.update(toks)
                if first:
                    for i, t in enumerate(toks):
                        for n in first.get(t, ()):
                            g = tuple(toks[i:i + n])
                            if g in phrases:
                                pc[g] += 1
    return {t for t, c in syl.items() if c >= min_syl}, pc


def build_all(domains: list[str], clean_dir: Path, lexicon_dir: Path, seed: int = 42):
    """-> ({domain: (terms, candidates)}, en_names). Stock-symbol English names go to en_names only."""
    clean_dir, lexicon_dir = Path(clean_dir), Path(lexicon_dir)
    texts = _collect_texts(str(clean_dir))
    base: dict[str, list[tuple[str, str, str]]] = {}
    cand_map: dict[str, list[tuple[str, float]]] = {}
    en: list[tuple[str, str, str]] = []
    for d in domains:
        seen: set[str] = set()
        rows: list[tuple[str, str, str]] = []

        def add(t, g, src, rows=rows, seen=seen):
            t = t.strip().replace("\t", " ").replace("|", " ")
            if t and t.lower() not in seen:
                seen.add(t.lower())
                rows.append((t, g, src))

        for t, g, src in lexicon_terms(d, clean_dir, lexicon_dir):
            if src == "stock_symbols":
                en.append((t, g, src))
            else:
                add(t, g, src)
        cands: list[tuple[str, float]] = []
        pool = MINING_POOL.get(d, d)
        if d != "chung" and texts.get(pool):
            cands = mine_candidates(texts[pool], texts.get("chung", []), proper_filter=d != "sales")
            picked = 0
            for t, _ in cands:
                if picked >= MAX_TFIDF:
                    break
                if t.lower() not in seen and _passes_filters(t):
                    add(t, "candidate", "tfidf")
                    picked += 1
        base[d], cand_map[d] = rows, cands
    allrows = [r for rs in base.values() for r in rs] + en
    known = Known(terms={t.lower() for t, _, _ in allrows} | {t for cs in cand_map.values() for t, _ in cs})
    phrases = {tuple(v.lower().split()) for t, _, _ in allrows for v in _all_variants(t, seed)
               if len(v.split()) >= 2}
    known.syllables, known.phrases = _scan_vocab(clean_dir, phrases)
    out = {d: ([Term(t, d, g, make_variants(t, seed, known), s) for t, g, s in base[d]], cand_map[d])
           for d in domains}
    en_terms = [Term(t, "tai_chinh", g, make_variants(t, seed, known), s) for t, g, s in en]
    return out, en_terms


def build_glossary_full(domain: str, clean_dir: Path, lexicon_dir: Path,
                        seed: int = 42) -> tuple[list[Term], list[tuple[str, float]]]:
    return build_all([domain], clean_dir, lexicon_dir, seed)[0][domain]


def build_glossary(domain: str, clean_dir: Path, lexicon_dir: Path) -> list[Term]:
    return build_glossary_full(domain, clean_dir, lexicon_dir)[0]


def run(clean_dir: str, lexicon_dir: str, out_dir: str, domains: list[str] | None = None) -> int:
    doms = domains or DOMAINS
    res, en = build_all(doms, Path(clean_dir), Path(lexicon_dir))
    for d in doms:
        terms, cands = res[d]
        save_tsv(Path(out_dir) / f"{d}.tsv", terms)
        save_candidates(Path(out_dir) / f"{d}.candidates.tsv", cands)
        c = Counter(t.source for t in terms)
        print(f"{d}: {len(terms)} terms {dict(c)}; {len(cands)} candidates", flush=True)
    if "tai_chinh" in doms:
        save_tsv(Path(out_dir) / "tai_chinh.en_names.tsv", en)
        print(f"tai_chinh.en_names: {len(en)} (not loaded by default)")
    return 0
