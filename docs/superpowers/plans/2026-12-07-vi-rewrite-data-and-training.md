# Vietnamese Domain Rewrite Model — Data Pipeline & LoRA Training Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Xây pipeline dữ liệu tiếng Việt đa domain (chính tả chung, ASR, y tế, tài chính/ngân hàng, kinh tế, sales, CSKH, telecom, pháp lý) sinh cặp `noisy → clean` chất lượng cao, rồi fine-tune LoRA (Unsloth) `openbmb/MiniCPM5-15B-A2.5B` thành model rewrite/sửa chính tả, có harness đánh giá.

**Architecture:** Package Python `vrw` gồm các stage độc lập, mỗi stage đọc/ghi JSONL trong `data/`: `fetch → adapt → clean/filter → dedup/decontam → glossary → (pseudo-label real noisy text | noise-inject clean text) → mix/format SFT → eval`. Training là script riêng chạy trong env Unsloth tách biệt (pin version theo recipe OpenBMB), đọc `data/sft/*.jsonl`.

**Tech Stack:** Python 3.11, `uv`, `datasets`, `huggingface_hub`, `pyarrow`, `datasketch` (MinHash), `regex`, `pyyaml`, `pytest`, `playwright` (scrape FAQ), OpenAI-compatible HTTP client (teacher LLM). Training: `unsloth==2026.11.6 unsloth-zoo==2026.11.6 transformers==5.6.2 peft==0.18.1 trl==0.24.0` + compat model code OpenBMB; serving `vllm` + LoRA adapter.

**Spec:** `vi-rewrite-ft/PLAN.md` (task definition, model facts, metrics, risks). Danh sách dataset trong plan này (Task 1 registry) **thay thế** §2 của PLAN.md.

## Global Constraints

- Root dự án: `/home/ubuntu/workspace/vi-rewrite-ft/`; mọi path dưới đây tương đối root này.
- Hai env tách biệt: `.venv-data` (pipeline, không torch) và `.venv-train` (Unsloth stack pin ở trên). Không cài torch vào `.venv-data`.
- Disk `/` chỉ còn ~44GB (92%) và là disk dùng chung: mọi lệnh download phải gọi `vrw.fetch.check_disk(min_free_gb=10)` trước và dừng nếu dưới ngưỡng. Bộ lớn (>300MB) chỉ lấy **mẫu streaming** (`max_rows`), không tải toàn bộ. Không merge model 16-bit trên server.
- GPU dùng chung (~45GB đang bị process khác chiếm): script train kiểm tra VRAM free trước khi chạy; < 45GB → chuyển QLoRA.
- Unicode: mọi text lưu xuống đều NFC; target dùng **kiểu bỏ dấu cũ** (`hòa`, `thủy`, `khỏe`) — xem Task 3.
- Chính sách số: model **giữ nguyên dạng số như input** (chữ số vẫn là chữ số, số đọc bằng chữ vẫn là chữ); không chuẩn hoá số.
- Chế độ chat: luôn render với `enable_thinking=False`, train và infer như nhau.
- System prompt cố định (copy chính xác):
  `Bạn là công cụ sửa lỗi chính tả và chuẩn hoá thuật ngữ tiếng Việt. Chỉ trả về văn bản đã sửa, không giải thích. Giữ nguyên nghĩa, số liệu, tên riêng.`
- User turn: `[domain: <domain>]\n<noisy text>`; domain ∈ `{chung, y_te, tai_chinh, kinh_te, sales, cskh, telecom, phap_ly}`; tag bị bỏ với xác suất 0.3.
- Mọi random dùng `random.Random(seed)` truyền vào, seed mặc định 42 — pipeline phải tái lập được.
- Mỗi record mang `license`; build có cờ `--commercial-only` loại các license NC/ND/unknown.
- Test set đóng băng: `data/sft/test_*.jsonl` + `data/sft/test_hashes.txt` (sha256 từng `src`); không bao giờ sinh lại sau khi đã chạy baseline.

## Review Focus

1. **Input đã đúng** → model trả lại y nguyên (over-correction). Pin: Task 11 `test_identity_share` + Task 12 `test_overcorrection_rate`.
2. **Số, mã, URL, email, SĐT, mã CK, mã gói cước (`V120`, `ST90`, `HPG`, `0912345678`)** trong input → giữ nguyên tuyệt đối. Pin: Task 7 `test_protected_spans_untouched`, Task 9 `test_reject_number_change`, Task 12 `test_number_preservation`.
3. **Từ nước ngoài/thương hiệu/thuật ngữ Latin (`iPhone 15 Pro Max`, `eSIM`, `HbA1c`, `amoxicillin`)** → không bị Việt hoá hay "sửa" thành từ Việt. Pin: Task 3 `test_valid_ratio_ignores_foreign`, Task 7 `test_latin_tokens_protected`.
4. **Văn bản nhiều đoạn, có xuống dòng / bullet** → giữ cấu trúc dòng. Pin: Task 3 `test_segment_keeps_newlines`, Task 11 `test_paragraph_share`.
5. **Kiểu bỏ dấu khác nhau (`hoà`/`hòa`, `thuý`/`thúy`)** → không tính là lỗi khi chấm, không làm model đổi qua lại. Pin: Task 3 `test_tone_placement_old_style`, Task 12 `test_metric_ignores_tone_style`.

---

## Dataset registry (nội dung `configs/datasets.yaml`)

Đã probe ngày 2026-12-07 (schema + mẫu dòng). `kind`: **pair** = có cặp sẵn · **clean** = văn bản sạch → noise-inject · **noisy** = văn bản thật của người dùng còn lỗi → pseudo-label · **asr** = audio, tự chạy ASR · **lexicon** = chỉ lấy thực thể/thuật ngữ · **eval** = chỉ dùng test.

| name | hf_id | kind | domain | cột dùng | rows (lấy) | license | ghi chú từ probe |
|---|---|---|---|---|---|---|---|
| vsec | `ura-hcmut/VSEC` | eval | chung | text→correct | 9,341 | cc-by-nc-nd-4.0 | **chỉ test** (ND) |
| vilexnorm | `visolex/ViLexNorm` | pair | chung | original→normalized | 10,463 | unknown | teencode thật |
| coung21 | `coung21/vi-spelling-correction` | pair | chung | source→target | 880K (lấy 150K) + test 97K (lấy 3K dev) | mit | lỗi giống teencode + typo, text kiểu wiki |
| shynbui | `ShynBui/Vietnamese_spelling_error` | pair | chung | error_text→text | 422K (lấy ≤60K sau lọc) | apache-2.0 | lỗi **rất nặng**, câu nguồn lặp ý → lọc CER + dedup |
| csconda | `ura-hcmut/Vietnamese-Customer-Support-QA` | noisy | cskh | question, answer, type | ~9.8K (test 1.5K) | cc-by-nc-4.0 | gated, **token `.env` đã có quyền**; cả question lẫn answer là chat thật còn lỗi (`ko đc`, `ktra`), answer có câu cụt → cả hai cột là noisy |
| visfd | `visolex/ViSFD` | noisy | sales | comment | 11,122 | unknown | review điện thoại, có `ko`, `sài`, `hom qua` |
| uts_bank | `undertheseanlp/UTS2017_Bank` | noisy | tai_chinh | text (cfg classification) | 2,471 | apache-2.0 | bình luận khách hàng ngân hàng |
| vifinqa | `AIGuruTinix/ViFinQA` | clean+lexicon | tai_chinh | question | 1,012 | unknown | tên công ty + mã CK |
| namsyntax_news | `NamSyntax/vietnamese-news-classification` | clean | theo label | text | 1.35M (lấy 120K) | apache-2.0 | label: 2 Kinh doanh→kinh_te, 4 BĐS→kinh_te, 5 Sức khỏe→y_te, 8 Pháp luật→phap_ly, còn lại→chung |
| vi_healthcare | `urnus11/Vietnamese-Healthcare` | clean | y_te | split `vinmec_article_content` (32.6K bài) + `medical_qa` (10K): url, title, content | lấy 40K đoạn | unknown | gated, đã có quyền; `url` làm doc id; medical_qa trùng nguồn vinmec với 2 bộ medQA khác → dedup chéo nguồn |
| dqdung_medqa | `Dqdung205/medical-vietnamese-qa` | clean | y_te | question, answer | 13,594 | cc-by-sa-4.0 | lỗi dính chữ khi scrape (`bác sĩngón`, `không?Cảm`) → sửa trước |
| hungnm_medqa | `hungnm/vietnamese-medical-qa` | clean | y_te | question, answer | 9,335 | apache-2.0 | như trên |
| bkai_news | `bkai-foundation-models/NewsCategory` | clean | theo label | id, label, title, sapo, content | 596K (lấy 80K) | apache-2.0 | gated, đã có quyền; ~1GB → streaming; label chuỗi: `Kinh doanh`→kinh_te, `Sức khỏe`→y_te, `Pháp luật`→phap_ly, còn lại→chung; cùng nguồn VnExpress với NamSyntax → dedup chéo nguồn |
| viocd | `tarudesu/ViOCD` | noisy | sales | review | 5,484 | unknown | review e-commerce |
| ecom_ner | `tnhyen/vietnamese-ecommerce-ner` | lexicon+clean | sales | text, entities(BRAND/MODEL/PRODUCT_TYPE) | ~3K | cc-by-nc-sa-4.0 | file jsonl, không có viewer |
| vietent | `diepduclai/VietENT-Text` | clean+lexicon | y_te | text, term, group | 20,908 | cc-by-4.0 | câu dạng nói, 235 term y khoa / 17 group |
| viettel_faq | web `hub.vietteltelecom.vn/vx/ho-tro/cau-hoi-thuong-gap` | clean+lexicon | telecom | Q&A | ~vài trăm | site ToS | SPA (JS) → Playwright |
| asr_corr | `522H0134-NguyenNhatHuy/vietnamese-asr-correction` | eval | chung | src_whisper→gt | 1.5K | unknown | lỗi ASR thật |
| vietmed | `leduckhai/VietMed` | asr | y_te | audio, text | 9.1K | mit | chạy Whisper ngoài server (Task 10) |
| finance_asr | `g-group-ai-lab/vi-asr-finance-test` | asr/eval | tai_chinh | audio, text | 529 | cc-by-nc-4.0 | test |
| vihealthcorpus | `BookingCare/ViHealthCorpus` | clean | y_te | content | lấy 30K đoạn | apache-2.0 | bổ sung |
| ecom_alpaca | `5CD-AI/Vietnamese-Ecommerce-Alpaca` | clean | sales | output | lấy 20K | unknown | bổ sung |
| stock_symbols | `kjhq/Vietnam-Stock-Symbols-and-Metadata` | lexicon | tai_chinh | symbol, name | all | unknown | bổ sung |

**Telecom vẫn thiếu nhiều nhất** → Viettel FAQ + hội thoại tổng hợp từ teacher LLM (Task 10).

---

## File Structure

```
vi-rewrite-ft/
  PLAN.md
  pyproject.toml                 # package vrw, deps data env, pytest config
  configs/
    datasets.yaml                # registry (bảng trên)
    noise_profiles.yaml          # profile → ops + tỉ lệ lỗi
    mix.yaml                     # tỉ lệ trộn SFT
    teacher.yaml                 # endpoint/model/giá teacher LLM
    train_stage_a.yaml, train_stage_b.yaml
  vrw/
    registry.py                  # DatasetSpec, load_registry
    fetch.py                     # check_disk, fetch_dataset, manifest
    record.py                    # Record dataclass + jsonl io
    text.py                      # normalize_text, syllable validator, segment
    adapters/__init__.py         # ADAPTERS: dict[name, Callable]
    adapters/<one file per family>.py   # pairs.py, news.py, medical.py, reviews.py, legal.py, lexicon.py
    filters.py                   # quality filters
    dedup.py                     # exact + minhash + decontaminate
    glossary.py                  # Term, build_glossary, io
    noise/ops.py                 # từng operator
    noise/protect.py             # protected span detection
    noise/inject.py              # NoiseInjector theo profile
    noise/confusions.py          # mine_confusions từ cặp thật
    teacher/client.py            # OpenAI-compatible client
    teacher/verify.py            # verify_correction
    teacher/label.py             # pseudo-label job + resume
    telecom/scrape_viettel.py    # Playwright scraper
    telecom/synth.py             # sinh hội thoại telecom
    sft/mix.py                   # build_mix, to_messages, split, report
    eval/align.py, eval/metrics.py, eval/run.py
    cli.py                       # `python -m vrw.cli <stage>`
  train/
    train.py                     # chỉnh từ train_unsloth.py của OpenBMB
    inspect_modules.py
    infer.py
  tests/                         # pytest, mirror vrw/
  data/{raw,interim,clean,pairs,glossary,sft,reports}/   # gitignored
```

---

### Task 1: Scaffold, data env, dataset registry

**Files:**
- Create: `pyproject.toml`, `.gitignore` (`data/`, `.venv-*`, `ckpt/`, `outputs/`), `configs/datasets.yaml`, `vrw/__init__.py`, `vrw/registry.py`
- Test: `tests/test_registry.py`

**Interfaces:**
- Produces: `@dataclass DatasetSpec(name: str, source: Literal["hf","web"], hf_id: str|None, configs: list[str], splits: list[str], files: list[str]|None, kind: list[str], domain: str|dict[str,str], columns: dict[str,str], max_rows: int|None, license: str, gated: bool, commercial_ok: bool)`; `load_registry(path="configs/datasets.yaml") -> dict[str, DatasetSpec]`.

- [ ] **Step 1:** `git init`, `uv venv .venv-data --python 3.11`, `uv pip install -e .[dev]` (deps: datasets, huggingface_hub, pyarrow, datasketch, regex, pyyaml, tqdm, httpx, pytest).
- [ ] **Step 2: Write failing test** `test_registry_loads_all`: `len(load_registry()) == 23`; `test_registry_fields_valid`: mọi spec có `kind` ⊂ `{pair,clean,noisy,asr,lexicon,eval}`, domain thuộc tập domain Global Constraints (hoặc dict map label→domain), `commercial_ok is False` khi license chứa `nc`/`nd`/`unknown`; `test_vsec_is_eval_only`: `load_registry()["vsec"].kind == ["eval"]`.
- [ ] **Step 3:** Run `pytest tests/test_registry.py -v` → FAIL (module missing).
- [ ] **Step 4:** Viết `configs/datasets.yaml` đúng bảng registry; implement `load_registry` (yaml → DatasetSpec, validate, `commercial_ok` tính từ license).
- [ ] **Step 5:** Run test → PASS. Commit `feat: project scaffold and dataset registry`.

### Task 2: Fetch stage

**Files:**
- Create: `vrw/fetch.py`, `vrw/cli.py`
- Test: `tests/test_fetch.py`

**Interfaces:**
- Consumes: `DatasetSpec`, `load_registry`.
- Token HF đọc từ `vi-rewrite-ft/.env` (`HF_TOKEN`, file chmod 600, gitignored) — không ghi đè `~/.cache/huggingface/token` của server.
- Produces: `check_disk(min_free_gb: float = 10, path="/") -> None` (raise `DiskSpaceError`); `fetch_dataset(spec: DatasetSpec, out_dir: Path, token: str|None, seed: int = 42) -> FetchResult(name, status: Literal["ok","gated","error","skipped"], rows: int, path: Path|None, message: str)`; ghi `data/raw/<name>/<config>__<split>.parquet`; `fetch_all(...)` ghi `data/raw/manifest.json`. CLI: `python -m vrw.cli fetch [--only name,...]`.

- [ ] **Step 1: Failing tests:** `test_check_disk_raises` (monkeypatch `shutil.disk_usage` free=5GB → `DiskSpaceError`); `test_gated_returns_status` (mock `huggingface_hub` raising `GatedRepoError` → `status=="gated"`, không raise); `test_max_rows_sampling` (mock streaming iterator 1000 rows, `max_rows=100` → parquet có 100 dòng, tái lập với seed); `@pytest.mark.network test_fetch_vsec_real`: rows == 9341.
- [ ] **Step 2:** Run → FAIL.
- [ ] **Step 3:** Implement. Bộ có `max_rows`: `datasets.load_dataset(..., streaming=True).shuffle(seed, buffer_size=10_000).take(max_rows)`; bộ nhỏ / `files` chỉ định: `hf_hub_download` theo file. Một dataset lỗi không dừng các bộ khác.
- [ ] **Step 4:** Run unit tests → PASS; chạy `python -m vrw.cli fetch`; expected: manifest có `ok` cho mọi bộ public, `gated` cho 4 bộ gated (cho tới khi user được cấp quyền), tổng `data/raw` < 4GB (`du -sh data/raw`).
- [ ] **Step 5:** Commit `feat: fetch stage with disk guard and streaming sampling`.

### Task 3: Text utilities (nền tảng cho mọi stage)

**Files:**
- Create: `vrw/text.py`, `vrw/record.py`
- Test: `tests/test_text.py`, `tests/test_record.py`

**Interfaces:**
- Produces:
  - `@dataclass Record(id: str, source: str, domain: str, kind: Literal["pair","clean","noisy"], text: str|None, src: str|None, tgt: str|None, license: str, commercial_ok: bool, meta: dict)`; `write_jsonl(path, Iterable[Record])`, `read_jsonl(path) -> Iterator[Record]`.
  - `normalize_text(s: str) -> str`: NFC, bỏ ký tự điều khiển/zero-width, gộp khoảng trắng (giữ `\n`), chuẩn dấu câu dính (`không?Cảm` → `không? Cảm`), **đặt dấu kiểu cũ** cho `oa, oe, uy` mở (`hoà→hòa`, `thuỷ→thủy`, `khoẻ→khỏe`), không đụng vần đóng (`hoàn`, `thuyền`).
  - `is_valid_syllable(tok: str) -> bool`: regex âm tiết tiếng Việt (phụ âm đầu × vần × thanh, có ràng buộc thanh với vần tắc -p/-t/-c/-ch chỉ sắc/nặng).
  - `valid_syllable_ratio(s: str) -> float`: tính trên token chữ cái thường; **bỏ qua** token có chữ số, toàn chữ hoa, chứa ký tự Latin không có trong tiếng Việt (f, j, w, z) hoặc nằm trong whitelist foreign.
  - `segment(s: str, max_words: int = 120) -> list[str]`: tách theo câu, gom thành đoạn ≤ `max_words`, không cắt giữa câu, giữ `\n` bên trong đoạn.
  - `strip_diacritics(s: str) -> str`, `tone_style_key(s: str) -> str` (chuẩn về kiểu cũ + lower, dùng cho so khớp/metric).

- [ ] **Step 1: Failing tests** (giá trị chính xác):
  - `test_tone_placement_old_style`: `normalize_text("hoà thuận, thuỷ lợi, khoẻ") == "hòa thuận, thủy lợi, khỏe"`; `normalize_text("hoàn thành thuyền") == "hoàn thành thuyền"`.
  - `test_fix_glued_punct`: `normalize_text("có sao không?Cảm ơn") == "có sao không? Cảm ơn"`; `normalize_text("3.5 triệu, v1.2") == "3.5 triệu, v1.2"` (không chèn space trong số).
  - `test_valid_syllable`: True cho `["nghiêng","quốc","giữa","khuỷu","đẹp","ngóc"]`; False cho `["ddaau","vieetj","kũg","sátng","mảjg","ngãc"]`.
  - `test_valid_ratio_ignores_foreign`: `valid_syllable_ratio("Uống amoxicillin 500mg, kiểm tra HbA1c và eSIM") == 1.0`.
  - `test_segment_keeps_newlines`: đoạn 2 dòng bullet 30 từ → 1 segment chứa nguyên `\n`; văn bản 300 từ, câu ~20 từ → mọi segment ≤ 120 từ và nối lại bằng text gốc (sau normalize whitespace).
  - `test_record_roundtrip`.
- [ ] **Step 2:** Run → FAIL.
- [ ] **Step 3:** Implement. Validator: tách tone khỏi nguyên âm bằng NFD, kiểm onset ∈ tập 27 phụ âm đầu (kể cả `gi, qu, ngh, gh`), rhyme ∈ bảng vần hợp lệ (~150 vần, liệt kê hằng trong file), ràng buộc `gh/ngh` chỉ trước `i,e,ê`, `k` chỉ trước `i,e,ê,y`.
- [ ] **Step 4:** Run → PASS. Commit `feat: vietnamese text normalization, syllable validator, segmenter`.

### Task 4: Source adapters → Record

**Files:**
- Create: `vrw/adapters/__init__.py`, `vrw/adapters/pairs.py` (vsec, vilexnorm, coung21, shynbui, asr_corr), `news.py` (namsyntax_news, bkai_news), `medical.py` (dqdung_medqa, hungnm_medqa, vi_healthcare, vihealthcorpus, vietent), `reviews.py` (visfd, uts_bank, viocd, csconda), `finance.py` (vifinqa), `sales.py` (ecom_ner, ecom_alpaca)
- Test: `tests/adapters/test_*.py` với fixture rows trong `tests/fixtures/<name>.jsonl` (copy 3–5 dòng thật từ probe)

**Interfaces:**
- Consumes: `Record`, `normalize_text`, `segment`, `DatasetSpec`.
- Produces: `ADAPTERS: dict[str, Callable[[DatasetSpec, Path], Iterator[Record]]]`; CLI `python -m vrw.cli adapt` → `data/interim/<name>.jsonl`.

Quy tắc theo nguồn (đã quyết):
- Pair: `src` = phía lỗi, `tgt` = phía đúng, cả hai qua `normalize_text`. ViLexNorm dùng cột chuỗi `original/normalized` (bỏ cột list). coung21 split `test` → `meta.split="dev"`.
- News: domain map theo label (bảng registry); dùng `text` (NamSyntax đã ghép title+description); `segment(max_words=120)`; 10% record giữ nguyên đoạn dài ≤300 từ, `meta.granularity="paragraph"`.
- Medical QA: trước normalize, sửa lỗi dính chữ bằng regex `(bác sĩ|cho em hỏi|cho cháu hỏi|cho tôi hỏi)(?=[^\s,.?!])` → chèn space; bỏ câu mở đầu khuôn mẫu `Chào bạn,` / `Chào bác sĩ,` khỏi segment đầu (giữ nội dung). Question và answer thành 2 record clean riêng.
- VietENT: `text` → clean (giữ dạng số đọc bằng chữ), `meta.term`, `meta.group`.
- Reviews/CSKH: kind `noisy`, `text` = comment/review; bỏ `n_star`, label. CSConDa: question và answer thành 2 record noisy riêng (`meta.role` = `customer`/`agent`, `meta.type`); bỏ câu < 3 từ.
- ecom_ner: title → clean domain sales chỉ khi `quality=="clean"`; entities → `meta.entities` (Task 6 dùng).

- [ ] **Step 1: Failing tests:** mỗi adapter: số record từ fixture đúng, `kind`/`domain` đúng; `test_medqa_glue_fix`: input `"Xin hỏi bác sĩngón chân đau rát kèm nóng khi bó bột 24 ngày có sao không?Cảm ơn bác sĩ."` → text chứa `"bác sĩ ngón chân"` và `"không? Cảm ơn"`; `test_namsyntax_label_map`: label 5 → `y_te`, 2 → `kinh_te`, 6 → `chung`; `test_shynbui_direction`: `src` == `error_text`.
- [ ] **Step 2:** Run → FAIL. **Step 3:** Implement. Với 4 bộ gated chưa tải được: adapter viết theo README; test fixture tạo sau khi tải (đánh `pytest.mark.skipif` khi file raw thiếu).
- [ ] **Step 4:** Run → PASS; chạy `python -m vrw.cli adapt`; mở 20 record ngẫu nhiên/nguồn (`python -m vrw.cli peek <name> -n 20`) và ghi nhận xét vào `data/reports/adapt_review.md`.
- [ ] **Step 5:** Commit `feat: source adapters to unified records`.

### Task 5: Quality filters, dedup, decontamination

**Files:**
- Create: `vrw/filters.py`, `vrw/dedup.py`
- Test: `tests/test_filters.py`, `tests/test_dedup.py`

**Interfaces:**
- Consumes: `Record`, `valid_syllable_ratio`, `strip_diacritics`.
- Produces: `filter_clean(r: Record) -> tuple[bool, str]` (lý do loại); `filter_pair(r: Record) -> tuple[bool, str]`; `char_error_rate(a: str, b: str) -> float`; `dedup(records: Iterable[Record], key: Literal["text","tgt"], near_threshold: float = 0.8) -> list[Record]`; `decontaminate(train: list[Record], tests: list[Record], n: int = 8) -> list[Record]`. CLI `python -m vrw.cli clean` → `data/clean/<name>.jsonl` + `data/reports/filter_stats.json` (đếm theo lý do).

Ngưỡng (đã quyết):
- Clean text: 5 ≤ số từ ≤ 300; `valid_syllable_ratio ≥ 0.97`; tỷ lệ ký tự chữ cái ≥ 0.6; loại nếu chứa HTML tag, `{{`, chuỗi lặp ký tự ≥ 5, hoặc > 30% token viết hoa toàn bộ; loại câu dịch máy lộ (`"Sure"`, `"Here is"`, `"Dưới đây là bản dịch"`).
- Pair: `tgt` phải qua filter clean; `0 < char_error_rate(src,tgt) ≤ 0.35` (ShynBui phần lớn bị loại bởi ngưỡng này — mục đích); `len(src)/len(tgt) ∈ [0.7, 1.4]`; mọi chuỗi chữ số trong `tgt` xuất hiện trong `src` *hoặc* nằm trong span khác biệt (cặp lỗi số giữ lại tối đa 5%).
- Noisy text: 3 ≤ số từ ≤ 200, không lọc valid ratio (vì có lỗi thật).
- Dedup: exact theo `strip_diacritics(lower(text))` rồi MinHash 5-gram ký tự-từ, 128 perm, threshold 0.8, trong từng domain **gộp mọi nguồn** (NamSyntax↔BKAI cùng VnExpress, 3 bộ medQA cùng vinmec).
- Decontaminate: loại record train có bất kỳ 8-gram (từ, sau `tone_style_key`) trùng với `src`/`tgt` của test (VSEC, asr_corr, finance_asr, hold-out).

- [ ] **Step 1: Failing tests:** `test_cer` (`char_error_rate("abc","abd")≈0.333`); `test_reject_heavy_shynbui`: dòng ShynBui thứ 1 trong fixture (CER > 0.35) bị loại với lý do `"cer_too_high"`; `test_keep_vsec_like_pair`; `test_reject_mt_artifact`; `test_dedup_near`: 2 câu chỉ khác 1 từ trong 20 → còn 1; `test_dedup_keeps_distinct`; `test_decontaminate` loại câu chứa nguyên câu VSEC.
- [ ] **Step 2–4:** FAIL → implement → PASS; chạy stage; kiểm `filter_stats.json` — nếu một nguồn bị loại > 60%, mở 30 mẫu bị loại để chỉnh ngưỡng (ghi quyết định vào `adapt_review.md`).
- [ ] **Step 5:** Commit `feat: quality filters, dedup, test decontamination`.

### Task 6: Domain glossary

**Files:**
- Create: `vrw/glossary.py`
- Test: `tests/test_glossary.py`

**Interfaces:**
- Consumes: clean records (`data/clean/`), `meta.entities`, `meta.term`.
- Produces: `@dataclass Term(term: str, domain: str, group: str, variants: list[str], source: str)`; `build_glossary(domain: str, clean_dir: Path, lexicon_dir: Path) -> list[Term]`; `save_tsv/load_tsv(path) -> list[Term]`; `mine_candidates(domain_texts, general_texts, top_k=2000) -> list[tuple[str,float]]` (TF-IDF n-gram 1–4 âm tiết, domain vs chung). CLI `python -m vrw.cli glossary` → `data/glossary/<domain>.tsv` + `data/glossary/<domain>.candidates.tsv`.

Nguồn term theo domain: y_te ← VietENT `term/group` (235) + candidates từ ViHealthcare/medQA; tai_chinh ← stock_symbols (mã + tên công ty), ViFinQA tên công ty (regex `(CTCP|Công ty Cổ phần|Tập đoàn) … \(([A-Z]{3})\)`), tên ngân hàng từ UTS2017 + candidates; sales ← ecom_ner BRAND/MODEL/PRODUCT_TYPE; telecom ← Task 10 (tên gói cước, dịch vụ); phap_ly ← candidates từ tin Pháp luật (NamSyntax label 8, BKAI `Pháp luật`) + seed list (`Nghị định`, `Thông tư`, `Bộ luật`…); kinh_te ← candidates news.
`variants` = lỗi điển hình sinh tự động: bỏ dấu, phiên âm Việt cho term Latin (`amoxicillin → a mô xi xi lin`, bảng quy tắc âm tiết hoá trong `glossary.py`), lỗi đồng âm/edit-1.

- [ ] **Step 1: Failing tests:** `test_vifinqa_company_extract`: `"…Công ty Cổ phần Điện Gia Lai (GEG)…"` → term `"GEG"` và `"Công ty Cổ phần Điện Gia Lai"`; `test_vietnamize_latin`: `"amoxicillin"` sinh variant chứa `"a mô xi xi lin"`; `test_tsv_roundtrip`; `test_candidates_rank_domain_terms`: corpus y tế giả lập → `"tăng huyết áp"` trong top 10.
- [ ] **Step 2–4:** FAIL → implement → PASS; chạy stage. **Bước thủ công:** duyệt `*.candidates.tsv`, chọn ≥ 300 term/domain vào `<domain>.tsv` (có thể nhờ teacher LLM lọc trước rồi người duyệt).
- [ ] **Step 5:** Commit `feat: domain glossary builder`.

### Task 7: Noise injector (cốt lõi sinh cặp)

**Files:**
- Create: `vrw/noise/protect.py`, `vrw/noise/ops.py`, `vrw/noise/inject.py`, `configs/noise_profiles.yaml`
- Test: `tests/noise/test_protect.py`, `tests/noise/test_ops.py`, `tests/noise/test_inject.py`

**Interfaces:**
- Consumes: `Term` list, `normalize_text`, confusion table từ Task 8 (optional arg, mặc định seed list).
- Produces:
  - `protected_spans(text: str, glossary: list[Term]) -> list[tuple[int,int,str]]` (loại: `number|code|url|email|phone|latin|term`).
  - Mỗi op: `op(tokens: list[Token], rng: Random, **params) -> list[Token]`, `Token(text: str, protected: bool, kind: str)`. Ops: `drop_diacritics_word`, `drop_diacritics_all`, `tone_confusion` (hỏi↔ngã, sắc↔nặng…), `telex_leak`, `vni_leak`, `dialect_swap` (l/n, s/x, tr/ch, d/gi/r, -n/-ng, -c/-t, i/y), `keyboard_typo` (adjacent/swap/drop/double, QWERTY), `teencode` (bảng seed + mined), `space_error` (gộp/tách âm tiết), `lower_strip_punct`, `term_corrupt` (chọn variant của term – **op duy nhất được đụng span `term`**), `confusion_mined`.
  - `NoiseInjector(profiles_path, glossary: dict[str,list[Term]], confusions: dict|None, seed: int)`; `.inject(text: str, domain: str, profile: str) -> NoisedSample(src: str, tgt: str, ops: list[str], n_edits: int)`.

Profiles (`configs/noise_profiles.yaml`, đã quyết):
| profile | ops (trọng số) | mật độ lỗi | mục đích | tỉ trọng trong synthetic |
|---|---|---|---|---|
| `llm` | tone_confusion .3, dialect_swap .25, term_corrupt .25, space_error .1, confusion_mined .1 | 1–3 lỗi/câu | **giống lỗi của model lớn** (gần đúng, lỗi tinh) | 40% |
| `chat` | teencode .3, drop_diacritics_word .2, keyboard_typo .2, telex_leak .1, confusion_mined .2 | 8–20% token | chat/CSKH/review | 25% |
| `asr` | lower_strip_punct (luôn), dialect_swap .3, space_error .2, term_corrupt .3, tone_confusion .2 | 5–15% token | transcript ASR | 25% |
| `nodiac` | drop_diacritics_all | toàn câu | gõ không dấu | 10% |

Quy tắc: protected span không bao giờ bị đổi (trừ `term_corrupt` với span `term`); `lower_strip_punct` của `asr` vẫn giữ nguyên hoa/thường của span `code/latin`; nếu sau inject `src == tgt` thì thử lại tối đa 3 lần rồi bỏ mẫu.

- [ ] **Step 1: Failing tests:**
  - `test_protected_spans_untouched`: với seed 0..199, `inject("Gói V120 giá 120.000đ, gọi 0912345678 hoặc vào https://viettel.vn", "telecom", p)` cho mọi profile → `"V120"`, `"120.000đ"`, `"0912345678"`, URL xuất hiện nguyên vẹn trong `src` (với `asr`: so khớp không phân biệt dấu câu cuối).
  - `test_latin_tokens_protected`: `"iPhone 15 Pro Max"`, `"eSIM"`, `"HbA1c"` không đổi qua 200 seed (trừ khi là term và op là term_corrupt).
  - `test_deterministic`: cùng seed → cùng `src`.
  - `test_llm_profile_density`: trên 500 câu news, trung vị `n_edits` ∈ [1,3].
  - `test_ops_individual`: `telex_leak` trên `"việt"` cho ra chuỗi trong `{"vieetj","vieejt","viêtj"}`; `dialect_swap` trên `"lo lắng"` có thể ra `"no lắng"`; `drop_diacritics_all("Đường phố") == "Duong pho"`.
  - `test_src_differs_from_tgt`.
- [ ] **Step 2–4:** FAIL → implement → PASS. Thêm `python -m vrw.cli noise-demo --n 50 --profile llm` in mẫu để người duyệt bằng mắt; ghi nhận xét vào `data/reports/noise_review.md`.
- [ ] **Step 5:** Commit `feat: profile-based vietnamese noise injector with protected spans`.

### Task 8: Mine confusion table từ lỗi thật

**Files:**
- Create: `vrw/noise/confusions.py`, `vrw/eval/align.py` (dùng chung với Task 12)
- Test: `tests/noise/test_confusions.py`, `tests/eval/test_align.py`

**Interfaces:**
- Produces: `align_syllables(src: str, tgt: str) -> list[Edit(src_span: tuple[int,int], tgt_span: tuple[int,int], src_text: str, tgt_text: str)]` (difflib trên token âm tiết, gộp replace liền kề); `mine_confusions(pairs: Iterable[tuple[str,str]], min_count: int = 3) -> dict[str, Counter]` (key = từ đúng, value = các dạng sai); `save/load_confusions(path)` → `data/pairs/confusions.json`.
- Nguồn cặp thật: ViLexNorm, coung21, pseudo-label Task 9 (chạy lại sau Task 9). **Không** dùng asr_corr/VSEC (là test).

- [ ] **Step 1: Failing tests:** `test_align_simple`: `align_syllables("chiện khum thể", "chuyện không thể")` → 2 edit `("chiện","chuyện")`, `("khum","không")`; `test_mine_counts`: 3 cặp chứa `dc→được` → `confusions["được"]["dc"] == 3`.
- [ ] **Step 2–4:** FAIL → implement → PASS; chạy trên ViLexNorm + coung21; in top 50 confusions vào `data/reports/confusions_top.md`.
- [ ] **Step 5:** Commit `feat: mine real-error confusion table`.

### Task 9: Pseudo-label văn bản lỗi thật bằng teacher LLM + verifier

**Files:**
- Create: `vrw/teacher/client.py`, `vrw/teacher/verify.py`, `vrw/teacher/label.py`, `configs/teacher.yaml`
- Test: `tests/teacher/test_verify.py`, `tests/teacher/test_label.py`

**Interfaces:**
- Consumes: noisy records (`visfd`, `uts_bank`, `viocd`, `csconda` questions), `align_syllables`, `valid_syllable_ratio`.
- Produces: `TeacherClient(base_url, model, api_key_env, max_concurrency, temperature=0)` với `.correct(texts: list[str], prompt_variant: Literal["a","b"]) -> list[str]`; `verify_correction(src: str, hyp: str) -> VerifyResult(ok: bool, reasons: list[str])`; `run_labeling(in_paths, out_path, client, resume=True)` → `data/pairs/real_<name>.jsonl` (Record kind `pair`, `meta.origin="pseudo"`).

Verifier (đã quyết): reject nếu (1) tập chuỗi chữ số khác nhau giữa src và hyp; (2) `len(hyp)/len(src) ∉ [0.8, 1.25]`; (3) `char_error_rate(src,hyp) > 0.35`; (4) `valid_syllable_ratio(hyp) < 0.98`; (5) hyp chứa lời dẫn (`"Văn bản đã sửa"`, `":"` ở đầu, ngoặc kép bao toàn bộ); (6) hai prompt variant a/b cho kết quả khác nhau sau `tone_style_key` → reject (self-consistency). Hyp == src hợp lệ → lưu thành identity thật.

- [ ] **Step 1: Failing tests:** `test_reject_number_change` (`"chuyển 1.100đ"` → `"chuyển 1.000đ"` reject `"numbers_changed"`); `test_reject_preamble`; `test_reject_length`; `test_accept_minimal_fix` (`"Mới mua hom qua mà ko biết sao"` → `"Mới mua hôm qua mà không biết sao"` ok); `test_label_resume` (mock client, chạy 2 lần → không gọi lại id đã có).
- [ ] **Step 2–4:** FAIL → implement → PASS.
- [ ] **Step 5 (cần quyết định của user):** chọn teacher (model + endpoint) trong `configs/teacher.yaml`; chạy thử 200 mẫu, in chi phí ước tính cho ~30K mẫu × 2 variant; **người duyệt 200 mẫu** đã pass verifier, mục tiêu ≥ 95% đúng — nếu thấp hơn, siết verifier/prompt trước khi chạy full.
- [ ] **Step 6:** Chạy full; ghi tỉ lệ pass vào `data/reports/pseudo_label.json`; chạy lại Task 8 với cặp mới. Commit `feat: teacher pseudo-labeling with verifier`.

### Task 10: Telecom data + ASR pairs

**Files:**
- Create: `vrw/telecom/scrape_viettel.py`, `vrw/telecom/synth.py`, `scripts/asr_transcribe.md` (hướng dẫn chạy ngoài server)
- Test: `tests/telecom/test_scrape_parse.py` (fixture HTML đã render, lưu `tests/fixtures/viettel_faq.html`), `tests/telecom/test_synth.py`

**Interfaces:**
- Produces: `scrape_faq(url: str, out: Path, delay_s: float = 2.0) -> int` (Playwright headless, bắt XHR JSON nếu có, fallback parse DOM; ghi `data/raw/viettel_faq/faq.jsonl` `{category, question, answer, url}`); `parse_faq_html(html: str) -> list[dict]`; `synth_dialogues(faq: list[dict], glossary: list[Term], client: TeacherClient, n: int, seed: int) -> Iterator[Record]` (hội thoại CSKH telecom 4–10 lượt, mỗi lượt là 1 record clean domain `telecom`, `meta.origin="synthetic"`).

- [ ] **Step 1:** Cài `playwright` vào `.venv-data` + `playwright install chromium` (~150MB, check_disk trước). Render trang 1 lần, lưu HTML fixture.
- [ ] **Step 2: Failing tests:** `test_parse_faq_html` (fixture → ≥ 1 cặp, question không rỗng, answer không chứa tag HTML); `test_synth_uses_glossary` (mock client; prompt gửi đi chứa ≥ 5 term từ glossary và ≥ 1 FAQ fact).
- [ ] **Step 3–4:** Implement → PASS. Scrape tôn trọng `delay_s`, user-agent chung, chỉ trang FAQ công khai, dữ liệu chỉ dùng nội bộ. Trích tên gói/dịch vụ (regex `\b[A-Z]{1,4}\d{2,4}[A-Z]?\b`, `5G`, `eSIM`, `roaming`…) vào `data/glossary/telecom.tsv`.
- [ ] **Step 5:** Sinh 5K lượt hội thoại telecom (+ 2K lượt CSKH ngân hàng/e-commerce nếu CSConDa gated chưa có); qua `filter_clean` + dedup như mọi nguồn.
- [ ] **Step 6 (ASR, chạy trên máy có GPU khác/Kaggle, không tải audio về server):** theo `scripts/asr_transcribe.md` chạy Whisper large-v3 (hoặc ASR production của team) trên VietMed train + vlsp2020 mẫu 10K → chỉ mang về JSONL `{gt, hyp}`; adapter `asr_pairs` đưa vào `data/pairs/asr_*.jsonl` sau `filter_pair` (không áp ngưỡng CER 0.35, dùng 0.5). finance_asr chỉ làm test.
- [ ] **Step 7:** Commit `feat: telecom faq scrape, synthetic dialogues, asr pair import`.

### Task 11: Build SFT mix, splits, data card

**Files:**
- Create: `vrw/sft/mix.py`, `configs/mix.yaml`
- Test: `tests/sft/test_mix.py`

**Interfaces:**
- Consumes: `data/pairs/*.jsonl`, `data/clean/*.jsonl`, `NoiseInjector`, tokenizer path (`ckpt/MiniCPM5-15B-A2.5B` — chỉ cần tokenizer files, tải riêng `hf download ... --include "tokenizer*" "*.json"`).
- Produces: `build_mix(cfg: MixConfig, seed: int) -> dict[str, list[Record]]` (keys `train`, `dev`, `test_<domain>`, `test_identity`); `to_messages(r: Record, rng: Random) -> dict` (format Global Constraints); `report(splits) -> dict` → `data/reports/data_card.md`; CLI `python -m vrw.cli build-sft [--commercial-only]` → `data/sft/{train,dev,test_*}.jsonl`, `test_hashes.txt`.

`configs/mix.yaml` (đã quyết, tổng train ~250K):
| nhóm | tỉ lệ | nguồn |
|---|---|---|
| pair_general | 22% | coung21 ≤150K→lấy, shynbui (sau lọc), vilexnorm (x2 upsample) |
| real_pseudo | 10% | Task 9 (visfd, uts_bank, viocd, csconda) |
| asr_real | 5% | Task 10 step 6 |
| synthetic_domain | 43% | noise-inject clean theo domain: y_te 8, tai_chinh 7, kinh_te 5, sales 6, cskh 5, telecom 6, phap_ly 4, chung 2 (% tổng) |
| identity | 20% | clean text không inject, trải đều domain + identity thật từ Task 9 |

Split: hold-out theo **nguồn văn bản gốc** (doc id / article url) trước khi segment-noise; mỗi domain 1,000 test + 500 dev; `test_identity` 2,000. Bỏ mẫu có tổng token (render đủ chat template) > 1024. 10% mẫu dạng paragraph. Domain tag dropout 0.3.

- [ ] **Step 1: Failing tests:** `test_mix_ratios` (sai lệch mỗi nhóm ≤ 2 điểm %); `test_identity_share` (src == tgt chiếm 20% ± 2); `test_paragraph_share` (≥ 8% mẫu train > 120 từ hoặc chứa `\n`); `test_no_doc_leak` (không doc id nào vừa ở train vừa ở test); `test_messages_format` (`to_messages` → 3 messages, system đúng chuỗi Global Constraints, user bắt đầu `[domain: ` hoặc không có tag ~30%); `test_chat_template_render` (`apply_chat_template(..., enable_thinking=False)` không chứa `<think>` có nội dung); `test_commercial_only` (cờ bật → không còn record `commercial_ok=False`).
- [ ] **Step 2–4:** FAIL → implement → PASS; chạy build; đọc `data_card.md` (đếm theo nguồn/domain/profile/license, histogram độ dài & n_edits) và duyệt 100 mẫu train ngẫu nhiên.
- [ ] **Step 5:** Commit `feat: sft mix builder, splits, data card`.

### Task 12: Eval harness

**Files:**
- Create: `vrw/eval/metrics.py`, `vrw/eval/run.py`
- Test: `tests/eval/test_metrics.py`

**Interfaces:**
- Consumes: `align_syllables`, `tone_style_key`, glossary.
- Produces: `score(srcs, hyps, refs, glossary=None) -> dict` với keys `precision, recall, f05, cer, wer, overcorrection_rate, term_accuracy, number_preservation, exact_match`; `run_eval(predict_fn: Callable[[list[dict]], list[str]], test_dir: Path, out: Path)` → `outputs/eval/<run_name>.json` + 50 lỗi tệ nhất/test.
- Định nghĩa: edits gold = `align(src, ref)`, edits pred = `align(src, hyp)`, so sau `tone_style_key`; TP = edit pred trùng span & text với gold. `overcorrection_rate` = % mẫu `src==ref` mà `hyp != ref` (sau `tone_style_key`). `number_preservation` = % mẫu có multiset chữ số của hyp == ref. `term_accuracy` = % lần xuất hiện term glossary trong ref cũng có trong hyp.

- [ ] **Step 1: Failing tests:** `test_perfect` (hyp==ref → f05 == 1.0); `test_overcorrection_rate` (2 mẫu identity, 1 bị sửa → 0.5); `test_number_preservation` (`"5 mg"` → `"50 mg"` → 0.0); `test_metric_ignores_tone_style` (ref `"hòa"`, hyp `"hoà"` → exact_match 1.0); `test_f05_partial` (gold 2 edit, pred đúng 1 + sai 1 → P=0.5, R=0.5).
- [ ] **Step 2–4:** FAIL → implement → PASS. Commit `feat: rewrite eval harness`.

### Task 13: Training env, module inspection, baselines, smoke test

**Files:**
- Create: `train/inspect_modules.py`, `train/train.py` (từ `MiniCPM/finetune/minicpm5-15b-a2.5b/train_unsloth.py`), `train/infer.py`, `configs/train_stage_a.yaml`, `configs/train_stage_b.yaml`, `scripts/tokenizer_fertility.py`

**Interfaces:**
- Consumes: `data/sft/*.jsonl`, `vrw.eval.run_eval`.
- Produces: `train.py --config <yaml>` → `outputs/<run>/checkpoint-*` (LoRA adapter); `infer.py --model <ckpt> [--adapter <dir>] --input <jsonl> --output <jsonl>` (batch, `enable_thinking=False`, greedy, `max_new_tokens = 1.5 × len(input_tokens) + 16`).

- [ ] **Step 1:** `check_disk(min_free_gb=40)` (model ~30GB + env ~8GB). Nếu không đủ: **dừng, báo user** dọn chỗ (xem memory server-disk-state) — không tự xoá gì.
- [ ] **Step 2:** `uv venv .venv-train --python 3.11`; cài torch CUDA build tương thích Blackwell (cu128) + stack pin; `git clone --depth 1 https://github.com/OpenBMB/MiniCPM ext/MiniCPM`; `hf download openbmb/MiniCPM5-15B-A2.5B --local-dir ckpt/MiniCPM5-15B-A2.5B`; copy `config.json configuration_minicpm.py modeling_minicpm.py` từ `ext/MiniCPM/finetune/minicpm5-15b-a2.5b/compat_model_code/`.
- [ ] **Step 3:** `python train/inspect_modules.py` in tên module Linear chứa `proj` theo layer 0/1, và cho biết expert là `nn.Linear` riêng hay tensor 3D fused. Expected: ghi kết quả vào `outputs/reports/modules.txt`; quyết định `target_modules` (mặc định: `q_proj,k_proj,v_proj,o_proj` + MLP dense/shared expert; expert LoRA chỉ ở ablation).
- [ ] **Step 4:** `python scripts/tokenizer_fertility.py --n 10000` (tokens/từ trên `data/clean` y_te+chung, so với tokenizer `models/Qwen3.5-4B` có sẵn trên server). Ghi `outputs/reports/fertility.json`.
- [ ] **Step 5: Baseline zero-shot**: `run_eval` với model gốc (few-shot 3 ví dụ) trên mọi test → `outputs/eval/baseline_minicpm5.json`. (Tuỳ: baseline Qwen3.5-4B.)
- [ ] **Step 6: Smoke test**: `train.py --config configs/train_stage_a.yaml --max_samples 2000 --steps 100`. Expected: loss giảm, peak VRAM in ra ≤ 45GB, `infer.py` trên 20 mẫu dev trả về text sạch không có `<think>`.
- [ ] **Step 7:** Commit `feat: training env, module inspection, baselines, smoke test`.

`configs/train_stage_a.yaml` (đã quyết): `lora_r: 32, lora_alpha: 64, lora_dropout: 0.0, target_modules: <từ Step 3>, max_seq_length: 1024, per_device_train_batch_size: 4, gradient_accumulation_steps: 8, learning_rate: 1.0e-4, lr_scheduler: cosine, warmup_ratio: 0.03, weight_decay: 0.1, num_train_epochs: 1, bf16: true, gradient_checkpointing: unsloth, train_on_responses_only: true, eval_steps: 500, save_steps: 500, save_total_limit: 2, load_in_4bit: auto` (auto = true nếu VRAM free < 45GB). Data: chỉ `pair_general + asr_real + real_pseudo + identity`.
`configs/train_stage_b.yaml`: kế thừa A, `init_adapter: outputs/stage_a/best`, full mix, `num_train_epochs: 2`, `learning_rate: 5.0e-5`.

### Task 14: Train Stage A/B, chọn checkpoint, ablation, export

**Files:**
- Create: `scripts/select_ckpt.py`, `scripts/serve_vllm.sh`
- Modify: `configs/train_stage_*.yaml` theo kết quả

- [ ] **Step 1:** Chạy Stage A trong `tmux`/nohup, log `outputs/stage_a/train.log`. Sau mỗi save, `select_ckpt.py` chạy `run_eval` trên `dev` (F0.5 + overcorrection) → chọn best: F0.5 cao nhất với `overcorrection_rate ≤ 0.02`.
- [ ] **Step 2:** Eval best Stage A trên mọi test → `outputs/eval/stage_a.json`; so với baseline.
- [ ] **Step 3:** Chạy Stage B; chọn checkpoint như Step 1; eval → `outputs/eval/stage_b.json`.
- [ ] **Step 4: Ablation** (mỗi run 1 epoch trên 50K mẫu, so trên dev): r 16 vs 32; có/không expert LoRA; tag domain dropout 0 vs 0.3; identity 15% vs 25%. Ghi bảng vào `outputs/reports/ablation.md`.
- [ ] **Step 5: Tiêu chí chấp nhận** (so với baseline zero-shot): F0.5 VSEC tăng ≥ 15 điểm; `overcorrection_rate ≤ 2%`; `number_preservation ≥ 99.5%`; `term_accuracy ≥ 95%` trên test domain; human eval 100 mẫu/domain thắng model lớn hiện tại ≥ 60%. Không đạt → quay lại dữ liệu (thường là: thiếu lỗi kiểu `llm`, thiếu identity, glossary mỏng).
- [ ] **Step 6:** `scripts/serve_vllm.sh` chạy vLLM với base + `--enable-lora --lora-modules rewrite=outputs/stage_b/best`; đo latency p50/p95 trên 500 mẫu. Merge 16-bit chỉ làm trên máy khác.
- [ ] **Step 7:** Commit `feat: stage a/b training, checkpoint selection, serving`.

---

## Việc user cần làm (chặn một số task)

1. ~~Xin quyền gated~~ — xong: CSConDa, Vietnamese-Healthcare, NewsCategory truy cập được bằng token `Ripefog` (`vi-rewrite-ft/.env`). VLSP2025 legal đã bỏ khỏi plan; domain pháp lý lấy từ tin Pháp luật (tuỳ chọn thêm `th1nhng0/vietnamese-legal-documents`, cc-by-4.0).
2. **Chọn teacher LLM** (Task 9, 10) và ngân sách.
3. **Dọn ~15–20GB disk** trước Task 13 (hoặc chỉ định ổ khác cho `ckpt/`).
4. Nếu có: **log lỗi thật của model lớn đang dùng** + log CSKH/telecom nội bộ — giá trị nhất cho cả train (profile `llm`) và test.
5. Xác nhận dùng thương mại hay nội bộ (quyết định bật `--commercial-only`).
