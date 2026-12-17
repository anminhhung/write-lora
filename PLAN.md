# Plan: Fine-tune MiniCPM5-15B-A2.5B thành model Rewrite / sửa chính tả tiếng Việt đa domain

Ngày lập: 2026-12-07

## 0. Mục tiêu & định nghĩa task

- **Input**: văn bản tiếng Việt lỗi (output LLM sai chính tả, ASR transcript, chat khách hàng, thiếu dấu, teencode, viết tắt) + (tuỳ chọn) tag domain.
- **Output**: văn bản đã sửa — đúng chính tả, đúng thuật ngữ domain, **giữ nguyên nghĩa**, không thêm/bớt thông tin.
- Ràng buộc quan trọng: **không over-correct** (câu đúng phải trả lại y nguyên), giữ số liệu / tên riêng / mã sản phẩm.
- Chạy **non-thinking** (`enable_thinking=False`) — rewrite cần latency thấp, không cần reasoning.

Prompt format (messages JSONL, đúng format recipe của OpenBMB):
```json
{"messages": [
  {"role": "system", "content": "Bạn là công cụ sửa lỗi chính tả và chuẩn hoá thuật ngữ tiếng Việt. Chỉ trả về văn bản đã sửa, không giải thích. Giữ nguyên nghĩa, số liệu, tên riêng."},
  {"role": "user", "content": "[domain: y_te]\nbn bi tang huyet ap, chi dinh dung amlodipin 5mg ngay 1 lan"},
  {"role": "assistant", "content": "Bệnh nhân bị tăng huyết áp, chỉ định dùng amlodipine 5 mg ngày 1 lần."}
]}
```

## 1. Thông tin model & tương thích

| Mục | Giá trị |
|---|---|
| Kiến trúc | MoE `MiniCPM5MoEForCausalLM`, 15B total / 2.5B active, 28 layers (layer 0 dense, 1–27 MoE: 160 experts, top-16 + 1 shared) |
| Context | 524K |
| Ngôn ngữ chính thức | EN, ZH — **không công bố tiếng Việt** → rủi ro chính (xem §7) |
| License | Apache-2.0 |
| Unsloth | Có, qua **compat code** của OpenBMB (Unsloth pin transformers ≤5.17, native support từ 5.25) |
| VRAM (seq 4096, bs 1) | BF16 LoRA ~40 GiB · QLoRA ~20 GiB (peak allocated) |

Stack pin theo recipe chính thức: `unsloth==2026.11.6 unsloth-zoo==2026.11.6 transformers==5.6.2 peft==0.18.1 trl==0.24.0` (container NVIDIA PyTorch 25.06).
Fallback nếu Unsloth lỗi: TRL + PEFT với `transformers>=5.25.0` (native, không cần compat code).

## 2. Datasets (đã verify tồn tại trên HF ngày 2026-12-07)

Ký hiệu: **PAIR** = có sẵn cặp lỗi→đúng · **RAW** = văn bản sạch domain, dùng để sinh lỗi tổng hợp · **ASR** = audio+transcript, chạy ASR để lấy lỗi thật · `?` = chưa ghi license · NC = phi thương mại.

### 2.1 Sửa lỗi chính tả chung (PAIR)
| Dataset | Size | License | Vai trò |
|---|---|---|---|
| `nguyenthanhasia/vsec-vietnamese-spell-correction` | 9.3K | other | **Eval chuẩn** (VSEC) |
| `ShynBui/Vietnamese_spelling_error` | 422K | apache-2.0 | Train |
| `duc-binh/vietnamese-correction-2.0` | 947K | ? | Train (lọc chất lượng) |
| `pqthinh232/vietnamese-correction-60k` | 60K | ? | Train |
| `yammdd/vietnamese-error-correction-corpus` | 56K | MIT | Train |
| `visolex/ViLexNorm` | 10.5K | research | Teencode/slang → chuẩn |
| `yammdd/vietnamese-diacritic-restoration-corpus` | 10M | ? | Phục hồi dấu (sample ~50K) |

### 2.2 ASR correction
| Dataset | Size | License | Vai trò |
|---|---|---|---|
| `522H0134-NguyenNhatHuy/vietnamese-asr-correction` | 1.5K | ? | **Lỗi ASR thật** (Whisper→GT), eval |
| `leduckhai/VietMed` | 9.1K utt | MIT | ASR y tế → tự chạy Whisper sinh cặp |
| `g-group-ai-lab/vi-asr-finance-test` | 529 | NC | Eval ASR tài chính |
| `doof-ferb/vlsp2020_vinai_100h` | 56K | cc-by-4.0 | ASR chung |
| `nhatminh/OneVoice` | ~1–10K | NC | Hội thoại CSKH tổng hợp |

### 2.3 Domain (RAW → sinh lỗi)
| Domain | Datasets |
|---|---|
| **Y tế** | `BookingCare/ViHealthCorpus` (37K bài, apache-2.0), `hungnm/vietnamese-medical-qa` (apache-2.0), `tarudesu/ViHealthQA`, `hungsvdut2k2/vietnamese-medical-notes`, `ntkhoi/Medical-Pretrain-Vietnamese` (gated), `PB3002/ViMedical_Disease` (NC) |
| **Tài chính / ngân hàng** | `infCapital/finance-alpaca_vi` (apache-2.0, dịch máy—lọc), `iaiuet/banking_sentiment_vietnamese`, `HoangVuSnape/Vietnamese_Banking_QA`, `Zenng2812/vietnamese-financial-summary` (NC), `kjhq/Vietnam-Stock-Symbols-and-Metadata` (list mã CK để inject entity) |
| **Kinh tế** | `myduy/vnexpress_plain_text_kinh_doanh` (16K), `myduy/vnexpress_plain_text` (lọc category kinh doanh) — không có corpus kinh tế chuyên biệt |
| **Sales / e-commerce** | `5CD-AI/Vietnamese-Ecommerce-Alpaca` (69K), `5CD-AI/Vietnamese-Ecommerce-Multi-turn-Chat` (apache-2.0), `p-storm/vietnamese-electronics-product-reviews` (apache-2.0, có typo thật), `tnhyen/vietnamese-ecommerce-ner` (list brand/sản phẩm) |
| **CSKH** | `ura-hcmut/Vietnamese-Customer-Support-QA` (9.8K, NC, gated), `nhatminh/OneVoice`, `5CD-AI/Vietnamese-Ecommerce-Multi-turn-Chat` |
| **Telecom** | **Không có dataset public dùng được.** Phương án: (1) log call/ticket nội bộ — tốt nhất; (2) sinh hội thoại tổng hợp bằng LLM lớn từ glossary (gói cước, data 4G/5G, eSIM, chuyển mạng giữ số, roaming, OTP, khiếu nại cước…); (3) bộ thương mại (FutureBeeAI, Nexdata) |
| **Pháp lý** (bonus) | `th1nhng0/vietnamese-legal-documents` (518K, cc-by-4.0), `duyet/vietnamese-legal-instruct`, `niits/vietnamese-legal-ocr` (lỗi OCR thật) |

> ⚠️ Nhiều bộ `?`/NC/gated — kiểm tra license trước khi dùng thương mại (đặc biệt các bộ crawl báo).

## 3. Pipeline dữ liệu

Chỉ phần chính tả chung có cặp sẵn → **cặp domain phải tự sinh**. Pipeline:

1. **Thu thập & làm sạch RAW**: tách câu/đoạn 20–300 từ, dedup (MinHash), lọc ngôn ngữ, bỏ đoạn dịch máy kém (perplexity filter hoặc heuristic), chuẩn hoá Unicode NFC.
2. **Xây glossary thuật ngữ mỗi domain** (500–3000 term): trích từ RAW (TF-IDF so với corpus chung) + list thủ công (tên thuốc, bệnh, sản phẩm ngân hàng, gói cước, mã CK, brand). Dùng để: inject entity vào câu, tạo lỗi thuật ngữ có chủ đích, và eval term accuracy.
3. **Noise injection** (trên câu sạch → cặp noisy→clean), trộn ngẫu nhiên 1–4 loại/câu, tỷ lệ lỗi 5–20% token:
   - Telex/VNI gõ lỗi (`ddaau`, `vieetj`), sai dấu thanh (hỏi/ngã, đặt dấu sai vị trí `hoà/hòa` — chuẩn hoá về 1 quy ước), bỏ dấu toàn phần/một phần
   - Lỗi phương ngữ: l/n, s/x, tr/ch, d/gi/r, -n/-ng, -c/-t
   - Typo bàn phím (adjacent key, swap, drop, double)
   - Teencode/viết tắt (`k`, `ko`, `dc`, `bn`, `ck`, `sdt`, `tk`…) — ngược lại map viết tắt domain hợp lệ giữ nguyên (`VNĐ`, `HbA1c`, `5G`)
   - ASR-style: đồng âm, tách/gộp từ, số đọc chữ ↔ chữ số, mất dấu câu, viết thường toàn bộ, thuật ngữ tiếng Anh phiên âm (`am lô đi pin`, `i sim`)
   - Sai thuật ngữ: thay term bằng biến thể gần (edit distance 1–2, đồng âm)
4. **Lỗi thật**: chạy Whisper/model ASR hiện có trên VietMed, VLSP, finance-ASR → cặp (ASR output, GT). Nếu có log output của "model lớn" đang dùng → lấy lỗi thật của nó, cho annotator/LLM mạnh sửa + review mẫu.
5. **Identity samples ~20–25%**: input đã đúng → output y nguyên (chống over-correct).
6. **Mix đề xuất (~250K mẫu train)**:

| Nguồn | Tỷ lệ |
|---|---|
| Chính tả chung (PAIR, sample) | 25% |
| Domain synthetic (y tế, tài chính, kinh tế, sales, CSKH, telecom, pháp lý — cân bằng ~5–7% mỗi domain) | 40% |
| ASR thật + teencode/ViLexNorm | 10–15% |
| Identity | 20–25% |

7. **Split**: hold-out theo *nguồn văn bản* (không theo câu) để tránh leak; giữ 1–2K mẫu test/domain.

## 4. Cấu hình fine-tune (Unsloth + LoRA)

### 4.1 Setup
```bash
# trong container nvcr.io/nvidia/pytorch:25.06-py3 hoặc venv riêng
pip install unsloth==2026.11.6 unsloth-zoo==2026.11.6 transformers==5.6.2 peft==0.18.1 trl==0.24.0
git clone https://github.com/OpenBMB/MiniCPM && hf download openbmb/MiniCPM5-15B-A2.5B --local-dir ckpt/MiniCPM5-15B-A2.5B
cp MiniCPM/finetune/minicpm5-15b-a2.5b/compat_model_code/{config.json,configuration_minicpm.py,modeling_minicpm.py} ckpt/MiniCPM5-15B-A2.5B/
```
Dùng `train_unsloth.py` của OpenBMB làm base, sửa data path + hyperparams.

### 4.2 Hyperparams đề xuất
| Param | Giá trị | Ghi chú |
|---|---|---|
| Method | LoRA BF16 (QLoRA 4-bit nếu VRAM chật) | |
| r / alpha / dropout | 32 / 64 / 0 | task cần học kiến thức ngôn ngữ mới → r cao hơn default 16 |
| target_modules | q,k,v,o + gate/up/down | **Bước 0: in `model.named_modules()`** để biết LoRA có trúng expert hay chỉ dense layer 0 + shared expert. Nếu expert là tensor 3D fused, LoRA chỉ vào attention + shared/dense MLP — vẫn đủ cho rewrite; thử thêm expert LoRA ở ablation. Router không train. |
| max_seq_length | 1024 | rewrite ngắn; giảm VRAM mạnh so với 4096 |
| LR | 1e-4 (cosine, warmup 3%) | 2e-4 nếu loss giảm chậm |
| Effective batch | 32 (bs 4 × grad_accum 8) | |
| Epochs | 1–2 | eval mỗi 500 step, chọn ckpt theo dev F0.5 |
| Loss | `train_on_responses_only` | có sẵn trong recipe |
| Gradient checkpointing | `"unsloth"` | |
| Chat template | `enable_thinking=False` khi render | train & infer nhất quán |

### 4.3 Lộ trình theo giai đoạn
1. **Smoke test** (2K mẫu, 100 step) — check load, loss giảm, VRAM, output đúng format.
2. **Stage A — SFT chung**: chính tả chung + ASR + identity (~100K).
3. **Stage B — SFT full mix** (~250K) từ adapter stage A (hoặc train 1 lần full mix nếu A ổn).
4. *(Tuỳ chọn)* **Stage 0 — continued pretraining LoRA** trên RAW tiếng Việt domain (~100–300M token) nếu §5 cho thấy model yếu tiếng Việt.
5. **Ablation**: r 16 vs 32 · có/không expert LoRA · có/không tag domain · tỷ lệ identity 15/25%.

## 5. Bước 0 — Kiểm tra trước khi train (quan trọng)

- **Tokenizer efficiency tiếng Việt**: đo tokens/word trên 10K câu VN so với Qwen3.5. Nếu > ~2 tokens/word → chậm & học kém; cân nhắc Stage 0.
- **Baseline zero-shot/few-shot**: chạy model gốc trên VSEC + ASR-correction + test domain → có số để so.
- **Baseline đối chứng**: một model đa ngữ nhỏ có tiếng Việt tốt (vd Qwen3.5-4B đã có trên server `models/Qwen3.5-4B`) fine-tune cùng data — nếu MiniCPM5 không vượt rõ, nên đổi base.

## 6. Đánh giá

| Metric | Ý nghĩa |
|---|---|
| Precision / Recall / **F0.5** (token-level, kiểu ERRANT) | ưu tiên precision |
| CER / WER vs reference | |
| **Over-correction rate** | % câu đúng bị sửa (trên identity test) — target < 2% |
| **Term accuracy** | % thuật ngữ glossary đúng ở output |
| Entity/number preservation | số, tên riêng, mã giữ nguyên 100% |
| Latency / tokens/s | non-thinking, vLLM |
| Human eval | 100 mẫu/domain, so với model lớn hiện tại |

Test sets: VSEC 9.3K · ASR-correction 1.5K · finance-ASR 529 · VietMed (ASR tự chạy) · hold-out mỗi domain · **mẫu lỗi thật từ production** (quan trọng nhất).

## 7. Tài nguyên & rủi ro

**Server hiện tại** (đo lúc lập plan): 1× RTX PRO 6000 96GB nhưng **~45GB đang bị process khác dùng** → còn ~52GB; disk `/` **còn 44GB (92%)**.
- VRAM: BF16 LoRA seq 1024 vừa ~52GB; nếu GPU bị chiếm thêm → QLoRA (~15–20GB).
- Disk: checkpoint BF16 ~30GB + data ~5–10GB → vừa sát. **Không merge 16-bit trên server** (thêm ~30GB) — serve bằng **vLLM + LoRA adapter** hoặc merge trên máy khác. Chỉ tải parquet split cần thiết, không tải bộ audio lớn (youtube-center 18.6GB) lên đây; chạy ASR trên Kaggle/máy khác rồi chỉ mang text về.
- Ước lượng thời gian: 250K mẫu × ~150 token ≈ 40M token/epoch; MoE 2.5B active → khoảng vài giờ–1 ngày/epoch trên 1 GPU (đo thực tế ở smoke test).

**Rủi ro**:
1. Model không được train tiếng Việt chính thức → tokenizer kém / kiến thức yếu → kiểm §5, có phương án đổi base.
2. Stack Unsloth + compat code mới ra (2026-12-03) → có thể lỗi; fallback TRL + transformers≥5.25.
3. Synthetic noise khác phân phối lỗi thật → bắt buộc có tập lỗi thật từ production cho eval và một phần train.
4. Telecom không có data public → cần data nội bộ hoặc synthetic có review.
5. License NC/không rõ → lọc trước khi dùng thương mại.

## 8. Checklist thực thi

- [ ] Bước 0: tokenizer test + baseline zero-shot (MiniCPM5 & Qwen3.5-4B)
- [ ] Tải & chuẩn hoá datasets (§2), kiểm license
- [ ] Xây glossary 7 domain
- [ ] Viết noise injector + unit test trên mẫu
- [ ] Sinh cặp ASR thật (Whisper) cho VietMed / VLSP / finance
- [ ] Thu thập lỗi thật từ model lớn đang dùng (production log)
- [ ] Build mix + split → JSONL messages
- [ ] Setup env Unsloth + compat code, smoke test
- [ ] Train Stage A → eval → Stage B → eval
- [ ] Ablations, chọn ckpt
- [ ] Deploy vLLM + LoRA adapter, đo latency
