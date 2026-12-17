# vi-rewrite-ft — Vietnamese spelling-correction / rewrite LoRA

Fine-tune **Qwen4-35B-A3B (FP8)** with **Unsloth LoRA** to fix Vietnamese text (typos, missing diacritics,
teencode, telex leaks, word confusions) while keeping meaning, numbers, proper names and domain terms intact.
Domains: general news, sales / customer service, telecom, economics, finance, health, legal.

The repo contains the full pipeline: dataset fetching → cleaning → glossary → noise injection → SFT mix →
2-stage LoRA training → evaluation (P/R/F0.5, overcorrection, number/term preservation).

## Results (Stage B adapter, `test_v2`, first 200 items per set, same prompt)

| test set | base Qwen4 F0.5 | fine-tuned F0.5 | fine-tuned P / R |
|---|---|---|---|
| chung (general) | 0.832 | **0.928** | 0.931 / 0.917 |
| kinh_te (economics) | 0.859 | **0.948** | 0.949 / 0.944 |
| phap_ly (legal) | 0.820 | **0.936** | 0.938 / 0.928 |
| sales | 0.885 | **0.968** | 0.974 / 0.948 |
| tai_chinh (finance) | 0.878 | **0.975** | 0.976 / 0.974 |
| y_te (health) | 0.817 | **0.947** | 0.949 / 0.940 |
| owennn (diacritics) | 0.863 | **0.947** | 0.948 / 0.945 |
| vsec | 0.565 | **0.877** | 0.890 / 0.827 |

- Overcorrection on already-correct text (identity set): **82.3 % → 0 %**. Number preservation 100 %.
- ASR transcripts (lowercase, no punctuation, mishearings) are out of scope (F0.5 ≈ 0.08).
- The adapter must be called with an instruction (system or user turn). With no instruction at all the
  model treats the text as a chat message and answers it.
- Known weaknesses: occasional wrong diacritics on rare place names; instructions beyond plain correction
  (keep-this-glossary, change tone, explain errors) are ignored because training used a single prompt.

## Repository layout

```
configs/            datasets.yaml (26 sources), noise_profiles.yaml, mix.yaml, train_stage_*.yaml
vrw/                data package
  registry.py fetch.py adapters/   download + per-dataset adapters -> common Record schema
  filters.py dedup.py text.py      cleaning, MinHash dedup, normalisation
  glossary.py                      per-domain term glossaries
  noise/                           rule-based noise injector (llm / chat / asr / nodiac profiles)
  sft/mix.py                       SFT mix builder, doc-level splits, frozen test sets + hashes
  eval/                            alignment + metrics + run_eval
  cli.py                           `python -m vrw.cli <cmd>`
train/
  train.py          Unsloth LoRA SFT (config-driven, packing, resume, strict adapter init)
  infer.py          batch inference / evaluation
  prompt_probe.py   prompt-robustness + multi-task probe
  common.py         config inheritance, Qwen4 chat encoding, adapter loading helpers
scripts/            tokenizer_fertility.py
tests/              pytest suite (data pipeline, eval, train helpers)
docs/               design plan
```

Not tracked (see `.gitignore`): `data/`, `ckpt/`, `outputs/`, `.venv-*`, `.env`.

## 1. Requirements

- Linux, NVIDIA GPU with ≥ 80 GB VRAM for the fast config (tested: RTX PRO 6000 Blackwell 96 GB, sm_120).
  Peak usage: ~70 GB training, ~44 GB inference.
- ~70 GB disk for the FP8 checkpoint, plus ~20 GB for data.
- Python 3.11, [uv](https://github.com/astral-sh/uv), CUDA 13 driver.
- A Hugging Face token with access to the gated datasets listed in `configs/datasets.yaml`.

## 2. Setup

Two separate environments: the data pipeline does not need torch.

```bash
git clone <this repo> vi-rewrite-ft && cd vi-rewrite-ft

# HF token (never commit this file)
echo "HF_TOKEN=hf_xxx" > .env && chmod 600 .env

# data env
uv venv .venv-data --python 3.11
uv pip install -p .venv-data -e ".[dev]"

# training env (versions used for the reported run)
uv venv .venv-train --python 3.11
uv pip install -p .venv-train torch==2.14.1 --index-url https://download.pytorch.org/whl/cu130
uv pip install -p .venv-train "transformers==5.26.0" "unsloth==2026.12.4" "unsloth_zoo==2026.12.3" \
    "peft==0.22.0" "trl==1.15.0" "accelerate==1.16.0" "datasets==5.2.0" "torchao==0.18.0" \
    "bitsandbytes==0.50.2" "triton==3.8.0" pyyaml
# Gated-DeltaNet kernels: the wrapper alone is not enough, install fla-core without deps
uv pip install -p .venv-train --no-deps "flash-linear-attention==0.6.1" "fla-core==0.6.1"
uv pip install -p .venv-train -e .

# base model (FP8 checkpoint, ~60 GB)
set -a; . ./.env; set +a
.venv-train/bin/hf download Qwen/Qwen4-35B-A3B-FP8 --local-dir ckpt/Qwen4-35B-A3B-FP8
```

Notes:
- `transformers >= 5.26` is required for `qwen4_moe`.
- `causal-conv1d` is optional. Without it, inference falls back to a slower PyTorch path (~125–180 gen tok/s batched);
  training uses Unsloth's Triton conv and is unaffected.
- Run the tests: `.venv-data/bin/pytest` (network tests are skipped by default).

## 3. Build the data

```bash
source .venv-data/bin/activate
set -a; . ./.env; set +a

python -m vrw.cli fetch                 # download sources -> data/raw   (--only a,b to limit)
python -m vrw.cli adapt                 # per-dataset adapters -> data/interim
python -m vrw.cli peek <dataset> -n 20  # eyeball samples
python -m vrw.cli clean                 # filters + dedup -> data/clean, reports in data/reports
python -m vrw.cli glossary              # domain term glossaries -> data/glossary
python -m vrw.cli confusions            # mine real confusion pairs -> data/pairs/confusions.json
python -m vrw.cli noise-demo --profile chat --n 20   # preview noise injection
python -m vrw.cli build-sft             # -> data/sft/{train,dev,test_*}.jsonl + test_hashes.txt + data card
```

`build-sft` freezes the test sets (`test_hashes.txt`); it refuses to rebuild them unless `--force-tests` is passed.
The SFT mix (250K) = `pair_general` 92K + `synthetic_domain` 105K + `identity` 53K. Each row has
`src`, `tgt`, `domain`, `meta.group` and chat `messages` (system / user / assistant).

System prompt used for every sample:

```
Bạn là công cụ sửa lỗi chính tả và chuẩn hoá thuật ngữ tiếng Việt. Chỉ trả về văn bản đã sửa, không giải thích. Giữ nguyên nghĩa, số liệu, tên riêng.
```

## 4. Train

Two stages, both with the "fast" configs (whole model on GPU, hybrid packing, LoRA r=16 / alpha=32 on the
attention + Gated-DeltaNet projections, experts frozen):

```bash
source .venv-train/bin/activate

# Stage A: general correction + identity, 1 epoch, lr 1e-4   (~8 h, ~25M tokens)
nohup python train/train.py --config configs/train_stage_a_qwen4_fast.yaml \
    > outputs/logs/stage_a_qwen4_fast.log 2>&1 &

# Stage B: init from Stage A best, full mix, 1 epoch, lr 5e-5 (~13 h, ~51M tokens)
nohup python train/train.py --config configs/train_stage_b_qwen4_fast.yaml \
    > outputs/logs/stage_b_qwen4_fast.log 2>&1 &
```

- Eval/save every 500 steps; the best checkpoint by `eval_loss` is written to `<output_dir>/best/`.
- Resume: `--resume latest` (or a checkpoint path). Smoke test: `--max_samples 200 --steps 20`.
- Configs support `inherit:`; override anything per stage. On a shared GPU set `vram_cap_gib`; with less
  VRAM use `configs/train_stage_a_qwen4.yaml` (layer offload, slower: ~25–100 h per epoch).
- Progress: `tr '\r' '\n' < outputs/logs/stage_b_qwen4_fast.log | grep -E "/[0-9]+ \[" | tail -1`, or read
  `trainer_state.json` inside the checkpoints.

## 5. Evaluate

```bash
# fine-tuned adapter
python train/infer.py --model ckpt/Qwen4-35B-A3B-FP8 --adapter outputs/stage_b_qwen4_fast/best \
    --eval --prefetch --limit 200 --batch_size 64 --test_dir data/sft/test_v2 --run_name stage_b

# base model, same prompt (drop --adapter)
python train/infer.py --model ckpt/Qwen4-35B-A3B-FP8 \
    --eval --prefetch --limit 200 --batch_size 64 --test_dir data/sft/test_v2 --run_name base

# recompute metrics from saved predictions (no GPU)
python -m vrw.cli eval-preds --preds outputs/eval/stage_b.preds.jsonl --run-name stage_b_rescored
```

Outputs in `outputs/eval/<run_name>.{json,preds.jsonl,worst.jsonl}`. Metrics are edit-level
precision / recall / F0.5, overcorrection rate (identity items), number preservation, term accuracy,
CER/WER and exact match, all case-preserving.

`data/sft/test_v2/` is a copy of the frozen tests with 34 audited reference fixes (gold labels that
themselves contained typos); sources and hashes are unchanged.

Prompt robustness and other tasks:

```bash
python train/prompt_probe.py --model ckpt/Qwen4-35B-A3B-FP8 --adapter outputs/stage_b_qwen4_fast/best
# -> outputs/prompt_probe/{variants.json,tasks.json}
```

## 6. Inference / serving

Batch file mode (`messages` with system + user turns, as in `data/sft/*.jsonl`):

```bash
python train/infer.py --model ckpt/Qwen4-35B-A3B-FP8 --adapter outputs/stage_b_qwen4_fast/best \
    --input my_inputs.jsonl --output my_outputs.jsonl
```

With PEFT directly:

```python
from unsloth import FastModel
from peft import PeftModel
model, tok = FastModel.from_pretrained("ckpt/Qwen4-35B-A3B-FP8", load_in_4bit=False, trust_remote_code=True)
model = PeftModel.from_pretrained(model, "outputs/stage_b_qwen4_fast/best")
FastModel.for_inference(model)
msgs = [{"role": "system", "content": "Bạn là công cụ sửa lỗi chính tả và chuẩn hoá thuật ngữ tiếng Việt. "
         "Chỉ trả về văn bản đã sửa, không giải thích. Giữ nguyên nghĩa, số liệu, tên riêng."},
        {"role": "user", "content": "Khach hang muon dang ki goi cuoc nhung chua nhan dc tin nhan xac nhan"}]
ids = tok.apply_chat_template(msgs, add_generation_prompt=True, enable_thinking=False, return_tensors="pt").to("cuda")
out = model.generate(ids, max_new_tokens=256, do_sample=False)
print(tok.decode(out[0, ids.shape[1]:], skip_special_tokens=True))
```

vLLM: serve the base model with `--enable-lora --max-lora-rank 16` and register the adapter directory;
use greedy decoding and thinking off.

The trained adapter (~57 MB, fp32) is also published privately on the Hugging Face Hub as
`qwen4-35b-a3b-vi-rewrite-lora`.

## License

No license file has been chosen for the code yet. Base model: Apache-2.0 (Qwen). Training data comes from the sources in
`configs/datasets.yaml`, each under its own license (`license` / `commercial_ok` fields are kept per row;
`build-sft --commercial-only` restricts the mix).
