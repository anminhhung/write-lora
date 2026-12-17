"""LoRA SFT with Unsloth on the `messages` field of data/sft/*.jsonl, loss on assistant content only.

    python train/train.py --config configs/train_stage_a_qwen4.yaml [--max_samples N] [--steps N]
                          [--output_dir DIR] [--resume PATH|latest] [--allow_slow_4bit]

Model family is detected from the checkpoint's config.json:
  qwen4   (Qwen/Qwen4-35B-A3B-FP8, default configs *_qwen4.yaml): ids + labels from Qwen's reference chat
          encoder (thinking off == reasoning_effort "off"), cross-checked against prompt-prefix masking;
          optional Unsloth block swap (offload_layers).
  minicpm (legacy MiniCPM5 configs): string render + train_on_responses_only, optional grouped-GEMM MoE.
Both render exactly what inference sees with enable_thinking=False.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (DEFAULT_TARGET_REGEX, INSTRUCTION_PART, RESPONSE_PART, ROOT, count_trainable,  # noqa: E402
                    cap_vram, load_adapter_strict, load_config, model_family, qwen4_tokens_and_labels, read_jsonl,
                    resolve_4bit)

# Unsloth must be imported before transformers/trl/peft.
from unsloth import FastModel, UnslothTrainer  # noqa: E402
from unsloth.chat_templates import train_on_responses_only  # noqa: E402

import torch  # noqa: E402
from datasets import Dataset  # noqa: E402
from transformers import AutoTokenizer, TrainerCallback, set_seed  # noqa: E402
from trl import SFTConfig  # noqa: E402


def host_ram_gib() -> tuple[float, float]:
    """(this process RSS, system available) in GiB."""
    import psutil
    return psutil.Process().memory_info().rss / (1 << 30), psutil.virtual_memory().available / (1 << 30)


class ThroughputCallback(TrainerCallback):
    """Logs peak VRAM, host RAM and step wall-clock; tokens/s comes from num_input_tokens_seen."""

    def __init__(self):
        self.t0 = None
        self.peak_rss = 0.0
        self.min_avail = float("inf")

    def on_train_begin(self, args, state, control, **kw):
        torch.cuda.reset_peak_memory_stats()
        self.t0 = time.time()

    def on_step_end(self, args, state, control, **kw):
        rss, avail = host_ram_gib()
        self.peak_rss, self.min_avail = max(self.peak_rss, rss), min(self.min_avail, avail)

    def on_log(self, args, state, control, logs=None, **kw):
        if logs is None:
            return
        logs["peak_alloc_gib"] = round(torch.cuda.max_memory_allocated() / (1 << 30), 2)
        logs["peak_reserved_gib"] = round(torch.cuda.max_memory_reserved() / (1 << 30), 2)
        el = time.time() - self.t0
        logs["elapsed_s"] = round(el, 1)
        if "loss" in logs:  # steady-state step time / tokens per second since the previous train log
            last = getattr(self, "_last", (0.0, 0, 0))
            dt, ds, dtok = el - last[0], state.global_step - last[1], state.num_input_tokens_seen - last[2]
            if ds > 0:
                logs["s_per_step_window"] = round(dt / ds, 2)
                logs["tok_per_s_window"] = round(dtok / dt, 1) if dt > 0 else None
            self._last = (el, state.global_step, state.num_input_tokens_seen)
        logs["peak_rss_gib"] = round(self.peak_rss, 2)
        logs["min_ram_avail_gib"] = round(self.min_avail, 2)
        if state.num_input_tokens_seen:
            logs["tok_per_s"] = round(state.num_input_tokens_seen / el, 1)


def gdn_status() -> dict:
    """Which Gated DeltaNet kernels Unsloth's block compile actually routed to (Qwen4 linear-attention layers).

    fla: Unsloth's opaque op passed its bit-exact self-check against fla's chunk_gated_delta_rule (else the
    transformers torch reference is used); conv: zoo's Triton causal conv passed its self-check."""
    out = {}
    try:
        from unsloth.models import _gdn_op as g
        out["fla_chunk_op"] = bool(g._FLA) if g._FLA is not None else None
        out["fla_varlen"] = bool(g._VARLEN[0])
        out["triton_conv"] = {f"{k[0]}/{k[1]}": v for k, v in g._CONV_OK.items()}
    except Exception as e:  # pragma: no cover - diagnostics only
        out["gdn_op_error"] = repr(e)
    try:
        from unsloth.models import _block_compile as b
        out["gdn_routed"] = b._GDN_OP[0]
        out["gdn_stats"] = dict(getattr(b, "_GDN_STATS", {}))
    except Exception as e:  # pragma: no cover
        out["block_compile_error"] = repr(e)
    return out


def hybrid_packing_status():
    try:
        from unsloth.utils import packing as pk
        return dict(pk.HYBRID_PACKING_STATS)
    except Exception as e:  # pragma: no cover
        return {"error": repr(e)}


class GdnStatusCallback(TrainerCallback):
    def on_step_end(self, args, state, control, **kw):
        if state.global_step == 1:
            print("[gdn]", json.dumps(gdn_status()), "[hybrid_packing]", json.dumps(hybrid_packing_status()),
                  flush=True)


def build_dataset_qwen4(rows, tokenizer, max_len):
    """Pre-tokenized ids + labels from the Qwen4 reference encoder (masking cross-checked per example)."""
    feats, dropped = [], 0
    for r in rows:
        ids, labels = qwen4_tokens_and_labels(tokenizer, r["messages"])
        if len(ids) > max_len:  # never truncate away the target
            dropped += 1
            continue
        feats.append({"input_ids": ids, "attention_mask": [1] * len(ids), "labels": labels})
    return Dataset.from_list(feats), dropped


def build_dataset(rows, tokenizer, max_len):
    texts, dropped = [], 0
    for r in rows:
        text = tokenizer.apply_chat_template(r["messages"], tokenize=False, enable_thinking=False)
        # the template already emits <s>; tokenize without adding another BOS
        ids = tokenizer(text, add_special_tokens=False).input_ids
        if len(ids) > max_len:  # never truncate away the target
            dropped += 1
            continue
        texts.append({"input_ids": ids, "attention_mask": [1] * len(ids)})
    return Dataset.from_list(texts), dropped


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", required=True)
    ap.add_argument("--max_samples", type=int, default=None)
    ap.add_argument("--steps", type=int, default=-1)
    ap.add_argument("--output_dir", default=None)
    ap.add_argument("--eval_max_samples", type=int, default=None)
    ap.add_argument("--logging_steps", type=int, default=None)
    ap.add_argument("--resume", default=None, metavar="PATH|latest",
                    help="resume from a checkpoint dir, or 'latest' = newest checkpoint-* in output_dir")
    ap.add_argument("--allow_slow_4bit", action="store_true",
                    help="permit a QLoRA run (fast MoE patch is unavailable in 4-bit: ~13x slower)")
    cli = ap.parse_args()

    cfg = load_config(cli.config)
    seed = cfg.get("seed", 42)
    set_seed(seed)
    os.chdir(ROOT)
    out_dir = Path(cli.output_dir or cfg["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    max_len = cfg["max_seq_length"]
    eval_steps, save_steps = cfg["eval_steps"], cfg["save_steps"]
    if 0 < cli.steps <= eval_steps:  # short runs (smoke): still exercise eval + checkpointing
        eval_steps = save_steps = max(1, cli.steps // 2)

    family = model_family(cfg["model"])
    print(f"[model] {cfg['model']} family={family}", flush=True)
    if family == "qwen4":
        # FP8 checkpoint: weights stay FP8 (no bnb 4-bit); VRAM pressure is handled by block swap.
        print(f"[gpu] free VRAM: {torch.cuda.mem_get_info()[0] / (1 << 30):.1f} GiB", flush=True)
        load_4bit = bool(cfg.get("load_in_4bit", False))
        cap_vram(cfg.get("vram_cap_gib"))
    else:
        load_4bit = resolve_4bit(cfg.get("load_in_4bit", "auto"))
    if family != "qwen4" and load_4bit and not cli.allow_slow_4bit:
        raise SystemExit(
            "[gpu] load_in_4bit resolved to True (free VRAM < 45 GiB or forced). In 4-bit the routed experts are "
            "bnb Linear4bit, so the grouped-GEMM MoE patch is skipped and training is ~13x slower. Free GPU "
            "memory and retry, or pass --allow_slow_4bit to run QLoRA anyway.")
    gc = cfg.get("gradient_checkpointing", "unsloth")

    args = SFTConfig(
        output_dir=str(out_dir),
        num_train_epochs=cfg["num_train_epochs"],
        max_steps=cli.steps,
        max_length=max_len,
        per_device_train_batch_size=cfg["per_device_train_batch_size"],
        per_device_eval_batch_size=cfg["per_device_train_batch_size"],
        gradient_accumulation_steps=cfg["gradient_accumulation_steps"],
        learning_rate=cfg["learning_rate"],
        lr_scheduler_type=cfg["lr_scheduler"],
        warmup_steps=cfg["warmup_ratio"],  # float < 1 = ratio (transformers 5)
        optim=cfg.get("optim", "adamw_torch"),
        weight_decay=cfg["weight_decay"],
        bf16=cfg.get("bf16", True),
        tf32=False,
        gradient_checkpointing=bool(gc),
        gradient_checkpointing_kwargs={"use_reentrant": False},
        # packing: TRL BFD packing of the pre-tokenized ids+labels into max_length rows (padding-free,
        # per-document seq_lengths); Unsloth's hybrid packing self-probe decides whether the GDN/PLE kernels
        # get document boundaries (else it keeps the padded path). Off unless the config enables it.
        packing=bool(cfg.get("packing", False)),
        padding_free=False,
        dataset_text_field="text",
        logging_steps=cli.logging_steps or cfg.get("logging_steps", 10),
        eval_strategy="steps",
        eval_steps=eval_steps,
        save_strategy="steps",
        save_steps=save_steps,
        save_total_limit=cfg["save_total_limit"],
        save_only_model=False,  # keep optimizer/scheduler/RNG state so --resume works
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        include_num_input_tokens_seen="non_padding",
        report_to="none",
        seed=seed,
        data_seed=seed,
    )

    train_rows = read_jsonl(cfg["train_file"], cfg.get("groups"), cli.max_samples, seed)
    eval_n = cli.eval_max_samples or cfg.get("eval_max_samples")
    eval_rows = read_jsonl(cfg["eval_file"], cfg.get("eval_groups"), eval_n, seed)
    if family == "qwen4":
        # Reference tokenizer (tiktoken, remote code); data is tokenized before the model load (host RAM).
        tokenizer = AutoTokenizer.from_pretrained(cfg["model"], trust_remote_code=True)
        train_ds, dropped = build_dataset_qwen4(train_rows, tokenizer, max_len)
        eval_ds, edropped = build_dataset_qwen4(eval_rows, tokenizer, max_len)
        model, tokenizer = load_qwen4(cfg, tokenizer, gc, seed)
    else:
        model, tokenizer, train_ds, dropped, eval_ds, edropped = load_minicpm(
            cfg, train_rows, eval_rows, load_4bit, gc, seed, max_len)
    print(f"[data] train {len(train_ds)} (dropped {dropped} > {max_len} tok), eval {len(eval_ds)} "
          f"(dropped {edropped})", flush=True)
    if cfg.get("init_adapter"):
        n_loaded = load_adapter_strict(model, cfg["init_adapter"])  # raises on any mismatch
        print(f"[init] loaded adapter {cfg['init_adapter']}: {n_loaded} LoRA tensors verified", flush=True)
    lora_mods = sorted({n.rsplit(".lora_A", 1)[0] for n, _ in model.named_parameters() if ".lora_A" in n})
    trainable, total = count_trainable(model)
    print(f"[lora] {len(lora_mods)} LoRA modules; trainable {trainable:,} / {total:,} "
          f"({100 * trainable / total:.3f}%)", flush=True)
    print("[lora] sample modules:", lora_mods[:6], "...", lora_mods[-3:], flush=True)
    (out_dir / "lora_modules.txt").write_text("\n".join(lora_mods) + "\n", encoding="utf-8")

    trainer = UnslothTrainer(model=model, args=args, train_dataset=train_ds, eval_dataset=eval_ds,
                             processing_class=tokenizer,
                             callbacks=[ThroughputCallback()] + ([GdnStatusCallback()] if family == "qwen4" else []))
    if family != "qwen4" and cfg.get("train_on_responses_only", True):
        trainer = train_on_responses_only(trainer, instruction_part=INSTRUCTION_PART,
                                          response_part=RESPONSE_PART)
    # Sanity: show what the loss sees for one example, after the trainer's own preprocessing + collator.
    ex = trainer.train_dataset[0]
    ids, labels = ex["input_ids"], ex["labels"]
    batch = trainer.data_collator([trainer.train_dataset[0]])
    got = batch["labels"].reshape(-1).tolist()[:len(labels)]
    if not cfg.get("packing", False) and got != list(labels):
        raise RuntimeError("[check] collator changed the labels of example 0")
    # packed rows: the collator may only mask more (document-boundary tokens), never supervise a masked token
    if any(lab == -100 and g != -100 for lab, g in zip(labels, got)):
        raise RuntimeError("[check] collator supervises a token the dataset masked")
    if cfg.get("packing", False):
        print(f"[check] packed row 0: {len(ids)} tokens, {len(ex.get('seq_lengths') or [])} documents; "
              f"collator masks {sum(1 for lab, g in zip(labels, got) if lab != -100 and g == -100)} extra "
              f"boundary tokens", flush=True)
    n_bos = sum(1 for i in ids[:3] if tokenizer.bos_token_id is not None and i == tokenizer.bos_token_id)
    print(f"[check] leading BOS tokens: {n_bos}")
    print("[check] rendered:", repr(tokenizer.decode(ids)))
    print("[check] supervised text:", repr(tokenizer.decode([i for i, l in zip(ids, labels) if l != -100])))

    resume = None
    if cli.resume:
        resume = True if cli.resume == "latest" else cli.resume
        print(f"[resume] resume_from_checkpoint={resume}", flush=True)
    result = trainer.train(resume_from_checkpoint=resume)
    best = out_dir / "best"
    trainer.save_model(str(best))
    tokenizer.save_pretrained(str(best))
    final_eval = trainer.evaluate()
    rss, avail = host_ram_gib()
    cb = next(c for c in trainer.callback_handler.callbacks if isinstance(c, ThroughputCallback))
    stats = {
        "train_runtime_s": result.metrics.get("train_runtime"),
        "train_loss": result.metrics.get("train_loss"),
        "global_step": trainer.state.global_step,
        "num_input_tokens_seen": trainer.state.num_input_tokens_seen,
        "tok_per_s": trainer.state.num_input_tokens_seen / max(result.metrics.get("train_runtime", 1), 1e-9),
        "peak_alloc_gib": torch.cuda.max_memory_allocated() / (1 << 30),
        "peak_reserved_gib": torch.cuda.max_memory_reserved() / (1 << 30),
        "peak_rss_gib": max(cb.peak_rss, rss),
        "min_ram_avail_gib": min(cb.min_avail, avail),
        "best_checkpoint": trainer.state.best_model_checkpoint,
        "final_eval": final_eval,
        "family": family,
        "gdn": gdn_status() if family == "qwen4" else None,
        "packing": bool(cfg.get("packing", False)),
        "hybrid_packing": hybrid_packing_status() if family == "qwen4" else None,
        "load_in_4bit": load_4bit,
        "offload_layers": cfg.get("offload_layers", 0),
        "trainable_params": trainable,
        "n_train": len(train_ds),
        "n_eval": len(eval_ds),
    }
    (out_dir / "train_stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    (out_dir / "log_history.json").write_text(json.dumps(trainer.state.log_history, indent=1), encoding="utf-8")
    print("[done]", json.dumps(stats, indent=2), flush=True)


def load_qwen4(cfg, tokenizer, gc, seed):
    """FP8 Qwen4 via Unsloth FastModel (+ block swap); LoRA on the language attention modules."""
    offload = cfg.get("offload_layers", 0)
    model, _processor = FastModel.from_pretrained(
        model_name=cfg["model"],
        max_seq_length=cfg["max_seq_length"],
        load_in_4bit=False,
        full_finetuning=False,
        trust_remote_code=True,
        device_map={"": torch.cuda.current_device()},
        use_gradient_checkpointing=gc,
        offload_layers=offload,
        **(cfg.get("from_pretrained_kwargs") or {}),
    )
    print(f"[gpu] after load: alloc {torch.cuda.memory_allocated() / (1 << 30):.1f} GiB, "
          f"free {torch.cuda.mem_get_info()[0] / (1 << 30):.1f} GiB, host rss {host_ram_gib()[0]:.1f} GiB",
          flush=True)
    peft_kw = dict(finetune_vision_layers=False, finetune_language_layers=True,
                   finetune_attention_modules=True, finetune_mlp_modules=False)
    if cfg.get("target_modules"):
        peft_kw = {"target_modules": cfg["target_modules"]}
    if offload:
        peft_kw["offload_layers"] = offload
    model = FastModel.get_peft_model(
        model,
        r=cfg["lora_r"],
        lora_alpha=cfg["lora_alpha"],
        lora_dropout=cfg["lora_dropout"],
        bias="none",
        use_gradient_checkpointing=gc,
        random_state=seed,
        **peft_kw,
    )
    return model, tokenizer


def load_minicpm(cfg, train_rows, eval_rows, load_4bit, gc, seed, max_len):
    model, tokenizer = FastModel.from_pretrained(
        model_name=cfg["model"],
        max_seq_length=max_len,
        dtype=torch.bfloat16,
        load_in_4bit=load_4bit,
        load_in_16bit=not load_4bit,
        full_finetuning=False,
        trust_remote_code=True,
        fix_tokenizer=False,
        device_map={"": torch.cuda.current_device()},
        attn_implementation="sdpa",
        use_gradient_checkpointing=gc,
        return_logits=True,
    )
    targets = cfg.get("target_modules") or DEFAULT_TARGET_REGEX
    model = FastModel.get_peft_model(
        model,
        r=cfg["lora_r"],
        target_modules=targets,
        lora_alpha=cfg["lora_alpha"],
        lora_dropout=cfg["lora_dropout"],
        bias="none",
        use_gradient_checkpointing=gc,
        random_state=seed,
    )
    if cfg.get("fast_moe", True) and not load_4bit:
        from moe_fast import patch_moe  # frozen routed experts -> grouped GEMM (same math, ~10x faster)
        print(f"[moe] grouped-GEMM experts patched in {patch_moe(model)} blocks", flush=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    train_ds, dropped = build_dataset(train_rows, tokenizer, max_len)
    eval_ds, edropped = build_dataset(eval_rows, tokenizer, max_len)
    return model, tokenizer, train_ds, dropped, eval_ds, edropped


if __name__ == "__main__":
    main()
