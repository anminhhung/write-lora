"""Inspect MiniCPM5-15B-A2.5B module structure on the meta device (no weights / GPU needed).

    python train/inspect_modules.py [--model ckpt/MiniCPM5-15B-A2.5B] [--out outputs/reports/modules.txt]

Prints the *proj* Linear modules of layer 0 (dense) and layer 1 (MoE), tells whether routed experts are
separate nn.Linear or fused 3D tensors, and counts LoRA params for the default target regex.
"""
from __future__ import annotations

import argparse
import re
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import DEFAULT_TARGET_REGEX, ROOT  # noqa: E402

import torch  # noqa: E402
from torch import nn  # noqa: E402
from transformers import AutoConfig, AutoModelForCausalLM  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=str(ROOT / "ckpt/MiniCPM5-15B-A2.5B"))
    ap.add_argument("--out", default=str(ROOT / "outputs/reports/modules.txt"))
    ap.add_argument("--r", type=int, default=32)
    a = ap.parse_args()

    cfg = AutoConfig.from_pretrained(a.model, trust_remote_code=True)
    with torch.device("meta"):
        model = AutoModelForCausalLM.from_config(cfg, trust_remote_code=True, dtype=torch.bfloat16)

    lines = [f"model: {a.model}", f"class: {type(model).__name__}",
             f"layers={cfg.num_hidden_layers} first_k_dense_replace={cfg.first_k_dense_replace} "
             f"n_routed_experts={cfg.n_routed_experts} top_k={cfg.num_experts_per_tok} "
             f"n_shared_experts={cfg.n_shared_experts} hidden={cfg.hidden_size} "
             f"intermediate={cfg.intermediate_size} moe_intermediate={cfg.moe_intermediate_size}", ""]
    total = sum(p.numel() for p in model.parameters())
    lines.append(f"total params: {total:,}")

    def norm(name):  # collapse expert index for readability
        return re.sub(r"experts\.\d+\.", "experts.<i>.", name)

    for layer in (0, 1):
        lines.append(f"\n== layer {layer}: Linear modules containing 'proj' ==")
        seen = Counter()
        shapes = {}
        for n, m in model.named_modules():
            if f".layers.{layer}." in n and isinstance(m, nn.Linear) and "proj" in n.rsplit(".", 1)[-1]:
                k = norm(n)
                seen[k] += 1
                shapes[k] = (m.in_features, m.out_features)
        for k, c in seen.items():
            lines.append(f"  {k:70s} in={shapes[k][0]:5d} out={shapes[k][1]:5d}" + (f"  x{c}" if c > 1 else ""))
        other = [(n, type(m).__name__) for n, m in model.named_modules()
                 if f".layers.{layer}.mlp" in n and n.count(".") <= 5 and not isinstance(m, nn.Linear)
                 and not re.search(r"experts\.([1-9]\d*)$", n)]
        lines.append("  non-Linear mlp submodules: " + ", ".join(f"{n.split('.layers.')[1]}:{t}" for n, t in other))
        params3d = [(n, tuple(p.shape)) for n, p in model.named_parameters()
                    if f".layers.{layer}." in n and p.dim() == 3]
        lines.append(f"  3D parameter tensors: {params3d or 'none'}")

    experts_linear = any(isinstance(m, nn.Linear) for n, m in model.named_modules() if ".experts.0." in n)
    fused = any(p.dim() == 3 for n, p in model.named_parameters() if "experts" in n)
    lines.append(f"\nrouted experts: {'separate nn.Linear per expert (ModuleList)' if experts_linear else ''}"
                 f"{'fused 3D tensors' if fused else ''}")
    lines.append("router: mlp.gate is MiniCPM5MoETopkRouter (nn.Parameter weight, not nn.Linear) -> never a LoRA target")

    # LoRA param count for the default target regex
    rx = re.compile(DEFAULT_TARGET_REGEX)
    hits = [(n, m) for n, m in model.named_modules() if isinstance(m, nn.Linear) and rx.fullmatch(n)]
    lora = sum(a.r * (m.in_features + m.out_features) for _, m in hits)
    by_kind = Counter(norm(re.sub(r"layers\.\d+\.", "layers.<L>.", n)).split("model.")[-1] for n, _ in hits)
    lines.append(f"\nchosen target_modules regex: {DEFAULT_TARGET_REGEX}")
    lines.append(f"matched Linear modules: {len(hits)}")
    for k, c in sorted(by_kind.items()):
        lines.append(f"  {k}: {c}")
    lines.append(f"LoRA r={a.r} trainable params: {lora:,} ({100 * lora / total:.3f}% of total)")
    # for reference: what targeting all routed experts too would cost
    exp = [m for n, m in model.named_modules() if isinstance(m, nn.Linear) and ".experts." in n]
    lora_exp = sum(a.r * (m.in_features + m.out_features) for m in exp)
    lines.append(f"(reference) adding all routed experts: +{len(exp)} modules, +{lora_exp:,} params")

    text = "\n".join(lines) + "\n"
    print(text)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
