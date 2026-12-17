"""Grouped-GEMM replacement for MiniCPM5MoESparseMoeBlock.moe (compat remote code).

The reference implementation loops over all 160 routed experts per layer in Python (torch.where per
expert => thousands of tiny kernels + host syncs per forward), which makes generation ~2 s/token on a
shared GPU. This patch stacks each layer's expert weights into 3D tensors (per-expert nn.Linear weights
become views into the stack, so no extra memory and state_dict names are unchanged) and runs the
routed experts with torch._grouped_mm. Same math as the reference: bf16 expert outputs, fp32 routing
weights, fp32 accumulation, cast back to the hidden dtype.

Only valid when routed experts are plain bf16 nn.Linear (not 4-bit, no LoRA on experts). Experts stay
frozen: the stacked weights are created with requires_grad=False; gradients flow to the inputs.
"""
from __future__ import annotations

import types

import torch
import torch.nn.functional as F


def _fast_moe(self, hidden_states: torch.Tensor, topk_indices: torch.Tensor, topk_weights: torch.Tensor):
    T, K = topk_indices.shape
    E = self._n_experts
    flat = topk_indices.reshape(-1)
    order = torch.argsort(flat, stable=True)
    tok = order // K
    counts = torch.bincount(flat, minlength=E)
    offs = torch.cumsum(counts, 0, dtype=torch.int32)
    xs = hidden_states[tok]
    g = torch._grouped_mm(xs, self._w_gate.transpose(1, 2), offs=offs)
    u = torch._grouped_mm(xs, self._w_up.transpose(1, 2), offs=offs)
    y = torch._grouped_mm(F.silu(g) * u, self._w_down.transpose(1, 2), offs=offs)
    w = topk_weights.reshape(-1)[order]
    out = torch.zeros(T, hidden_states.shape[-1], device=hidden_states.device, dtype=topk_weights.dtype)
    out = out.index_add(0, tok, y * w.unsqueeze(-1))
    return out.type(hidden_states.dtype)


def patch_moe(model) -> int:
    """Patch every MiniCPM5MoESparseMoeBlock in `model` in place. Returns the number of blocks patched."""
    n = 0
    for mod in model.modules():
        if type(mod).__name__ != "MiniCPM5MoESparseMoeBlock":
            continue
        experts = mod.experts
        if not all(type(e.gate_proj) is torch.nn.Linear for e in experts):
            raise RuntimeError("moe_fast: experts are not plain nn.Linear (4-bit or LoRA-wrapped?)")
        for name in ("gate_proj", "up_proj", "down_proj"):
            stack = torch.stack([getattr(e, name).weight.data for e in experts]).contiguous()
            for i, e in enumerate(experts):
                lin = getattr(e, name)
                lin.weight.data = stack[i]  # view: frees the original per-expert storage
                lin.weight.requires_grad_(False)
            setattr(mod, f"_w_{name.split('_')[0]}", stack)
        mod._n_experts = len(experts)
        mod.moe = types.MethodType(_fast_moe, mod)
        n += 1
    torch.cuda.empty_cache()
    return n
