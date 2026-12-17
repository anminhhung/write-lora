"""CPU check: grouped-GEMM MoE (train/moe_fast.py) == the compat reference per-expert loop."""
import pytest

torch = pytest.importorskip("torch")
if not hasattr(torch, "_grouped_mm"):
    pytest.skip("torch._grouped_mm not available", allow_module_level=True)

import torch.nn.functional as F  # noqa: E402
from torch import nn  # noqa: E402

from moe_fast import patch_moe  # noqa: E402

H, I, E, K = 32, 16, 8, 3


class MLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.gate_proj = nn.Linear(H, I, bias=False)
        self.up_proj = nn.Linear(H, I, bias=False)
        self.down_proj = nn.Linear(I, H, bias=False)

    def forward(self, x):
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class MiniCPM5MoESparseMoeBlock(nn.Module):  # name must match for patch_moe
    def __init__(self):
        super().__init__()
        self.experts = nn.ModuleList([MLP() for _ in range(E)])

    def moe(self, hidden_states, topk_indices, topk_weights):
        # verbatim copy of the reference loop in compat modeling_minicpm.py
        final_hidden_states = torch.zeros_like(hidden_states, dtype=topk_weights.dtype)
        expert_mask = torch.nn.functional.one_hot(topk_indices, num_classes=len(self.experts))
        expert_mask = expert_mask.permute(2, 0, 1)
        for expert_idx in range(len(self.experts)):
            expert = self.experts[expert_idx]
            mask = expert_mask[expert_idx]
            token_indices, weight_indices = torch.where(mask)
            expert_weights = topk_weights[token_indices, weight_indices]
            expert_input = hidden_states[token_indices]
            expert_output = expert(expert_input)
            weighted_output = expert_output * expert_weights.unsqueeze(-1)
            final_hidden_states.index_add_(0, token_indices, weighted_output)
        return final_hidden_states.type(hidden_states.dtype)


def _inputs(dtype, T=11, seed=0):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(T, H, generator=g).to(dtype)
    x[5] = x[2]  # duplicate token rows
    # experts 6 and 7 never selected (zero-token groups); first rows hit the same experts
    idx = torch.stack([torch.randperm(6, generator=g)[:K] for _ in range(T)])
    idx[1] = idx[0]
    w = torch.rand(T, K, generator=g, dtype=torch.float32)
    return x, idx, w


def _pair(dtype):
    torch.manual_seed(0)
    ref = MiniCPM5MoESparseMoeBlock().to(dtype)
    for p in ref.parameters():
        p.requires_grad_(False)  # experts are frozen in our LoRA setup
    fast = MiniCPM5MoESparseMoeBlock().to(dtype)
    fast.load_state_dict(ref.state_dict())
    for p in fast.parameters():
        p.requires_grad_(False)
    assert patch_moe(fast) == 1
    return ref, fast


def _run(block, x, idx, w):
    x = x.clone().requires_grad_(True)
    w = w.clone().requires_grad_(True)
    out = block.moe(x, idx, w)
    gx, gw = torch.autograd.grad((out.float() * torch.linspace(-1, 1, out.numel()).view_as(out)).sum(), (x, w))
    return out.detach(), gx, gw


@pytest.mark.parametrize("dtype,atol", [(torch.float32, 1e-6), (torch.bfloat16, 3e-2)])
def test_forward_and_grads_match_reference(dtype, atol):
    ref, fast = _pair(dtype)
    x, idx, w = _inputs(dtype)
    try:
        o_f, gx_f, gw_f = _run(fast, x, idx, w)
    except RuntimeError as e:  # some CPU builds lack a bf16 grouped_mm kernel
        if dtype is torch.bfloat16:
            pytest.skip(f"bf16 grouped_mm unsupported on CPU: {e}")
        raise
    o_r, gx_r, gw_r = _run(ref, x, idx, w)
    assert o_f.dtype == o_r.dtype == dtype
    torch.testing.assert_close(o_f.float(), o_r.float(), atol=atol, rtol=atol)
    torch.testing.assert_close(gx_f.float(), gx_r.float(), atol=atol, rtol=atol)
    torch.testing.assert_close(gw_f.float(), gw_r.float(), atol=atol, rtol=atol)


def test_patch_shares_storage_and_keeps_names():
    ref, fast = _pair(torch.float32)
    assert set(fast.state_dict()) == set(ref.state_dict())
    assert fast.experts[3].up_proj.weight.data_ptr() == fast._w_up[3].data_ptr()
    assert not any(p.requires_grad for p in fast.parameters())


def test_rejects_non_linear_experts():
    blk = MiniCPM5MoESparseMoeBlock()
    blk.experts[0].gate_proj = nn.Identity()
    with pytest.raises(RuntimeError):
        patch_moe(blk)
