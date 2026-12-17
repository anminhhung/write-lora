import pytest

pytest.importorskip("yaml")
from common import load_config, strip_think  # noqa: E402


def test_strip_think_keeps_newlines_and_whitespace():
    assert strip_think("dòng 1\n- ý 2\n  thụt lề ") == ("dòng 1\n- ý 2\n  thụt lề ", False)
    assert strip_think("<think>\nnghĩ\n</think>\n\nA\nB\n") == ("A\nB\n", True)
    assert strip_think("<think></think>\n\n\n  A") == ("\n  A", True)
    assert strip_think("A </think>B") == ("A B", True)


def test_stage_b_inherits_stage_a():
    from pathlib import Path
    root = Path(__file__).resolve().parents[2]
    a = load_config(root / "configs/train_stage_a.yaml")
    b = load_config(root / "configs/train_stage_b.yaml")
    assert b["lora_r"] == a["lora_r"] == 32 and b["target_modules"] == a["target_modules"]
    assert b["init_adapter"] == "outputs/stage_a/best" and b["groups"] is None
    assert b["num_train_epochs"] == 2 and b["learning_rate"] == 5e-5


def test_load_adapter_strict(tmp_path):
    torch = pytest.importorskip("torch")
    peft = pytest.importorskip("peft")
    pytest.importorskip("safetensors")
    from torch import nn

    from common import disable_peft_torchao, load_adapter_strict

    disable_peft_torchao()

    class Tiny(nn.Module):
        def __init__(self):
            super().__init__()
            self.q_proj = nn.Linear(8, 8)
            self.v_proj = nn.Linear(8, 8)
            self.o_proj = nn.Linear(8, 8)

        def forward(self, x):
            return self.o_proj(self.q_proj(x) + self.v_proj(x))

    def build(r=4, targets=("q_proj", "v_proj"), seed=0):
        torch.manual_seed(seed)
        cfg = peft.LoraConfig(r=r, lora_alpha=8, target_modules=list(targets), init_lora_weights=False)
        return peft.get_peft_model(Tiny(), cfg)

    src = build(seed=1)
    src.save_pretrained(tmp_path / "ad")
    dst = build(seed=2)
    before = dst.base_model.model.q_proj.lora_A["default"].weight.clone()
    assert load_adapter_strict(dst, tmp_path / "ad") == 4
    after = dst.base_model.model.q_proj.lora_A["default"].weight
    assert not torch.equal(before, after)
    assert torch.equal(after, src.base_model.model.q_proj.lora_A["default"].weight)

    with pytest.raises(RuntimeError, match="shape mismatch"):
        load_adapter_strict(build(r=8), tmp_path / "ad")
    with pytest.raises(RuntimeError, match="no saved tensor"):
        load_adapter_strict(build(targets=("q_proj", "v_proj", "o_proj")), tmp_path / "ad")
    big = build(targets=("q_proj", "v_proj", "o_proj"), seed=3)
    big.save_pretrained(tmp_path / "big")
    with pytest.raises(RuntimeError, match="unexpected keys"):
        load_adapter_strict(build(), tmp_path / "big")
    with pytest.raises(FileNotFoundError):
        load_adapter_strict(build(), tmp_path / "nope")
