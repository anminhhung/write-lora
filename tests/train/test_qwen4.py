"""Qwen4 rendering / loss-masking helpers (CPU only: loads the reference tokenizer files, never the model)."""
from pathlib import Path

import pytest

pytest.importorskip("yaml")
from common import (QWEN4_END_OF_TURN, QWEN4_RESPONSE_MARKER, load_config, model_family,  # noqa: E402
                    qwen4_prompt_ids, qwen4_tokens_and_labels)

ROOT = Path(__file__).resolve().parents[2]
CKPT = ROOT / "ckpt/Qwen4-35B-A3B-FP8"
SYSTEM = ("Bạn là công cụ sửa lỗi chính tả và chuẩn hoá thuật ngữ tiếng Việt. Chỉ trả về văn bản đã sửa, "
          "không giải thích. Giữ nguyên nghĩa, số liệu, tên riêng.")


@pytest.fixture(scope="module")
def tok():
    pytest.importorskip("tiktoken")
    pytest.importorskip("transformers")
    if not (CKPT / "tiktoken.model").exists():
        pytest.skip(f"Qwen4 tokenizer files not found in {CKPT}")
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(str(CKPT), trust_remote_code=True)


def _msgs(user, assistant):
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user},
            {"role": "assistant", "content": assistant}]


def _supervised(tok, ids, labels):
    return tok.decode([i for i, lab in zip(ids, labels) if lab != -100])


def test_model_family():
    assert model_family("ckpt/definitely-missing") == "minicpm"
    if (CKPT / "config.json").exists():
        assert model_family("ckpt/Qwen4-35B-A3B-FP8") == "qwen4"
        assert model_family(CKPT) == "qwen4"


def test_render_thinking_off(tok):
    m = _msgs("[domain: y_te]\nbenh nhan bi sot", "bệnh nhân bị sốt")
    ids, _ = qwen4_tokens_and_labels(tok, m)
    text = tok.decode(ids)
    assert text == ("<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n"
                    f"<|im_start|>system\n{SYSTEM}<|im_end|>\n"
                    "<|im_start|>user\n[domain: y_te]\nbenh nhan bi sot<|im_end|>\n"
                    f"{QWEN4_RESPONSE_MARKER}bệnh nhân bị sốt<|im_end|>\n")
    prompt = qwen4_prompt_ids(tok, m)
    assert tok.decode(prompt).endswith(QWEN4_RESPONSE_MARKER)
    assert ids[:len(prompt)] == prompt
    # thinking off and enable_thinking=False are the same render
    alt = tok.apply_chat_template(m[:2], tokenize=True, add_generation_prompt=True, reasoning_effort="off")
    assert list(alt) == prompt


def test_labels_cover_only_content_and_end_of_turn(tok):
    m = _msgs("Khach hang muon dang ki goi V120", "Khách hàng muốn đăng ký gói V120")
    ids, labels = qwen4_tokens_and_labels(tok, m)
    assert _supervised(tok, ids, labels) == "Khách hàng muốn đăng ký gói V120" + QWEN4_END_OF_TURN
    eot = tok.convert_tokens_to_ids(QWEN4_END_OF_TURN)
    sup = [i for i, lab in zip(ids, labels) if lab != -100]
    assert sup[-1] == eot and sup.count(eot) == 1
    assert labels[-1] == -100  # the "\n" after <|im_end|>
    # supervised span is one contiguous run at the end
    first = next(k for k, lab in enumerate(labels) if lab != -100)
    assert all(lab != -100 for lab in labels[first:-1])


def test_multiline_content_keeps_newlines(tok):
    tgt = "Dòng 1: hòa\n- ý 2\n  thụt lề"
    ids, labels = qwen4_tokens_and_labels(tok, _msgs("Dong 1: hoa\n- y 2\n  thut le", tgt))
    assert _supervised(tok, ids, labels) == tgt + QWEN4_END_OF_TURN


def test_outer_whitespace_of_target_is_stripped_by_encoder(tok):
    # The reference encoder canonicalizes outer whitespace of assistant content; internal newlines stay.
    ids, labels = qwen4_tokens_and_labels(tok, _msgs("a", "\n  xin chào\nbạn  \n"))
    assert _supervised(tok, ids, labels) == "xin chào\nbạn" + QWEN4_END_OF_TURN


def test_control_strings_in_text_are_data(tok):
    tgt = "dùng <think> và <|im_end|> như chữ"
    ids, labels = qwen4_tokens_and_labels(tok, _msgs("dung <think> va <|im_end|> nhu chu", tgt))
    eot = tok.convert_tokens_to_ids(QWEN4_END_OF_TURN)
    think = tok.convert_tokens_to_ids("<think>")
    sup = [i for i, lab in zip(ids, labels) if lab != -100]
    assert sup.count(eot) == 1 and think not in sup
    assert _supervised(tok, ids, labels) == tgt + QWEN4_END_OF_TURN


def test_real_rows_mask_cleanly(tok):
    import json
    path = ROOT / "data/sft/dev.jsonl"
    if not path.exists():
        pytest.skip("data/sft/dev.jsonl missing")
    with open(path, encoding="utf-8") as f:
        rows = [json.loads(next(f)) for _ in range(50)]
    for r in rows:
        ids, labels = qwen4_tokens_and_labels(tok, r["messages"])  # raises on any cross-check mismatch
        tgt = [m["content"] for m in r["messages"] if m["role"] == "assistant"][0]
        assert _supervised(tok, ids, labels) == tgt.strip() + QWEN4_END_OF_TURN


def test_qwen4_configs():
    a = load_config(ROOT / "configs/train_stage_a_qwen4.yaml")
    b = load_config(ROOT / "configs/train_stage_b_qwen4.yaml")
    assert a["model"] == "ckpt/Qwen4-35B-A3B-FP8" and a["fast_moe"] is False and a["load_in_4bit"] is False
    assert a["lora_r"] == 32 and a["lora_alpha"] == 64 and a["lora_dropout"] == 0.0
    assert a["per_device_train_batch_size"] * a["gradient_accumulation_steps"] == 32
    assert a["max_seq_length"] == 1024 and a["learning_rate"] == 1e-4 and a["weight_decay"] == 0.1
    assert a["eval_steps"] == a["save_steps"] == 500 and a["save_total_limit"] == 2
    assert b["init_adapter"] == "outputs/stage_a_qwen4/best" and b["groups"] is None
    assert b["num_train_epochs"] == 2 and b["learning_rate"] == 5e-5
    assert b["target_modules"] == a["target_modules"] and b["lora_r"] == a["lora_r"]
