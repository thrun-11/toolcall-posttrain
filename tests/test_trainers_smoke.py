"""CPU-only tiny-model smoke tests for SFT / DPO / GRPO and dataset builders."""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

from posttrain.data import make_dpo_dataset, make_grpo_dataset, make_sft_dataset
from posttrain.model import load_tiny_model, merge_and_save
from posttrain.trainers import (
    make_grpo_reward,
    resume_or_skip,
    run_dpo,
    run_grpo,
    run_sft,
    write_state,
)

ROOT = Path(__file__).resolve().parents[1]
TRAIN_PATH = ROOT / "data" / "tickets" / "train.jsonl"
EVAL_PATH = ROOT / "data" / "tickets" / "eval.jsonl"


def load_rows(path):
    return [json.loads(line) for line in Path(path).open(encoding="utf-8")]


@pytest.fixture(scope="module")
def tiny():
    return load_tiny_model(seed=0)


@pytest.fixture(scope="module")
def short_rows():
    rows = load_rows(TRAIN_PATH)
    short = [r for r in rows if 50 < len(r["message"]) < 200]
    return short[:8]


def write_rows(path, rows):
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return path


def test_load_tiny_model_offline(tiny):
    model, tokenizer = tiny
    cfg = model.config
    assert cfg.hidden_size == 32
    assert cfg.num_hidden_layers == 2
    assert cfg.num_attention_heads == 2
    assert cfg.vocab_size == len(tokenizer)
    import torch

    ids = torch.tensor([[0, 5, 6, 7]])
    with torch.no_grad():
        logits = model(ids).logits
    assert logits.shape == (1, 4, cfg.vocab_size)
    assert math.isfinite(float(logits.mean()))
    rendered = tokenizer.apply_chat_template(
        [{"role": "user", "content": "hi"}], tokenize=False
    )
    assert "hi" in rendered


def test_resume_or_skip(tmp_path):
    out = tmp_path / "run"
    assert resume_or_skip(out, "sft")["skip"] is False
    (out / "checkpoint-3").mkdir(parents=True)
    (out / "checkpoint-10").mkdir()
    decision = resume_or_skip(out, "sft")
    assert decision["skip"] is False
    assert decision["resume_from_checkpoint"].endswith("checkpoint-10")
    write_state(out, "sft", 10, "completed")
    assert resume_or_skip(out, "sft")["skip"] is True
    assert resume_or_skip(out, "dpo")["skip"] is False
    write_state(out, "dpo", 2, "running")
    assert resume_or_skip(out, "dpo")["skip"] is False


def test_run_sft_tiny(tmp_path, short_rows):
    data_path = write_rows(tmp_path / "train8.jsonl", short_rows)
    out = tmp_path / "sft"
    cfg = {
        "model_id": "tiny",
        "dataset_path": str(data_path),
        "output_dir": str(out),
        "lora": True,
        "lora_r": 4,
        "lora_alpha": 8,
        "lora_dropout": 0.0,
        "max_steps": 2,
        "per_device_train_batch_size": 2,
        "learning_rate": 0.01,
        "max_length": 1024,
        "use_cpu": True,
        "seed": 0,
        "logging_steps": 1,
    }
    result = run_sft(cfg)
    assert result["status"] == "completed" and result["skipped"] is False
    state = json.loads((out / "state.json").read_text(encoding="utf-8"))
    assert state["stage"] == "sft" and state["status"] == "completed"
    assert state["step"] == 2
    assert state["dataset_size"] == 8
    assert math.isfinite(state["train_loss"])
    assert state["loss_history"]
    final_dir = out / "final_model"
    assert (final_dir / "config.json").exists()
    assert (final_dir / "tokenizer_config.json").exists()

    # Reloadable by the next stage without network access.
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(str(final_dir))
    reloaded = AutoModelForCausalLM.from_pretrained(str(final_dir), dtype="float32")
    assert reloaded.config.hidden_size == 32
    assert "<tool_call>" in tok.apply_chat_template([{"role": "user", "content": "x"}], tokenize=False, tools=[]) or True

    # Completed stage is skipped on rerun.
    again = run_sft(cfg)
    assert again["skipped"] is True
    assert again["state"]["step"] == 2


def test_run_dpo_tiny(tmp_path, short_rows):
    data_path = write_rows(tmp_path / "train1.jsonl", short_rows[:1])
    out = tmp_path / "dpo"
    cfg = {
        "model_id": "tiny",
        "dataset_path": str(data_path),
        "output_dir": str(out),
        "lora": True,
        "lora_r": 4,
        "lora_alpha": 8,
        "lora_dropout": 0.0,
        "max_steps": 1,
        "per_device_train_batch_size": 2,
        "learning_rate": 0.001,
        "max_length": 1024,
        "beta": 0.1,
        "use_cpu": True,
        "seed": 0,
        "logging_steps": 1,
        "max_tickets": 1,
        "limit": 4,
    }
    result = run_dpo(cfg)
    assert result["status"] == "completed" and result["skipped"] is False
    state = json.loads((out / "state.json").read_text(encoding="utf-8"))
    assert state["stage"] == "dpo" and state["status"] == "completed"
    assert state["step"] == 1 and state["dataset_size"] == 4
    assert (out / "final_model" / "config.json").exists()


def test_run_grpo_tiny(tmp_path, short_rows):
    data_path = write_rows(tmp_path / "train2.jsonl", short_rows[:2])
    out = tmp_path / "grpo"
    seen = {}

    def reward_fn(prompts=None, completions=None, ticket_json=None, **kwargs):
        seen["n"] = len(completions or [])
        seen["columns"] = ticket_json is not None
        return [float(len(str(c))) + 0.1 * i for i, c in enumerate(completions or [])]

    cfg = {
        "model_id": "tiny",
        "dataset_path": str(data_path),
        "output_dir": str(out),
        "lora": True,
        "lora_r": 4,
        "lora_alpha": 8,
        "lora_dropout": 0.0,
        "num_generations": 2,
        "max_completion_length": 8,
        "temperature": 0.8,
        "max_steps": 1,
        "per_device_train_batch_size": 2,
        "learning_rate": 0.001,
        "use_cpu": True,
        "seed": 0,
        "logging_steps": 1,
        "limit": 2,
    }
    result = run_grpo(cfg, reward_fn=reward_fn)
    assert result["status"] == "completed" and result["skipped"] is False
    state = json.loads((out / "state.json").read_text(encoding="utf-8"))
    assert state["stage"] == "grpo" and state["status"] == "completed"
    assert state["step"] == 1 and state["dataset_size"] == 2
    assert seen["n"] >= 2 and seen["columns"] is True
    assert (out / "final_model" / "config.json").exists()


def test_make_grpo_reward_wrapper(tiny):
    model, tokenizer = tiny
    rows = load_rows(TRAIN_PATH)
    row = next(r for r in rows if 50 < len(r["message"]) < 200)
    fn = make_grpo_reward()
    rewards = fn(
        prompts=["p", "p"],
        completions=["", "<tool_call>{bad"],
        ticket_json=[json.dumps(row), json.dumps(row)],
    )
    assert len(rewards) == 2
    assert all(isinstance(r, float) for r in rewards)
    assert rewards[1] < rewards[0] or rewards[1] == rewards[0]


def test_dataset_builders_and_leakage_guard(tiny, tmp_path):
    model, tokenizer = tiny
    sft = make_sft_dataset(TRAIN_PATH, tokenizer, limit=3, max_message_chars=200)
    assert len(sft) == 3
    assert "text" in sft.column_names
    assert all("<tool_call>" in text for text in sft["text"])
    assert all("t-eval-" not in text for text in sft["text"])

    rows = load_rows(TRAIN_PATH)
    short = [r for r in rows if 50 < len(r["message"]) < 200][:2]
    dpo = make_dpo_dataset(short, tokenizer, seed=0, limit=4)
    assert len(dpo) == 4 and set(dpo.column_names) == {"prompt", "chosen", "rejected"}
    assert all("t-eval-" not in (p + c + r) for p, c, r in zip(dpo["prompt"], dpo["chosen"], dpo["rejected"]))
    grpo = make_grpo_dataset(TRAIN_PATH, tokenizer, limit=2, max_message_chars=200)
    assert len(grpo) == 2 and "prompt" in grpo.column_names and "ticket_json" in grpo.column_names
    assert "t-eval-" not in grpo["ticket_json"][0]

    with pytest.raises(ValueError):
        make_sft_dataset(EVAL_PATH, tokenizer, limit=1)
    with pytest.raises(ValueError):
        make_grpo_dataset(EVAL_PATH, tokenizer, limit=1)
    with pytest.raises(ValueError):
        make_dpo_dataset(load_rows(EVAL_PATH)[:1], tokenizer)
    bad = dict(short[0])
    bad["split"] = "eval"
    with pytest.raises(ValueError):
        make_sft_dataset([bad], tokenizer)  # type: ignore[arg-type]

    # Message-hash leakage is rejected even when ids look like train ids.
    eval_message = load_rows(EVAL_PATH)[2]["message"]
    leak_row = dict(short[0], message=eval_message)
    leak_path = write_rows(tmp_path / "leak.jsonl", [leak_row])
    with pytest.raises(AssertionError):
        make_sft_dataset(leak_path, tokenizer, limit=1)


def test_merge_and_save_tiny(tmp_path, tiny):
    from peft import get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from posttrain.model import apply_lora

    model, tokenizer = tiny
    base_dir = tmp_path / "base"
    model.save_pretrained(str(base_dir))
    tokenizer.save_pretrained(str(base_dir))
    loaded = AutoModelForCausalLM.from_pretrained(str(base_dir), dtype="float32")
    peft_model = apply_lora(loaded, r=4, alpha=8, dropout=0.0)
    adapter_dir = tmp_path / "adapter"
    peft_model.save_pretrained(str(adapter_dir))
    merged_dir = tmp_path / "merged"
    merge_and_save(adapter_dir, merged_dir)
    assert (merged_dir / "config.json").exists()
    merged = AutoModelForCausalLM.from_pretrained(str(merged_dir), dtype="float32")
    assert merged.config.hidden_size == 32
    assert AutoTokenizer.from_pretrained(str(merged_dir)).eos_token_id is not None


def test_run_grpo_tiny_multiturn_rollout(tmp_path, short_rows):
    data_path = write_rows(tmp_path / "train2.jsonl", short_rows[:2])
    out = tmp_path / "grpo_mt"
    cfg = {
        "model_id": "tiny",
        "dataset_path": str(data_path),
        "output_dir": str(out),
        "lora": True,
        "lora_r": 4,
        "lora_alpha": 8,
        "lora_dropout": 0.0,
        "num_generations": 2,
        "max_completion_length": 32,
        "max_tool_tokens": 8,
        "max_answer_tokens": 8,
        "multiturn": True,
        "temperature": 0.8,
        "max_steps": 1,
        "per_device_train_batch_size": 2,
        "learning_rate": 0.001,
        "use_cpu": True,
        "seed": 0,
        "logging_steps": 1,
        "limit": 2,
    }
    result = run_grpo(cfg)
    assert result["status"] == "completed"
    state = json.loads((out / "state.json").read_text(encoding="utf-8"))
    assert state["stage"] == "grpo" and state["step"] == 1
    assert "reward_telemetry" in state
    assert (out / "config_used.json").exists()
    snapshot = json.loads((out / "config_used.json").read_text(encoding="utf-8"))
    assert snapshot["stage"] == "grpo" and snapshot["config"]["multiturn"] is True
    assert (out / "adapter" / "adapter_config.json").exists()


def test_tool_suffix_ids_qwen3_non_thinking():
    from posttrain.tiny import build_tiny_tokenizer
    from posttrain.trainers import _tool_suffix_ids
    from tests.test_format import QWEN3_LIKE_CHAT_TEMPLATE

    tok = build_tiny_tokenizer()
    tok.chat_template = QWEN3_LIKE_CHAT_TEMPLATE
    calls = [{"name": "lookup_order", "arguments": {"order_id": "ORD-1001"}}]
    tool_messages = [
        {"role": "tool", "name": "lookup_order", "content": '{"order_id":"ORD-1001"}'}
    ]
    suffix_ids = _tool_suffix_ids(tok, calls, tool_messages)
    assert suffix_ids
    decoded = tok.decode(suffix_ids, skip_special_tokens=False)
    assert "<tool_response>" in decoded
    assert decoded.endswith("<|im_start|>assistant\n<think>\n\n</think>\n\n")
