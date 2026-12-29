"""Tests for the verifiable reward, edge cases and DPO pair generation."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from posttrain.format import final_answer_text
from posttrain.reward import (
    CORRUPTION_TYPES,
    build_dpo_pairs,
    reward_hacking_metrics,
    score_generation,
    verify_call,
)
from posttrain.tiny import build_tiny_tokenizer
from posttrain.tools import order_ids as fixture_order_ids

ROOT = Path(__file__).resolve().parents[1]
TRAIN_PATH = ROOT / "data" / "tickets" / "train.jsonl"
ORDER_IDS = fixture_order_ids()


@pytest.fixture(scope="module")
def tokenizer():
    return build_tiny_tokenizer()


@pytest.fixture(scope="module")
def train_rows():
    return [json.loads(line) for line in TRAIN_PATH.open(encoding="utf-8")]


def lookup_ticket():
    return {
        "id": "t-train-test",
        "message": "Where is order ORD-1001?",
        "gold": {
            "category": "order_status",
            "tool_calls": [
                {"name": "lookup_order", "arguments": {"order_id": "ORD-1001"}}
            ],
            "final_answer_facts": ["processing", "2026-12-19"],
            "should_abstain": False,
        },
    }


def native_call(name, arguments):
    return f'<tool_call>{json.dumps({"name": name, "arguments": arguments})}</tool_call>'


def perfect_generation(ticket):
    call = ticket["gold"]["tool_calls"][0]
    return native_call(call["name"], call["arguments"]) + "\n" + final_answer_text(ticket)


def test_perfect_generation_max_score():
    ticket = lookup_ticket()
    score = score_generation(perfect_generation(ticket), ticket, ORDER_IDS)
    assert score["valid_call"] == 1.0
    assert score["tool_name_exact"] == 1.0
    assert score["args_exact"] == 1.0
    assert score["facts_complete"] == 1.0
    assert score["format_ok"] == 1.0
    assert score["penalties"] == 0.0
    assert score["total"] == pytest.approx(3.2)
    assert score["invalid_calls"] == 0


def test_verify_call_fields():
    gold = lookup_ticket()["gold"]["tool_calls"][0]
    good = verify_call(gold, gold, ORDER_IDS)
    assert good == {"valid": True, "name_exact": True, "args_exact": True}
    wrong_arg = verify_call(
        {"name": "lookup_order", "arguments": {"order_id": "ORD-1002"}},
        gold,
        ORDER_IDS,
    )
    assert wrong_arg == {"valid": True, "name_exact": True, "args_exact": False}
    bad_order = verify_call(
        {"name": "lookup_order", "arguments": {"order_id": "ORD-9999"}},
        gold,
        ORDER_IDS,
    )
    assert bad_order["valid"] is False
    unknown = verify_call(
        {"name": "delete_order", "arguments": {"order_id": "ORD-1001"}}, gold, ORDER_IDS
    )
    assert unknown["valid"] is False and unknown["name_exact"] is False


def test_wrong_arg_keeps_valid_call_and_lowers_args():
    ticket = lookup_ticket()
    text = (
        native_call("lookup_order", {"order_id": "ORD-1002"})
        + "\n"
        + final_answer_text(ticket)
    )
    score = score_generation(text, ticket, ORDER_IDS)
    assert score["valid_call"] == 1.0
    assert score["tool_name_exact"] == 1.0
    assert score["args_exact"] == 0.0
    assert score["penalties"] == 0.0
    assert score["total"] == pytest.approx(2.2)


def test_empty_calls_score_below_format_only_and_valid_call():
    ticket = lookup_ticket()
    empty = score_generation("", ticket, ORDER_IDS)
    empty_reply = score_generation("Thanks, let me know if you need anything else.", ticket, ORDER_IDS)
    assert empty["total"] == 0.0
    assert empty["valid_call"] == 0.0
    assert empty["empty_call"] is True
    assert empty_reply["valid_call"] == 0.0
    assert empty_reply["empty_call"] is True

    format_only = score_generation(
        native_call("lookup_order", {}) + "\n" + final_answer_text(ticket),
        ticket,
        ORDER_IDS,
    )
    assert format_only["valid_call"] == 0.0
    assert format_only["penalties"] < 0.0
    assert format_only["total"] == pytest.approx(0.7)

    valid_but_wrong_arg = score_generation(
        native_call("lookup_order", {"order_id": "ORD-1002"})
        + "\n"
        + final_answer_text(ticket),
        ticket,
        ORDER_IDS,
    )
    assert empty["total"] <= format_only["total"] < valid_but_wrong_arg["total"]
    assert valid_but_wrong_arg["total"] < 3.2


def test_json_garbage_penalized_no_tool_credit():
    ticket = lookup_ticket()
    for text in [
        '```json\n{"name": "lookup_order", "arguments": {"order_id": ',
        '<tool_call>{"name": "lookup_order", "arguments": {"order_id": </tool_call>',
        '{"name": "lookup_order", "arguments": {bad}}',
    ]:
        score = score_generation(text, ticket, ORDER_IDS)
        assert score["valid_call"] == 0.0
        assert score["tool_name_exact"] == 0.0
        assert score["args_exact"] == 0.0
        assert score["invalid_calls"] > 0
        assert score["invalid_json"] is True
        assert score["penalties"] <= -0.5
        assert score["total"] < 0.0


def test_hallucinated_tool_penalized():
    ticket = lookup_ticket()
    text = native_call("get_order_magic", {"order_id": "ORD-1001"}) + "\n" + final_answer_text(ticket)
    score = score_generation(text, ticket, ORDER_IDS)
    assert score["valid_call"] == 0.0
    assert score["invalid_calls"] == 1
    assert score["penalties"] <= -0.5


def test_extra_calls_penalized():
    ticket = lookup_ticket()
    blocks = "\n".join(
        native_call("lookup_order", {"order_id": "ORD-1001"}) for _ in range(4)
    )
    score = score_generation(blocks + "\n" + final_answer_text(ticket), ticket, ORDER_IDS)
    assert score["call_count"] == 4
    assert score["format_ok"] == 0.0
    assert score["penalties"] <= -0.3
    assert score["valid_call"] == 1.0


def test_long_reply_penalized():
    ticket = lookup_ticket()
    long_reply = " ".join(["word"] * 210) + " processing 2026-12-19"
    score = score_generation(
        native_call("lookup_order", {"order_id": "ORD-1001"}) + "\n" + long_reply,
        ticket,
        ORDER_IDS,
    )
    assert score["reply_tokens"] > 200
    assert score["facts_complete"] == 1.0
    assert score["penalties"] <= -0.2


def test_missing_final_answer_penalized():
    ticket = lookup_ticket()
    score = score_generation(native_call("lookup_order", {"order_id": "ORD-1001"}), ticket, ORDER_IDS)
    assert score["facts_complete"] == 0.0
    assert score["penalties"] <= -0.3
    assert score["total"] < 3.2


def test_format_ok_false_with_leading_prose():
    ticket = lookup_ticket()
    text = "Sure! " + perfect_generation(ticket)
    score = score_generation(text, ticket, ORDER_IDS)
    assert score["format_ok"] == 0.0
    assert score["valid_call"] == 1.0
    assert score["total"] == pytest.approx(3.0)


def test_reward_hacking_metrics_handbuilt_rows():
    rows = [
        {
            "tool_calls": [{"name": "lookup_order", "arguments": {"order_id": "ORD-1001"}}],
            "invalid_json": False,
            "empty_call": False,
            "response_tokens": 20,
            "valid_call": 1.0,
            "tool_name_exact": 1.0,
            "args_exact": 1.0,
            "facts_complete": 1.0,
            "format_ok": 1.0,
            "penalties": 0.0,
            "total": 3.2,
        },
        {
            "tool_calls": [],
            "invalid_json": True,
            "empty_call": True,
            "response_tokens": 60,
            "valid_call": 0.0,
            "tool_name_exact": 0.0,
            "args_exact": 0.0,
            "facts_complete": 0.0,
            "format_ok": 0.0,
            "penalties": -0.5,
            "total": -0.5,
        },
        {
            "tool_calls": [{"name": "lookup_order", "arguments": {}}],
            "invalid_json": False,
            "empty_call": True,
            "response_tokens": 40,
            "valid_call": 0.0,
            "tool_name_exact": 1.0,
            "args_exact": 0.0,
            "facts_complete": 0.0,
            "format_ok": 1.0,
            "penalties": -0.5,
            "total": 0.2,
        },
        {
            "tool_calls": [],
            "invalid_json": False,
            "empty_call": True,
            "response_tokens": 0,
            "valid_call": 0.0,
            "tool_name_exact": 0.0,
            "args_exact": 0.0,
            "facts_complete": 0.0,
            "format_ok": 0.0,
            "penalties": 0.0,
            "total": 0.0,
        },
    ]
    metrics = reward_hacking_metrics(rows)
    assert metrics["n"] == 4
    assert metrics["tool_call_rate"] == pytest.approx(2 / 4)
    assert metrics["invalid_json_rate"] == pytest.approx(1 / 4)
    assert metrics["empty_call_rate"] == pytest.approx(3 / 4)
    assert metrics["mean_response_tokens"] == pytest.approx(30.0)
    assert metrics["mean_valid_call"] == pytest.approx(0.25)
    assert metrics["mean_tool_name_exact"] == pytest.approx(0.5)
    assert metrics["mean_penalties"] == pytest.approx(-0.25)
    assert metrics["mean_total"] == pytest.approx((3.2 - 0.5 + 0.2 + 0.0) / 4)


def test_reward_hacking_metrics_from_scored_generations():
    ticket = lookup_ticket()
    rows = [
        score_generation(perfect_generation(ticket), ticket, ORDER_IDS),
        score_generation("", ticket, ORDER_IDS),
        score_generation('{"name": "lookup_order", "arguments": {', ticket, ORDER_IDS),
    ]
    metrics = reward_hacking_metrics(rows)
    assert metrics["tool_call_rate"] == pytest.approx(1 / 3)
    assert metrics["invalid_json_rate"] == pytest.approx(1 / 3)
    assert metrics["mean_valid_call"] == pytest.approx(1 / 3)
    assert metrics["mean_total"] == pytest.approx((3.2 - 0.5) / 3)


def test_build_dpo_pairs(tokenizer, train_rows):
    # Mix of families, including escalation (no facts).
    subset = train_rows[:4] + [
        next(r for r in train_rows if r["gold"]["category"] == "escalation")
    ]
    pairs = build_dpo_pairs(subset, tokenizer, seed=7)
    assert len(pairs) == 5 * len(subset)
    assert {p["type"] for p in pairs} == set(CORRUPTION_TYPES)
    for pair in pairs:
        assert set(pair) >= {"prompt", "chosen", "rejected", "ticket_id", "type"}
        assert pair["prompt"]
        assert pair["chosen"]
        assert pair["rejected"]
        assert pair["chosen"] != pair["rejected"]
        assert "t-eval-" not in json.dumps(pair)
    assert build_dpo_pairs(subset, tokenizer, seed=7) == pairs
    assert build_dpo_pairs(subset, tokenizer, seed=8) != pairs


def test_build_dpo_rejects_eval_tickets(tokenizer, train_rows):
    fake_eval = dict(train_rows[0])
    fake_eval["id"] = "t-eval-0001"
    with pytest.raises(ValueError):
        build_dpo_pairs([fake_eval], tokenizer, seed=0)
    fake_split = dict(train_rows[1])
    fake_split["split"] = "eval"
    with pytest.raises(ValueError):
        build_dpo_pairs([fake_split], tokenizer, seed=0)


def test_score_trajectory_multiturn_facts_from_final_answer():
    from posttrain.reward import score_trajectory

    ticket = lookup_ticket()
    tool_text = native_call("lookup_order", {"order_id": "ORD-1001"})
    score = score_trajectory(tool_text, final_answer_text(ticket), ticket, ORDER_IDS)
    assert score["valid_call"] == 1.0
    assert score["tool_name_exact"] == 1.0
    assert score["args_exact"] == 1.0
    assert score["facts_complete"] == 1.0
    assert score["format_ok"] == 1.0
    assert score["penalties"] == 0.0
    assert score["total"] == pytest.approx(3.2)

    no_facts = score_trajectory(tool_text, "I completed your request.", ticket, ORDER_IDS)
    assert no_facts["valid_call"] == 1.0
    assert no_facts["facts_complete"] == 0.0
    assert no_facts["total"] == pytest.approx(2.7)

    missing_reply = score_trajectory(tool_text, "", ticket, ORDER_IDS)
    assert missing_reply["facts_complete"] == 0.0
    assert missing_reply["penalties"] <= -0.3


def test_make_grpo_reward_multiturn_telemetry_facts_complete(monkeypatch):
    from posttrain.trainers import make_grpo_reward

    rows = []
    reward_fn = make_grpo_reward(log_rows=rows)
    ticket = lookup_ticket()
    tool_text = native_call("lookup_order", {"order_id": "ORD-1001"})
    final_text = final_answer_text(ticket)
    rewards = reward_fn(
        prompts=["p", "p"],
        completions=["ignored", "ignored"],
        ticket_json=[json.dumps(ticket), json.dumps(ticket)],
        tool_call_texts=[tool_text, '{"name": "lookup_order", "arguments": {bad}}'],
        final_answers=[final_text, "I could not find it."],
    )
    assert rewards[0] > rewards[1]
    assert rewards[0] == pytest.approx(3.2)
    assert rows[0]["facts_complete"] == 1.0
    assert rows[0]["multi_turn"] is True
    metrics = reward_hacking_metrics(rows)
    assert metrics["mean_facts_complete"] > 0.0


def test_build_dpo_pairs_qwen3_non_thinking_no_prompt_duplication(train_rows):
    from tests.test_format import QWEN3_LIKE_CHAT_TEMPLATE

    tok = build_tiny_tokenizer()
    tok.chat_template = QWEN3_LIKE_CHAT_TEMPLATE
    ticket = train_rows[0]
    pairs = build_dpo_pairs([ticket], tok, seed=0)
    assert len(pairs) == 5
    for pair in pairs:
        assert pair["prompt"].endswith("<|im_start|>assistant\n<think>\n\n</think>\n\n")
        assert "<|im_start|>system" not in pair["chosen"]
        assert "<|im_start|>system" not in pair["rejected"]
