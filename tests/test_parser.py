"""Tests for the generation parser."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from posttrain.format import build_sft_trace, render_messages
from posttrain.parser import parse_generation
from posttrain.tiny import build_tiny_tokenizer
from posttrain.tools import TOOL_SCHEMAS

ROOT = Path(__file__).resolve().parents[1]
TRAIN_PATH = ROOT / "data" / "tickets" / "train.jsonl"

CALL = '<tool_call>{"name": "lookup_order", "arguments": {"order_id": "ORD-1002"}}</tool_call>'


@pytest.fixture(scope="module")
def tokenizer():
    return build_tiny_tokenizer()


@pytest.fixture(scope="module")
def train_rows():
    return [json.loads(line) for line in TRAIN_PATH.open(encoding="utf-8")]


def test_round_trip_builder_output(tokenizer, train_rows):
    tool_names = [
        "lookup_order",
        "check_refund_eligibility",
        "search_products",
        "escalate_to_human",
    ]
    for tool_name in tool_names:
        ticket = next(
            r for r in train_rows if r["gold"]["tool_calls"][0]["name"] == tool_name
        )
        trace = build_sft_trace(ticket, tokenizer)
        assistant_call = trace["messages"][2]
        # Render the assistant tool-call turn without the system/tools preamble.
        rendered = render_messages([assistant_call], tokenizer, tools=None)
        parsed = parse_generation(rendered)
        assert parsed["invalid_calls"] == 0, parsed
        assert parsed["tool_calls"] == ticket["gold"]["tool_calls"]
        assert parsed["reply"] == ""


def test_code_fence_json_fallback():
    text = '```json\n{"name": "search_products", "arguments": {"query": "usb charger"}}\n```'
    parsed = parse_generation(text)
    assert parsed["tool_calls"] == [
        {"name": "search_products", "arguments": {"query": "usb charger"}}
    ]
    assert parsed["invalid_calls"] == 0
    assert parsed["reply"] == ""


def test_bare_json_fallback_with_prose():
    parsed = parse_generation('Calling tool now: {"name":"lookup_order","arguments":{"order_id":"ORD-1001"}}')
    assert parsed["tool_calls"] == [
        {"name": "lookup_order", "arguments": {"order_id": "ORD-1001"}}
    ]
    assert parsed["reply"] == ""


def test_extra_prose_before_call_is_ignored():
    parsed = parse_generation("Sure, let me look that up for you.\n" + CALL)
    assert parsed["tool_calls"] == [
        {"name": "lookup_order", "arguments": {"order_id": "ORD-1002"}}
    ]
    assert parsed["reply"] == ""
    assert parsed["invalid_calls"] == 0


def test_reply_after_last_tool_block():
    text = CALL + "\nOrder ORD-1002 has shipped and arrives 2026-12-18."
    parsed = parse_generation(text)
    assert len(parsed["tool_calls"]) == 1
    assert parsed["reply"] == "Order ORD-1002 has shipped and arrives 2026-12-18."


def test_malformed_truncated_json_no_crash():
    texts = [
        '<tool_call>{"name": "lookup_order", "arguments": {"order_id": "ORD-1002"</tool_call>',
        '<tool_call>{"name": "lookup_order", "arguments": {"order_id":',
        '{"name": "lookup_order", "arguments": {"order_id":',
        '```json\n{"name": "lookup_order", "arguments": \n```',
    ]
    for text in texts:
        parsed = parse_generation(text)
        assert parsed["tool_calls"] == []
        assert parsed["invalid_calls"] > 0
        assert parsed["parse_error"]


def test_unknown_tool_rejected():
    text = '<tool_call>{"name": "delete_order", "arguments": {"order_id": "ORD-1002"}}</tool_call>'
    parsed = parse_generation(text)
    assert parsed["tool_calls"] == []
    assert parsed["invalid_calls"] == 1
    assert "unknown tool" in parsed["parse_error"]


def test_non_dict_arguments_rejected():
    text = '<tool_call>{"name": "lookup_order", "arguments": ["ORD-1002"]}</tool_call>'
    parsed = parse_generation(text)
    assert parsed["tool_calls"] == []
    assert parsed["invalid_calls"] == 1
    assert "dict" in parsed["parse_error"]


def test_empty_text_and_non_string():
    assert parse_generation("") == {
        "tool_calls": [],
        "reply": "",
        "invalid_calls": 0,
        "parse_error": None,
    }
    assert parse_generation("   \n")["tool_calls"] == []
    assert parse_generation(None)["parse_error"]


def test_multi_call_order_preserved():
    text = (
        '<tool_call>{"name": "lookup_order", "arguments": {"order_id": "ORD-1001"}}</tool_call>\n'
        "Checking the catalog too.\n"
        '<tool_call>{"name": "search_products", "arguments": {"query": "cable"}}</tool_call>\n'
        "Both checks are done."
    )
    parsed = parse_generation(text)
    assert [c["name"] for c in parsed["tool_calls"]] == [
        "lookup_order",
        "search_products",
    ]
    assert parsed["tool_calls"][0]["arguments"] == {"order_id": "ORD-1001"}
    assert parsed["tool_calls"][1]["arguments"] == {"query": "cable"}
    assert parsed["reply"] == "Both checks are done."


def test_special_tokens_are_stripped_and_fences_roundtrip():
    text = "<|im_end|>" + CALL + "<|im_end|>"
    parsed = parse_generation(text)
    assert len(parsed["tool_calls"]) == 1
    assert parsed["reply"] == ""
    # OpenAI-style function wrapper in a fence.
    wrapped = '```\n{"type": "function", "function": {"name": "lookup_order", "arguments": {"order_id": "ORD-1003"}}}\n```'
    parsed = parse_generation(wrapped)
    assert parsed["tool_calls"] == [
        {"name": "lookup_order", "arguments": {"order_id": "ORD-1003"}}
    ]


def test_malformed_output_never_raises_fuzz():
    samples = [
        "<tool_call>",
        "</tool_call>",
        '{"name": "lookup_order"}',
        '{"name": 123, "arguments": {}}',
        '{"tool_calls": [{"name": "lookup_order", "arguments": {}}]}',
        "```json\nnot json\n```",
        "plain answer with facts shipped 2026-12-18",
    ]
    for sample in samples:
        parsed = parse_generation(sample)
        assert isinstance(parsed["tool_calls"], list)
        assert isinstance(parsed["reply"], str)
        assert isinstance(parsed["invalid_calls"], int)


def test_known_tools_override():
    text = '<tool_call>{"name": "lookup_order", "arguments": {"order_id": "ORD-1002"}}</tool_call>'
    assert parse_generation(text, known_tools=["other"])["tool_calls"] == []
    assert parse_generation(text, known_tools=["lookup_order"])["invalid_calls"] == 0
