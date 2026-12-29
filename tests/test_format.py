"""Tests for the tool-call chat format builder and simulator dispatch."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from posttrain.format import (
    assert_disjoint,
    build_prompt,
    build_sft_trace,
    render_messages,
)
from posttrain.tiny import build_tiny_tokenizer
from posttrain.tools import TOOL_NAMES, TOOL_SCHEMAS, run_tool

ROOT = Path(__file__).resolve().parents[1]
TRAIN_PATH = ROOT / "data" / "tickets" / "train.jsonl"
EVAL_PATH = ROOT / "data" / "tickets" / "eval.jsonl"


@pytest.fixture(scope="module")
def tokenizer():
    return build_tiny_tokenizer()


@pytest.fixture(scope="module")
def train_rows():
    return [json.loads(line) for line in TRAIN_PATH.open(encoding="utf-8")]


@pytest.fixture(scope="module")
def eval_rows():
    return [json.loads(line) for line in EVAL_PATH.open(encoding="utf-8")]


def sample_for(train_rows, tool_name):
    return next(
        row
        for row in train_rows
        if row["gold"]["tool_calls"][0]["name"] == tool_name
    )


def test_four_tool_schemas():
    names = [schema["function"]["name"] for schema in TOOL_SCHEMAS]
    assert set(names) == {
        "lookup_order",
        "check_refund_eligibility",
        "search_products",
        "escalate_to_human",
    }
    assert set(TOOL_NAMES) == set(names)
    for schema in TOOL_SCHEMAS:
        assert schema["type"] == "function"
        assert schema["function"]["parameters"]["required"]


@pytest.mark.parametrize(
    "tool_name",
    [
        "lookup_order",
        "check_refund_eligibility",
        "search_products",
        "escalate_to_human",
    ],
)
def test_sft_trace_structure_and_facts(train_rows, tokenizer, tool_name):
    ticket = sample_for(train_rows, tool_name)
    trace = build_sft_trace(ticket, tokenizer)
    messages = trace["messages"]
    assert trace["id"] == ticket["id"]
    assert len(messages) == 5
    assert [m["role"] for m in messages] == [
        "system",
        "user",
        "assistant",
        "tool",
        "assistant",
    ]
    assert messages[2]["tool_calls"] == [
        {"name": c["name"], "arguments": c["arguments"]}
        for c in ticket["gold"]["tool_calls"]
    ]
    rendered = render_messages(messages, tokenizer)
    assert "<tool_call>" in rendered
    blocks = re.findall(r"<tool_call>(.*?)</tool_call>", rendered, flags=re.S)
    parsed_blocks = []
    for block in blocks:
        try:
            parsed_blocks.append(json.loads(block.strip()))
        except json.JSONDecodeError:
            pass
    assert messages[2]["tool_calls"][0] in parsed_blocks
    result = json.loads(messages[3]["content"])
    assert isinstance(result, dict)
    reply = messages[4]["content"]
    assert reply.strip()
    assert reply != messages[1]["content"]
    for fact in ticket["gold"]["final_answer_facts"]:
        assert fact.lower() in reply.lower()


def test_simulator_results_match_gold_expectations(train_rows):
    lookup = sample_for(train_rows, "lookup_order")
    res = run_tool("lookup_order", lookup["gold"]["tool_calls"][0]["arguments"])
    assert res["order_id"] == "ORD-1001"
    assert res["status"] == "processing" and res["eta"] == "2026-12-19"
    assert "final_sale" not in res

    refund = sample_for(train_rows, "check_refund_eligibility")
    res = run_tool("check_refund_eligibility", refund["gold"]["tool_calls"][0]["arguments"])
    assert res == {"eligible": False, "reason": "not_delivered"}

    search = sample_for(train_rows, "search_products")
    res = run_tool("search_products", search["gold"]["tool_calls"][0]["arguments"])
    assert res["results"][0]["sku"] == "SKU-010"

    esc = sample_for(train_rows, "escalate_to_human")
    res = run_tool("escalate_to_human", esc["gold"]["tool_calls"][0]["arguments"])
    assert res == {"escalated": True, "reason": "out_of_scope"}


def test_run_tool_error_paths():
    assert run_tool("lookup_order", {"order_id": "ORD-9999"})["error"] == "order_not_found"
    assert run_tool("nope", {})["error"] == "unknown_tool"
    assert run_tool("lookup_order", {})["error"] == "invalid_arguments"
    assert run_tool("lookup_order", "bad")["error"] == "invalid_arguments"


def test_prompt_renders_tools_as_json(train_rows, tokenizer):
    ticket = sample_for(train_rows, "lookup_order")
    prompt = build_prompt(ticket, tokenizer)
    assert ticket["message"] in prompt
    for name in TOOL_NAMES:
        assert f'"name": "{name}"' in prompt
    assert prompt.rstrip().endswith("<|im_start|>assistant")
    assert "<tools>" in prompt


def test_assert_disjoint_accepts_train_and_eval(train_rows, eval_rows):
    assert_disjoint(train_rows, eval_rows)
    assert_disjoint(TRAIN_PATH, EVAL_PATH)
    with pytest.raises(AssertionError):
        assert_disjoint(train_rows, train_rows[:1])


def test_assert_disjoint_detects_message_hash_overlap(eval_rows):
    leaked = [dict(eval_rows[0], id="t-train-leak")]
    with pytest.raises(AssertionError, match="message hashes"):
        assert_disjoint(leaked, eval_rows[:1])


QWEN3_LIKE_CHAT_TEMPLATE = """{%- for message in messages %}
{%- if loop.first and message['role'] == 'system' %}
{{- '<|im_start|>system\\n' + (message['content'] or '') }}
{%- if tools %}
{{- '\\n\\n<tools>\\n' }}
{%- for tool in tools %}
{{- (tool | tojson) + '\\n' }}
{%- endfor %}
{{- '</tools>' }}
{%- endif %}
{{- '<|im_end|>\\n' }}
{%- elif message['role'] == 'user' %}
{{- '<|im_start|>user\\n' + (message['content'] or '') + '<|im_end|>\\n' }}
{%- elif message['role'] == 'assistant' %}
{{- '<|im_start|>assistant\\n' }}
{%- if message['tool_calls'] and not loop.last %}
{%- for tool_call in message['tool_calls'] %}
{%- if tool_call['function'] is defined %}
{{- '<tool_call>\\n' + (tool_call['function'] | tojson) + '\\n</tool_call>' }}
{%- else %}
{{- '<tool_call>\\n' + (tool_call | tojson) + '\\n</tool_call>' }}
{%- endif %}
{%- endfor %}
{%- else %}
{%- if enable_thinking is defined and enable_thinking is false %}
{{- '<think>\\n\\n</think>\\n\\n' }}
{%- endif %}
{%- if message['content'] %}
{{- message['content'] }}
{%- endif %}
{%- if message['tool_calls'] %}
{%- for tool_call in message['tool_calls'] %}
{%- if tool_call['function'] is defined %}
{{- '<tool_call>\\n' + (tool_call['function'] | tojson) + '\\n</tool_call>' }}
{%- else %}
{{- '<tool_call>\\n' + (tool_call | tojson) + '\\n</tool_call>' }}
{%- endif %}
{%- endfor %}
{%- endif %}
{%- endif %}
{{- '<|im_end|>\\n' }}
{%- elif message['role'] == 'tool' %}
{{- '<|im_start|>user\\n<tool_response>\\n' + (message['content'] or '') + '\\n</tool_response><|im_end|>\\n' }}
{%- endif %}
{%- endfor %}
{%- if add_generation_prompt %}
{{- '<|im_start|>assistant\\n' }}
{%- if enable_thinking is defined and enable_thinking is false %}
{{- '<think>\\n\\n</think>\\n\\n' }}
{%- endif %}
{%- endif %}
"""


@pytest.fixture(scope="module")
def qwen3_like_tokenizer():
    tok = build_tiny_tokenizer()
    tok.chat_template = QWEN3_LIKE_CHAT_TEMPLATE
    return tok


def test_qwen3_non_thinking_stub_aligned_across_turns(train_rows, qwen3_like_tokenizer):
    ticket = sample_for(train_rows, "lookup_order")
    prompt = build_prompt(ticket, qwen3_like_tokenizer)
    stub_header = "<|im_start|>assistant\n<think>\n\n</think>\n\n"
    assert prompt.endswith(stub_header)

    trace = build_sft_trace(ticket, qwen3_like_tokenizer)
    rendered = render_messages(trace["messages"], qwen3_like_tokenizer)
    assert rendered.startswith(prompt)
    assert stub_header + "<tool_call>" in rendered
    assert stub_header + "Here is what I found" in rendered
    assert "<think>\n\n</think>\n\n<think>" not in rendered

    turn2_prompt = render_messages(
        trace["messages"][:4], qwen3_like_tokenizer, add_generation_prompt=True
    )
    assert turn2_prompt.startswith(prompt)
    assert turn2_prompt.endswith(stub_header)


def test_tiny_tokenizer_without_enable_thinking_unchanged(train_rows, tokenizer):
    ticket = sample_for(train_rows, "lookup_order")
    prompt = build_prompt(ticket, tokenizer)
    trace = build_sft_trace(ticket, tokenizer)
    rendered = render_messages(trace["messages"], tokenizer)
    assert "<think>" not in prompt
    assert "<think>" not in rendered
