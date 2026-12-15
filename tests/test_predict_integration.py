"""Integration tests: generation loop, prediction schema and eval reporting."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from eval.report import CoverageError
from posttrain.format import assert_disjoint, build_sft_trace
from posttrain.predict import (
    PREDICTION_KEYS,
    run_generate,
    score_predictions,
    write_prediction_row,
)
from posttrain.tiny import build_tiny_tokenizer

ROOT = Path(__file__).resolve().parents[1]
EVAL_PATH = ROOT / "data" / "tickets" / "eval.jsonl"
TRAIN_PATH = ROOT / "data" / "tickets" / "train.jsonl"


@pytest.fixture(scope="module")
def tokenizer():
    return build_tiny_tokenizer()


@pytest.fixture(scope="module")
def eval_rows():
    return [json.loads(line) for line in EVAL_PATH.open(encoding="utf-8")]


class FakeModel:
    """Deterministic callable fake: emits a lookup call, then a shipped reply."""

    def __init__(self):
        self.prompts = []

    def __call__(self, prompt: str, max_new_tokens: int = 64) -> str:
        self.prompts.append(prompt)
        if "<tool_response>" in prompt:
            return "Order ORD-1002 has shipped and arrives 2026-12-18."
        user_part = prompt.split("<|im_start|>user\n", 1)[-1].split("<|im_end|>", 1)[0]
        match = re.search(r"ORD-\d{4}", user_part)
        order_id = match.group(0) if match else "ORD-1002"
        call = {"name": "lookup_order", "arguments": {"order_id": order_id}}
        return "<tool_call>" + json.dumps(call) + "</tool_call>"


def write_jsonl(path, rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    return path


def test_write_prediction_row_exact_schema():
    row = write_prediction_row(
        "t1",
        "sft",
        {"tool_calls": [{"name": "lookup_order", "arguments": {"order_id": "ORD-1001"}}], "reply": "x"},
        None,
        {"latency_ms": 5.0, "prompt_tokens": 10, "response_tokens": 4, "error": None},
    )
    assert tuple(row.keys()) == PREDICTION_KEYS
    assert row["reply"] == "x"
    assert row["tool_calls"] == [{"name": "lookup_order", "arguments": {"order_id": "ORD-1001"}}]


def test_fake_model_20_ticket_eval_subset(tmp_path, tokenizer, eval_rows):
    subset = eval_rows[:20]
    tickets_path = write_jsonl(tmp_path / "tickets20.jsonl", subset)
    model = FakeModel()
    rows = run_generate(model, tokenizer, subset, "fake", max_new_tokens=32)
    assert len(rows) == 20
    assert [r["ticket_id"] for r in rows] == [t["id"] for t in subset]
    for row in rows:
        assert set(row.keys()) == set(PREDICTION_KEYS)
        assert row["config"] == "fake"
        assert isinstance(row["reply"], str) and row["reply"]
        assert isinstance(row["tool_calls"], list) and row["tool_calls"]
        assert row["latency_ms"] is not None and row["latency_ms"] >= 0
        assert row["prompt_tokens"] > 0 and row["response_tokens"] > 0
        assert row["error"] is None
    # Two-turn loop ran for every ticket.
    assert len(model.prompts) == 40

    pred_path = write_jsonl(tmp_path / "predictions.jsonl", rows)
    report_out = tmp_path / "tmp.json"
    summary = score_predictions(tickets_path, pred_path, report_out, markdown=True)
    assert summary["n"] == 20
    assert summary["errors"] == 0
    assert summary["success_rate"] > 0.0
    assert report_out.exists()
    assert report_out.with_suffix(".md").exists()
    saved = json.loads(report_out.read_text(encoding="utf-8"))
    assert saved["n"] == 20
    assert "Success" in report_out.with_suffix(".md").read_text(encoding="utf-8")


def test_generation_exception_becomes_error_row(tmp_path, tokenizer, eval_rows):
    class FailingModel:
        def __call__(self, prompt, max_new_tokens=64):
            if "BOOM" in prompt:
                raise RuntimeError("simulated failure")
            return FakeModel()(prompt, max_new_tokens=max_new_tokens)

    tickets = [dict(eval_rows[0]), dict(eval_rows[2])]
    tickets[1] = dict(tickets[1], id="t-eval-boom", message="BOOM " + tickets[1]["message"])
    rows = run_generate(FailingModel(), tokenizer, tickets, "fake")
    assert len(rows) == 2
    assert rows[0]["error"] is None
    err = rows[1]
    assert err["ticket_id"] == "t-eval-boom"
    assert "simulated failure" in err["error"]
    assert err["latency_ms"] is None
    assert err["tool_calls"] == []
    assert err["reply"] == ""

    tickets_path = write_jsonl(tmp_path / "tickets.jsonl", tickets)
    pred_path = write_jsonl(tmp_path / "preds.jsonl", rows)
    summary = score_predictions(tickets_path, pred_path, tmp_path / "rep.json")
    assert summary["n"] == 2
    assert summary["errors"] == 1
    items = {item["ticket_id"]: item for item in summary["items"]}
    assert items["t-eval-boom"]["success"] is False
    assert items[tickets[0]["id"]]["success"] is True


def test_error_rows_excluded_from_latency_percentiles(tmp_path, eval_rows):
    tickets = eval_rows[:2]
    tickets_path = write_jsonl(tmp_path / "tickets.jsonl", tickets)
    good = write_prediction_row(
        tickets[0]["id"],
        "cfg",
        {"tool_calls": tickets[0]["gold"]["tool_calls"], "reply": "shipped 2026-12-18"},
        "shipped 2026-12-18",
        {"latency_ms": 12.5, "prompt_tokens": 5, "response_tokens": 3, "error": None},
    )
    bad = write_prediction_row(
        tickets[1]["id"],
        "cfg",
        {"tool_calls": [], "reply": ""},
        "",
        {"latency_ms": 9999.0, "prompt_tokens": 5, "response_tokens": 0, "error": "boom"},
    )
    pred_path = write_jsonl(tmp_path / "preds.jsonl", [good, bad])
    summary = score_predictions(tickets_path, pred_path, tmp_path / "rep.json")
    assert summary["errors"] == 1
    assert summary["p50_ms"] == 12.5
    assert summary["p95_ms"] == 12.5


def test_missing_ticket_triggers_coverage_error(tmp_path, tokenizer, eval_rows):
    subset = eval_rows[:3]
    tickets_path = write_jsonl(tmp_path / "tickets.jsonl", subset)
    rows = run_generate(FakeModel(), tokenizer, subset[:2], "fake")
    pred_path = write_jsonl(tmp_path / "preds.jsonl", rows)
    with pytest.raises(CoverageError) as excinfo:
        score_predictions(tickets_path, pred_path, tmp_path / "rep.json")
    assert subset[2]["id"] in excinfo.value.missing


def test_train_builder_has_no_eval_leakage(tokenizer):
    train_rows = [json.loads(line) for line in TRAIN_PATH.open(encoding="utf-8")]
    eval_rows = [json.loads(line) for line in EVAL_PATH.open(encoding="utf-8")]
    assert_disjoint(TRAIN_PATH, EVAL_PATH)
    eval_ids = {row["id"] for row in eval_rows}
    eval_messages = {row["message"] for row in eval_rows if row["message"]}
    for row in train_rows[:25]:
        trace = build_sft_trace(row, tokenizer)
        text = json.dumps(trace)
        assert not (eval_ids & set(re.findall(r"t-eval-\d+", text)))
        user_message = trace["messages"][1]["content"]
        assert user_message not in eval_messages
    assert not ({row["id"] for row in train_rows} & eval_ids)
