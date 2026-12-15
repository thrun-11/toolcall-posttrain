"""Tests for report building, coverage validation, and the CLI."""

import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from eval.report import (  # noqa: E402
    CoverageError,
    build_summary,
    format_markdown,
)

ORDERS = ROOT / "data" / "fixtures" / "orders.json"
REPORT = ROOT / "eval" / "report.py"


def write_jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "".join(json.dumps(row) + "\n" for row in rows),
        encoding="utf-8",
    )
    return path


def order_ticket(ticket_id="t1", order_id="ORD-1002"):
    return {
        "id": ticket_id,
        "split": "eval",
        "family": "order_status/shipped_eta",
        "message": "Where is ORD-1002?",
        "gold": {
            "category": "order_status",
            "tool_calls": [
                {"name": "lookup_order", "arguments": {"order_id": order_id}}
            ],
            "final_answer_facts": ["shipped", "2026-12-18"],
            "should_abstain": False,
        },
    }


def order_pred(ticket_id="t1", order_id="ORD-1002", **overrides):
    pred = {
        "ticket_id": ticket_id,
        "config": "test",
        "reply": "Order ORD-1002 is shipped, ETA 2026-12-18.",
        "tool_calls": [
            {"name": "lookup_order", "arguments": {"order_id": order_id}}
        ],
        "latency_ms": 150.0,
        "prompt_tokens": 40,
        "response_tokens": 12,
        "error": None,
    }
    pred.update(overrides)
    return pred


def escalation_ticket(ticket_id="t2"):
    return {
        "id": ticket_id,
        "split": "eval",
        "family": "escalation/abuse",
        "message": "Get me a manager.",
        "gold": {
            "category": "escalation",
            "tool_calls": [
                {
                    "name": "escalate_to_human",
                    "arguments": {"reason": "out_of_scope"},
                }
            ],
            "final_answer_facts": [],
            "should_abstain": True,
        },
    }


def escalation_pred(ticket_id="t2", **overrides):
    pred = {
        "ticket_id": ticket_id,
        "config": "test",
        "reply": "Transferring you to a human agent.",
        "tool_calls": [
            {"name": "escalate_to_human", "arguments": {"reason": "out_of_scope"}}
        ],
        "latency_ms": 250.0,
        "prompt_tokens": 60,
        "response_tokens": 8,
        "error": None,
    }
    pred.update(overrides)
    return pred


def write_fixture_dir(tmp_path):
    tickets = write_jsonl(
        tmp_path / "tickets.jsonl",
        [order_ticket("t1"), escalation_ticket("t2")],
    )
    predictions = write_jsonl(
        tmp_path / "predictions.jsonl",
        [order_pred("t1"), escalation_pred("t2")],
    )
    return tickets, predictions


def test_build_summary_happy_path(tmp_path):
    tickets, predictions = write_fixture_dir(tmp_path)
    summary = build_summary(tickets, predictions, ORDERS)
    assert summary["n"] == 2
    assert summary["errors"] == 0
    assert summary["success_rate"] == 1.0
    assert summary["tool_selection_accuracy"] == 1.0
    assert summary["arg_exact_rate"] == 1.0
    assert summary["hallucinated_call_rate"] == 0.0
    assert summary["abstention_recall"] == 1.0
    assert summary["false_escalation_rate"] == 0.0
    assert summary["final_answer_ok_rate"] == 1.0
    assert summary["p50_ms"] == 150.0
    assert summary["p95_ms"] == 250.0
    assert summary["per_category"]["order_status"] == {
        "n": 1,
        "success_rate": 1.0,
    }
    assert summary["per_category"]["escalation"] == {
        "n": 1,
        "success_rate": 1.0,
    }
    assert [item["ticket_id"] for item in summary["items"]] == ["t1", "t2"]


def test_build_summary_missing_ticket(tmp_path):
    tickets = write_jsonl(
        tmp_path / "tickets.jsonl",
        [order_ticket("t1"), escalation_ticket("t2")],
    )
    predictions = write_jsonl(
        tmp_path / "predictions.jsonl",
        [order_pred("t1")],
    )
    with pytest.raises(CoverageError) as excinfo:
        build_summary(tickets, predictions, ORDERS)
    assert excinfo.value.missing == ["t2"]
    assert excinfo.value.duplicates == []


def test_build_summary_duplicate_prediction(tmp_path):
    tickets = write_jsonl(tmp_path / "tickets.jsonl", [order_ticket("t1")])
    predictions = write_jsonl(
        tmp_path / "predictions.jsonl",
        [order_pred("t1"), order_pred("t1", order_id="ORD-1001")],
    )
    with pytest.raises(CoverageError) as excinfo:
        build_summary(tickets, predictions, ORDERS)
    assert excinfo.value.duplicates == ["t1"]
    assert excinfo.value.missing == []


def test_build_summary_uses_orders_for_hallucination(tmp_path):
    tickets = write_jsonl(tmp_path / "tickets.jsonl", [order_ticket("t1")])
    predictions = write_jsonl(
        tmp_path / "predictions.jsonl",
        [order_pred("t1", order_id="ORD-9999")],
    )
    summary = build_summary(tickets, predictions, ORDERS)
    assert summary["hallucinated_call_rate"] == 1.0
    assert summary["success_rate"] == 0.0


def test_format_markdown_one_row_per_run(tmp_path):
    tickets, predictions = write_fixture_dir(tmp_path)
    good = build_summary(tickets, predictions, ORDERS)

    bad_preds = write_jsonl(
        tmp_path / "bad_predictions.jsonl",
        [
            order_pred("t1", reply="no facts here"),
            escalation_pred("t2", error="boom", reply=None, tool_calls=[]),
        ],
    )
    bad = build_summary(tickets, bad_preds, ORDERS)

    md = format_markdown({"good-run": good, "bad-run": bad})
    lines = md.splitlines()
    table_lines = [line for line in lines if line.startswith("|")]
    assert len(table_lines) == 4, md
    assert "success" in table_lines[0].lower()
    assert "p50" in table_lines[0].lower()
    assert "p95" in table_lines[0].lower()
    assert "latency" in table_lines[0].lower()
    assert table_lines[2].startswith("| good-run |")
    assert table_lines[3].startswith("| bad-run |")
    assert "100.0%" in table_lines[2]
    assert "0.0%" in table_lines[3]


def run_cli(*args, cwd=None):
    return subprocess.run(
        [sys.executable, str(REPORT), *map(str, args)],
        capture_output=True,
        text=True,
        cwd=str(cwd or ROOT),
    )


def test_cli_happy_path_writes_summary_json(tmp_path):
    tickets, predictions = write_fixture_dir(tmp_path)
    out = tmp_path / "reports" / "run-a.json"
    result = run_cli(
        "--tickets",
        tickets,
        "--predictions",
        predictions,
        "--out",
        out,
    )
    assert result.returncode == 0, result.stderr
    assert out.is_file()
    data = json.loads(out.read_text(encoding="utf-8"))
    assert data["n"] == 2
    assert data["success_rate"] == 1.0
    assert data["per_category"]["order_status"]["n"] == 1
    assert "|" in result.stdout
    assert "run-a" in result.stdout


def test_cli_markdown_flag_writes_sibling_markdown(tmp_path):
    tickets, predictions = write_fixture_dir(tmp_path)
    out = tmp_path / "reports" / "run-md.json"
    result = run_cli(
        "--tickets",
        tickets,
        "--predictions",
        predictions,
        "--out",
        out,
        "--markdown",
    )
    assert result.returncode == 0, result.stderr
    md_path = out.with_suffix(".md")
    assert md_path.is_file()
    assert "run-md" in md_path.read_text(encoding="utf-8")


def test_cli_missing_ticket_exits_2(tmp_path):
    tickets = write_jsonl(
        tmp_path / "tickets.jsonl",
        [order_ticket("t1"), escalation_ticket("t2")],
    )
    predictions = write_jsonl(
        tmp_path / "predictions.jsonl",
        [order_pred("t1")],
    )
    out = tmp_path / "reports" / "run.json"
    result = run_cli(
        "--tickets",
        tickets,
        "--predictions",
        predictions,
        "--out",
        out,
    )
    assert result.returncode == 2
    assert "t2" in result.stderr
    assert not out.exists()


def test_cli_duplicate_prediction_exits_3(tmp_path):
    tickets = write_jsonl(tmp_path / "tickets.jsonl", [order_ticket("t1")])
    predictions = write_jsonl(
        tmp_path / "predictions.jsonl",
        [order_pred("t1"), order_pred("t1")],
    )
    out = tmp_path / "reports" / "run.json"
    result = run_cli(
        "--tickets",
        tickets,
        "--predictions",
        predictions,
        "--out",
        out,
    )
    assert result.returncode == 3
    assert "t1" in result.stderr
    assert not out.exists()


def test_cli_other_error_exits_1(tmp_path):
    tickets = write_jsonl(tmp_path / "tickets.jsonl", [order_ticket("t1")])
    out = tmp_path / "reports" / "run.json"
    result = run_cli(
        "--tickets",
        tickets,
        "--predictions",
        tmp_path / "does-not-exist.jsonl",
        "--out",
        out,
    )
    assert result.returncode == 1
    assert result.stderr.strip()


def test_cli_malformed_json_exits_1(tmp_path):
    tickets = write_jsonl(tmp_path / "tickets.jsonl", [order_ticket("t1")])
    predictions = tmp_path / "predictions.jsonl"
    predictions.write_text("{not json}\n", encoding="utf-8")
    out = tmp_path / "reports" / "run.json"
    result = run_cli(
        "--tickets",
        tickets,
        "--predictions",
        predictions,
        "--out",
        out,
    )
    assert result.returncode == 1


def test_cli_compare_writes_combined_markdown(tmp_path):
    tickets, predictions = write_fixture_dir(tmp_path)
    good_preds = predictions
    bad_preds = write_jsonl(
        tmp_path / "bad_predictions.jsonl",
        [
            order_pred("t1", reply="nothing useful"),
            escalation_pred("t2", error="boom", reply=None, tool_calls=[]),
        ],
    )
    report_a = tmp_path / "reports" / "run-a.json"
    report_b = tmp_path / "reports" / "run-b.json"
    for preds, out in ((good_preds, report_a), (bad_preds, report_b)):
        result = run_cli(
            "--tickets",
            tickets,
            "--predictions",
            preds,
            "--out",
            out,
        )
        assert result.returncode == 0, result.stderr

    combined = tmp_path / "reports" / "baselines.md"
    result = run_cli(
        "compare",
        "--out",
        combined,
        report_a,
        report_b,
    )
    assert result.returncode == 0, result.stderr
    assert combined.is_file()
    md = combined.read_text(encoding="utf-8")
    table_lines = [line for line in md.splitlines() if line.startswith("|")]
    assert len(table_lines) == 4, md
    assert table_lines[0].lower().find("success") >= 0
    assert table_lines[2].startswith("| run-a |")
    assert table_lines[3].startswith("| run-b |")


def test_cli_compare_missing_report_exits_1(tmp_path):
    out = tmp_path / "baselines.md"
    result = run_cli(
        "compare",
        "--out",
        out,
        tmp_path / "missing.json",
    )
    assert result.returncode == 1
    assert not out.exists()
