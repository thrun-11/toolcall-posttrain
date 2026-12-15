"""Colab artifacts, dry-run orchestration, budget tracking and telemetry tests."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
COLAB_STAGE = ROOT / "scripts" / "colab_stage.py"
NOTEBOOK = ROOT / "colab" / "ProjectB_ToolCall_Posttrain.ipynb"
RUNBOOK = ROOT / "colab" / "RUNBOOK.md"
from posttrain.predict import PREDICTION_KEYS  # noqa: E402
from posttrain.reward import reward_hacking_metrics  # noqa: E402
from posttrain.trainers import make_grpo_reward  # noqa: E402
from scripts.colab_stage import BudgetTracker, budget_table  # noqa: E402


def _run(args):
    return subprocess.run(
        [sys.executable, str(COLAB_STAGE), *args],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
    )


def test_dry_list_and_budget_table():
    result = _run(["--dry-list"])
    assert result.returncode == 0, result.stderr[-1500:]
    marker = [l for l in result.stdout.splitlines() if l.startswith("COLAB_PLAN ")]
    assert marker, result.stdout[-1000:]
    payload = json.loads(marker[-1].split(" ", 1)[1])
    stages = [s["stage"] for s in payload["stages"]]
    assert stages == ["base", "sft", "dpo", "grpo", "quantize"]
    assert all(s["config_exists"] for s in payload["stages"])
    table = budget_table()
    assert [row["stage"] for row in table] == stages
    assert round(sum(row["expected_l4_hours"] for row in table), 2) == 4.1
    assert round(table[-1]["cumulative_cu"], 2) == 6.15
    assert payload["cu_per_hour"] == 1.5
    assert payload["default_max_cu"] == 80.0
    for cfg in ("configs/sft.yaml", "configs/dpo.yaml", "configs/grpo.yaml", "configs/model.yaml"):
        assert (ROOT / cfg).exists()
    assert (ROOT / "configs" / "dpo.yaml").read_text().count("model_id") == 1


def test_notebook_is_valid_and_has_required_cells():
    nb = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    assert len(nb["cells"]) >= 12
    text = "\n".join("".join(c.get("source", [])) for c in nb["cells"])
    for needle in (
        "colab/setup.sh",
        "drive.mount",
        "--check-data",
        "colab_stage.py --dry-list",
        "'--stage', 'base'",
        "'--stage', 'sft'",
        "'--stage', 'dpo'",
        "'--stage', 'grpo'",
        "'--stage', 'quantize'",
        "reward",
        "colab_budget.json",
        "files.download",
        "Disconnect and delete runtime",
        "runtime.unassign",
    ):
        assert needle in text, f"missing notebook content: {needle}"
    assert any(c["cell_type"] == "markdown" for c in nb["cells"])
    assert sum(1 for c in nb["cells"] if c["cell_type"] == "code") >= 10


def test_runbook_has_resume_budget_and_configs():
    text = RUNBOOK.read_text(encoding="utf-8")
    lower = text.lower()
    for needle in (
        "## 1. compute budget",
        "resume",
        "disconnect",
        "disconnect and delete runtime",
        "l4",
        "t4",
        "bitsandbytes",
        "vllm",
        "trl",
        "1.5 cu/hour",
        "80 cu",
        "colab_budget.json",
        "colab_state.json",
    ):
        assert needle in lower, f"RUNBOOK missing {needle}"
    for ref in (
        "configs/sft.yaml",
        "configs/dpo.yaml",
        "configs/grpo.yaml",
        "configs/model.yaml",
        "scripts/colab_stage.py",
        "colab/ProjectB_ToolCall_Posttrain.ipynb",
        "requirements-colab.txt",
    ):
        assert ref in text, f"RUNBOOK does not reference {ref}"
        # Paths inside the repo exist (notebook is in colab/, scripts/... resolved from ROOT)
        assert (ROOT / ref).exists(), f"missing referenced path: {ref}"


def test_dry_run_orchestration_and_budget(tmp_path):
    out = tmp_path / "out"
    result = _run(
        [
            "--dry-run",
            "--eval-limit",
            "2",
            "--max-new-tokens",
            "8",
            "--output-root",
            str(out),
        ]
    )
    assert result.returncode == 0, result.stderr[-2000:]
    marker = [l for l in result.stdout.splitlines() if l.startswith("COLAB_STAGE_RESULT ")]
    assert marker
    payload = json.loads(marker[-1].split(" ", 1)[1])
    assert payload["status"] == "ok" and payload["dry_run"] is True
    statuses = {s["stage"]: s["status"] for s in payload["stages"]}
    assert statuses["base"] == "dry_run_completed"
    assert statuses["sft"] == "dry_run_planned"
    assert statuses["quantize"] == "dry_run_planned"

    state = json.loads((out / "colab_state.json").read_text())
    assert state["stages"]["base"]["status"] == "dry_run_completed"
    assert state["stages"]["grpo"]["status"] == "dry_run_planned"
    assert state["stages"]["sft"]["config"] == "configs/sft.yaml"

    budget = json.loads((out / "colab_budget.json").read_text())
    assert budget["cu_per_hour"] == 1.5
    assert budget["max_cu"] == 80.0
    assert len(budget["budget_table"]) == 5
    assert budget["totals_expected"]["l4_hours"] == 4.1
    assert budget["totals_expected"]["cu"] == 6.15
    assert budget["used_cu"] >= 0.0

    report = json.loads((out / "reports" / "base.json").read_text())
    assert report["n"] == 2
    assert report["stage"] == "base"
    preds = [
        json.loads(line)
        for line in (out / "predictions" / "base.jsonl").read_text().splitlines()
        if line.strip()
    ]
    assert len(preds) == 2
    for row in preds:
        assert set(row.keys()) == set(PREDICTION_KEYS)


def test_budget_tracker_stops_at_max_cu(tmp_path):
    path = tmp_path / "colab_budget.json"
    tracker = BudgetTracker(path, cu_per_hour=1.5, max_cu=1.0)
    assert tracker.exceeded() is False
    tracker.record("base", 0.5, "completed")
    assert tracker.used_cu() == 0.75 and tracker.exceeded() is False
    tracker.record("sft", 0.5, "completed")
    assert tracker.used_cu() == 1.5 and tracker.exceeded() is True
    payload = tracker.write("budget_exceeded")
    on_disk = json.loads(path.read_text())
    assert on_disk["used_cu"] == payload["used_cu"] == 1.5
    assert on_disk["status"] == "budget_exceeded"
    assert len(on_disk["runs"]) == 2


def test_check_data_command():
    result = _run(["--check-data"])
    assert result.returncode == 0, result.stderr[-1500:]
    line = [l for l in result.stdout.splitlines() if l.startswith("COLAB_DATA ")][-1]
    payload = json.loads(line.split(" ", 1)[1])
    assert payload["ok"] is True
    assert payload["files"]["data/tickets/eval.jsonl"]["rows"] == 600
    assert payload["files"]["data/tickets/train.jsonl"]["rows"] == 2400


def test_grpo_reward_telemetry_rows():
    rows = []
    reward_fn = make_grpo_reward(log_rows=rows)
    ticket = {
        "id": "t1",
        "gold": {
            "category": "order_status",
            "tool_calls": [
                {"name": "lookup_order", "arguments": {"order_id": "ORD-1002"}}
            ],
            "final_answer_facts": ["shipped"],
            "should_abstain": False,
        },
    }
    completion = (
        '<tool_call>\n{"name": "lookup_order", "arguments": {"order_id": "ORD-1002"}}\n'
        "</tool_call>\nYour order is shipped."
    )
    rewards = reward_fn(
        prompts=["p", "p"],
        completions=[completion, "{}"],
        ticket_json=[json.dumps(ticket), json.dumps(ticket)],
    )
    assert len(rewards) == 2
    assert rewards[0] > rewards[1]
    assert len(rows) == 2
    assert rows[0]["tool_calls"] == 1 and rows[1]["tool_calls"] == 0
    metrics = reward_hacking_metrics(rows)
    assert metrics["n"] == 2
    assert metrics["tool_call_rate"] == 0.5
    assert metrics["mean_total"] == sum(rewards) / 2
