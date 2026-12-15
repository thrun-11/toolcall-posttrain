"""End-to-end tiny dry-run test (subprocess, CPU-only)."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

from posttrain.predict import PREDICTION_KEYS

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "dry_run.py"
STAGES = ("base", "sft", "sft_dpo", "sft_dpo_grpo")
TRACKED_REPORT = ROOT / "reports" / "tiny-dry-run.json"


def run_dry(outdir: Path, report_out: Path):
    return subprocess.run(
        [
            sys.executable,
            str(SCRIPT),
            "--tiny",
            "--limit",
            "20",
            "--outdir",
            str(outdir),
            "--report-out",
            str(report_out),
            "--seed",
            "0",
        ],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
    )


def test_dry_run_end_to_end_and_determinism(tmp_path):
    out1 = tmp_path / "run1"
    rep1 = tmp_path / "report1.json"
    result1 = run_dry(out1, rep1)
    assert result1.returncode == 0, result1.stderr[-2000:]
    marker = [line for line in result1.stdout.splitlines() if line.startswith("DRY_RUN_RESULT ")]
    assert marker, result1.stdout[-1000:]
    payload = json.loads(marker[-1].split(" ", 1)[1])
    assert payload["status"] == "ok"
    assert "NOT A REAL BENCHMARK RESULT" in payload["label"]

    report1 = json.loads(rep1.read_text(encoding="utf-8"))
    assert report1["synthetic"] is True
    assert "NOT A REAL BENCHMARK RESULT" in report1["label"]
    assert set(report1["stages"]) == set(STAGES)
    assert report1["limit"] == 20
    assert len(report1["eval_ticket_ids"]) == 20
    assert report1["eval_ticket_ids"] == [f"t-eval-{i:04d}" for i in range(1, 21)]
    assert report1["training"]["sft"]["status"] == "completed"
    assert report1["training"]["dpo"]["status"] == "completed"
    assert report1["training"]["grpo"]["status"] == "completed"
    assert "trl" in report1["versions"]

    comparison = (out1 / "comparison.md").read_text(encoding="utf-8")
    for stage in STAGES:
        assert stage in comparison
        assert (out1 / "reports" / f"{stage}.json").exists()
        assert (out1 / "reports" / f"{stage}.md").exists()
        pred_path = out1 / f"predictions_{stage}.jsonl"
        assert pred_path.exists()
        rows = [json.loads(line) for line in pred_path.read_text(encoding="utf-8").splitlines() if line.strip()]
        assert len(rows) == 20
        assert [row["ticket_id"] for row in rows] == report1["eval_ticket_ids"]
        for row in rows:
            assert set(row.keys()) == set(PREDICTION_KEYS)

    # Same seed => same ticket order and deterministic predictions order.
    out2 = tmp_path / "run2"
    rep2 = tmp_path / "report2.json"
    result2 = run_dry(out2, rep2)
    assert result2.returncode == 0, result2.stderr[-2000:]
    report2 = json.loads(rep2.read_text(encoding="utf-8"))
    assert report2["eval_ticket_ids"] == report1["eval_ticket_ids"]
    for stage in STAGES:
        ids1 = [json.loads(l)["ticket_id"] for l in (out1 / f"predictions_{stage}.jsonl").read_text().splitlines() if l.strip()]
        ids2 = [json.loads(l)["ticket_id"] for l in (out2 / f"predictions_{stage}.jsonl").read_text().splitlines() if l.strip()]
        assert ids1 == ids2


def test_tracked_dry_run_report_is_labeled_synthetic():
    assert TRACKED_REPORT.exists()
    report = json.loads(TRACKED_REPORT.read_text(encoding="utf-8"))
    assert report["synthetic"] is True
    assert "NOT A REAL BENCHMARK RESULT" in report["label"]
    assert set(report["stages"]) == set(STAGES)
    assert report["notes"].lower().startswith("random tiny model")
    assert report["comparison_md"] == "artifacts/tiny/comparison.md"
