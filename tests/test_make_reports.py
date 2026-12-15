"""Tests for scripts/make_reports.py report generation and --check provenance."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "make_reports.py"
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

import make_reports as mr  # noqa: E402


def _copy_reports(tmp_path: Path) -> Path:
    dst = tmp_path / "reports"
    dst.mkdir()
    for name in (
        "project_a_reference.json",
        "compute_budget.json",
        "dataset_reference.json",
        "environment_reference.json",
        "method_reference.json",
        "pipeline-evidence.json",
    ):
        shutil.copy2(ROOT / "reports" / name, dst / name)
    return dst


def test_repo_reports_check_passes():
    result = subprocess.run(
        [sys.executable, str(SCRIPT), "--check"],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr[-2000:]
    assert "CHECK_OK" in result.stdout


def test_comparison_has_required_rows_and_pending_markers(tmp_path):
    reports = _copy_reports(tmp_path)
    comparison = mr.build_comparison_md(reports)
    for stage_id, name, _desc, _fn in mr.STAGE_ROWS:
        assert f"| {stage_id} |" in comparison
        assert name in comparison
    for ref_name in mr.PROJECT_A_NAMES:
        assert ref_name in comparison
    pending_lines = [l for l in comparison.splitlines() if l.startswith("| B")]
    assert len(pending_lines) == 5
    for line in pending_lines:
        assert "PENDING" in line
        assert "%" not in line
    assert "PENDING" in mr.build_reward_md(reports)
    assert "PENDING" in mr.build_throughput_md(reports)


def test_number_provenance_detects_fabricated_metric():
    allowed = {"48.5", "600", "0.0"}
    assert mr.check_number_provenance("Success 48.5% on 600 tickets.", allowed, "x") == []
    failures = mr.check_number_provenance("Success 87.3% on 600 tickets.", allowed, "x")
    assert failures and "87.3" in failures[0]
    # Code spans, model ids, dates and IDs are not metric numbers.
    text = "`--max-steps 99` Qwen3-1.7B 2026-12-15 B4 L4 NF4"
    assert mr.check_number_provenance(text, set(), "x") == []


def test_measured_report_renders_and_checks(tmp_path):
    reports = _copy_reports(tmp_path)
    fake = {
        "n": 600,
        "errors": 0,
        "success_rate": 0.615,
        "tool_selection_accuracy": 0.72,
        "arg_exact_rate": 0.71,
        "final_answer_ok_rate": 0.8,
        "abstention_recall": 0.55,
        "false_escalation_rate": 0.01,
        "hallucinated_call_rate": 0.02,
        "p50_ms": 1234.5,
        "p95_ms": 2345.6,
    }
    (reports / "sft.json").write_text(json.dumps(fake), encoding="utf-8")
    comparison = mr.build_comparison_md(reports)
    b1 = [l for l in comparison.splitlines() if l.startswith("| B1 |")][0]
    assert "measured" in b1
    assert "61.5%" in b1 and "1234.5" in b1
    assert "PENDING" in [l for l in comparison.splitlines() if l.startswith("| B0 |")][0]
    # Measured stage numbers are traced: check via a temporary root.
    root = tmp_path / "repo"
    (root / "reports").mkdir(parents=True)
    shutil.rmtree(root / "reports")
    shutil.copytree(reports, root / "reports")
    (root / "reports" / "comparison.md").write_text(comparison, encoding="utf-8")
    (root / "reports" / "final-comparison.md").write_text(comparison, encoding="utf-8")
    (root / "README.md").write_text(mr.build_readme(reports), encoding="utf-8")
    # reward_hacking.md/throughput.md are not scanned by run_check but must generate.
    assert mr.build_reward_md(reports) and mr.build_throughput_md(reports)
    assert mr.run_check(root, root / "reports") == []
