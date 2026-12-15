#!/usr/bin/env python3
"""Local tiny-model dry run of the full Project B pipeline.

Clearly synthetic: a random tiny Qwen3 config is trained for a few CPU steps
through SFT -> DPO -> GRPO, then evaluated on a small eval subset with
Project A's eval harness. Output is NOT a real benchmark result.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from eval.report import format_markdown  # noqa: E402
from posttrain.model import load_tiny_model  # noqa: E402
from posttrain.predict import run_generate, score_predictions  # noqa: E402
from posttrain.trainers import (  # noqa: E402
    make_grpo_reward,
    run_dpo,
    run_grpo,
    run_sft,
)

TRAIN_PATH = ROOT / "data" / "tickets" / "train.jsonl"
EVAL_PATH = ROOT / "data" / "tickets" / "eval.jsonl"
STAGES = ("base", "sft", "sft_dpo", "sft_dpo_grpo")
LABEL = "SYNTHETIC TINY-MODEL DRY RUN - NOT A REAL BENCHMARK RESULT"


def _load_rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.open(encoding="utf-8") if line.strip()]


def _write_jsonl(path: Path, rows: list[dict]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "".join(json.dumps(row, sort_keys=True) + "\n" for row in rows),
        encoding="utf-8",
    )
    return path


def _load_saved_model(model_dir: Path):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(str(model_dir))
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    try:
        model = AutoModelForCausalLM.from_pretrained(str(model_dir), dtype="float32")
    except TypeError:
        model = AutoModelForCausalLM.from_pretrained(str(model_dir), torch_dtype="float32")
    model.eval()
    return model, tokenizer


def _versions() -> dict[str, str]:
    import datasets
    import peft
    import torch
    import transformers
    import trl

    return {
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "trl": trl.__version__,
        "peft": peft.__version__,
        "datasets": datasets.__version__,
    }


def _rel(path: str | Path) -> str:
    try:
        return str(Path(path).resolve().relative_to(ROOT.resolve()))
    except ValueError:
        return str(path)


def _compact_summary(summary: dict) -> dict:
    keys = [
        "n",
        "errors",
        "success_rate",
        "tool_selection_accuracy",
        "arg_exact_rate",
        "hallucinated_call_rate",
        "abstention_recall",
        "false_escalation_rate",
        "final_answer_ok_rate",
        "p50_ms",
        "p95_ms",
        "mean_prompt_tokens",
        "mean_response_tokens",
        "per_category",
    ]
    return {key: summary.get(key) for key in keys}


def run_dry_run(
    limit: int,
    outdir: Path,
    seed: int,
    report_out: Path,
) -> dict:
    outdir.mkdir(parents=True, exist_ok=True)
    data_dir = outdir / "data"
    train_rows = _load_rows(TRAIN_PATH)
    eval_rows = _load_rows(EVAL_PATH)
    short_rows = [r for r in train_rows if 50 < len(r["message"]) < 200]
    if len(short_rows) < 8:
        raise RuntimeError("not enough short train tickets for tiny dry run")

    sft_path = _write_jsonl(data_dir / "train_sft.jsonl", short_rows[:8])
    dpo_path = _write_jsonl(data_dir / "train_dpo.jsonl", short_rows[:2])
    grpo_path = _write_jsonl(data_dir / "train_grpo.jsonl", short_rows[:2])
    eval_subset = eval_rows[: int(limit)]
    tickets_path = _write_jsonl(outdir / "eval_tickets.jsonl", eval_subset)

    tiny_cfg = {
        "model_id": "tiny",
        "lora": True,
        "lora_r": 4,
        "lora_alpha": 8,
        "lora_dropout": 0.0,
        "per_device_train_batch_size": 2,
        "use_cpu": True,
        "seed": int(seed),
        "logging_steps": 1,
    }

    sft_cfg = dict(
        tiny_cfg,
        dataset_path=str(sft_path),
        output_dir=str(outdir / "sft"),
        max_steps=2,
        learning_rate=0.01,
        max_length=1024,
        limit=8,
    )
    training: dict[str, dict] = {}
    sft_result = run_sft(sft_cfg)
    training["sft"] = {"status": sft_result["status"], "state": sft_result["state"]}

    dpo_cfg = dict(
        tiny_cfg,
        model_id=str(outdir / "sft" / "final_model"),
        dataset_path=str(dpo_path),
        output_dir=str(outdir / "sft_dpo"),
        max_steps=1,
        learning_rate=0.001,
        max_length=1024,
        beta=0.1,
        max_tickets=2,
        limit=4,
    )
    dpo_result = run_dpo(dpo_cfg)
    training["dpo"] = {"status": dpo_result["status"], "state": dpo_result["state"]}

    grpo_cfg = dict(
        tiny_cfg,
        model_id=str(outdir / "sft_dpo" / "final_model"),
        dataset_path=str(grpo_path),
        output_dir=str(outdir / "sft_dpo_grpo"),
        num_generations=2,
        max_completion_length=8,
        temperature=0.8,
        max_steps=1,
        learning_rate=0.001,
        limit=2,
    )
    grpo_status = "pending"
    grpo_state: dict | None = None
    grpo_error: str | None = None
    try:
        grpo_result = run_grpo(grpo_cfg, reward_fn=make_grpo_reward())
        grpo_status = grpo_result["status"]
        grpo_state = grpo_result["state"]
    except Exception as exc:  # noqa: BLE001 - record honest skip reason
        grpo_status = "skipped"
        grpo_error = f"{type(exc).__name__}: {exc}"
    training["grpo"] = {
        "status": grpo_status,
        "state": grpo_state,
        "error": grpo_error,
    }

    model_dirs = {
        "base": None,
        "sft": outdir / "sft" / "final_model",
        "sft_dpo": outdir / "sft_dpo" / "final_model",
        "sft_dpo_grpo": outdir / "sft_dpo_grpo" / "final_model",
    }
    report_dir = outdir / "reports"
    report_dir.mkdir(parents=True, exist_ok=True)
    stage_summaries: dict[str, dict] = {}
    predictions_paths: dict[str, str] = {}

    active_stages = [stage for stage in STAGES if stage != "sft_dpo_grpo" or grpo_status == "completed"]
    for stage in active_stages:
        if model_dirs[stage] is None:
            model, tokenizer = load_tiny_model(seed=int(seed))
        else:
            model, tokenizer = _load_saved_model(model_dirs[stage])
        rows = run_generate(
            model,
            tokenizer,
            eval_subset,
            f"tiny_{stage}",
            max_new_tokens=12,
        )
        pred_path = _write_jsonl(outdir / f"predictions_{stage}.jsonl", rows)
        predictions_paths[stage] = _rel(pred_path)
        summary = score_predictions(
            tickets_path,
            pred_path,
            report_dir / f"{stage}.json",
            markdown=True,
        )
        stage_summaries[stage] = summary

    comparison_path = outdir / "comparison.md"
    if active_stages:
        subprocess.run(
            [
                sys.executable,
                "-m",
                "eval.report",
                "compare",
                "--out",
                str(comparison_path),
                *[str(report_dir / f"{stage}.json") for stage in active_stages],
            ],
            cwd=str(ROOT),
            check=True,
            capture_output=True,
            text=True,
        )

    report = {
        "label": LABEL,
        "synthetic": True,
        "tiny_model": {
            "kind": "random Qwen3 config (offline)",
            "hidden_size": 32,
            "num_hidden_layers": 2,
            "num_attention_heads": 2,
        },
        "seed": int(seed),
        "limit": int(limit),
        "eval_ticket_ids": [row["id"] for row in eval_subset],
        "training": training,
        "stages": {
            stage: _compact_summary(stage_summaries[stage])
            for stage in stage_summaries
        },
        "predictions": predictions_paths,
        "comparison_md": _rel(comparison_path),
        "versions": _versions(),
        "notes": (
            "Random tiny model trained for 1-2 CPU steps on a tiny train subset. "
            "Metrics only validate the pipeline and are not benchmark results; "
            "real-model GPU stages remain pending in T8/T9."
        ),
    }
    report_out.parent.mkdir(parents=True, exist_ok=True)
    report_out.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tiny", action="store_true", help="run the local tiny dry run")
    parser.add_argument("--limit", type=int, default=20, help="eval tickets to score")
    parser.add_argument("--outdir", default="artifacts/tiny", help="artifact directory")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--report-out",
        default=str(ROOT / "reports" / "tiny-dry-run.json"),
        help="synthetic summary report JSON path",
    )
    args = parser.parse_args(argv)
    if not args.tiny:
        parser.error("only --tiny local dry runs are supported in this phase")
    outdir = Path(args.outdir)
    if not outdir.is_absolute():
        outdir = ROOT / outdir
    report_out = Path(args.report_out)
    if not report_out.is_absolute():
        report_out = ROOT / report_out
    report = run_dry_run(args.limit, outdir, args.seed, report_out)
    payload = {
        "status": "ok",
        "label": report["label"],
        "stages": {k: v["success_rate"] for k, v in report["stages"].items()},
        "comparison_md": report["comparison_md"],
        "report": _rel(report_out),
    }
    print("DRY_RUN_RESULT " + json.dumps(payload, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
