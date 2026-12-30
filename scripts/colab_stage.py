#!/usr/bin/env python3
"""Resumable Colab orchestrator for Project B stages + compute-unit budget.

Stages: base (eval only) -> sft -> dpo -> grpo -> quantize. Each training stage
trains, saves to the output root (use Google Drive on Colab), and immediately
scores the 600-ticket eval set with Project A's harness. Completed stages are
skipped via state.json / existing reports unless --force is given.

Examples:
    python scripts/colab_stage.py --dry-list
    python scripts/colab_stage.py --dry-run --eval-limit 2 --output-root /tmp/pb
    python scripts/colab_stage.py --stage all --output-root /content/drive/MyDrive/projectb
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

STAGES = ("base", "sft", "dpo", "grpo", "quantize")
TRAIN_STAGES = ("sft", "dpo", "grpo")
# Expected L4 GPU-hours per stage (training + eval for trained stages).
BUDGET_L4_HOURS = {
    "base": 0.4,
    "sft": 0.8,
    "dpo": 1.0,
    "grpo": 1.5,
    "quantize": 0.4,
}
L4_CU_PER_HOUR = 1.5
DEFAULT_MAX_CU = 80.0
CONFIG_FILES = {
    "sft": "configs/sft.yaml",
    "dpo": "configs/dpo.yaml",
    "grpo": "configs/grpo.yaml",
    "model": "configs/model.yaml",
}
REPORT_STAGE = {
    "base": "base",
    "sft": "sft",
    "dpo": "sft_dpo",
    "grpo": "sft_dpo_grpo",
    "quantize": "quantized",
}


def _now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _write_json(path: Path, payload: Any) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    tmp.replace(path)
    return path


def _read_json(path: Path) -> Any:
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return None


def gpu_info() -> dict[str, Any]:
    info: dict[str, Any] = {"cuda": False, "device": None}
    try:
        import torch

        info["torch"] = torch.__version__
        if torch.cuda.is_available():
            info["cuda"] = True
            info["device"] = torch.cuda.get_device_name(0)
            props = torch.cuda.get_device_properties(0)
            info["memory_gb"] = round(props.total_memory / (1024**3), 1)
    except Exception as exc:  # noqa: BLE001
        info["error"] = f"{type(exc).__name__}: {exc}"
    return info


def build_plan(args: argparse.Namespace) -> list[dict[str, Any]]:
    """Return the ordered stage plan with configs and expected budget."""
    selected = STAGES if args.stage == "all" else (args.stage,)
    plan = []
    for stage in STAGES:
        if stage not in selected:
            continue
        config_path = CONFIG_FILES.get(stage)
        plan.append(
            {
                "stage": stage,
                "report_stage": REPORT_STAGE[stage],
                "config": config_path,
                "config_exists": (ROOT / config_path).exists() if config_path else True,
                "expected_l4_hours": BUDGET_L4_HOURS[stage],
                "expected_cu": round(BUDGET_L4_HOURS[stage] * L4_CU_PER_HOUR, 2),
                "output_dir": str(Path(args.output_root) / stage),
            }
        )
    return plan


def budget_table() -> list[dict[str, Any]]:
    rows = []
    cum_h = 0.0
    for stage in STAGES:
        hours = BUDGET_L4_HOURS[stage]
        cum_h += hours
        rows.append(
            {
                "stage": stage,
                "expected_l4_hours": hours,
                "expected_cu": round(hours * L4_CU_PER_HOUR, 2),
                "cumulative_l4_hours": round(cum_h, 2),
                "cumulative_cu": round(cum_h * L4_CU_PER_HOUR, 2),
            }
        )
    return rows


class BudgetTracker:
    """Persist run timings and estimated Colab compute units (L4 CU/hr)."""

    def __init__(
        self,
        path: Path,
        cu_per_hour: float = L4_CU_PER_HOUR,
        max_cu: float = DEFAULT_MAX_CU,
        dry_run: bool = False,
    ):
        self.path = path
        self.cu_per_hour = float(cu_per_hour)
        self.max_cu = float(max_cu)
        self.dry_run = bool(dry_run)
        existing = _read_json(path) or {}
        self.runs: list[dict[str, Any]] = list(existing.get("runs", []))
        self.gpu = existing.get("gpu") or gpu_info()
        self.started_at = _now()

    def used_cu(self) -> float:
        return round(sum(float(r.get("hours", 0.0)) for r in self.runs) * self.cu_per_hour, 3)

    def exceeded(self) -> bool:
        return self.used_cu() >= self.max_cu

    def record(self, stage: str, hours: float, status: str, **extra: Any) -> dict[str, Any]:
        entry = {
            "stage": stage,
            "status": status,
            "hours": round(float(hours), 5),
            "cu": round(float(hours) * self.cu_per_hour, 4),
            "at": _now(),
        }
        entry.update(extra)
        self.runs.append(entry)
        return entry

    def write(self, status: str = "running") -> dict[str, Any]:
        payload = {
            "status": status,
            "updated_at": _now(),
            "started_at": self.started_at,
            "gpu": self.gpu,
            "cu_per_hour": self.cu_per_hour,
            "max_cu": self.max_cu,
            "used_hours": round(sum(float(r.get("hours", 0.0)) for r in self.runs), 5),
            "used_cu": self.used_cu(),
            "budget_table": budget_table(),
            "totals_expected": {
                "l4_hours": round(sum(BUDGET_L4_HOURS.values()), 2),
                "cu": round(sum(BUDGET_L4_HOURS.values()) * self.cu_per_hour, 2),
            },
            "runs": self.runs,
        }
        _write_json(self.path, payload)
        return payload


def check_data() -> dict[str, Any]:
    """Verify dataset row counts and checksums against data/MANIFEST.md."""
    files = {
        "data/tickets/train.jsonl": 2400,
        "data/tickets/eval.jsonl": 600,
        "data/tickets/unlabeled.jsonl": 1200,
    }
    result: dict[str, Any] = {"files": {}, "manifest_present": (ROOT / "data" / "MANIFEST.md").exists()}
    ok = True
    manifest_text = (
        (ROOT / "data" / "MANIFEST.md").read_text(encoding="utf-8")
        if result["manifest_present"]
        else ""
    )
    for rel, expected_rows in files.items():
        path = ROOT / rel
        rows = 0
        if path.exists():
            with path.open("r", encoding="utf-8") as handle:
                rows = sum(1 for line in handle if line.strip())
        digest = hashlib.sha256(path.read_bytes()).hexdigest() if path.exists() else None
        in_manifest = bool(digest and digest in manifest_text)
        file_ok = rows == expected_rows and (in_manifest or not manifest_text)
        ok = ok and file_ok
        result["files"][rel] = {
            "rows": rows,
            "expected_rows": expected_rows,
            "sha256": digest,
            "in_manifest": in_manifest,
            "ok": file_ok,
        }
    result["ok"] = ok
    return result


def _apply_common_overrides(
    cfg: dict[str, Any],
    args: argparse.Namespace,
    model_id: str,
    output_dir: Path,
    *,
    quantize_4bit: bool,
) -> dict[str, Any]:
    cfg = dict(cfg)
    cfg["model_id"] = model_id
    cfg["output_dir"] = str(output_dir)
    cfg["quantize_4bit"] = bool(quantize_4bit)
    cfg.setdefault("dataset_path", "data/tickets/train.jsonl")
    if args.max_steps is not None:
        cfg["max_steps"] = int(args.max_steps)
        cfg.pop("num_train_epochs", None)
    if args.train_limit is not None:
        cfg["limit"] = int(args.train_limit)
        if cfg.get("stage") == "dpo" or "max_tickets" in cfg:
            cfg["max_tickets"] = max(1, int(args.train_limit) // 5)
    if getattr(args, "max_length", None) is not None:
        cfg["max_length"] = int(args.max_length)
    if getattr(args, "train_batch_size", None) is not None:
        cfg["per_device_train_batch_size"] = int(args.train_batch_size)
    if getattr(args, "grad_accum", None) is not None:
        cfg["gradient_accumulation_steps"] = int(args.grad_accum)
    if getattr(args, "no_grad_ckpt", False):
        cfg["gradient_checkpointing"] = False
    if args.bf16 is not None:
        cfg["bf16"] = bool(args.bf16)
    else:
        import torch

        from posttrain.model import cuda_bf16_native

        if torch.cuda.is_available():
            if cuda_bf16_native():
                cfg["bf16"] = True
                cfg.pop("fp16", None)
            else:
                cfg["bf16"] = False
                cfg["fp16"] = True
    return cfg


def resolve_training_config(
    stage: str, args: argparse.Namespace, output_root: Path, base_model_id: str
) -> dict[str, Any]:
    cfg = yaml.safe_load((ROOT / CONFIG_FILES[stage]).read_text(encoding="utf-8")) or {}
    if cfg.get("dataset_path"):
        cfg["dataset_path"] = str(ROOT / cfg["dataset_path"])
    qlora = bool(getattr(args, "qlora", False))
    if stage == "sft":
        return _apply_common_overrides(
            cfg, args, base_model_id, output_root / "sft", quantize_4bit=qlora
        )
    if stage == "dpo":
        prev = output_root / "sft" / "final_model"
        return _apply_common_overrides(
            cfg, args, str(prev), output_root / "sft_dpo", quantize_4bit=qlora
        )
    grpo_init = getattr(args, "grpo_init_model", None)
    prev = Path(grpo_init) if grpo_init else output_root / "sft_dpo" / "final_model"
    return _apply_common_overrides(
        cfg, args, str(prev), output_root / "sft_dpo_grpo", quantize_4bit=qlora
    )


def stage_model_dir(stage: str, args: argparse.Namespace, output_root: Path, base_model_id: str) -> str:
    mapping = {
        "base": base_model_id,
        "sft": str(output_root / "sft" / "final_model"),
        "dpo": str(output_root / "sft_dpo" / "final_model"),
        "grpo": str(output_root / "sft_dpo_grpo" / "final_model"),
    }
    if stage == "quantize":
        for candidate in (
            output_root / "sft_dpo_grpo" / "final_model",
            output_root / "sft_dpo" / "final_model",
            output_root / "sft" / "final_model",
        ):
            if candidate.exists():
                return str(candidate)
        return base_model_id
    return mapping[stage]


def _update_state(path: Path, stage: str, status: str, **extra: Any) -> dict[str, Any]:
    state = _read_json(path) or {}
    stages = state.setdefault("stages", {})
    entry = {"status": status, "updated_at": _now()}
    entry.update(extra)
    stages[stage] = entry
    state["updated_at"] = _now()
    _write_json(path, state)
    return state


def _eval_stage(
    stage: str,
    model_id: str,
    args: argparse.Namespace,
    output_root: Path,
    *,
    quantize_4bit: bool = False,
    force: bool = False,
) -> dict[str, Any]:
    from scripts.eval_stage import evaluate_stage

    report_stage = REPORT_STAGE[stage]
    reports_dir = output_root / "reports"
    report_path = reports_dir / f"{report_stage}.json"
    predictions_path = output_root / "predictions" / f"{report_stage}.jsonl"
    if report_path.exists() and predictions_path.exists() and not force:
        existing = _read_json(report_path) or {}
        return {"stage": report_stage, "skipped": True, "summary": existing}
    tickets_path = ROOT / "data" / "tickets" / "eval.jsonl"
    summary = evaluate_stage(
        report_stage,
        model_id,
        tickets_path,
        predictions_path,
        report_path,
        limit=args.eval_limit,
        max_new_tokens=args.max_new_tokens,
        batch_size=args.eval_batch_size,
        quantize_4bit=quantize_4bit,
        markdown=True,
    )
    return {"stage": report_stage, "skipped": False, "summary": summary}


def _benchmark_report(
    model: Any,
    tokenizer: Any,
    tickets: list[dict[str, Any]],
    *,
    stage: str,
    model_id: str,
    max_new_tokens: int,
    batch_size: int,
) -> dict[str, Any]:
    from posttrain.benchmark import benchmark_throughput

    metrics = benchmark_throughput(
        model,
        tokenizer,
        tickets,
        max_new_tokens=max_new_tokens,
        batch_size=batch_size,
    )
    return {
        "stage": stage,
        "model_id": model_id,
        "quant_method": stage,
        "limit": len(tickets),
        "metrics": metrics,
    }


def _run_quantize(
    args: argparse.Namespace, output_root: Path, force: bool = False
) -> dict[str, Any]:
    import gc

    import torch
    from transformers import AutoTokenizer

    from posttrain.quantize import (
        bnb_config_kwargs,
        build_bnb_config,
        effective_compute_dtype,
        jsonable_bnb_config,
        quantize_bnb,
    )
    from scripts.eval_stage import evaluate_stage, load_eval_model, load_tickets

    report_stage = "quantized"
    source_dir = stage_model_dir("quantize", args, output_root, args.model_id)
    reports_dir = output_root / "reports"
    report_path = reports_dir / f"{report_stage}.json"
    predictions_path = output_root / "predictions" / f"{report_stage}.jsonl"
    bench_path = reports_dir / "benchmark_quantized.json"
    quant_report_path = reports_dir / "quantization.json"
    tickets_path = ROOT / "data" / "tickets" / "eval.jsonl"
    tickets = load_tickets(tickets_path)
    bench_tickets = tickets[: int(args.bench_limit)]
    methods = [m.strip() for m in str(args.quant_methods).split(",") if m.strip()]
    variants: dict[str, dict[str, Any]] = {}
    benchmarks: dict[str, Any] = {}

    if (
        quant_report_path.exists()
        and report_path.exists()
        and predictions_path.exists()
        and not force
    ):
        return {"stage": report_stage, "skipped": True, "summary": _read_json(report_path)}

    # Validate the 4-bit config before loading (imports bitsandbytes).
    if "nf4" in methods:
        _ = build_bnb_config(load_in_4bit=True)
    tokenizer = AutoTokenizer.from_pretrained(source_dir)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    quant_methods = {
        "nf4": {"stage": "quantized", "report": "quantized", "bench": "benchmark_quantized.json"},
        "int8": {"stage": "quantized_int8", "report": "quantized_int8", "bench": "benchmark_quantized_int8.json"},
    }
    summaries: dict[str, Any] = {}
    for method in methods:
        info = quant_methods[method]
        stage = info["stage"]
        q_model = quantize_bnb(source_dir, load_in_4bit=(method == "nf4"))
        summary = evaluate_stage(
            stage,
            source_dir,
            tickets_path,
            output_root / "predictions" / f"{stage}.jsonl",
            reports_dir / f"{stage}.json",
            limit=args.eval_limit,
            max_new_tokens=args.max_new_tokens,
            batch_size=args.eval_batch_size,
            quantize_4bit=(method == "nf4"),
            markdown=True,
            model=q_model,
            tokenizer=tokenizer,
        )
        summaries[method] = summary
        bench_report = _benchmark_report(
            q_model,
            tokenizer,
            bench_tickets,
            stage=method,
            model_id=source_dir,
            max_new_tokens=args.max_new_tokens,
            batch_size=args.bench_batch_size,
        )
        _write_json(reports_dir / info["bench"], bench_report)
        bench = bench_report["metrics"]
        benchmarks[method] = {
            "report_path": str(reports_dir / info["bench"]),
            "n": bench.get("n"),
            "single_request": bench.get("single_request"),
            "batched": bench.get("batched"),
            "tokens_per_s": bench.get("tokens_per_s"),
            "p50_ms": bench.get("p50_ms"),
            "p95_ms": bench.get("p95_ms"),
            "peak_memory_mb": bench.get("peak_memory_mb"),
            "device": bench.get("device"),
            "max_new_tokens": bench.get("max_new_tokens"),
        }
        variants[method] = {
            "method": "bitsandbytes_nf4" if method == "nf4" else "bitsandbytes_int8",
            "eval": {
                "n": summary.get("n"),
                "errors": summary.get("errors"),
                "success_rate": summary.get("success_rate"),
                "tool_selection_accuracy": summary.get("tool_selection_accuracy"),
                "arg_exact_rate": summary.get("arg_exact_rate"),
                "final_answer_ok_rate": summary.get("final_answer_ok_rate"),
                "report_path": str(reports_dir / f"{stage}.json"),
                "predictions_path": str(output_root / "predictions" / f"{stage}.jsonl"),
            },
            "benchmark": benchmarks[method],
        }
        del q_model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # Unquantized reference benchmark on the same tickets (single+batched).
    try:
        ref_model, ref_tok = load_eval_model(source_dir)
        ref_bench = _benchmark_report(
            ref_model,
            ref_tok,
            bench_tickets,
            stage="unquantized",
            model_id=source_dir,
            max_new_tokens=args.max_new_tokens,
            batch_size=args.bench_batch_size,
        )
        _write_json(reports_dir / "benchmark_unquantized.json", ref_bench)
        rb = ref_bench["metrics"]
        benchmarks["unquantized"] = {
            "report_path": str(reports_dir / "benchmark_unquantized.json"),
            "n": rb.get("n"),
            "single_request": rb.get("single_request"),
            "batched": rb.get("batched"),
            "tokens_per_s": rb.get("tokens_per_s"),
            "p50_ms": rb.get("p50_ms"),
            "p95_ms": rb.get("p95_ms"),
            "peak_memory_mb": rb.get("peak_memory_mb"),
            "device": rb.get("device"),
            "max_new_tokens": rb.get("max_new_tokens"),
        }
        del ref_model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception as exc:  # noqa: BLE001 - reference benchmark is supplementary
        benchmarks["unquantized"] = {"error": f"{type(exc).__name__}: {exc}"}

    base_report = _read_json(reports_dir / "sft_dpo_grpo.json")
    delta = None
    reference = "sft_dpo_grpo"
    if not isinstance(base_report, dict):
        base_report = _read_json(reports_dir / "sft.json")
        reference = "sft"
    primary_summary = summaries.get("nf4") or next(iter(summaries.values()), {})
    if isinstance(base_report, dict) and base_report.get("success_rate") is not None:
        base_sr = float(base_report["success_rate"])
        delta = {
            "reference_stage": reference,
            "reference_success_rate": base_sr,
            "quantized_success_rate": primary_summary.get("success_rate"),
            "success_rate_delta": round(
                float(primary_summary.get("success_rate") or 0.0) - base_sr, 6
            ),
        }
    primary_bench = benchmarks.get("nf4") or next(iter(benchmarks.values()), {})
    quant_report = {
        "stage": report_stage,
        "base_model": source_dir,
        "method": "bitsandbytes_nf4",
        "load_in_4bit": True,
        "bnb_config": jsonable_bnb_config(
            bnb_config_kwargs(
                load_in_4bit=True, compute_dtype=effective_compute_dtype("bfloat16")
            )
        ),
        "eval": variants.get("nf4", {}).get("eval", {
            "n": primary_summary.get("n"),
            "errors": primary_summary.get("errors"),
            "success_rate": primary_summary.get("success_rate"),
            "tool_selection_accuracy": primary_summary.get("tool_selection_accuracy"),
            "arg_exact_rate": primary_summary.get("arg_exact_rate"),
            "report_path": str(report_path),
            "predictions_path": str(predictions_path),
        }),
        "accuracy_delta": delta,
        "benchmark": {
            "n": primary_bench.get("n"),
            "tokens_per_s": primary_bench.get("tokens_per_s"),
            "p50_ms": primary_bench.get("p50_ms"),
            "p95_ms": primary_bench.get("p95_ms"),
            "peak_memory_mb": primary_bench.get("peak_memory_mb"),
            "device": primary_bench.get("device"),
            "max_new_tokens": primary_bench.get("max_new_tokens"),
            "single_request": primary_bench.get("single_request"),
            "batched": primary_bench.get("batched"),
            "path": str(bench_path),
        },
        "variants": variants,
        "benchmarks": benchmarks,
        "methods_requested": methods,
        "device": gpu_info(),
        "gguf_export": "optional (scripts/gguf_export.py); see reports/gguf.json if present",
        "updated_at": _now(),
    }
    if delta and "int8" in variants:
        int8_sr = variants["int8"]["eval"].get("success_rate") or 0.0
        delta["int8_success_rate"] = variants["int8"]["eval"].get("success_rate")
        delta["int8_success_rate_delta"] = round(
            float(int8_sr) - float(delta["reference_success_rate"]), 6
        )
    _write_json(quant_report_path, quant_report)
    return {
        "stage": report_stage,
        "skipped": False,
        "summary": primary_summary,
        "quantization": quant_report,
    }


def run_pipeline(args: argparse.Namespace) -> dict[str, Any]:
    output_root = Path(args.output_root)
    if not output_root.is_absolute():
        output_root = ROOT / output_root
    output_root.mkdir(parents=True, exist_ok=True)
    state_path = output_root / "colab_state.json"
    budget_path = Path(args.budget_file) if args.budget_file else output_root / "colab_budget.json"
    tracker = BudgetTracker(
        budget_path,
        cu_per_hour=args.cu_per_hour,
        max_cu=args.max_cu,
        dry_run=args.dry_run,
    )
    base_model_id = args.force_model_id or args.model_id
    plan = build_plan(args)
    results: list[dict[str, Any]] = []
    state = _read_json(state_path) or {"stages": {}}
    state.update({"updated_at": _now(), "output_root": str(output_root), "dry_run": bool(args.dry_run)})
    _write_json(state_path, state)

    for item in plan:
        stage = item["stage"]
        if not item["config_exists"]:
            _update_state(state_path, stage, "failed", error="missing config")
            raise SystemExit(f"missing config for {stage}: {item['config']}")
        if tracker.exceeded():
            _update_state(state_path, stage, "aborted_budget", used_cu=tracker.used_cu())
            tracker.write("budget_exceeded")
            raise SystemExit(
                f"CU budget exceeded: {tracker.used_cu()} >= {tracker.max_cu}"
            )

        if args.dry_run:
            if stage == "base":
                started = time.perf_counter()
                eval_result = _eval_stage(
                    "base",
                    "tiny",
                    args,
                    output_root,
                    quantize_4bit=False,
                    force=True,
                )
                elapsed_h = (time.perf_counter() - started) / 3600.0
                tracker.record(stage, elapsed_h, "dry_run_completed")
                _update_state(
                    state_path,
                    stage,
                    "dry_run_completed",
                    report="reports/base.json",
                    success_rate=eval_result["summary"].get("success_rate"),
                )
                results.append({"stage": stage, "status": "dry_run_completed"})
            else:
                tracker.record(stage, 0.0, "dry_run_planned")
                _update_state(
                    state_path,
                    stage,
                    "dry_run_planned",
                    config=item["config"],
                    expected_l4_hours=item["expected_l4_hours"],
                )
                results.append({"stage": stage, "status": "dry_run_planned"})
            tracker.write("running")
            continue

        started = time.perf_counter()
        try:
            if stage == "base":
                _update_state(state_path, stage, "running", model=base_model_id)
                eval_result = _eval_stage(
                    stage, base_model_id, args, output_root, force=args.force
                )
                summary = eval_result["summary"]
                _update_state(
                    state_path,
                    stage,
                    "completed",
                    model=base_model_id,
                    success_rate=summary.get("success_rate"),
                    skipped=eval_result.get("skipped"),
                )
                results.append(
                    {
                        "stage": stage,
                        "status": "completed",
                        "skipped": eval_result.get("skipped"),
                        "success_rate": summary.get("success_rate"),
                    }
                )
            elif stage in TRAIN_STAGES:
                from posttrain.trainers import run_dpo, run_grpo, run_sft

                cfg = resolve_training_config(stage, args, output_root, base_model_id)
                _update_state(
                    state_path, stage, "training", config=item["config"], model_id=cfg["model_id"]
                )
                if stage == "sft":
                    train_result = run_sft(cfg)
                elif stage == "dpo":
                    train_result = run_dpo(cfg)
                else:
                    train_result = run_grpo(cfg)
                train_state = train_result.get("state", {})
                model_dir = str(Path(cfg["output_dir"]) / "final_model")
                _update_state(
                    state_path,
                    stage,
                    "evaluating",
                    model_dir=model_dir,
                    train_skipped=train_result.get("skipped"),
                )
                eval_result = _eval_stage(
                    stage, model_dir, args, output_root, force=args.force
                )
                summary = eval_result["summary"]
                _update_state(
                    state_path,
                    stage,
                    "completed",
                    model_dir=model_dir,
                    train_skipped=train_result.get("skipped"),
                    train_step=train_state.get("step"),
                    train_loss=train_state.get("train_loss"),
                    success_rate=summary.get("success_rate"),
                )
                results.append(
                    {
                        "stage": stage,
                        "status": "completed",
                        "skipped": eval_result.get("skipped"),
                        "train_skipped": train_result.get("skipped"),
                        "success_rate": summary.get("success_rate"),
                    }
                )
            elif stage == "quantize":
                _update_state(state_path, stage, "running")
                quant_result = _run_quantize(args, output_root, force=args.force)
                summary = quant_result.get("summary") or {}
                _update_state(
                    state_path,
                    stage,
                    "completed",
                    skipped=quant_result.get("skipped"),
                    success_rate=summary.get("success_rate"),
                    report="reports/quantization.json",
                )
                results.append(
                    {
                        "stage": stage,
                        "status": "completed",
                        "skipped": quant_result.get("skipped"),
                        "success_rate": summary.get("success_rate"),
                    }
                )
            tracker.record(stage, (time.perf_counter() - started) / 3600.0, "completed")
            tracker.write("running")
        except BaseException as exc:  # noqa: BLE001 - persist failure state
            elapsed_h = (time.perf_counter() - started) / 3600.0
            tracker.record(stage, elapsed_h, "failed", error=f"{type(exc).__name__}: {exc}")
            tracker.write("failed")
            _update_state(
                state_path, stage, "failed", error=f"{type(exc).__name__}: {exc}"
            )
            raise

    budget = tracker.write("dry_run" if args.dry_run else "completed")
    state = _read_json(state_path) or {}
    state["completed_at"] = _now()
    _write_json(state_path, state)
    payload = {
        "status": "ok",
        "dry_run": bool(args.dry_run),
        "stages": results,
        "used_cu": budget["used_cu"],
        "max_cu": budget["max_cu"],
        "output_root": str(output_root),
        "state_path": str(state_path),
        "budget_path": str(budget_path),
    }
    if args.drive_dir and Path(args.drive_dir).resolve() != output_root.resolve():
        drive = Path(args.drive_dir)
        drive.mkdir(parents=True, exist_ok=True)
        for name in ("reports", "predictions"):
            src = output_root / name
            if src.exists():
                shutil.copytree(src, drive / name, dirs_exist_ok=True)
        for name in ("colab_state.json", "colab_budget.json"):
            src = output_root / name
            if src.exists():
                shutil.copy2(src, drive / name)
        payload["drive_dir"] = str(drive)
    return payload


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=["all", *STAGES], default="all")
    parser.add_argument("--model-id", default="Qwen/Qwen3-1.7B")
    parser.add_argument("--force-model-id", default=None, help="override primary model id")
    parser.add_argument(
        "--grpo-init-model",
        default=None,
        help="override model_id for GRPO stage (e.g. start directly from SFT)",
    )
    parser.add_argument("--output-root", default="artifacts/colab")
    parser.add_argument("--drive-dir", default=None)
    parser.add_argument("--budget-file", default=None)
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--train-limit", "--limit", dest="train_limit", type=int, default=None)
    parser.add_argument("--eval-limit", type=int, default=None)
    parser.add_argument("--eval-batch-size", type=int, default=8)
    parser.add_argument("--bench-limit", type=int, default=50)
    parser.add_argument("--bench-batch-size", type=int, default=8)
    parser.add_argument("--quant-methods", default="nf4,int8")
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--cu-per-hour", type=float, default=L4_CU_PER_HOUR)
    parser.add_argument("--max-cu", type=float, default=DEFAULT_MAX_CU)
    parser.add_argument("--bf16", action="store_true", default=None)
    parser.add_argument("--max-length", type=int, default=None)
    parser.add_argument("--train-batch-size", type=int, default=None)
    parser.add_argument("--grad-accum", type=int, default=None)
    parser.add_argument("--no-grad-ckpt", action="store_true")
    parser.add_argument(
        "--qlora",
        action="store_true",
        help="train with 4-bit NF4 QLoRA (default: 16-bit LoRA for reliable merge on T4/L4)",
    )
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--dry-list", action="store_true")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--check-data", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.dry_list:
        payload = {
            "stages": [
                {
                    "stage": stage,
                    "config": CONFIG_FILES.get(stage),
                    "config_exists": (ROOT / CONFIG_FILES[stage]).exists()
                    if stage in CONFIG_FILES
                    else True,
                    "expected_l4_hours": BUDGET_L4_HOURS[stage],
                    "expected_cu": round(BUDGET_L4_HOURS[stage] * L4_CU_PER_HOUR, 2),
                }
                for stage in STAGES
            ],
            "budget_table": budget_table(),
            "cu_per_hour": L4_CU_PER_HOUR,
            "default_max_cu": DEFAULT_MAX_CU,
            "model": CONFIG_FILES["model"],
        }
        print("COLAB_PLAN " + json.dumps(payload, sort_keys=True))
        return 0
    if args.check_data:
        result = check_data()
        print("COLAB_DATA " + json.dumps(result, sort_keys=True))
        return 0 if result["ok"] else 2
    payload = run_pipeline(args)
    print("COLAB_STAGE_RESULT " + json.dumps(payload, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
