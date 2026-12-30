#!/usr/bin/env python3
"""Generate comparison/reward/throughput reports and README from reports/*.json.

Every metric written to README.md and reports/comparison.md comes from a JSON
file under reports/ (stage reports, project_a_reference.json,
compute_budget.json, dataset_reference.json, environment_reference.json,
method_reference.json, pipeline-evidence.json, colab_status.json, or
quantization/telemetry reports). `--check` re-verifies that invariant, checks
pending rows carry no accuracy numbers, and checks all required stages/rows.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"

STAGE_ROWS = (
    ("B0", "base", "Qwen3-1.7B base", "base.json"),
    ("B1", "sft", "+ LoRA SFT", "sft.json"),
    ("B2", "sft_dpo", "+ DPO", "sft_dpo.json"),
    ("B3", "sft_dpo_grpo", "+ GRPO (verifiable reward)", "sft_dpo_grpo.json"),
    ("B4", "quantized", "B3 merged, NF4 4-bit", "quantized.json"),
)
PENDING = "PENDING (not run)"
PROJECT_A_NAMES = (
    "Apple FM zero-shot",
    "Apple FM few-shot",
    "Hybrid routing",
    "Distilled Core ML classifier",
)


def load_json(path: Path) -> Any:
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return None


def pct(value: Any) -> str:
    if value is None:
        return "n/a"
    return f"{float(value) * 100.0:.1f}%"


def ms(value: Any) -> str:
    if value is None:
        return "n/a"
    return f"{float(value):.1f}"


def num(value: Any, digits: int = 1) -> str:
    if value is None:
        return "n/a"
    return f"{float(value):.{digits}f}"


def stage_reports(reports_dir: Path) -> dict[str, dict[str, Any] | None]:
    return {
        name: load_json(reports_dir / filename)
        for _, name, _, filename in STAGE_ROWS
    }


def _ablation_table_lines(ablation: dict[str, Any]) -> list[str]:
    stages = ablation.get("stages") or {}
    rows = (
        ("sft", "SFT (ablation init)"),
        ("sft_grpo", "SFT → GRPO (skip DPO)"),
        ("quantized_nf4", "SFT → GRPO + NF4 (4-bit)"),
        ("quantized_int8", "SFT → GRPO + INT8 (LLM.int8)"),
    )
    lines = [
        "| Stage | Status | N | Errors | Success | Tool Sel. | Arg Exact | Final Answer "
        "| Abstain Recall | False Esc. | Halluc. Call | p50 (ms) | p95 (ms) |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for key, label in rows:
        st = stages.get(key)
        if not isinstance(st, dict):
            continue
        lines.append(
            "| {label} | measured | {n} | {err} | {sr} | {tool} | {arg} | {fa} "
            "| {abst} | {fe} | {hal} | {p50} | {p95} |".format(
                label=label,
                n=st.get("n", "n/a"),
                err=st.get("errors", "n/a"),
                sr=pct(st.get("success_rate")),
                tool=pct(st.get("tool_selection_accuracy")),
                arg=pct(st.get("arg_exact_rate")),
                fa=pct(st.get("final_answer_ok_rate")),
                abst=pct(st.get("abstention_recall")),
                fe=pct(st.get("false_escalation_rate")),
                hal=pct(st.get("hallucinated_call_rate")),
                p50=ms(st.get("p50_ms")),
                p95=ms(st.get("p95_ms")),
            )
        )
    return lines


def _ablation_takeaway(ablation: dict[str, Any]) -> str:
    stages = ablation.get("stages") or {}
    deltas = ablation.get("comparison_deltas") or {}
    tel = ablation.get("grpo_telemetry") or {}
    sft_grpo = stages.get("sft_grpo") or {}
    ref_b3 = ablation.get("reference_b3_success_rate")
    delta_vs_b3 = deltas.get("sft_grpo_vs_dpo_grpo_success_delta")
    changed_sft = deltas.get("changed_tool_calls_sft_vs_grpo")
    changed_int8 = deltas.get("changed_tool_calls_grpo_vs_int8")
    below_max = deltas.get("rollouts_below_max_reward")
    tel_n = tel.get("n")
    tel_total = tel.get("mean_total")
    return (
        f"Skipping DPO preserves {pct(sft_grpo.get('success_rate'))} success "
        f"({sft_grpo.get('errors')} errors) vs {pct(ref_b3)} for B3 "
        f"(`sft_dpo_grpo`, delta +{pct(delta_vs_b3)}). "
        f"All {tel_n} multi-turn GRPO rollouts hit the max reward {num(tel_total, 1)} "
        f"({below_max} below max; {changed_sft} changed tool calls vs SFT), showing "
        f"in-distribution reward saturation; on the clean checkpoint, INT8 shifted "
        f"{changed_int8} borderline tool calls (see `reports/ablation_sft_grpo.json`)."
    )


def build_comparison_md(reports_dir: Path) -> str:
    reports = stage_reports(reports_dir)
    ref = load_json(reports_dir / "project_a_reference.json") or {}
    ablation = load_json(reports_dir / "ablation_sft_grpo.json")
    lines = [
        "# Final Comparison — Project B vs Project A (600-ticket eval set)",
        "",
        "Generated by `scripts/make_reports.py` from `reports/*.json`. Real numbers only;",
        "stages without a stage report are marked **PENDING** and carry no accuracy numbers.",
        "Project A baselines come from `reports/project_a_reference.json` (source:",
        "Project A `reports/final-comparison.md`, same 600-ticket eval set).",
        "",
        "## Project B stages",
        "",
        "| ID | Stage | Status | N | Success | Tool Sel. | Arg Exact | Final Answer "
        "| Abstain Recall | False Esc. | Halluc. Call | p50 (ms) | p95 (ms) |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for stage_id, name, desc, _filename in STAGE_ROWS:
        report = reports.get(name)
        if not isinstance(report, dict):
            lines.append(
                f"| {stage_id} | {name} {desc} | {PENDING} | — | — | — | — | — | — | — | — | — | — |"
            )
            continue
        lines.append(
            "| {id} | {name} {desc} | measured | {n} | {sr} | {tool} | {arg} | {fa} "
            "| {abst} | {fe} | {hal} | {p50} | {p95} |".format(
                id=stage_id,
                name=name,
                desc=desc,
                n=report.get("n", "n/a"),
                sr=pct(report.get("success_rate")),
                tool=pct(report.get("tool_selection_accuracy")),
                arg=pct(report.get("arg_exact_rate")),
                fa=pct(report.get("final_answer_ok_rate")),
                abst=pct(report.get("abstention_recall")),
                fe=pct(report.get("false_escalation_rate")),
                hal=pct(report.get("hallucinated_call_rate")),
                p50=ms(report.get("p50_ms")),
                p95=ms(report.get("p95_ms")),
            )
        )
    lines += [
        "",
        "Notes: B0–B4 share the same ticket set, tool simulator, parser and `eval/metrics.py` "
        "as Project A. Eval latency for B0–B4 is end-to-end tool-loop latency from the "
        "Colab run; when batched generation is used, `p50_ms`/`p95_ms` are amortized "
        "per-ticket batch latency, while `reports/throughput.md` reports single-request "
        "benchmark latency.",
        "",
        "## Project A reference rows",
        "",
        "| Config | Success | Tool Sel. | Arg Exact | Final Answer | Abstain Recall "
        "| False Esc. | p50 (ms) | p95 (ms) | Notes |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    ref_rows = {row.get("id"): row for row in ref.get("rows", [])}
    for row_id in ("A-zero-shot", "A-few-shot"):
        row = ref_rows.get(row_id, {})
        lines.append(
            f"| {row.get('name', row_id)} | {pct(row.get('success_rate'))} "
            f"| {pct(row.get('tool_selection_accuracy'))} | {pct(row.get('arg_exact_rate'))} "
            f"| {pct(row.get('final_answer_ok_rate'))} | {pct(row.get('abstention_recall'))} "
            f"| {pct(row.get('false_escalation_rate'))} | {ms(row.get('p50_ms'))} "
            f"| {ms(row.get('p95_ms'))} | Foundation Model on-device |"
        )
    hybrid = ref_rows.get("A-hybrid-routing", {})
    lines.append(
        f"| {hybrid.get('name', 'Hybrid routing')} | {pct(hybrid.get('success_rate'))} "
        f"| n/a | n/a | n/a | n/a | n/a | n/a | n/a "
        f"| coverage {pct(hybrid.get('coverage'))}, fast-route {pct(hybrid.get('fast_success_rate'))}, "
        f"mean latency {ms(hybrid.get('mean_latency_ms'))} ms |"
    )
    clf = ref_rows.get("A-classifier-coreml", {})
    lines.append(
        f"| {clf.get('name', 'Distilled Core ML classifier')} "
        f"| {pct(clf.get('gold_accuracy'))} gold / {pct(clf.get('pseudo_accuracy'))} pseudo "
        f"| n/a | n/a | n/a | n/a | n/a | {ms(clf.get('int8_p50_ms'))} "
        f"| {ms(clf.get('int8_p95_ms'))} "
        f"| int8 Core ML; gold macro-F1 {clf.get('gold_macro_f1', 'n/a')}; size {clf.get('size_mb', 'n/a')} MB |"
    )
    measured = [name for name, rep in reports.items() if isinstance(rep, dict)]
    lines += ["", "## Summary", ""]
    if not measured:
        lines.append(
            "**Status: PENDING** — none of the Project B GPU stages (B0–B4) has a completed "
            "report yet. See `reports/colab-status.md` and the Colab runbook for the exact "
            "commands. The pipeline is verified locally by the CPU test suite and the labeled "
            "synthetic tiny dry run (`reports/tiny-dry-run.json`); no accuracy is fabricated."
        )
    else:
        parts = []
        for name, rep in reports.items():
            if isinstance(rep, dict):
                parts.append(f"{name}: {pct(rep.get('success_rate'))} success")
        lines.append(
            "Measured Project B stages: " + "; ".join(parts) + ". "
            "Compare against Apple FM zero-shot and few-shot rows above."
        )
    if isinstance(ablation, dict):
        lines += [
            "",
            "## Follow-up ablation: SFT → multi-turn GRPO (skipping DPO)",
            "",
            f"Run `{ablation.get('kernel', 'arvido/toolcall-posttrain-sft-grpo')}` on "
            f"{ablation.get('gpu', 'Tesla T4')} ({num(ablation.get('elapsed_minutes'), 2)} min / "
            f"{num(ablation.get('elapsed_hours'), 2)} GPU-hours, {num(ablation.get('used_cu'), 3)} CU billed). "
            "Source: `reports/ablation_sft_grpo.json`.",
            "",
        ]
        lines += _ablation_table_lines(ablation)
        lines += ["", _ablation_takeaway(ablation)]
    lines.append("")
    return "\n".join(lines)


def build_reward_md(reports_dir: Path) -> str:
    method = load_json(reports_dir / "method_reference.json") or {}
    telemetry = load_json(reports_dir / "grpo_telemetry.json")
    weights = method.get("reward_weights", {})
    penalties = method.get("reward_penalties", {})
    lines = [
        "# Reward Hacking Telemetry — GRPO",
        "",
        "Reward definition (`posttrain/reward.py`, `reports/method_reference.json`):",
        "",
        "```",
        "R = 1.0 * valid_call + 0.5 * tool_name_exact + 1.0 * args_exact",
        "    + 0.5 * facts_complete + 0.2 * format_ok - shaping_penalties",
        "```",
        "",
        "| Component | Weight |",
        "| --- | --- |",
    ]
    for key in ("valid_call", "tool_name_exact", "args_exact", "facts_complete", "format_ok"):
        lines.append(f"| {key} | {num(weights.get(key), 1)} |")
    lines += [
        "",
        "| Penalty | Value |",
        "| --- | --- |",
    ]
    for key, value in penalties.items():
        lines.append(f"| {key} | {num(value, 1)} |")
    lines += [
        "",
        f"Limits: max calls {method.get('max_calls', 'n/a')}, max reply tokens "
        f"{method.get('max_reply_tokens', 'n/a')}.",
        "",
        "## GRPO training telemetry",
        "",
    ]
    if not isinstance(telemetry, dict) or not telemetry.get("n"):
        lines += [
            "**Status: PENDING** — GRPO stage has not reported telemetry yet.",
            "",
            "When GRPO runs, `posttrain/trainers.py::make_grpo_reward` logs one compact row per",
            "scored completion to `<output_dir>/reward_telemetry.jsonl` and stores aggregated",
            "metrics in `state.json[reward_telemetry]`: tool-call rate, invalid-JSON rate,",
            "empty-call rate, mean response tokens, and mean of every reward component.",
            "Unit tests cover the reward edge cases and metrics aggregation; no numbers are",
            "fabricated while the stage is pending.",
            "",
        ]
        return "\n".join(lines)
    lines += [
        "| Metric | Value |",
        "| --- | --- |",
        f"| scored completions (n) | {telemetry.get('n')} |",
        f"| tool-call rate | {pct(telemetry.get('tool_call_rate'))} |",
        f"| invalid-JSON rate | {pct(telemetry.get('invalid_json_rate'))} |",
        f"| empty-call rate | {pct(telemetry.get('empty_call_rate'))} |",
        f"| mean response tokens | {num(telemetry.get('mean_response_tokens'))} |",
    ]
    for key in ("valid_call", "tool_name_exact", "args_exact", "facts_complete", "format_ok", "penalties", "total"):
        lines.append(f"| mean {key} | {num(telemetry.get(f'mean_{key}'), 3)} |")
    if float(telemetry.get("mean_facts_complete") or 0.0) > 0.0:
        lines += [
            "",
            "Interpretation: multi-turn GRPO (`make_multiturn_rollout`) samples the tool-call turn, "
            "executes the simulated tool, masks tool-result tokens via `env_mask`, and samples the "
            f"final answer so `facts_complete` is scored directly during rollouts (mean "
            f"{num(telemetry.get('mean_facts_complete'), 3)} across {telemetry.get('n')} scored "
            "completions). Tool-call rate, invalid-JSON rate, empty-call rate and response length "
            "are the live reward-hacking signals.",
            "",
        ]
    else:
        lines += [
            "",
            "Interpretation / limitation: GRPO reward callables score single-turn completions",
            "(the assistant tool-call turn), so `facts_complete` and `final_answer` cannot be earned",
            "during rollouts — hence mean facts_complete 0.000 while the full two-turn eval loop",
            "reaches the success rate in `reports/final-comparison.md`. Tool-call rate, invalid-JSON",
            "rate, empty-call rate and length are the live reward-hacking signals; component means",
            "show the policy mostly maximizes tool-name/args/format rewards without spamming calls.",
            "",
        ]
    dpo_rep = load_json(reports_dir / "sft_dpo.json")
    grpo_rep = load_json(reports_dir / "sft_dpo_grpo.json")
    if isinstance(dpo_rep, dict) and isinstance(grpo_rep, dict):
        lines += [
            "Held-out eval agreement (full two-turn loop, 600 tickets): SFT+DPO "
            f"{pct(dpo_rep.get('success_rate'))} success / "
            f"{pct(dpo_rep.get('hallucinated_call_rate'))} hallucinated-call rate → SFT+DPO+GRPO "
            f"{pct(grpo_rep.get('success_rate'))} success / "
            f"{pct(grpo_rep.get('hallucinated_call_rate'))} hallucinated-call rate; "
            f"tool selection {pct(grpo_rep.get('tool_selection_accuracy'))}, "
            f"arg exact {pct(grpo_rep.get('arg_exact_rate'))}. "
            "No reward collapse or hallucinated-call surge was observed in training telemetry.",
            "",
        ]
    ablation = load_json(reports_dir / "ablation_sft_grpo.json")
    if isinstance(ablation, dict) and isinstance(ablation.get("grpo_telemetry"), dict):
        atel = ablation["grpo_telemetry"]
        deltas = ablation.get("comparison_deltas") or {}
        sft_grpo = (ablation.get("stages") or {}).get("sft_grpo") or {}
        lines += [
            "## Follow-up ablation telemetry (SFT → GRPO, skipping DPO)",
            "",
            f"Run `{ablation.get('kernel', 'arvido/toolcall-posttrain-sft-grpo')}` "
            "(source: `reports/ablation_sft_grpo.json`):",
            "",
            "| Metric | Value |",
            "| --- | --- |",
            f"| scored completions (n) | {atel.get('n')} |",
            f"| tool-call rate | {pct(atel.get('tool_call_rate'))} |",
            f"| invalid-JSON rate | {pct(atel.get('invalid_json_rate'))} |",
            f"| empty-call rate | {pct(atel.get('empty_call_rate'))} |",
            f"| mean response tokens | {num(atel.get('mean_response_tokens'))} |",
        ]
        for key in ("valid_call", "tool_name_exact", "args_exact", "facts_complete", "format_ok", "penalties", "total"):
            lines.append(f"| mean {key} | {num(atel.get(f'mean_{key}'), 3)} |")
        lines += [
            f"| rollouts below max reward | {deltas.get('rollouts_below_max_reward')} |",
            f"| changed tool calls vs SFT | {deltas.get('changed_tool_calls_sft_vs_grpo')} |",
            "",
            "Interpretation: starting directly from a strong SFT checkpoint saturated the "
            f"verifiable reward on every rollout (mean total {num(atel.get('mean_total'), 3)}, "
            f"mean facts_complete {num(atel.get('mean_facts_complete'), 3)}, "
            f"{deltas.get('rollouts_below_max_reward')} rollouts below max across {atel.get('n')} "
            "completions). With zero reward variance inside each group, GRPO made "
            f"{deltas.get('changed_tool_calls_sft_vs_grpo')} changed tool calls and preserved "
            f"{pct(sft_grpo.get('success_rate'))} held-out success ({sft_grpo.get('errors')} errors). "
            "Further gains beyond SFT would require harder or out-of-distribution training prompts.",
            "",
        ]
    return "\n".join(lines)


def build_throughput_md(reports_dir: Path) -> str:
    quant = load_json(reports_dir / "quantization.json")
    lines = [
        "# Quantization and Throughput",
        "",
        "Generated from `reports/quantization.json` (NF4 bitsandbytes evaluation + benchmark).",
        "",
    ]
    if not isinstance(quant, dict):
        lines += [
            "**Status: PENDING** — quantized stage (B4) has not been run yet.",
            "",
            "Planned measurement: load the merged final model with bitsandbytes NF4, re-run the",
            "600-ticket eval into `reports/quantized.json`, measure accuracy delta vs the",
            "unquantized stage, and benchmark tokens/s, p50/p95 latency and peak GPU memory",
            "with `scripts/benchmark.py` (`reports/benchmark_quantized.json`). Code paths are",
            "covered by mock-based unit tests (`tests/test_quantize_benchmark.py`).",
            "",
        ]
        return "\n".join(lines)
    bnb = quant.get("bnb_config", {})
    bench = quant.get("benchmark", {})
    delta = quant.get("accuracy_delta") or {}
    ev = quant.get("eval", {})
    lines += [
        f"- Method: `{quant.get('method', 'n/a')}` on `{quant.get('base_model', 'n/a')}`",
        f"- bnb config: 4-bit={bnb.get('load_in_4bit')}, quant_type={bnb.get('bnb_4bit_quant_type')}, "
        f"double_quant={bnb.get('bnb_4bit_use_double_quant')}",
        f"- Device: {quant.get('device', {}).get('device')}",
        "",
        "## Accuracy delta",
        "",
        "| Metric | Value |",
        "| --- | --- |",
        f"| eval n | {ev.get('n')} |",
        f"| quantized errors | {ev.get('errors', 'n/a')} |",
        f"| quantized success | {pct(ev.get('success_rate'))} |",
        f"| quantized tool selection | {pct(ev.get('tool_selection_accuracy'))} |",
        f"| quantized arg exact | {pct(ev.get('arg_exact_rate'))} |",
    ]
    if delta:
        lines += [
            f"| reference stage | {delta.get('reference_stage')} |",
            f"| reference success | {pct(delta.get('reference_success_rate'))} |",
            f"| success delta (quantized - reference) | {pct(delta.get('success_rate_delta'))} |",
        ]
    lines += [
        "",
        "## Throughput benchmark (single-request greedy generation)",
        "",
        "| Metric | Value |",
        "| --- | --- |",
        f"| tickets benchmarked | {bench.get('n')} |",
        f"| tokens/s | {num(bench.get('tokens_per_s'), 3)} |",
        f"| p50 latency (ms) | {num(bench.get('p50_ms'), 3)} |",
        f"| p95 latency (ms) | {num(bench.get('p95_ms'), 3)} |",
        f"| peak GPU memory (MB) | {num(bench.get('peak_memory_mb'), 2)} |",
        f"| max new tokens | {bench.get('max_new_tokens')} |",
        "",
    ]
    variants = quant.get("variants") or {}
    benchmarks = quant.get("benchmarks") or {}
    if variants or benchmarks:
        lines += [
            "## Unquantized vs INT8 vs NF4 comparison",
            "",
            "| Variant | Success | Delta vs B3 | Errors | Single tok/s (p50 ms) | Batched tok/s (p50 ms) | Peak VRAM bs=1 / bs=8 (MB) |",
            "| --- | --- | --- | --- | --- | --- | --- |",
        ]
        ref_sr = delta.get("reference_success_rate")
        for key, label in (("unquantized", "Unquantized (fp16)"), ("int8", "INT8 (LLM.int8)"), ("nf4", "NF4 (4-bit)")):
            b = benchmarks.get(key) or (variants.get(key, {}).get("benchmark") if key in variants else None)
            if not isinstance(b, dict) or b.get("error"):
                continue
            ev_v = variants.get(key, {}).get("eval") if key in variants else None
            if key == "unquantized":
                ref_rep = load_json(reports_dir / f"{delta.get('reference_stage', 'sft_dpo_grpo')}.json") or {}
                sr_str = pct(ref_sr)
                delta_str = "—"
                err_str = str(ref_rep.get("errors", "n/a"))
            elif isinstance(ev_v, dict):
                sr_str = pct(ev_v.get("success_rate"))
                d_val = (float(ev_v["success_rate"]) - float(ref_sr)) if ref_sr is not None and ev_v.get("success_rate") is not None else None
                delta_str = f"{d_val * 100.0:+.1f} pts" if d_val is not None else "n/a"
                err_str = str(ev_v.get("errors", "n/a"))
            else:
                sr_str, delta_str, err_str = "n/a", "n/a", "n/a"
            sr_b = b.get("single_request") or {}
            bt_b = b.get("batched") or {}
            single_str = f"{num(sr_b.get('tokens_per_s', b.get('tokens_per_s')), 2)} ({num(sr_b.get('p50_ms', b.get('p50_ms')), 1)})"
            batch_str = f"{num(bt_b.get('tokens_per_s'), 2)} ({num(bt_b.get('p50_ms'), 1)})" if bt_b else "n/a"
            mem_str = f"{num(sr_b.get('peak_memory_mb', b.get('peak_memory_mb')), 1)} / {num(bt_b.get('peak_memory_mb'), 1)}" if bt_b else num(b.get("peak_memory_mb"), 1)
            lines.append(f"| {label} | {sr_str} | {delta_str} | {err_str} | {single_str} | {batch_str} | {mem_str} |")
        lines.append("")
    ablation = load_json(reports_dir / "ablation_sft_grpo.json")
    if isinstance(ablation, dict) and isinstance(ablation.get("benchmarks"), dict):
        astages = ablation.get("stages") or {}
        abenches = ablation["benchmarks"]
        aref_sr = (astages.get("sft_grpo") or {}).get("success_rate")
        lines += [
            "## Clean-checkpoint quantization (SFT → GRPO ablation, skipping DPO)",
            "",
            "Source: `reports/ablation_sft_grpo.json` (`arvido/toolcall-posttrain-sft-grpo`).",
            "",
            "| Variant | Success | Delta vs SFT→GRPO | Errors | Single tok/s (p50 ms) | Batched tok/s (p50 ms) | Peak VRAM bs=1 / bs=8 (MB) |",
            "| --- | --- | --- | --- | --- | --- | --- |",
        ]
        for key, label, stage_key in (
            ("unquantized", "Unquantized (fp16)", "sft_grpo"),
            ("int8", "INT8 (LLM.int8)", "quantized_int8"),
            ("nf4", "NF4 (4-bit)", "quantized_nf4"),
        ):
            b_wrap = abenches.get(key) or {}
            b = b_wrap.get("metrics") if isinstance(b_wrap, dict) else None
            st = astages.get(stage_key) or {}
            if not isinstance(b, dict):
                continue
            sr_val = st.get("success_rate")
            sr_str = pct(sr_val)
            if key == "unquantized":
                delta_str = "—"
            elif aref_sr is not None and sr_val is not None:
                delta_str = f"{(float(sr_val) - float(aref_sr)) * 100.0:+.1f} pts"
            else:
                delta_str = "n/a"
            err_str = str(st.get("errors", "n/a"))
            sr_b = b.get("single_request") or {}
            bt_b = b.get("batched") or {}
            single_str = f"{num(sr_b.get('tokens_per_s', b.get('tokens_per_s')), 2)} ({num(sr_b.get('p50_ms', b.get('p50_ms')), 1)})"
            batch_str = f"{num(bt_b.get('tokens_per_s'), 2)} ({num(bt_b.get('p50_ms'), 1)})" if bt_b else "n/a"
            mem_str = f"{num(sr_b.get('peak_memory_mb', b.get('peak_memory_mb')), 1)} / {num(bt_b.get('peak_memory_mb'), 1)}" if bt_b else num(b.get("peak_memory_mb"), 1)
            lines.append(f"| {label} | {sr_str} | {delta_str} | {err_str} | {single_str} | {batch_str} | {mem_str} |")
        esc_fp16 = ((astages.get("sft_grpo") or {}).get("per_category") or {}).get("escalation")
        esc_int8 = ((astages.get("quantized_int8") or {}).get("per_category") or {}).get("escalation")
        changed_int8 = (ablation.get("comparison_deltas") or {}).get("changed_tool_calls_grpo_vs_int8")
        lines += [
            "",
            f"Note: INT8 changed {changed_int8} tool calls relative to fp16, flipping borderline "
            f"`escalation` predictions ({pct(esc_fp16)} → {pct(esc_int8)}); treat the INT8 gain "
            "as greedy quantization/tie-breaking variance on this synthetic slice rather than a "
            "general accuracy improvement.",
            "",
        ]
    lines += [
        "## Notes / limitations",
        "",
        "- bitsandbytes NF4 is a CUDA-only path locally; unit tests validate the config kwargs",
        "  and save flow with mocks, and the real measurement requires a GPU runtime.",
        "- GGUF export is optional (`scripts/export_gguf.sh`) and not part of the reported delta.",
        "- Eval latency in stage reports may be amortized over batched generation; the",
        "  benchmark above measures one request at a time.",
        "",
    ]
    return "\n".join(lines)


def _project_b_table_lines(reports_dir: Path) -> list[str]:
    reports = stage_reports(reports_dir)
    lines = [
        "| ID | Stage | Status | N | Success | Tool Sel. | Arg Exact | Final Answer "
        "| Abstain Recall | False Esc. | Halluc. Call | p50 (ms) | p95 (ms) |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for stage_id, name, desc, _filename in STAGE_ROWS:
        report = reports.get(name)
        if not isinstance(report, dict):
            lines.append(
                f"| {stage_id} | {name} {desc} | {PENDING} | — | — | — | — | — | — | — | — | — | — |"
            )
            continue
        lines.append(
            "| {id} | {name} {desc} | measured | {n} | {sr} | {tool} | {arg} | {fa} "
            "| {abst} | {fe} | {hal} | {p50} | {p95} |".format(
                id=stage_id,
                name=name,
                desc=desc,
                n=report.get("n", "n/a"),
                sr=pct(report.get("success_rate")),
                tool=pct(report.get("tool_selection_accuracy")),
                arg=pct(report.get("arg_exact_rate")),
                fa=pct(report.get("final_answer_ok_rate")),
                abst=pct(report.get("abstention_recall")),
                fe=pct(report.get("false_escalation_rate")),
                hal=pct(report.get("hallucinated_call_rate")),
                p50=ms(report.get("p50_ms")),
                p95=ms(report.get("p95_ms")),
            )
        )
    return lines


def build_readme(reports_dir: Path) -> str:
    reports = stage_reports(reports_dir)
    ref = load_json(reports_dir / "project_a_reference.json") or {}
    budget = load_json(reports_dir / "compute_budget.json") or {}
    dataset = load_json(reports_dir / "dataset_reference.json") or {}
    method = load_json(reports_dir / "method_reference.json") or {}
    evidence = load_json(reports_dir / "pipeline-evidence.json") or {}
    colab = load_json(reports_dir / "colab_status.json") or {}
    quant = load_json(reports_dir / "quantization.json")
    ablation = load_json(reports_dir / "ablation_sft_grpo.json")
    measured = [name for name, rep in reports.items() if isinstance(rep, dict)]
    pending = [name for name, rep in reports.items() if not isinstance(rep, dict)]
    lines = [
        "# Project B — Post-Training a Small Open LLM for Support Tool-Calling",
        "",
        "Companion to Project A (on-device Apple Foundation Model / Core ML support agent).",
        "Project B trains `Qwen/Qwen3-1.7B` with the standard post-training stack — LoRA/QLoRA",
        "SFT, DPO, then GRPO with a verifiable reward — and evaluates every stage on the same",
        "600-ticket eval set using Project A's `eval/metrics.py` and `eval/report.py` unchanged.",
        "",
        "**Honesty policy:** every metric below is generated from `reports/*.json`; stages",
        "without a run report are marked **PENDING** and carry no numbers. The tiny CPU dry run",
        "(`reports/tiny-dry-run.json`) is synthetic and is never presented as a benchmark result.",
        "",
    ]
    if colab:
        if float(colab.get("used_cu") or 0.0) == 0.0 and "kaggle" in str(colab.get("platform", "")).lower():
            lines.append(
                f"GPU run status: **{colab.get('status', 'unknown')}** on {colab.get('gpu', 'n/a')} "
                f"({colab.get('platform', 'Kaggle')}): {num(colab.get('used_hours'), 2)} GPU-hours "
                f"on free weekly quota ({num(colab.get('used_cu'), 3)} CU billed). "
                "Details: `reports/colab-status.md`."
            )
        else:
            lines.append(
                f"Colab run status: **{colab.get('status', 'unknown')}** on {colab.get('gpu', 'n/a')} "
                f"({colab.get('platform', 'Colab')}): {num(colab.get('used_hours'), 2)} GPU-hours = "
                f"{num(colab.get('used_cu'), 3)} CU at {num(colab.get('cu_per_hour'), 1)} CU/hour "
                f"(hard stop {num(colab.get('max_cu'), 0)} CU). Details: `reports/colab-status.md`."
            )
        lines.append("")
    if measured:
        lines.append(
            "Measured GPU stages: " + ", ".join(measured)
            + (". Pending stages: " + ", ".join(pending) + "." if pending else ".")
        )
    else:
        lines.append(
            "GPU stage status: **PENDING** — none of B0–B4 has a completed GPU report yet. "
            "See `reports/colab-status.md` for status, exact commands and the CU budget."
        )
    lines += [
        "",
        "## Results (600-ticket eval set)",
        "",
        "Full comparison with Project A baselines: `reports/final-comparison.md` (also `reports/comparison.md`).",
        "",
    ]
    lines += _project_b_table_lines(reports_dir)
    if isinstance(ablation, dict):
        lines += [
            "",
            _ablation_takeaway(ablation),
            "",
            "### Follow-up ablation: SFT → multi-turn GRPO (skipping DPO)",
            "",
        ]
        lines += _ablation_table_lines(ablation)
    lines += [
        "",
        "Project A reference rows (same 600-ticket eval, from `reports/project_a_reference.json`):",
        "",
        "| Config | Success | Tool Sel. | Arg Exact | Final Answer | Abstain Recall "
        "| False Esc. | p50 (ms) | p95 (ms) |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    ref_rows = {row.get("id"): row for row in ref.get("rows", [])}
    for row_id in ("A-zero-shot", "A-few-shot"):
        row = ref_rows.get(row_id, {})
        lines.append(
            f"| {row.get('name', row_id)} | {pct(row.get('success_rate'))} "
            f"| {pct(row.get('tool_selection_accuracy'))} | {pct(row.get('arg_exact_rate'))} "
            f"| {pct(row.get('final_answer_ok_rate'))} | {pct(row.get('abstention_recall'))} "
            f"| {pct(row.get('false_escalation_rate'))} | {ms(row.get('p50_ms'))} "
            f"| {ms(row.get('p95_ms'))} |"
        )
    hybrid = ref_rows.get("A-hybrid-routing", {})
    lines.append(
        f"| {hybrid.get('name', 'Hybrid routing')} | {pct(hybrid.get('success_rate'))} @ "
        f"{pct(hybrid.get('coverage'))} coverage | n/a | n/a | n/a | n/a | n/a | n/a | n/a |"
    )
    clf = ref_rows.get("A-classifier-coreml", {})
    lines.append(
        f"| {clf.get('name', 'Distilled Core ML classifier')} | {pct(clf.get('gold_accuracy'))} gold / "
        f"{pct(clf.get('pseudo_accuracy'))} pseudo | n/a | n/a | n/a | n/a | n/a "
        f"| {ms(clf.get('int8_p50_ms'))} | {ms(clf.get('int8_p95_ms'))} |"
    )
    lines += [
        "",
        "## Architecture",
        "",
        "- `posttrain/format.py` — system prompt, tool schemas and two-turn chat traces rendered",
        "  exclusively through the tokenizer's `apply_chat_template` (Qwen3 non-thinking mode).",
        "- `posttrain/tools.py` + `tools/fixtures.py` — deterministic order/product/refund",
        "  simulator backing tool results.",
        "- `posttrain/parser.py` — robust extraction of native `<tool_call>` blocks, JSON fences",
        "  and bare JSON, with invalid-call reporting and no exceptions.",
        "- `posttrain/reward.py` — verifiable reward, reward-hacking telemetry, DPO pair builder.",
        "- `posttrain/data.py` / `posttrain/trainers.py` — leak-guarded SFT/DPO/GRPO datasets and",
        "  TRL trainer builders with state markers, checkpoint resume and reward telemetry logging.",
        "- `posttrain/predict.py` / `scripts/eval_stage.py` — two-turn evaluation generation",
        "  writing Project A prediction rows and scoring with Project A's report builder.",
        "- `posttrain/quantize.py`, `posttrain/benchmark.py`, `scripts/benchmark.py` — NF4",
        "  bitsandbytes quantization and throughput/latency/memory measurement.",
        "- `scripts/colab_stage.py`, `colab/ProjectB_ToolCall_Posttrain.ipynb`, `colab/RUNBOOK.md` —",
        "  resumable Colab orchestration, budget tracker and click-by-click runbook.",
        "- `eval/` — Project A harness imported unchanged (not forked).",
        "",
        "## Data and format contract",
        "",
        f"- Tickets: {dataset.get('train_rows')} train / {dataset.get('eval_rows')} eval / "
        f"{dataset.get('unlabeled_rows')} unlabeled JSONL rows; leak guards reject eval ids and",
        "  message hashes in training data.",
        f"- Tools ({dataset.get('tool_count')}): " + ", ".join(f"`{t}`" for t in dataset.get("tools", [])) + ".",
        f"- Eval categories ({dataset.get('eval_category_count')}): "
        + ", ".join(f"`{c}`" for c in (dataset.get("eval_categories") or {})) + ".",
        "- SFT trace: system (tools) → user → assistant native tool call(s) → tool simulator",
        "  results → assistant final answer containing all gold facts.",
        "- DPO pairs: five deterministic corruptions per train ticket (wrong arg, hallucinated",
        "  tool, wrong order/extra call, missing call, wrong fact/malformed JSON).",
        "- GRPO inputs: prompt-only train tickets; the JSON ticket travels as an extra column",
        "  consumed by the reward callable.",
        "",
        "## Verifiable reward",
        "",
        "```",
        "R = 1.0 * valid_call + 0.5 * tool_name_exact + 1.0 * args_exact",
        "    + 0.5 * facts_complete + 0.2 * format_ok - shaping_penalties",
        "```",
        "",
        "Weights and penalties are defined in `posttrain/reward.py` and mirrored in",
        "`reports/method_reference.json` / `reports/reward_hacking.md`. Reward-hacking telemetry",
        "(tool-call rate, invalid-JSON rate, empty-call rate, response length, per-component",
        "means) is logged during GRPO to `reward_telemetry.jsonl` and summarized in",
        "`reports/reward_hacking.md`.",
        "",
        "## Experiment matrix",
        "",
        "| ID | Model | Method | Eval | Report |",
        "| --- | --- | --- | --- | --- |",
    ]
    matrix = [
        ("B0", "Qwen/Qwen3-1.7B", "none (base)", "base", "base.json"),
        ("B1", "B0 + LoRA", "SFT", "sft", "sft.json"),
        ("B2", "B1", "+ DPO", "sft_dpo", "sft_dpo.json"),
        ("B3", "B2", "+ GRPO (verifiable reward)", "sft_dpo_grpo", "sft_dpo_grpo.json"),
        ("B4", "B3 merged", "NF4 4-bit + throughput", "quantized", "quantized.json"),
    ]
    for row_id, model_desc, method_desc, stage_name, filename in matrix:
        state = "measured" if isinstance(reports.get(stage_name), dict) else "PENDING"
        lines.append(
            f"| {row_id} | {model_desc} | {method_desc} | 600-ticket eval | "
            f"reports/{filename} ({state}) |"
        )
    if isinstance(ablation, dict):
        lines.append(
            "| A1 | B1 (skip DPO) | SFT → multi-turn GRPO (+ NF4/INT8) | 600-ticket eval | "
            "reports/ablation_sft_grpo.json (measured) |"
        )
    lines += [
        "| B5 | tiny random Qwen config | SFT→DPO→GRPO smoke | small subset | reports/tiny-dry-run.json (synthetic) |",
        "",
        "## Quantization and throughput",
        "",
    ]
    if isinstance(quant, dict):
        q_eval = quant.get("eval", {})
        delta = quant.get("accuracy_delta") or {}
        bench = quant.get("benchmark", {})
        lines.append(
            f"NF4 4-bit quantized B4 scored **{pct(q_eval.get('success_rate'))}** success vs "
            f"**{pct(delta.get('reference_success_rate'))}** unquantized B3 "
            f"(delta {pct(delta.get('success_rate_delta'))}); single-request benchmark on "
            f"{bench.get('device')}: {num(bench.get('tokens_per_s'), 3)} tokens/s, "
            f"p50 {num(bench.get('p50_ms'), 1)} ms, p95 {num(bench.get('p95_ms'), 1)} ms, "
            f"peak memory {num(bench.get('peak_memory_mb'), 2)} MB. See `reports/throughput.md`."
        )
        if isinstance(ablation, dict):
            ast = ablation.get("stages") or {}
            nf4_a = ast.get("quantized_nf4") or {}
            int8_a = ast.get("quantized_int8") or {}
            lines.append(
                f" On the clean SFT → GRPO checkpoint (`reports/ablation_sft_grpo.json`), "
                f"NF4 retained **{pct(nf4_a.get('success_rate'))}** ({nf4_a.get('errors')} errors) "
                f"and INT8 scored **{pct(int8_a.get('success_rate'))}** ({int8_a.get('errors')} errors)."
            )
    else:
        lines.append(
            "**PENDING** — B4 has not been run; see `reports/throughput.md` for the planned "
            "measurement and limitations."
        )
    lines += [
        "",
        "## Reproduction",
        "",
        "Local CPU verification (no GPU, no downloads):",
        "",
        "```bash",
        "python -m pytest tests -q",
        "python scripts/dry_run.py --tiny --limit 20 --outdir artifacts/tiny",
        "python scripts/colab_stage.py --dry-list",
        "python scripts/colab_stage.py --dry-run --eval-limit 2 --output-root /tmp/pb_dry",
        "python scripts/make_reports.py --check",
        "```",
        "",
        "Colab GPU run (L4 preferred, T4 fallback; see `colab/RUNBOOK.md` and",
        "`colab/ProjectB_ToolCall_Posttrain.ipynb`):",
        "",
        "```bash",
        "bash colab/setup.sh",
        "python scripts/colab_stage.py --check-data",
        "python scripts/colab_stage.py --stage base --output-root /content/drive/MyDrive/projectb_toolcall",
        "python scripts/colab_stage.py --stage sft --output-root /content/drive/MyDrive/projectb_toolcall",
        "python scripts/colab_stage.py --stage dpo --output-root /content/drive/MyDrive/projectb_toolcall",
        "python scripts/colab_stage.py --stage grpo --output-root /content/drive/MyDrive/projectb_toolcall",
        "python scripts/colab_stage.py --stage quantize --output-root /content/drive/MyDrive/projectb_toolcall",
        "```",
        "",
        f"Compute budget (`reports/compute_budget.json`): {num(budget.get('totals', {}).get('l4_hours'), 1)} "
        f"expected L4-hours ({num(budget.get('totals', {}).get('cu'), 2)} CU at "
        f"{num(budget.get('cu_per_hour'), 1)} CU/hour), hard stop "
        f"{num(budget.get('max_cu'), 0)} CU enforced by `colab_budget.json`. "
        "Disconnect and delete the runtime when done.",
        "",
        "## Limitations",
        "",
        "- Any stage marked PENDING has no GPU measurement; the local dry run is synthetic and",
        "  only checks pipeline correctness.",
        "- Eval latency in stage reports is end-to-end tool-loop latency; batched Colab evals",
        "  report amortized per-ticket latency, not single-request latency.",
        "- The GPU rerun used Kaggle's free T4 GPU (pinned single GPU via `CUDA_VISIBLE_DEVICES=0`,",
        "  `fp16` auto-fallback because T4 lacks native `bf16`), 16-bit LoRA, full config step budgets",
        "  (`SFT 300`, `DPO 250`, `GRPO 150`, `multiturn: true`), and NF4 + INT8 quantization.",
        "- Qwen3-1.7B is the primary model; `Qwen/Qwen2.5-1.5B-Instruct` is the fallback if a",
        "  template/Tool-parser issue appears.",
        "- Reward shaping is rule-based over four tools; the reward and the Project A scorer",
        "  share the same gold facts, so reward-model agreement is not an independent judge.",
        "- GGUF export and on-device Core ML conversion of the trained model are out of scope.",
        "",
        "## Resume bullets",
        "",
    ]
    if measured:
        measured_bits = []
        for name, rep in reports.items():
            if isinstance(rep, dict):
                measured_bits.append(
                    f"{name} {pct(rep.get('success_rate'))} success / "
                    f"{pct(rep.get('tool_selection_accuracy'))} tool selection"
                )
        lines.append(
            "- Post-trained Qwen3-1.7B with LoRA/QLoRA (SFT → DPO → GRPO with a verifiable "
            "tool-calling reward) and evaluated on the shared 600-ticket support benchmark: "
            + "; ".join(measured_bits)
            + (f". Remaining GPU stages pending." if pending else ".")
        )
    else:
        lines.append(
            "- Built a complete verifiable-reward post-training pipeline for support tool-calling "
            "(SFT → DPO → GRPO) on a small open LLM, with leak-guarded datasets, a robust tool-call "
            "parser, and Project A-compatible evaluation; GPU benchmarks are pending."
        )
    evidence_bits = []
    if evidence.get("pytest_passed") is not None:
        evidence_bits.append(f"{evidence.get('pytest_passed')} CPU tests passing")
    if evidence.get("tiny_dry_run_seconds") is not None:
        evidence_bits.append(
            f"end-to-end tiny dry run in {num(evidence.get('tiny_dry_run_seconds'), 1)} s"
        )
    if evidence.get("eval_rows") is not None:
        evidence_bits.append(
            f"validated on {evidence.get('eval_rows')} eval tickets / {evidence.get('train_rows')} train tickets"
        )
    if colab and colab.get("status") == "completed":
        lines.append(
            "- Engineered resumable GPU orchestration with state checkpoints, adapter snapshots and "
            f"budget tracking; completed all five GPU stages on {colab.get('gpu')} "
            f"({colab.get('platform', 'Colab')}) in {num(colab.get('used_hours'), 2)} GPU-hours "
            f"({num(colab.get('used_cu'), 3)} CU) with "
            + (", ".join(evidence_bits) if evidence_bits else "local verification")
            + "."
        )
    else:
        lines.append(
            "- Engineered resumable Colab training orchestration with state checkpoints, Drive-safe "
            "artifact layout and a compute-unit budget tracker ("
            + (", ".join(evidence_bits) if evidence_bits else "local verification")
            + "); GPU stage results pending."
        )
    if isinstance(quant, dict):
        q_eval = quant.get("eval", {})
        delta = quant.get("accuracy_delta") or {}
        bench = quant.get("benchmark", {})
        lines.append(
            "- Quantized the GRPO-merged model with bitsandbytes NF4 and benchmarked it on "
            f"{bench.get('device')}: {num(bench.get('tokens_per_s'), 3)} tokens/s, "
            f"p50 {num(bench.get('p50_ms'), 1)} ms, p95 {num(bench.get('p95_ms'), 1)} ms, "
            f"peak memory {num(bench.get('peak_memory_mb'), 2)} MB; 600-ticket eval "
            f"{pct(q_eval.get('success_rate'))} success vs {pct(delta.get('reference_success_rate'))} "
            f"unquantized (delta {pct(delta.get('success_rate_delta'))})."
        )
    else:
        lines.append(
            "- Implemented NF4 quantization/throughput benchmarking and mock-verified evaluation "
            "tooling integrated with Project A's 600-ticket harness; real-model quantized metrics "
            "pending."
        )
    if isinstance(ablation, dict):
        ast = ablation.get("stages") or {}
        sft_grpo_a = ast.get("sft_grpo") or {}
        nf4_a = ast.get("quantized_nf4") or {}
        int8_a = ast.get("quantized_int8") or {}
        lines.append(
            "- Isolated DPO over-optimization via a follow-up SFT → multi-turn GRPO ablation "
            f"(skipping DPO, {num(ablation.get('elapsed_hours'), 2)} GPU-hours): "
            f"{pct(sft_grpo_a.get('success_rate'))} success ({sft_grpo_a.get('errors')} errors), "
            f"NF4 {pct(nf4_a.get('success_rate'))} ({nf4_a.get('errors')} errors), "
            f"INT8 {pct(int8_a.get('success_rate'))} ({int8_a.get('errors')} errors); "
            f"diagnosed reward saturation at {num((ablation.get('grpo_telemetry') or {}).get('mean_total'), 1)} "
            f"across {(ablation.get('grpo_telemetry') or {}).get('n')} rollouts."
        )
    lines += [
        "",
        "## Reports",
        "",
        "- `reports/final-comparison.md` / `reports/comparison.md` — Project B stages vs Project A",
        "- `reports/ablation_sft_grpo.json` — follow-up SFT → multi-turn GRPO ablation (skipping DPO)",
        "- `reports/reward_hacking.md` — reward definition + GRPO telemetry",
        "- `reports/throughput.md` — quantization accuracy delta + throughput",
        "- `reports/colab-status.md` / `reports/colab_status.json` — Colab execution status",
        "- `reports/tiny-dry-run.json` — synthetic pipeline dry-run (not a benchmark)",
        "- `reports/project_a_reference.json`, `reports/compute_budget.json`, `reports/dataset_reference.json`,"
        " `reports/method_reference.json`, `reports/environment_reference.json`, `reports/pipeline-evidence.json`",
        "- `docs/superpowers/specs/2026-12-15-toolcall-posttrain-design.md`, `docs/superpowers/plans/2026-12-15-toolcall-posttrain-plan.md`",
        "",
    ]
    return "\n".join(lines)


SKIP_KEYS = {
    "items",
    "runs",
    "eval_ticket_ids",
    "ticket_id",
    "tickets_path",
    "predictions_path",
    "report_path",
    "path",
    "output_root",
    "state_path",
    "budget_path",
    "updated_at",
    "at",
    "started_at",
    "completed_at",
}


def _collect_numbers(obj: Any, tokens: set[str]) -> None:
    if isinstance(obj, dict):
        for key, value in obj.items():
            if key in SKIP_KEYS:
                continue
            _collect_numbers(value, tokens)
    elif isinstance(obj, list):
        for value in obj:
            _collect_numbers(value, tokens)
    elif isinstance(obj, bool):
        return
    elif isinstance(obj, (int, float)):
        v = float(obj)
        a = abs(v)
        for x in (v, a):
            tokens.add(str(obj) if isinstance(obj, int) else f"{x:g}")
            for digits in (0, 1, 2, 3, 4):
                tokens.add(f"{x:.{digits}f}")
        if 0.0 <= a <= 1.0:
            for digits in (0, 1, 2, 3):
                tokens.add(f"{a * 100.0:.{digits}f}")
    elif isinstance(obj, str):
        # Allow version-like numbers embedded in reference strings (e.g. pins).
        for match in re.findall(r"\d+(?:\.\d+)+", obj):
            tokens.add(match)


def allowed_number_tokens(reports_dir: Path) -> set[str]:
    tokens: set[str] = set()
    for path in sorted(reports_dir.glob("*.json")):
        if path.name == "tiny-dry-run.json":
            continue
        _collect_numbers(load_json(path), tokens)
    return tokens


_STRIP_PATTERNS = [
    re.compile(r"```.*?```", re.S),
    re.compile(r"`[^`]*`"),
    re.compile(r"https?://\S+"),
    re.compile(r"<!--.*?-->", re.S),
    re.compile(r"\b20\d{2}-\d{2}-\d{2}\b"),
    re.compile(r"\bQwen(?:/Qwen)?3-1\.7B\b"),
    re.compile(r"\bQwen(?:/Qwen)?2\.5-1\.5B(?:-Instruct)?\b"),
    re.compile(r"\b[ABT]\d+\b"),
    re.compile(r"\b(?:NF4|int8|fp16|bf16|bfloat16|float16|Q4_K_M|L4|T4|A100|H100|V100)\b"),
]


def strip_non_metric_text(text: str) -> str:
    for pattern in _STRIP_PATTERNS:
        text = pattern.sub(" ", text)
    lines = []
    for line in text.splitlines():
        line = re.sub(r"^#+\s*\d+\.\s*", "## ", line)
        line = re.sub(r"^#+\s*\d+\.\d+\s*", "### ", line)
        lines.append(line)
    return "\n".join(lines)


def check_number_provenance(text: str, allowed: set[str], label: str) -> list[str]:
    cleaned = strip_non_metric_text(text)
    failures = []
    for match in re.finditer(r"(?<![\w.])(\d+(?:\.\d+)?)(?![\w.])", cleaned):
        token = match.group(1)
        if token not in allowed:
            context = cleaned[max(0, match.start() - 40) : match.end() + 40].replace("\n", " ")
            failures.append(f"{label}: number {token!r} not traceable to reports/*.json: ...{context}...")
    return failures


def run_check(root: Path, reports_dir: Path) -> list[str]:
    failures: list[str] = []
    comparison = (root / "reports" / "final-comparison.md")
    comparison2 = (root / "reports" / "comparison.md")
    readme = root / "README.md"
    for path in (comparison, comparison2, readme):
        if not path.exists():
            failures.append(f"missing generated file: {path}")
    if failures:
        return failures
    allowed = allowed_number_tokens(reports_dir)
    for path in (comparison, comparison2, readme):
        failures += check_number_provenance(
            path.read_text(encoding="utf-8"), allowed, str(path.relative_to(root))
        )
    comp_text = comparison.read_text(encoding="utf-8")
    reports = stage_reports(reports_dir)
    stage_ids = [row[0] for row in STAGE_ROWS]
    for stage_id in stage_ids:
        if f"| {stage_id} |" not in comp_text:
            failures.append(f"comparison missing Project B stage row {stage_id}")
    for name in PROJECT_A_NAMES:
        if name not in comp_text:
            failures.append(f"comparison missing Project A reference row: {name}")
    # Pending stages must not carry percentages/accuracy.
    for line in comp_text.splitlines():
        if not line.startswith("| B"):
            continue
        cells = [c.strip() for c in line.strip("|").split("|")]
        if len(cells) < 4:
            continue
        stage_id = cells[0]
        stage_name = next((r[1] for r in STAGE_ROWS if r[0] == stage_id), None)
        report = reports.get(stage_name) if stage_name else None
        if not isinstance(report, dict):
            if "PENDING" not in line:
                failures.append(f"pending row {stage_id} missing PENDING marker")
            if "%" in line or "measured" in line:
                failures.append(f"pending row {stage_id} has fabricated metrics")
        else:
            if "measured" not in line:
                failures.append(f"measured row {stage_id} should say measured")
    if "PENDING" not in comp_text and "measured" not in comp_text:
        failures.append("comparison has no status markers")
    return failures


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reports-dir", default=str(REPORTS))
    parser.add_argument("--root", default=str(ROOT))
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--no-write", action="store_true")
    args = parser.parse_args(argv)
    reports_dir = Path(args.reports_dir)
    root = Path(args.root)
    if not args.no_write and not args.check:
        (root / "reports").mkdir(parents=True, exist_ok=True)
        comparison = build_comparison_md(reports_dir)
        (root / "reports" / "comparison.md").write_text(comparison, encoding="utf-8")
        (root / "reports" / "final-comparison.md").write_text(comparison, encoding="utf-8")
        (root / "reports" / "reward_hacking.md").write_text(
            build_reward_md(reports_dir), encoding="utf-8"
        )
        (root / "reports" / "throughput.md").write_text(
            build_throughput_md(reports_dir), encoding="utf-8"
        )
        (root / "README.md").write_text(build_readme(reports_dir), encoding="utf-8")
    failures = run_check(root, reports_dir)
    if failures:
        for failure in failures[:40]:
            print("CHECK_FAIL", failure, file=sys.stderr)
        print(f"CHECK_FAILED {len(failures)} issue(s)")
        return 1
    print("CHECK_OK reports, comparison and README are traceable")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

