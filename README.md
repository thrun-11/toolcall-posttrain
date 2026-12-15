# Project B — Post-Training a Small Open LLM for Support Tool-Calling

Companion to Project A (on-device Apple Foundation Model / Core ML support agent).
Project B trains `Qwen/Qwen3-1.7B` with the standard post-training stack — LoRA/QLoRA
SFT, DPO, then GRPO with a verifiable reward — and evaluates every stage on the same
600-ticket eval set using Project A's `eval/metrics.py` and `eval/report.py` unchanged.

**Honesty policy:** every metric below is generated from `reports/*.json`; stages
without a run report are marked **PENDING** and carry no numbers. The tiny CPU dry run
(`reports/tiny-dry-run.json`) is synthetic and is never presented as a benchmark result.

GPU stage status: **PENDING** — none of B0–B4 has a completed GPU report yet. See `reports/colab-status.md` for status, exact commands and the CU budget.

## Results (600-ticket eval set)

Full comparison with Project A baselines: `reports/final-comparison.md` (also `reports/comparison.md`).

| ID | Stage | Status | N | Success | Tool Sel. | Arg Exact | Final Answer | Abstain Recall | False Esc. | Halluc. Call | p50 (ms) | p95 (ms) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| B0 | base Qwen3-1.7B base | PENDING (not run) | — | — | — | — | — | — | — | — | — | — |
| B1 | sft + LoRA SFT | PENDING (not run) | — | — | — | — | — | — | — | — | — | — |
| B2 | sft_dpo + DPO | PENDING (not run) | — | — | — | — | — | — | — | — | — | — |
| B3 | sft_dpo_grpo + GRPO (verifiable reward) | PENDING (not run) | — | — | — | — | — | — | — | — | — | — |
| B4 | quantized B3 merged, NF4 4-bit | PENDING (not run) | — | — | — | — | — | — | — | — | — | — |

Project A reference rows (same 600-ticket eval, from `reports/project_a_reference.json`):

| Config | Success | Tool Sel. | Arg Exact | Final Answer | Abstain Recall | False Esc. | p50 (ms) | p95 (ms) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Apple FM zero-shot | 48.5% | 70.3% | 70.3% | 72.5% | 45.4% | 0.0% | 1574.1 | 2490.4 |
| Apple FM few-shot | 49.7% | 69.3% | 68.5% | 74.2% | 50.0% | 0.0% | 1582.7 | 2524.5 |
| Hybrid routing (tau=0.50) | 80.3% @ 60.0% coverage | n/a | n/a | n/a | n/a | n/a | n/a | n/a |
| Distilled Core ML classifier | 99.7% gold / 71.5% pseudo | n/a | n/a | n/a | n/a | n/a | 1.9 | 1.9 |

## Architecture

- `posttrain/format.py` — system prompt, tool schemas and two-turn chat traces rendered
  exclusively through the tokenizer's `apply_chat_template` (Qwen3 non-thinking mode).
- `posttrain/tools.py` + `tools/fixtures.py` — deterministic order/product/refund
  simulator backing tool results.
- `posttrain/parser.py` — robust extraction of native `<tool_call>` blocks, JSON fences
  and bare JSON, with invalid-call reporting and no exceptions.
- `posttrain/reward.py` — verifiable reward, reward-hacking telemetry, DPO pair builder.
- `posttrain/data.py` / `posttrain/trainers.py` — leak-guarded SFT/DPO/GRPO datasets and
  TRL trainer builders with state markers, checkpoint resume and reward telemetry logging.
- `posttrain/predict.py` / `scripts/eval_stage.py` — two-turn evaluation generation
  writing Project A prediction rows and scoring with Project A's report builder.
- `posttrain/quantize.py`, `posttrain/benchmark.py`, `scripts/benchmark.py` — NF4
  bitsandbytes quantization and throughput/latency/memory measurement.
- `scripts/colab_stage.py`, `colab/ProjectB_ToolCall_Posttrain.ipynb`, `colab/RUNBOOK.md` —
  resumable Colab orchestration, budget tracker and click-by-click runbook.
- `eval/` — Project A harness imported unchanged (not forked).

## Data and format contract

- Tickets: 2400 train / 600 eval / 1200 unlabeled JSONL rows; leak guards reject eval ids and
  message hashes in training data.
- Tools (4): `lookup_order`, `check_refund_eligibility`, `search_products`, `escalate_to_human`.
- Eval categories (5): `escalation`, `order_status`, `product_search`, `refund_eligibility`, `unanswerable`.
- SFT trace: system (tools) → user → assistant native tool call(s) → tool simulator
  results → assistant final answer containing all gold facts.
- DPO pairs: five deterministic corruptions per train ticket (wrong arg, hallucinated
  tool, wrong order/extra call, missing call, wrong fact/malformed JSON).
- GRPO inputs: prompt-only train tickets; the JSON ticket travels as an extra column
  consumed by the reward callable.

## Verifiable reward

```
R = 1.0 * valid_call + 0.5 * tool_name_exact + 1.0 * args_exact
    + 0.5 * facts_complete + 0.2 * format_ok - shaping_penalties
```

Weights and penalties are defined in `posttrain/reward.py` and mirrored in
`reports/method_reference.json` / `reports/reward_hacking.md`. Reward-hacking telemetry
(tool-call rate, invalid-JSON rate, empty-call rate, response length, per-component
means) is logged during GRPO to `reward_telemetry.jsonl` and summarized in
`reports/reward_hacking.md`.

## Experiment matrix

| ID | Model | Method | Eval | Report |
| --- | --- | --- | --- | --- |
| B0 | Qwen/Qwen3-1.7B | none (base) | 600-ticket eval | reports/base.json (or PENDING) |
| B1 | B0 + LoRA | SFT | 600-ticket eval | reports/sft.json (or PENDING) |
| B2 | B1 | + DPO | 600-ticket eval | reports/sft_dpo.json (or PENDING) |
| B3 | B2 | + GRPO (verifiable reward) | 600-ticket eval | reports/sft_dpo_grpo.json (or PENDING) |
| B4 | B3 merged | NF4 4-bit + throughput | 600-ticket eval | reports/quantized.json (or PENDING) |
| B5 | tiny random Qwen config | SFT→DPO→GRPO smoke | small subset | reports/tiny-dry-run.json (synthetic) |

## Quantization and throughput

**PENDING** — B4 has not been run; see `reports/throughput.md` for the planned measurement and limitations.

## Reproduction

Local CPU verification (no GPU, no downloads):

```bash
python -m pytest tests -q
python scripts/dry_run.py --tiny --limit 20 --outdir artifacts/tiny
python scripts/colab_stage.py --dry-list
python scripts/colab_stage.py --dry-run --eval-limit 2 --output-root /tmp/pb_dry
python scripts/make_reports.py --check
```

Colab GPU run (L4 preferred, T4 fallback; see `colab/RUNBOOK.md` and
`colab/ProjectB_ToolCall_Posttrain.ipynb`):

```bash
bash colab/setup.sh
python scripts/colab_stage.py --check-data
python scripts/colab_stage.py --stage base --output-root /content/drive/MyDrive/projectb_toolcall
python scripts/colab_stage.py --stage sft --output-root /content/drive/MyDrive/projectb_toolcall
python scripts/colab_stage.py --stage dpo --output-root /content/drive/MyDrive/projectb_toolcall
python scripts/colab_stage.py --stage grpo --output-root /content/drive/MyDrive/projectb_toolcall
python scripts/colab_stage.py --stage quantize --output-root /content/drive/MyDrive/projectb_toolcall
```

Compute budget (`reports/compute_budget.json`): 4.1 expected L4-hours (6.15 CU at 1.5 CU/hour), hard stop 80 CU enforced by `colab_budget.json`. Disconnect and delete the runtime when done.

## Limitations

- Any stage marked PENDING has no GPU measurement; the local dry run is synthetic and
  only checks pipeline correctness.
- Eval latency in stage reports is end-to-end tool-loop latency; batched Colab evals
  report amortized per-ticket latency, not single-request latency.
- Qwen3-1.7B is the primary model; `Qwen/Qwen2.5-1.5B-Instruct` is the fallback if a
  template/Tool-parser issue appears.
- Reward shaping is rule-based over four tools; the reward and the Project A scorer
  share the same gold facts, so reward-model agreement is not an independent judge.
- GGUF export and on-device Core ML conversion of the trained model are out of scope.

## Resume bullets

- Built a complete verifiable-reward post-training pipeline for support tool-calling (SFT → DPO → GRPO) on a small open LLM, with leak-guarded datasets, a robust tool-call parser, and Project A-compatible evaluation; GPU benchmarks are pending.
- Engineered resumable Colab training orchestration with state checkpoints, Drive-safe artifact layout and a compute-unit budget tracker (108 CPU tests passing, end-to-end tiny dry run in 5.2 s, validated on 600 eval tickets / 2400 train tickets); GPU stage results pending.
- Implemented NF4 quantization/throughput benchmarking and mock-verified evaluation tooling integrated with Project A's 600-ticket harness; real-model quantized metrics pending.

## Reports

- `reports/final-comparison.md` / `reports/comparison.md` — Project B stages vs Project A
- `reports/reward_hacking.md` — reward definition + GRPO telemetry
- `reports/throughput.md` — quantization accuracy delta + throughput
- `reports/colab-status.md` / `reports/colab_status.json` — Colab execution status
- `reports/tiny-dry-run.json` — synthetic pipeline dry-run (not a benchmark)
- `reports/project_a_reference.json`, `reports/compute_budget.json`, `reports/dataset_reference.json`, `reports/method_reference.json`, `reports/environment_reference.json`, `reports/pipeline-evidence.json`
- `docs/superpowers/specs/2026-12-15-toolcall-posttrain-design.md`, `docs/superpowers/plans/2026-12-15-toolcall-posttrain-plan.md`
