# Project B — Post-Training a Small Open LLM for Support Tool-Calling

Companion to Project A (on-device Apple Foundation Model / Core ML support agent).
Project B trains `Qwen/Qwen3-1.7B` with the standard post-training stack — LoRA/QLoRA
SFT, DPO, then GRPO with a verifiable reward — and evaluates every stage on the same
600-ticket eval set using Project A's `eval/metrics.py` and `eval/report.py` unchanged.

**Honesty policy:** every metric below is generated from `reports/*.json`; stages
without a run report are marked **PENDING** and carry no numbers. The tiny CPU dry run
(`reports/tiny-dry-run.json`) is synthetic and is never presented as a benchmark result.

GPU run status: **completed** on Tesla T4 (Kaggle Notebooks (free T4 x2, pinned CUDA_VISIBLE_DEVICES=0)): 4.07 GPU-hours on free weekly quota (0.000 CU billed). Details: `reports/colab-status.md`.

Measured GPU stages: base, sft, sft_dpo, sft_dpo_grpo, quantized.

## Results (600-ticket eval set)

Full comparison with Project A baselines: `reports/final-comparison.md` (also `reports/comparison.md`).

| ID | Stage | Status | N | Success | Tool Sel. | Arg Exact | Final Answer | Abstain Recall | False Esc. | Halluc. Call | p50 (ms) | p95 (ms) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| B0 | base Qwen3-1.7B base | measured | 600 | 47.0% | 62.8% | 62.8% | 80.3% | 16.7% | 0.0% | 0.0% | 465.3 | 669.3 |
| B1 | sft + LoRA SFT | measured | 600 | 94.3% | 99.7% | 94.3% | 99.7% | 100.0% | 0.6% | 0.0% | 346.0 | 416.1 |
| B2 | sft_dpo + DPO | measured | 600 | 61.7% | 93.3% | 87.2% | 76.7% | 95.8% | 0.6% | 0.0% | 549.2 | 990.1 |
| B3 | sft_dpo_grpo + GRPO (verifiable reward) | measured | 600 | 73.7% | 97.3% | 93.0% | 87.3% | 94.2% | 0.6% | 0.0% | 658.2 | 1062.6 |
| B4 | quantized B3 merged, NF4 4-bit | measured | 600 | 65.7% | 89.0% | 80.0% | 84.0% | 94.2% | 0.6% | 0.0% | 662.0 | 859.6 |

Skipping DPO preserves 95.5% success (0 errors) vs 73.7% for B3 (`sft_dpo_grpo`, delta +21.8%). All 2400 multi-turn GRPO rollouts hit the max reward 3.2 (0 below max; 0 changed tool calls vs SFT), showing in-distribution reward saturation; on the clean checkpoint, INT8 shifted 25 borderline tool calls (see `reports/ablation_sft_grpo.json`).

### Follow-up ablation: SFT → multi-turn GRPO (skipping DPO)

| Stage | Status | N | Errors | Success | Tool Sel. | Arg Exact | Final Answer | Abstain Recall | False Esc. | Halluc. Call | p50 (ms) | p95 (ms) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| SFT (ablation init) | measured | 600 | 0 | 95.5% | 99.7% | 95.5% | 99.7% | 100.0% | 0.6% | 0.0% | 325.3 | 377.7 |
| SFT → GRPO (skip DPO) | measured | 600 | 0 | 95.5% | 99.7% | 95.5% | 99.7% | 100.0% | 0.6% | 0.0% | 336.6 | 397.5 |
| SFT → GRPO + NF4 (4-bit) | measured | 600 | 0 | 92.0% | 98.5% | 94.3% | 97.3% | 97.1% | 0.6% | 0.0% | 416.4 | 469.9 |
| SFT → GRPO + INT8 (LLM.int8) | measured | 600 | 0 | 98.8% | 99.7% | 99.3% | 99.2% | 100.0% | 0.0% | 0.0% | 733.2 | 1037.1 |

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
| B0 | Qwen/Qwen3-1.7B | none (base) | 600-ticket eval | reports/base.json (measured) |
| B1 | B0 + LoRA | SFT | 600-ticket eval | reports/sft.json (measured) |
| B2 | B1 | + DPO | 600-ticket eval | reports/sft_dpo.json (measured) |
| B3 | B2 | + GRPO (verifiable reward) | 600-ticket eval | reports/sft_dpo_grpo.json (measured) |
| B4 | B3 merged | NF4 4-bit + throughput | 600-ticket eval | reports/quantized.json (measured) |
| A1 | B1 (skip DPO) | SFT → multi-turn GRPO (+ NF4/INT8) | 600-ticket eval | reports/ablation_sft_grpo.json (measured) |
| B5 | tiny random Qwen config | SFT→DPO→GRPO smoke | small subset | reports/tiny-dry-run.json (synthetic) |

## Quantization and throughput

NF4 4-bit quantized B4 scored **65.7%** success vs **73.7%** unquantized B3 (delta -8.0%); single-request benchmark on Tesla T4: 13.238 tokens/s, p50 6303.1 ms, p95 6949.9 ms, peak memory 1416.86 MB. See `reports/throughput.md`.
 On the clean SFT → GRPO checkpoint (`reports/ablation_sft_grpo.json`), NF4 retained **92.0%** (0 errors) and INT8 scored **98.8%** (0 errors).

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
- The GPU rerun used Kaggle's free T4 GPU (pinned single GPU via `CUDA_VISIBLE_DEVICES=0`,
  `fp16` auto-fallback because T4 lacks native `bf16`), 16-bit LoRA, full config step budgets
  (`SFT 300`, `DPO 250`, `GRPO 150`, `multiturn: true`), and NF4 + INT8 quantization.
- Qwen3-1.7B is the primary model; `Qwen/Qwen2.5-1.5B-Instruct` is the fallback if a
  template/Tool-parser issue appears.
- Reward shaping is rule-based over four tools; the reward and the Project A scorer
  share the same gold facts, so reward-model agreement is not an independent judge.
- GGUF export and on-device Core ML conversion of the trained model are out of scope.

## Resume bullets

- Post-trained Qwen3-1.7B with LoRA/QLoRA (SFT → DPO → GRPO with a verifiable tool-calling reward) and evaluated on the shared 600-ticket support benchmark: base 47.0% success / 62.8% tool selection; sft 94.3% success / 99.7% tool selection; sft_dpo 61.7% success / 93.3% tool selection; sft_dpo_grpo 73.7% success / 97.3% tool selection; quantized 65.7% success / 89.0% tool selection.
- Engineered resumable GPU orchestration with state checkpoints, adapter snapshots and budget tracking; completed all five GPU stages on Tesla T4 (Kaggle Notebooks (free T4 x2, pinned CUDA_VISIBLE_DEVICES=0)) in 4.07 GPU-hours (0.000 CU) with 116 CPU tests passing, end-to-end tiny dry run in 5.2 s, validated on 600 eval tickets / 2400 train tickets.
- Quantized the GRPO-merged model with bitsandbytes NF4 and benchmarked it on Tesla T4: 13.238 tokens/s, p50 6303.1 ms, p95 6949.9 ms, peak memory 1416.86 MB; 600-ticket eval 65.7% success vs 73.7% unquantized (delta -8.0%).
- Isolated DPO over-optimization via a follow-up SFT → multi-turn GRPO ablation (skipping DPO, 2.17 GPU-hours): 95.5% success (0 errors), NF4 92.0% (0 errors), INT8 98.8% (0 errors); diagnosed reward saturation at 3.2 across 2400 rollouts.

## Reports

- `reports/final-comparison.md` / `reports/comparison.md` — Project B stages vs Project A
- `reports/ablation_sft_grpo.json` — follow-up SFT → multi-turn GRPO ablation (skipping DPO)
- `reports/reward_hacking.md` — reward definition + GRPO telemetry
- `reports/throughput.md` — quantization accuracy delta + throughput
- `reports/colab-status.md` / `reports/colab_status.json` — Colab execution status
- `reports/tiny-dry-run.json` — synthetic pipeline dry-run (not a benchmark)
- `reports/project_a_reference.json`, `reports/compute_budget.json`, `reports/dataset_reference.json`, `reports/method_reference.json`, `reports/environment_reference.json`, `reports/pipeline-evidence.json`
- `docs/superpowers/specs/2026-12-15-toolcall-posttrain-design.md`, `docs/superpowers/plans/2026-12-15-toolcall-posttrain-plan.md`
