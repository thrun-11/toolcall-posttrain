# Colab Execution Status — Project B (real GPU run)

**STATUS: COMPLETED** — all five real-model stages (B0 base, B1 SFT, B2 DPO, B3 GRPO, B4 NF4 quantized)
were executed on a Google Colab **Tesla T4** GPU and scored on the full 600-ticket eval set with
Project A's eval harness. No synthetic numbers are included; the synthetic tiny dry run lives
separately in `reports/tiny-dry-run.json`.

## Environment and runtime

- Platform: Google Colab, GPU runtime (T4 fallback; L4 unavailable in picker, see below).
- GPU: Tesla T4 (14.6 GB VRAM); `torch==2.14.1+cu130` (Colab preinstalled, kept).
- Pinned installs from `requirements-colab.txt` via `colab/setup.sh`:
  `transformers==5.27.1`, `trl==1.20.0`, `peft==0.22.0`, `datasets==5.2.0`,
  `accelerate==1.16.0`, `bitsandbytes==0.51.0`.
- Model: `Qwen/Qwen3-1.7B` (primary; fallback `Qwen/Qwen2.5-1.5B-Instruct` not needed).
- Workspace: repo unzipped at `/content/toolcall-posttrain`; outputs in `/content/projectb_artifacts`
  (no Google Drive mount; model checkpoints stayed ephemeral and report/prediction bundle was downloaded).
- Runtime was disconnected and deleted at the end via **Runtime → Disconnect and delete runtime**.
- Machine-readable status: `reports/colab_status.json`; tracker: `reports/colab_budget.json`,
  `reports/colab_state.json`.

## Compute-unit budget (L4 rate 1.5 CU/hour, hard stop 80 CU)

| Stage | Status | Steps run | Wall hours | Est. CU | Expected L4 h | Expected CU |
|---|---|---|---|---|---|---|
| base | completed | eval 600 | 0.451 | 0.676 | 0.4 | 0.6 |
| sft | completed | 100 train steps | 0.357 | 0.535 | 0.8 | 1.2 |
| dpo | completed | 60 train steps | 0.432 | 0.648 | 1.0 | 1.5 |
| grpo | completed | 40 train steps | 0.250 | 0.375 | 1.5 | 2.25 |
| quantize | completed | eval 600 + bench 50 | 0.099 | 0.149 | 0.4 | 0.6 |
| **Total** | **completed** | | **1.588** | **2.383** | **4.1** | **6.15** |

CU is estimated as `GPU hours × 1.5 CU/hour` (L4 rate, conservative for T4); the 80 CU hard stop
was never approached. Colab's UI did not expose a per-session CU meter in this run.

## Stage results (full 600-ticket eval, Project A harness)

| Stage | N | Errors | Success | Tool Sel. | Arg Exact | Final Answer | Abstain Recall | False Esc. | p50 (ms) | p95 (ms) | Preds |
|---|---|---|---|---|---|---|---|---|---|---|---|
| base (B0) | 600 | 0 | 59.3% | 68.8% | 68.8% | 90.2% | 22.9% | 0.0% | 2766.0 | 3674.5 | `reports/predictions/base.jsonl` |
| sft (B1) | 600 | 0 | 73.2% | 74.5% | 74.5% | 96.2% | 42.5% | 0.0% | 339.4 | 412.6 | `reports/predictions/sft.jsonl` |
| sft_dpo (B2) | 600 | 0 | 81.0% | 97.5% | 91.8% | 88.8% | 94.6% | 0.6% | 346.2 | 481.6 | `reports/predictions/sft_dpo.jsonl` |
| sft_dpo_grpo (B3) | 600 | 0 | 81.5% | 97.5% | 91.8% | 89.3% | 94.6% | 0.6% | 352.7 | 436.1 | `reports/predictions/sft_dpo_grpo.jsonl` |
| quantized NF4 (B4) | 600 | 9 | 69.0% | 93.8% | 76.7% | 88.8% | 85.4% | 0.6% | 425.6 | 506.2 | `reports/predictions/quantized.jsonl` |

- Eval generation: base used HF batched generate with batch size 8 and `max_new_tokens=160`;
  SFT/DPO/GRPO/quantized used batch size 16 and `max_new_tokens=128`. Stage p50/p95 are
  amortized per-ticket batch latencies (see `reports/final-comparison.md` notes).
- Quantization delta: NF4 69.0% vs unquantized B3 81.5% (−12.5 points, success_rate_delta −0.125);
  errors increased from 0 to 9 on 600 tickets.
- GRPO reward telemetry (640 scored completions): tool-call rate 99.1%, invalid-JSON rate 0.16%,
  empty-call rate 0.94%, mean response 7.91 words, mean total reward 2.377; per-component means in
  `reports/reward_hacking.md` / `reports/grpo_telemetry.json`.
- Quantized throughput benchmark (50 tickets, sequential greedy, max 128 new tokens, T4):
  14.451 tokens/s, p50 1632.2 ms, p95 2110.7 ms, peak GPU memory 1397.36 MB
  (`reports/benchmark_quantized.json`).

## Deviations from the plan (honest notes)

1. **L4 unavailable**: in the Colab runtime picker (Dec 2026 UI) the L4/A100/H100/G4 radios were
   disabled behind a Google AI plans upsell; only T4 GPU was enabled. Used T4 fallback as allowed.
2. **16-bit LoRA instead of QLoRA for training**: `colab_stage.py` defaults to 16-bit LoRA
   (fits T4 15 GB for a 1.7B model and merges cleanly into `final_model`); `--qlora` is available.
   NF4 bitsandbytes was used for the B4 quantized evaluation/benchmark.
3. **Reduced training steps for session time** (configs target ~300/200/150 steps):
   SFT `--max-steps 100`, DPO `--max-steps 60`, GRPO `--max-steps 40`.
4. **No Drive mount / weights ephemeral**: reports, predictions, budget/state and telemetry were
   downloaded as `projectb_bundle.zip`; 3.4 GB merged checkpoints stayed in `/content` and were
   discarded with the runtime. Re-running the commands regenerates them (resumable state + Drive
   support documented in `colab/RUNBOOK.md`).
5. **Mid-run issues fixed and recorded**:
   - T4 bf16 emulation broke SFT backward (`gemm input type at::BFloat16 and output type float is
     only supported for CUDA devices with compute capability 8.0 or higher`). Fixed
     `cuda_bf16_native()` to require native bf16 (capability ≥ 8.0) and fall back to fp16; reran
     the SFT smoke then the full SFT stage. Base eval had run before the fix with emulated bf16.
   - Quantize stage completed quantized eval + 50-ticket benchmark, then failed writing
     `quantization.json` (`TypeError: Object of type dtype is not JSON serializable` from a
     `torch.dtype` in `bnb_config`). Fixed with `jsonable_bnb_config` /
     `effective_compute_dtype`; `quantization.json` was reconstructed from the completed
     `quantized.json` and `benchmark_quantized.json` reports without recomputation. The recorded
     quantize wall time/CU is the actual stage run time until the write error.
   - Harmless warnings: `torchao` version incompatible (PEFT disabled torchao), pip resolver
     notices about Colab's numba/cudf vs numpy 2.5.5 / pyarrow; training stack worked.
   - `Qwen3-1.7B` was used directly; `enable_thinking=False` is passed automatically by
     `posttrain/format.py` when the template supports it.

## Exact commands run (repo root `/content/toolcall-posttrain`)

```bash
bash colab/setup.sh
python scripts/colab_stage.py --check-data
python scripts/colab_stage.py --stage base \
  --output-root /content/projectb_artifacts --eval-batch-size 8 --max-new-tokens 160
python scripts/colab_stage.py --stage sft --max-steps 100 \
  --eval-batch-size 16 --max-new-tokens 128 --output-root /content/projectb_artifacts
python scripts/colab_stage.py --stage dpo --max-steps 60 \
  --eval-batch-size 16 --max-new-tokens 128 --output-root /content/projectb_artifacts
python scripts/colab_stage.py --stage grpo --max-steps 40 \
  --eval-batch-size 16 --max-new-tokens 128 --output-root /content/projectb_artifacts
python scripts/colab_stage.py --stage quantize \
  --eval-batch-size 16 --max-new-tokens 128 --bench-limit 50 \
  --output-root /content/projectb_artifacts
```

Smoke runs (separate root `/content/projectb_smoke*`, 4-8 tickets, not in reports):
`--stage sft --max-steps 2 --train-limit 16 --eval-limit 8 --eval-batch-size 4 --max-new-tokens 64`
plus `scripts/eval_stage.py --stage base_smoke --limit 4 --eval-batch-size 4 --max-new-tokens 64`.

## Imported artifacts in this repo

- `reports/{base,sft,sft_dpo,sft_dpo_grpo,quantized}.json` (+ `.md`) — Project A schema reports
  (paths normalized to `reports/predictions/<stage>.jsonl` and `data/tickets/eval.jsonl`).
- `reports/predictions/*.jsonl` — the 600 prediction rows per stage (traceable inputs).
- `reports/quantization.json`, `reports/benchmark_quantized.json`, `reports/grpo_telemetry.json`,
  `reports/grpo_reward_telemetry.jsonl`, `reports/state_{sft,dpo,grpo}.json`,
  `reports/colab_{budget,state,status}.json`.
- Large weights (`artifacts/`, `*.gguf`) are gitignored and were not imported.
