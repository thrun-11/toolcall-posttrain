# GPU Execution Status — Project B (Full-Config Kaggle T4 Rerun)

**STATUS: COMPLETED** — all five full-config stages (B0 base, B1 SFT, B2 DPO, B3 multi-turn GRPO,
B4 NF4 + INT8 quantized) ran unattended on **Kaggle Notebooks (Tesla T4, 14.6 GB VRAM)** from
commit `aa45480` (with the Qwen3 `<think>` non-thinking stub fix) and were scored on the full
600-ticket eval set using Project A's eval harness.

## Environment and runtime

- Platform: Kaggle Notebooks (`arvido/toolcall-posttrain-rerun`, free T4 x2, pinned `CUDA_VISIBLE_DEVICES=0`).
- Reason for Kaggle: Colab Google AI Pro CU balance unexpectedly dropped from `189.11 CU` to `0.00 CU` (Dec 2026 `googlecolab/colabtools` #6510–#6585).
- GPU: Tesla T4 (14.6 GB VRAM, `fp16` auto-fallback); `torch==2.11.0+cu130`, `Python 3.13.16`.
- Pinned installs from `requirements-colab.txt`:
  `transformers==5.27.1`, `trl==1.20.0`, `peft==0.22.0`, `datasets==5.2.0`,
  `accelerate==1.16.0`, `bitsandbytes==0.51.0`.
- Total wall time: **244.43 minutes (4.07 GPU-hours)** on Kaggle's free weekly quota (`0.000 CU` billed).

## Stage results (full 600-ticket eval, Project A harness)

| Stage | Steps | N | Errors | Success | Tool Sel. | Arg Exact | Final Answer | Abstain Recall | False Esc. | Wall (min) |
|---|---|---|---|---|---|---|---|---|---|---|
| base (B0) | eval 600 | 600 | 0 | 47.0% | 62.8% | 62.8% | 80.3% | 16.7% | 0.0% | 5.42 |
| sft (B1) | 300 | 600 | 0 | **94.3%** | **99.7%** | **94.3%** | **99.7%** | **100.0%** | 0.6% | 54.22 |
| sft_dpo (B2) | 250 | 600 | 71 | 61.7% | 93.3% | 87.2% | 76.7% | 95.8% | 0.6% | 54.17 |
| sft_dpo_grpo (B3) | 150 (multi-turn) | 600 | 56 | 73.7% | 97.3% | 93.0% | 87.3% | 94.2% | 0.6% | 86.76 |
| quantized NF4 (B4) | eval + bench | 600 | 118 | 65.7% | 89.0% | 80.0% | 84.0% | 94.2% | 0.6% | 42.86* |
| quantized INT8 (B4) | eval + bench | 600 | 62 | **72.5%** | 94.7% | 88.3% | 85.0% | 96.2% | 0.8% | *incl. above* |

*\*Quantize wall time covers NF4 eval, INT8 eval, and all 3 throughput benchmarks (50 tickets each).*

## Key findings

1. **Qwen3 `<think>` alignment fix (`aa45480`) validated:** B1 SFT jumped from **0.0%** (broken Dec 15 A100 run) / **73.2%** (partial Dec 15 T4 run) to **94.3% success, 99.7% tool selection, 100.0% abstention recall, 0 errors**.
2. **B2 DPO over-optimization:** Loss collapsed to `0.00015` by step 40 and `2.5e-6` by step 240 on 6,000 synthetic corruption pairs at `lr=5e-5`, introducing Turn 2 JSON formatting drift (`71` errors) and dropping success from `94.3%` to `61.7%`.
3. **B3 multi-turn GRPO recovery:** Across 2,400 scored multi-turn rollouts, GRPO recovered **+12.0 pts** over DPO (`61.7% → 73.7%`) with **`mean_facts_complete: 0.723`** (vs `0.000` in the old single-turn T4 run) and `mean_total: 2.947`.
4. **INT8 vs NF4 trade-off:** INT8 retains **72.5%** (−1.2 pts vs B3) while NF4 drops to **65.7%** (−8.0 pts vs B3), cuts peak VRAM by ~58% (`1416.9 MB` single-req), and hits the highest batched throughput (`77.6 tok/s` vs `52.9` unquantized and `22.9` INT8).
5. **Follow-up experiment (COMPLETED):** Multi-turn GRPO starting directly from SFT (`arvido/toolcall-posttrain-sft-grpo`, skipping the over-trained DPO stage) finished in **130.26 minutes (2.17 GPU-hours)** on Tesla T4 (`0.000 CU` billed).

### Follow-up ablation: `SFT → multi-turn GRPO` (skipping DPO, 600-ticket eval)

| Stage | Steps | N | Errors | Success | Tool Sel. | Arg Exact | Final Answer | Abstain Recall | False Esc. | Wall (min) |
|---|---|---|---|---|---|---|---|---|---|---|
| `sft` (ablation init) | 300 | 600 | 0 | **95.5%** | 99.7% | 95.5% | 99.7% | 100.0% | 0.6% | 49.56 |
| `sft → grpo` | 150 (multi-turn) | 600 | 0 | **95.5%** | 99.7% | 95.5% | 99.7% | 100.0% | 0.6% | 58.11 |
| `quantized` NF4 | eval + bench | 600 | 0 | 92.0% | 98.5% | 94.3% | 97.3% | 97.1% | 0.6% | 21.08* |
| `quantized` INT8 | eval + bench | 600 | 0 | **98.8%** | 99.7% | 99.3% | 99.2% | 100.0% | 0.0% | *incl. above* |

- **Skipping DPO beats `SFT → DPO → GRPO` by +21.8 pts** (`95.5%` vs `73.7%`, `0` errors vs `56`).
- **Reward saturation:** Across all 2,400 multi-turn GRPO rollouts, `0` scored below the max reward `3.2` (`mean_facts_complete: 1.0`, `mean_args_exact: 1.0`, `tool_call_rate: 1.0`, `mean_penalties: 0.0`), leaving zero group-relative advantage variance and resulting in `0` changed tool calls relative to `sft`.
- **Clean-checkpoint quantization:** NF4 retained `92.0%` (`0` errors, `1416.9 MB` VRAM, `72.48 tok/s` batched bs=8); INT8 scored `98.8%` (`0` errors, `25` changed tool calls on borderline escalation tickets where greedy tie-breaking flipped `escalation` from `79.2%` to `98.3%`). Full metrics: `reports/ablation_sft_grpo.json`.
