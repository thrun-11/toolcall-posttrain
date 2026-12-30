# Quantization and Throughput

Generated from `reports/quantization.json` (NF4 bitsandbytes evaluation + benchmark).

- Method: `bitsandbytes_nf4` on `artifacts/sft_dpo_grpo/final_model`
- bnb config: 4-bit=True, quant_type=nf4, double_quant=True
- Device: Tesla T4

## Accuracy delta

| Metric | Value |
| --- | --- |
| eval n | 600 |
| quantized errors | 118 |
| quantized success | 65.7% |
| quantized tool selection | 89.0% |
| quantized arg exact | 80.0% |
| reference stage | sft_dpo_grpo |
| reference success | 73.7% |
| success delta (quantized - reference) | -8.0% |

## Throughput benchmark (single-request greedy generation)

| Metric | Value |
| --- | --- |
| tickets benchmarked | 50 |
| tokens/s | 13.238 |
| p50 latency (ms) | 6303.127 |
| p95 latency (ms) | 6949.928 |
| peak GPU memory (MB) | 1416.86 |
| max new tokens | 160 |

## Unquantized vs INT8 vs NF4 comparison

| Variant | Success | Delta vs B3 | Errors | Single tok/s (p50 ms) | Batched tok/s (p50 ms) | Peak VRAM bs=1 / bs=8 (MB) |
| --- | --- | --- | --- | --- | --- | --- |
| Unquantized (fp16) | 73.7% | — | 56 | 16.47 (1605.4) | 52.92 (1059.3) | 3412.7 / 3951.5 |
| INT8 (LLM.int8) | 72.5% | -1.2 pts | 62 | 5.48 (4669.7) | 22.87 (3288.7) | 2125.2 / 2696.6 |
| NF4 (4-bit) | 65.7% | -8.0 pts | 118 | 13.24 (6303.1) | 77.61 (874.8) | 1416.9 / 1955.8 |

## Clean-checkpoint quantization (SFT → GRPO ablation, skipping DPO)

Source: `reports/ablation_sft_grpo.json` (`arvido/toolcall-posttrain-sft-grpo`).

| Variant | Success | Delta vs SFT→GRPO | Errors | Single tok/s (p50 ms) | Batched tok/s (p50 ms) | Peak VRAM bs=1 / bs=8 (MB) |
| --- | --- | --- | --- | --- | --- | --- |
| Unquantized (fp16) | 95.5% | — | 0 | 14.81 (1685.9) | 83.78 (273.7) | 3412.7 / 3951.5 |
| INT8 (LLM.int8) | 98.8% | +3.3 pts | 0 | 5.01 (4997.0) | 29.68 (762.0) | 2128.7 / 2699.2 |
| NF4 (4-bit) | 92.0% | -3.5 pts | 0 | 12.46 (1994.3) | 72.48 (316.2) | 1416.9 / 1955.8 |

Note: INT8 changed 25 tool calls relative to fp16, flipping borderline `escalation` predictions (79.2% → 98.3%); treat the INT8 gain as greedy quantization/tie-breaking variance on this synthetic slice rather than a general accuracy improvement.

## Notes / limitations

- bitsandbytes NF4 is a CUDA-only path locally; unit tests validate the config kwargs
  and save flow with mocks, and the real measurement requires a GPU runtime.
- GGUF export is optional (`scripts/export_gguf.sh`) and not part of the reported delta.
- Eval latency in stage reports may be amortized over batched generation; the
  benchmark above measures one request at a time.
