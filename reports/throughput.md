# Quantization and Throughput

Generated from `reports/quantization.json` (NF4 bitsandbytes evaluation + benchmark).

- Method: `bitsandbytes_nf4` on `sft_dpo_grpo/final_model (Colab)`
- bnb config: 4-bit=True, quant_type=nf4, double_quant=True
- Device: Tesla T4

## Accuracy delta

| Metric | Value |
| --- | --- |
| eval n | 600 |
| quantized errors | 9 |
| quantized success | 69.0% |
| quantized tool selection | 93.8% |
| quantized arg exact | 76.7% |
| reference stage | sft_dpo_grpo |
| reference success | 81.5% |
| success delta (quantized - reference) | -12.5% |

## Throughput benchmark (single-request greedy generation)

| Metric | Value |
| --- | --- |
| tickets benchmarked | 50 |
| tokens/s | 14.451 |
| p50 latency (ms) | 1632.185 |
| p95 latency (ms) | 2110.745 |
| peak GPU memory (MB) | 1397.36 |
| max new tokens | 128 |

## Notes / limitations

- bitsandbytes NF4 is a CUDA-only path locally; unit tests validate the config kwargs
  and save flow with mocks, and the real measurement requires a GPU runtime.
- GGUF export is optional (`scripts/export_gguf.sh`) and not part of the reported delta.
- Eval latency in stage reports may be amortized over batched generation; the
  benchmark above measures one request at a time.
