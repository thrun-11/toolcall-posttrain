# Quantization and Throughput

Generated from `reports/quantization.json` (NF4 bitsandbytes evaluation + benchmark).

**Status: PENDING** — quantized stage (B4) has not been run yet.

Planned measurement: load the merged final model with bitsandbytes NF4, re-run the
600-ticket eval into `reports/quantized.json`, measure accuracy delta vs the
unquantized stage, and benchmark tokens/s, p50/p95 latency and peak GPU memory
with `scripts/benchmark.py` (`reports/benchmark_quantized.json`). Code paths are
covered by mock-based unit tests (`tests/test_quantize_benchmark.py`).
