#!/usr/bin/env bash
# Optional GGUF export for the merged stage model using llama.cpp.
#
# Usage:
#   scripts/export_gguf.sh artifacts/sft_dpo_grpo/final_model artifacts/sft_dpo_grpo_q4_k_m.gguf
#
# Requires a llama.cpp checkout at $LLAMA_CPP (default /content/llama.cpp) with
# convert_hf_to_gguf.py and the quantize binary built. Large .gguf files are
# gitignored and should stay in Drive / artifacts.
set -euo pipefail

MODEL_DIR="${1:-artifacts/sft_dpo_grpo/final_model}"
OUT_GGUF="${2:-artifacts/sft_dpo_grpo_q4_k_m.gguf}"
LLAMA_CPP="${LLAMA_CPP:-/content/llama.cpp}"
QUANT_TYPE="${QUANT_TYPE:-Q4_K_M}"

if [ ! -d "$MODEL_DIR" ]; then
  echo "model dir not found: $MODEL_DIR" >&2
  exit 1
fi
if [ ! -f "$LLAMA_CPP/convert_hf_to_gguf.py" ]; then
  echo "llama.cpp not found at $LLAMA_CPP (clone it and build quantize, or skip GGUF)" >&2
  exit 1
fi

mkdir -p "$(dirname "$OUT_GGUF")"
python3 "$LLAMA_CPP/convert_hf_to_gguf.py" "$MODEL_DIR" --outtype f16 --outfile "${OUT_GGUF%.gguf}.f16.gguf"
if [ -x "$LLAMA_CPP/build/bin/llama-quantize" ]; then
  "$LLAMA_CPP/build/bin/llama-quantize" "${OUT_GGUF%.gguf}.f16.gguf" "$OUT_GGUF" "$QUANT_TYPE"
else
  echo "quantize binary missing; leaving fp16 GGUF at ${OUT_GGUF%.gguf}.f16.gguf" >&2
fi
echo "exported $OUT_GGUF"
