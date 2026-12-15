#!/usr/bin/env bash
# Colab setup: install pinned training deps without replacing Colab's CUDA torch.
set -euo pipefail

python3 - <<'PY'
import torch
print(f"preinstalled torch={torch.__version__} cuda={torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"gpu={torch.cuda.get_device_name(0)}")
PY

python3 -m pip install -q -r requirements-colab.txt

python3 - <<'PY'
import bitsandbytes, datasets, peft, torch, transformers, trl
print("versions:")
for mod in (torch, transformers, trl, peft, datasets, bitsandbytes):
    print(f"  {mod.__name__}=={mod.__version__}")
print(f"cuda_available={torch.cuda.is_available()}")
PY
