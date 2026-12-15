# Colab Runbook — Project B Tool-Calling Post-Training

Run the real Qwen3-1.7B stages (B0–B4) on a Colab **L4 24 GB** GPU with the
reproducible orchestrator `scripts/colab_stage.py` (or the notebook
`colab/ProjectB_ToolCall_Posttrain.ipynb`). Everything is resumable and writes
a budget tracker; stages already completed are skipped.

## 1. Compute budget

Colab bills GPU compute units (CU); the L4 rate used here is **1.5 CU/hour**.
The project has 200 CU; target ≤ 60–80 CU and hard-stop at **80 CU**
(`--max-cu 80`, enforced by `BudgetTracker` in `scripts/colab_stage.py`).

| Stage | What runs | Expected L4 hours | Expected CU | Cumulative CU |
|---|---|---|---|---|
| base | eval Qwen/Qwen3-1.7B on 600 tickets | 0.4 | 0.6 | 0.6 |
| sft | QLoRA SFT (2 epochs) + 600-ticket eval | 0.8 | 1.2 | 1.8 |
| dpo | QLoRA DPO (max 200 steps) + 600-ticket eval | 1.0 | 1.5 | 3.3 |
| grpo | QLoRA GRPO (max 150 steps, G=4) + 600-ticket eval | 1.5 | 2.25 | 5.55 |
| quantize | NF4 load + 600-ticket eval + 50-ticket benchmark | 0.4 | 0.6 | 6.15 |
| **Total** | | **4.1** | **6.15** | |

Contingency for retries/queueing: budget up to ~10 L4-hours (~15 CU), still far
below the 60–80 CU target and the 80 CU hard stop. Large artifacts (final model
checkpoints) stay on Google Drive / `/content`; only small JSON/MD/JSONL report
files are copied back to the git repo (`reports/`).

## 2. One-time setup (click-by-click)

1. Open `https://colab.research.google.com/` in the logged-in browser.
2. Click **Upload notebook** and select `colab/ProjectB_ToolCall_Posttrain.ipynb`
   (or click **New notebook** and paste cells from the notebook).
3. Top menu **Runtime → Change runtime type**:
   - Hardware accelerator: **GPU**
   - GPU type: **L4** (fallback: **T4** if L4 is not offered; avoid A100 —
     it burns CU faster than needed for a 1.7B model).
   - Click **Save**.
4. Click **Connect** (top right). Wait for the green checkmark.
5. Run the **Setup** cell: it installs `requirements-colab.txt` without
   touching Colab's preinstalled CUDA `torch`:
   ```bash
   bash colab/setup.sh
   ```
   Recorded pins: `transformers==5.27.1`, `peft==0.22.0`, `trl==1.20.0`,
   `datasets==5.2.0`, `accelerate==1.16.0`, `tokenizers==0.23.3`,
   `huggingface-hub==2.7.0`, `numpy==2.5.5`, `PyYAML==6.0.5`,
   `bitsandbytes==0.51.0`; Colab's preinstalled `torch` (CUDA 13 build) is kept.
6. Run the **Repo** cell: upload `toolcall-posttrain.zip` (repo without
   `.venv`, `.git`, `artifacts`) into `/content` and unzip it:
   ```bash
   cd /content && unzip -q toolcall-posttrain.zip -d toolcall-posttrain
   cd /content/toolcall-posttrain
   ```
7. (Optional but recommended) **Mount Drive** so checkpoints survive a
   disconnect: run the Drive cell (`from google.colab import drive;
   drive.mount('/content/drive')`), which sets:
   ```bash
   export OUTPUT_ROOT=/content/drive/MyDrive/projectb_toolcall
   ```
   If Drive is not mounted, `OUTPUT_ROOT=/content/projectb_toolcall` and you
   must download the zip before disconnecting.
8. Run the **Data sanity** cell:
   ```bash
   python scripts/colab_stage.py --check-data
   ```
   It verifies row counts (train 2400 / eval 600 / unlabeled 1200) and SHA-256
   hashes against `data/MANIFEST.md`.

## 3. Running stages

Each stage is a standalone, idempotent command. Run them in order
(`base → sft → dpo → grpo → quantize`), or run everything with `--stage all`.
Stage hyperparameters come from `configs/sft.yaml`, `configs/dpo.yaml`,
`configs/grpo.yaml`; model choice and the Qwen2.5 fallback are recorded in
`configs/model.yaml`. By default `colab_stage.py` trains 16-bit LoRA (fits a
T4/L4 for a 1.7B model and merges cleanly into `final_model`); pass `--qlora`
to train with 4-bit NF4 QLoRA instead (requires enough VRAM to merge the
adapter at save time). On T4 (no bf16) the orchestrator switches TRL from
bf16 to fp16 automatically.

```bash
cd /content/toolcall-posttrain
export OUTPUT_ROOT=/content/drive/MyDrive/projectb_toolcall

# Plan + budget (no GPU work)
python scripts/colab_stage.py --dry-list

# B0: base model eval (600 tickets)
python scripts/colab_stage.py --stage base --output-root "$OUTPUT_ROOT" --eval-batch-size 8

# B1: SFT + eval
python scripts/colab_stage.py --stage sft --output-root "$OUTPUT_ROOT" --eval-batch-size 8

# B2: DPO + eval
python scripts/colab_stage.py --stage dpo --output-root "$OUTPUT_ROOT" --eval-batch-size 8

# B3: GRPO + eval
python scripts/colab_stage.py --stage grpo --output-root "$OUTPUT_ROOT" --eval-batch-size 8

# B4: NF4 quantized eval + throughput benchmark
python scripts/colab_stage.py --stage quantize --output-root "$OUTPUT_ROOT" --eval-batch-size 8 --bench-limit 50
```

Time estimates per stage (L4): base ~20–25 min, SFT ~45 min incl. eval,
DPO ~60 min, GRPO ~90 min, quantize ~25 min. Smoke test with a tiny subset first:

```bash
python scripts/colab_stage.py --stage sft --max-steps 2 --train-limit 32 \
  --eval-limit 20 --eval-batch-size 4 --output-root /content/smoke
```

Fallback model (only if Qwen3 template/TRL integration fails):

```bash
python scripts/colab_stage.py --stage all --force-model-id Qwen/Qwen2.5-1.5B-Instruct \
  --output-root "$OUTPUT_ROOT"
```

## 4. Resume / disconnect recovery

All progress lives under `--output-root` (Drive when mounted):

- `colab_state.json` — per-stage status (`running` / `completed` / `failed`)
  plus train step, loss, eval success rate.
- `colab_budget.json` — every run's wall time, cumulative hours and CU
  estimated as `GPU hours × 1.5 CU/hr`; stops if `used_cu >= --max-cu` (80).
- `<stage>/state.json` + `checkpoint-N/` — TRL resume markers
  (`resume_or_skip` resumes the latest checkpoint or skips a completed stage).
- `reports/<stage>.json` + `predictions/<stage>.jsonl` — eval artifacts;
  existing reports are reused unless `--force` is passed.

After a Colab disconnect: reconnect, re-run setup (if the runtime was
recycled), mount Drive, then simply re-run the same stage command or the
**Resume cell**:

```bash
python scripts/colab_stage.py --stage all --output-root "$OUTPUT_ROOT" --eval-batch-size 8
```

Completed training stages are skipped by `state.json`; interrupted training
resumes from the newest `checkpoint-N`; completed eval reports are reused.
Use `--force` only to deliberately re-run eval/training.

## 5. Artifact download

Reports are small; zip and download them from the **Artifacts** cell:

```python
import shutil
from google.colab import files
shutil.make_archive('/content/projectb_reports', 'zip', '/content/projectb_artifacts', 'reports')
shutil.copy('/content/projectb_artifacts/colab_budget.json', '/content/')
shutil.copy('/content/projectb_artifacts/colab_state.json', '/content/')
files.download('/content/projectb_reports.zip')
files.download('/content/colab_budget.json')
files.download('/content/colab_state.json')
```

Put the downloaded `reports/*.json` into the repo `reports/` directory and run
`python scripts/make_reports.py` to regenerate comparison/README numbers.
Download the final model checkpoints from Drive only if needed; they are large
and gitignored (`artifacts/`, `*.gguf`).

## 6. Stop burning compute units (mandatory at the end)

1. Run the **Disconnect** cell (`runtime.unassign()` where available).
2. In the UI: **Runtime → Disconnect and delete runtime**, then confirm.
3. Verify the top-right button says **Connect** (not Connected); check
   **Runtime → Manage sessions** shows no active session.
4. Record the used CU from `colab_budget.json` (and Colab's own usage panel
   if shown) in `reports/colab_status.json` / `reports/colab-status.md`.

## 7. Known failure fixes

- **Pinned dependency resolution fails (transformers/trl/peft)**: install in
  the order `transformers==5.27.1 peft==0.22.0 trl==1.20.0 datasets==5.2.0
  accelerate==1.16.0 bitsandbytes==0.51.0`; if Colab's preinstalled CUDA
  torch is too old for the wheel, restart the runtime once after install
  (the notebook prints `torch.__version__` and `cuda_available`).
- **TRL API drift (`processing_class` vs `tokenizer`, `SFTConfig` fields)**:
  `posttrain/trainers.py` already filters config kwargs to dataclass fields
  and chooses `processing_class` when present. If a new error mentions
  `max_length` vs `max_seq_length`, keep `max_length` in the YAML — the helper
  maps it automatically.
- **DPO `ref_model=None` / empty path error**: with PEFT (`lora: true`) TRL
  disables the adapter for the reference model; the trainer passes
  `ref_model=None` only for PEFT and a deep-copied model otherwise. Ensure
  `configs/dpo.yaml` keeps `lora: true` on Colab.
- **bitsandbytes / NF4 error (`requires CUDA`, `libbitsandbytes_cuda*.so`)**:
  confirm Runtime is **L4/T4 GPU** (not CPU), run `bash colab/setup.sh`, and
  restart the runtime if the CUDA library was installed after `torch` loaded.
  Locally, 4-bit paths raise `RuntimeError("bitsandbytes quantization requires
  a CUDA device")` by design; tests use mocks.
- **CUDA OOM during SFT/DPO/GRPO**: lower `per_device_train_batch_size` to 1
  via the YAML, raise `gradient_accumulation_steps` to 16, keep
  `gradient_checkpointing: true`, or run with `--eval-batch-size 4`. For GRPO
  lower `num_generations` from 4 to 2.
- **vLLM**: not installed by default (it can pull a conflicting torch).
  HF `generate` with batched eval (`--eval-batch-size 8`) is the supported
  path. If you want vLLM, install `vllm==0.35.0` only after training and
  verify `import vllm` doesn't change torch; otherwise stay on HF generate.
- **Qwen3 output contains a thinking block / chat template error**: the repo
  passes `enable_thinking=False` automatically when the tokenizer template
  supports it. If Qwen3 template still misbehaves, switch to the fallback
  `Qwen/Qwen2.5-1.5B-Instruct`.
- **Drive not mounted / quota exceeded**: use
  `--output-root /content/projectb_artifacts` and download the reports zip
  before the runtime is recycled.
- **Session times out mid-eval**: eval writes predictions only after the full
  ticket loop; rerun the same stage (training is skipped; eval restarts from
  ticket 0). For very large eval subsets use `--eval-limit` to smoke-test.
