# Colab quickstart

See [RUNBOOK.md](RUNBOOK.md) for the full click-by-click guide, budget table,
resume recovery and troubleshooting. A real Tesla T4 run completed all stages
(B0–B4); see `reports/colab-status.md` and `reports/final-comparison.md`.

- Notebook: `colab/ProjectB_ToolCall_Posttrain.ipynb`
- Setup: `bash colab/setup.sh` (installs `requirements-colab.txt`, keeps
  Colab's CUDA torch)
- Orchestrator: `python scripts/colab_stage.py --stage all --output-root /content/drive/MyDrive/projectb_toolcall`
- Compute budget: ~4.1 expected L4-hours (~6.15 CU at 1.5 CU/hr), hard stop
  80 CU enforced by `colab_budget.json`.
- Stop the runtime when done: **Runtime → Disconnect and delete runtime**.

Local offline orchestration check (no GPU):

```bash
python scripts/colab_stage.py --dry-list
python scripts/colab_stage.py --dry-run --eval-limit 2 --output-root /tmp/pb_dry
```
