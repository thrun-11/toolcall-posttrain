#!/usr/bin/env python3
"""Train one stage (sft | dpo | grpo) from a YAML config."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from posttrain.trainers import load_config, run_dpo, run_grpo, run_sft  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run a post-training stage.")
    parser.add_argument("--config", required=True, help="YAML config path")
    parser.add_argument("--stage", choices=["sft", "dpo", "grpo"], required=True)
    parser.add_argument("--output-dir", default=None, help="override output_dir")
    args = parser.parse_args(argv)
    cfg = load_config(args.config)
    if args.output_dir:
        cfg["output_dir"] = args.output_dir
    if "output_dir" not in cfg:
        parser.error("config must define output_dir")
    if args.stage == "sft":
        result = run_sft(cfg)
    elif args.stage == "dpo":
        result = run_dpo(cfg)
    else:
        result = run_grpo(cfg)
    print(json.dumps(result.get("state", result), indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
