#!/usr/bin/env python3
"""Thin convenience wrapper around scripts/colab_stage.py.

Usage inside a Colab cell (from the repo root):
    !python colab/run_colab.py --stage base --output-root /content/drive/MyDrive/projectb
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

from colab_stage import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())
