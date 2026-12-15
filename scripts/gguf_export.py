#!/usr/bin/env python3
"""Export the merged final model to GGUF and quantize it with llama.cpp.

Example:
    python scripts/gguf_export.py --model-dir artifacts/sft_dpo_grpo/final_model \
        --out artifacts/sft_dpo_grpo_q4_k_m.gguf --quant-type Q4_K_M \
        --llama-cpp /content/llama.cpp --report reports/gguf.json
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]


def run_cmd(cmd: list[str], *, cwd: Path | None = None, timeout: int | None = None) -> dict[str, Any]:
    t0 = time.perf_counter()
    proc = subprocess.run(
        cmd,
        cwd=str(cwd) if cwd else None,
        capture_output=True,
        text=True,
        timeout=timeout,
    )
    return {
        "cmd": cmd,
        "returncode": proc.returncode,
        "seconds": round(time.perf_counter() - t0, 2),
        "stdout_tail": proc.stdout[-2000:],
        "stderr_tail": proc.stderr[-2000:],
    }


def _size_mb(path: Path) -> float | None:
    if not path.exists():
        return None
    return round(path.stat().st_size / (1024.0 * 1024.0), 2)


def ensure_llama_cpp(llama_dir: Path, log: list[dict[str, Any]]) -> bool:
    if not (llama_dir / "convert_hf_to_gguf.py").exists():
        res = run_cmd(
            ["git", "clone", "--depth", "1", "https://github.com/ggml-org/llama.cpp.git", str(llama_dir)],
            timeout=300,
        )
        log.append(res)
        if res["returncode"] != 0:
            return False
    return (llama_dir / "convert_hf_to_gguf.py").exists()


def ensure_conversion_deps(log: list[dict[str, Any]]) -> None:
    res = run_cmd(
        [sys.executable, "-m", "pip", "install", "-q", "gguf", "sentencepiece", "protobuf"],
        timeout=300,
    )
    log.append(res)


def ensure_quantize_binary(llama_dir: Path, log: list[dict[str, Any]]) -> Path | None:
    candidates = [
        llama_dir / "build" / "bin" / "llama-quantize",
        llama_dir / "build" / "llama-quantize",
        llama_dir / "llama-quantize",
    ]
    for path in candidates:
        if path.exists() and os.access(path, os.X_OK):
            return path
    # Try a prebuilt release binary download (Linux x64) before compiling.
    if not (llama_dir / "build" / "CMakeCache.txt").exists():
        res = run_cmd(
            ["cmake", "-S", str(llama_dir), "-B", str(llama_dir / "build"),
             "-DGGML_CUDA=OFF", "-DLLAMA_BUILD_TESTS=OFF",
             "-DLLAMA_BUILD_EXAMPLES=OFF", "-DLLAMA_BUILD_SERVER=OFF",
             "-DLLAMA_CURL=OFF", "-DGGML_NATIVE=OFF"],
            timeout=300,
        )
        log.append(res)
    jobs = str(max(1, os.cpu_count() or 2))
    res = run_cmd(
        ["cmake", "--build", str(llama_dir / "build"), "--target", "llama-quantize", "-j", jobs],
        timeout=1200,
    )
    log.append(res)
    for path in candidates:
        if path.exists() and os.access(path, os.X_OK):
            return path
    return None


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--quant-type", default="Q4_K_M")
    parser.add_argument("--llama-cpp", default="/content/llama.cpp")
    parser.add_argument("--report", default="reports/gguf.json")
    parser.add_argument("--keep-f16", action="store_true")
    args = parser.parse_args(argv)

    model_dir = Path(args.model_dir)
    if not model_dir.is_absolute():
        model_dir = ROOT / model_dir
    out_path = Path(args.out)
    if not out_path.is_absolute():
        out_path = ROOT / out_path
    report_path = Path(args.report)
    if not report_path.is_absolute():
        report_path = ROOT / report_path
    llama_dir = Path(args.llama_cpp)
    log: list[dict[str, Any]] = []
    report: dict[str, Any] = {
        "model_dir": str(model_dir),
        "out": str(out_path),
        "quant_type": args.quant_type,
        "llama_cpp": str(llama_dir),
        "status": "failed",
        "log": log,
    }
    started = time.perf_counter()
    try:
        if not (model_dir / "config.json").exists():
            raise FileNotFoundError(f"model dir missing config.json: {model_dir}")
        out_path.parent.mkdir(parents=True, exist_ok=True)
        if not ensure_llama_cpp(llama_dir, log):
            raise RuntimeError("llama.cpp checkout unavailable")
        ensure_conversion_deps(log)
        f16_path = out_path.with_name(out_path.stem + ".f16.gguf")
        res = run_cmd(
            [sys.executable, str(llama_dir / "convert_hf_to_gguf.py"), str(model_dir),
             "--outtype", "f16", "--outfile", str(f16_path)],
            timeout=1200,
        )
        log.append(res)
        report["f16_gguf"] = str(f16_path)
        report["f16_size_mb"] = _size_mb(f16_path)
        if res["returncode"] != 0:
            raise RuntimeError("convert_hf_to_gguf.py failed")
        quantize_bin = ensure_quantize_binary(llama_dir, log)
        if quantize_bin is None:
            raise RuntimeError("llama-quantize binary unavailable")
        res = run_cmd(
            [str(quantize_bin), str(f16_path), str(out_path), args.quant_type],
            timeout=1200,
        )
        log.append(res)
        if res["returncode"] != 0 or not out_path.exists():
            raise RuntimeError("llama-quantize failed")
        report["size_mb"] = _size_mb(out_path)
        report["status"] = "completed"
        if not args.keep_f16 and f16_path.exists():
            f16_path.unlink()
            report["f16_removed"] = True
    except Exception as exc:  # noqa: BLE001
        report["error"] = f"{type(exc).__name__}: {exc}"
    report["seconds"] = round(time.perf_counter() - started, 2)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print("GGUF_EXPORT_RESULT " + json.dumps(
        {k: report.get(k) for k in ("status", "out", "quant_type", "size_mb", "error")},
        sort_keys=True,
    ))
    return 0 if report["status"] == "completed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
