"""Mock-based tests for quantization configs, benchmark stats and eval_stage CLI."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
EVAL_STAGE = ROOT / "scripts" / "eval_stage.py"
BENCHMARK = ROOT / "scripts" / "benchmark.py"
EVAL_TICKETS = ROOT / "data" / "tickets" / "eval.jsonl"


def write_subset(path: Path, n: int = 2) -> Path:
    rows = [json.loads(l) for l in EVAL_TICKETS.read_text().splitlines() if l.strip()]
    path.write_text("".join(json.dumps(r) + "\n" for r in rows[:n]), encoding="utf-8")
    return path


def test_bnb_config_kwargs_nf4_and_8bit():
    import torch

    from posttrain.quantize import bnb_config_kwargs, quantization_report

    kwargs = bnb_config_kwargs(load_in_4bit=True)
    assert kwargs["load_in_4bit"] is True
    assert kwargs["bnb_4bit_quant_type"] == "nf4"
    assert kwargs["bnb_4bit_compute_dtype"] is torch.bfloat16
    assert kwargs["bnb_4bit_use_double_quant"] is True
    eight = bnb_config_kwargs(load_in_4bit=False)
    assert eight == {"load_in_4bit": False, "load_in_8bit": True}
    rep = quantization_report("some/model")
    assert rep["method"] == "bitsandbytes_nf4"
    assert rep["bnb_config"]["bnb_4bit_quant_type"] == "nf4"
    assert rep["bnb_config"]["bnb_4bit_compute_dtype"] == "bfloat16"
    json.dumps(rep)  # report must be JSON serializable


def test_quantize_bnb_requires_cuda(monkeypatch):
    import torch

    from posttrain.quantize import quantize_bnb

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(RuntimeError, match="CUDA"):
        quantize_bnb("Qwen/Qwen3-1.7B")


def test_quantize_bnb_kwargs_and_save_with_mocks(monkeypatch, tmp_path):
    import torch
    import transformers

    import posttrain.quantize as quant

    captured = {}
    sentinel_cfg = object()

    class FakeModel:
        def save_pretrained(self, path):
            captured["model_saved"] = path

    class FakeTok:
        def save_pretrained(self, path):
            captured["tok_saved"] = path

    def fake_build(**kwargs):
        captured["config_kwargs"] = kwargs
        return sentinel_cfg

    def fake_from_pretrained(model_id, **kwargs):
        captured["model_id"] = model_id
        captured["from_kwargs"] = kwargs
        return FakeModel()

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(quant, "build_bnb_config", fake_build)
    monkeypatch.setattr(
        transformers.AutoModelForCausalLM,
        "from_pretrained",
        staticmethod(fake_from_pretrained),
    )
    monkeypatch.setattr(
        transformers.AutoTokenizer,
        "from_pretrained",
        staticmethod(lambda model_id, **kw: FakeTok()),
    )

    class ModelLike:
        class config:
            _name_or_path = "artifacts/sft_dpo_grpo/final_model"

    out = tmp_path / "quantized"
    model = quant.quantize_bnb(ModelLike(), load_in_4bit=True, save_dir=out)
    assert isinstance(model, FakeModel)
    assert captured["config_kwargs"]["load_in_4bit"] is True
    assert captured["config_kwargs"]["quant_type"] == "nf4"
    assert captured["model_id"] == "artifacts/sft_dpo_grpo/final_model"
    assert captured["from_kwargs"]["quantization_config"] is sentinel_cfg
    assert captured["from_kwargs"]["device_map"] == "auto"
    assert captured["model_saved"] == str(out)
    assert captured["tok_saved"] == str(out)


def test_summarize_benchmark_stats():
    from posttrain.benchmark import summarize_benchmark

    summary = summarize_benchmark(
        [10.0, 20.0, 30.0, 40.0],
        100,
        2.0,
        123.456,
        n=4,
        prompt_tokens=200,
        max_new_tokens=64,
        device="test-gpu",
    )
    assert summary["n"] == 4
    assert summary["tokens_per_s"] == 50.0
    assert summary["p50_ms"] == 25.0
    assert summary["p95_ms"] == 38.5
    assert summary["mean_ms"] == 25.0
    assert summary["peak_memory_mb"] == 123.46
    assert summary["prompt_tokens"] == 200
    assert summary["device"] == "test-gpu"
    empty = summarize_benchmark([], 0, 0.0, None)
    assert empty["tokens_per_s"] == 0.0 and empty["p50_ms"] is None


def test_benchmark_throughput_with_callable_fake():
    from posttrain.benchmark import benchmark_throughput
    from posttrain.model import load_tiny_model

    tickets = [
        {"id": "t1", "message": "Where is ORD-1002?"},
        {"id": "t2", "message": "Refund?"},
    ]

    def fake_model(prompt, max_new_tokens=64):
        return "hello world from fake model"

    tokenizer = load_tiny_model()[1]
    metrics = benchmark_throughput(fake_model, tokenizer, tickets, max_new_tokens=16)
    expected_tokens = 2 * len(tokenizer.encode("hello world from fake model"))
    assert metrics["n"] == 2
    assert metrics["generated_tokens"] == expected_tokens
    assert metrics["tokens_per_s"] > 0
    assert metrics["p50_ms"] is not None and metrics["p95_ms"] is not None
    assert metrics["max_new_tokens"] == 16
    assert "device" in metrics


def test_eval_stage_cli_tiny_writes_predictions_and_report(tmp_path):
    tickets = write_subset(tmp_path / "tickets.jsonl", 2)
    preds = tmp_path / "pred.jsonl"
    out = tmp_path / "smoke.json"
    result = subprocess.run(
        [
            sys.executable,
            str(EVAL_STAGE),
            "--stage",
            "smoke",
            "--model-id",
            "tiny",
            "--tickets",
            str(tickets),
            "--predictions",
            str(preds),
            "--out",
            str(out),
            "--max-new-tokens",
            "8",
        ],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr[-2000:]
    marker = [l for l in result.stdout.splitlines() if l.startswith("EVAL_STAGE_RESULT ")]
    assert marker
    payload = json.loads(marker[-1].split(" ", 1)[1])
    assert payload["status"] == "ok" and payload["n"] == 2
    rows = [json.loads(l) for l in preds.read_text().splitlines() if l.strip()]
    assert len(rows) == 2
    assert {r["ticket_id"] for r in rows} == {"t-eval-0001", "t-eval-0002"}
    report = json.loads(out.read_text())
    assert report["n"] == 2 and report["stage"] == "smoke"
    assert report["model_id"] == "tiny"
    assert out.with_suffix(".md").exists()


def test_eval_stage_batched_path_and_exit_codes(tmp_path, monkeypatch, capsys):
    from eval.report import CoverageError
    from posttrain.model import load_tiny_model
    import scripts.eval_stage as es

    tickets_path = write_subset(tmp_path / "tickets.jsonl", 2)
    model, tokenizer = load_tiny_model(seed=0)
    summary = es.evaluate_stage(
        "batched",
        "tiny",
        tickets_path,
        tmp_path / "pred.jsonl",
        tmp_path / "batched.json",
        max_new_tokens=8,
        batch_size=2,
        model=model,
        tokenizer=tokenizer,
    )
    assert summary["n"] == 2
    rows = [json.loads(l) for l in (tmp_path / "pred.jsonl").read_text().splitlines() if l.strip()]
    assert len(rows) == 2
    assert all(r["latency_ms"] is not None for r in rows)
    assert (tmp_path / "tickets_batched_2.jsonl").exists()
    # Invalid predictions coverage -> exit code 2.
    original = es.evaluate_stage
    monkeypatch.setattr(
        es, "evaluate_stage", lambda *a, **k: (_ for _ in ()).throw(CoverageError(missing=["x"]))
    )
    code = es.main(["--stage", "x", "--model-id", "tiny", "--tickets", str(tickets_path), "--out", str(tmp_path / "x.json")])
    assert code == 2
    assert "CoverageError" in capsys.readouterr().err
    monkeypatch.setattr(es, "evaluate_stage", original)
    # Missing tickets file -> exit code 1.
    code = es.main(["--stage", "x", "--model-id", "tiny", "--tickets", str(tmp_path / "missing.jsonl"), "--out", str(tmp_path / "y.json")])
    assert code == 1


def test_benchmark_cli_tiny(tmp_path):
    tickets = write_subset(tmp_path / "tickets.jsonl", 2)
    out = tmp_path / "bench.json"
    result = subprocess.run(
        [
            sys.executable,
            str(BENCHMARK),
            "--stage",
            "smoke",
            "--model-id",
            "tiny",
            "--tickets",
            str(tickets),
            "--limit",
            "2",
            "--max-new-tokens",
            "4",
            "--out",
            str(out),
        ],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr[-2000:]
    report = json.loads(out.read_text())
    assert report["stage"] == "smoke" and report["limit"] == 2
    assert report["metrics"]["n"] == 2
    assert report["metrics"]["tokens_per_s"] >= 0


def test_benchmark_throughput_reports_single_and_batched():
    from posttrain.benchmark import benchmark_throughput
    from posttrain.model import load_tiny_model

    model, tokenizer = load_tiny_model(seed=0)
    tickets = [
        {"id": "t1", "message": "Where is ORD-1002?"},
        {"id": "t2", "message": "Refund?"},
    ]
    metrics = benchmark_throughput(model, tokenizer, tickets, max_new_tokens=4, batch_size=2)
    assert metrics["single_request"]["batch_size"] == 1
    assert metrics["single_request"]["p50_ms"] is not None
    assert metrics["batched"] is not None
    assert metrics["batched"]["batch_size"] == 2
    assert metrics["batched"]["tokens_per_s"] > 0
    assert metrics["batched"]["p50_ms"] is not None
