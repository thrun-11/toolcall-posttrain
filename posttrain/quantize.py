"""Quantization helpers (bitsandbytes NF4) and GGUF export guidance.

`bnb_config_kwargs` is pure Python so tests can verify the exact configuration
without CUDA or bitsandbytes installed. `quantize_bnb` accepts either a model
id / local directory or a loaded model whose `config._name_or_path` points at
one, and reloads it with a bitsandbytes quantization config.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any


def _resolve_dtype(compute_dtype: Any) -> Any:
    if not isinstance(compute_dtype, str):
        return compute_dtype
    import torch

    mapping = {
        "bfloat16": torch.bfloat16,
        "bf16": torch.bfloat16,
        "float16": torch.float16,
        "fp16": torch.float16,
        "float32": torch.float32,
        "fp32": torch.float32,
    }
    if compute_dtype not in mapping:
        raise ValueError(f"unsupported compute_dtype: {compute_dtype}")
    return mapping[compute_dtype]


def bnb_config_kwargs(
    load_in_4bit: bool = True,
    quant_type: str = "nf4",
    compute_dtype: str = "bfloat16",
    double_quant: bool = True,
) -> dict[str, Any]:
    """Return BitsAndBytesConfig keyword arguments for NF4 (or 8-bit) load."""
    if load_in_4bit:
        return {
            "load_in_4bit": True,
            "bnb_4bit_quant_type": quant_type,
            "bnb_4bit_compute_dtype": _resolve_dtype(compute_dtype),
            "bnb_4bit_use_double_quant": bool(double_quant),
        }
    return {
        "load_in_4bit": False,
        "load_in_8bit": True,
    }


def effective_compute_dtype(compute_dtype: str = "bfloat16") -> "str":
    """Resolve the compute dtype bitsandbytes will actually use on this GPU."""
    if compute_dtype in ("bfloat16", "bf16"):
        try:
            from posttrain.model import cuda_bf16_native

            if not cuda_bf16_native():
                return "float16"
        except Exception:  # noqa: BLE001
            pass
    return compute_dtype


def build_bnb_config(
    load_in_4bit: bool = True,
    quant_type: str = "nf4",
    compute_dtype: str = "bfloat16",
    double_quant: bool = True,
):
    """Build a transformers BitsAndBytesConfig (imports bitsandbytes lazily)."""
    from transformers import BitsAndBytesConfig

    return BitsAndBytesConfig(
        **bnb_config_kwargs(
            load_in_4bit=load_in_4bit,
            quant_type=quant_type,
            compute_dtype=compute_dtype,
            double_quant=double_quant,
        )
    )


def _model_id_of(model: Any) -> str:
    if isinstance(model, (str, Path)):
        return str(model)
    config = getattr(model, "config", None)
    if config is not None:
        for attr in ("_name_or_path", "name_or_path"):
            value = getattr(config, attr, None)
            if isinstance(value, str) and value:
                return value
    value = getattr(model, "name_or_path", None)
    if isinstance(value, str) and value:
        return value
    raise ValueError(
        "quantize_bnb needs a model id/path or a loaded model with config._name_or_path"
    )


def quantize_bnb(
    model: Any,
    load_in_4bit: bool = True,
    *,
    quant_type: str = "nf4",
    compute_dtype: str = "bfloat16",
    double_quant: bool = True,
    model_id: str | None = None,
    device_map: str = "auto",
    trust_remote_code: bool = False,
    save_dir: str | Path | None = None,
) -> Any:
    """Reload/quantize `model` with bitsandbytes NF4 (or 8-bit) on CUDA.

    Raises RuntimeError when CUDA is unavailable. When `save_dir` is given the
    quantized model and tokenizer are saved there for later inference.
    """
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if not torch.cuda.is_available():
        raise RuntimeError("bitsandbytes quantization requires a CUDA device")
    compute_dtype = effective_compute_dtype(compute_dtype)
    resolved_id = model_id or _model_id_of(model)
    config = build_bnb_config(
        load_in_4bit=load_in_4bit,
        quant_type=quant_type,
        compute_dtype=compute_dtype,
        double_quant=double_quant,
    )
    quantized = AutoModelForCausalLM.from_pretrained(
        resolved_id,
        quantization_config=config,
        device_map=device_map,
        trust_remote_code=trust_remote_code,
    )
    if save_dir is not None:
        out = Path(save_dir)
        out.mkdir(parents=True, exist_ok=True)
        quantized.save_pretrained(str(out))
        tokenizer = AutoTokenizer.from_pretrained(
            resolved_id, trust_remote_code=trust_remote_code
        )
        tokenizer.save_pretrained(str(out))
    return quantized


def jsonable_bnb_config(kwargs: dict[str, Any]) -> dict[str, Any]:
    """Convert a bnb_config_kwargs dict (incl. torch.dtype) to JSON-safe values."""
    out: dict[str, Any] = {}
    for key, value in kwargs.items():
        if isinstance(value, (bool, int, float, str)) or value is None:
            out[key] = value
        else:
            out[key] = str(value).replace("torch.", "")
    return out


def quantization_report(
    base_model: str,
    method: str = "bitsandbytes_nf4",
    load_in_4bit: bool = True,
    **extra: Any,
) -> dict[str, Any]:
    """Describe a quantization configuration for reports (no measurements)."""
    report = {
        "base_model": base_model,
        "method": method,
        "load_in_4bit": bool(load_in_4bit),
        "bnb_config": jsonable_bnb_config(bnb_config_kwargs(load_in_4bit=load_in_4bit)),
    }
    report.update(extra)
    return report
