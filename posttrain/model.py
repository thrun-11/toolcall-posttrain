"""Model/tokenizer loading, tiny offline model and adapter merging."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    Qwen3Config,
    Qwen3ForCausalLM,
)

from posttrain.tiny import build_tiny_tokenizer

TINY_SPEC = {
    "hidden_size": 32,
    "intermediate_size": 64,
    "num_hidden_layers": 2,
    "num_attention_heads": 2,
    "num_key_value_heads": 2,
    "max_position_embeddings": 1024,
}


def cuda_bf16_native() -> bool:
    """True only when the CUDA device has native bf16 (capability >= 8.0).

    Newer PyTorch reports `is_bf16_supported() == True` on T4 via emulation,
    which breaks mixed float32/bf16 matmuls (e.g. TRL chunked logprob backward).
    """
    try:
        import torch

        if not torch.cuda.is_available():
            return False
        try:
            return bool(torch.cuda.is_bf16_supported(including_emulation=False))
        except TypeError:
            return torch.cuda.get_device_capability()[0] >= 8
    except Exception:  # noqa: BLE001
        return False


def apply_lora(model: Any, r: int = 16, alpha: int = 32, dropout: float = 0.05):
    """Wrap a causal LM with LoRA adapters on all attention/MLP projections."""
    from peft import LoraConfig, get_peft_model

    config = LoraConfig(
        r=r,
        lora_alpha=alpha,
        lora_dropout=dropout,
        target_modules=[
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ],
        bias="none",
        task_type="CAUSAL_LM",
    )
    return get_peft_model(model, config)


def load_tiny_model(seed: int = 0) -> tuple[Any, Any]:
    """Build a random tiny Qwen3-compatible model + tokenizer (no downloads)."""
    tokenizer = build_tiny_tokenizer()
    config = Qwen3Config(
        vocab_size=len(tokenizer),
        hidden_size=TINY_SPEC["hidden_size"],
        intermediate_size=TINY_SPEC["intermediate_size"],
        num_hidden_layers=TINY_SPEC["num_hidden_layers"],
        num_attention_heads=TINY_SPEC["num_attention_heads"],
        num_key_value_heads=TINY_SPEC["num_key_value_heads"],
        max_position_embeddings=TINY_SPEC["max_position_embeddings"],
        bos_token_id=0,
        eos_token_id=tokenizer.eos_token_id,
        pad_token_id=tokenizer.pad_token_id,
        tie_word_embeddings=False,
    )
    torch.manual_seed(seed)
    model = Qwen3ForCausalLM(config)
    model.eval()
    return model, tokenizer


def load_model_and_tokenizer(
    model_id: str,
    quantize_4bit: bool = False,
    lora: bool = False,
    lora_r: int = 16,
    lora_alpha: int = 32,
    lora_dropout: float = 0.05,
    trust_remote_code: bool = False,
):
    """Load a real (or tiny) model/tokenizer, optionally 4-bit QLoRA-ready."""
    if model_id in ("tiny", "tiny-qwen3", "tiny-random"):
        model, tokenizer = load_tiny_model()
        if lora:
            model = apply_lora(model, lora_r, lora_alpha, lora_dropout)
        return model, tokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        model_id, trust_remote_code=trust_remote_code
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    cuda_dtype = None
    if torch.cuda.is_available():
        cuda_dtype = torch.bfloat16 if cuda_bf16_native() else torch.float16
    kwargs: dict[str, Any] = {"trust_remote_code": trust_remote_code}
    if quantize_4bit:
        if not torch.cuda.is_available():
            raise RuntimeError("4-bit quantization requires CUDA")
        from transformers import BitsAndBytesConfig

        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=cuda_dtype or torch.bfloat16,
            bnb_4bit_use_double_quant=True,
        )
        kwargs["device_map"] = "auto"
    elif torch.cuda.is_available():
        kwargs["dtype"] = cuda_dtype or torch.bfloat16
        kwargs["device_map"] = "auto"
    try:
        model = AutoModelForCausalLM.from_pretrained(model_id, **kwargs)
    except TypeError:  # older transformers uses torch_dtype
        if "dtype" in kwargs:
            kwargs["torch_dtype"] = kwargs.pop("dtype")
        model = AutoModelForCausalLM.from_pretrained(model_id, **kwargs)
    if lora:
        model = apply_lora(model, lora_r, lora_alpha, lora_dropout)
    return model, tokenizer


def merge_and_save(
    adapter_dir: str | Path,
    out_dir: str | Path,
    base_model_id: str | None = None,
) -> str:
    """Merge a saved LoRA adapter into its base model and save the result."""
    from peft import PeftConfig, PeftModel

    adapter_dir = Path(adapter_dir)
    out_dir = Path(out_dir)
    peft_config = PeftConfig.from_pretrained(str(adapter_dir))
    base_id = base_model_id or peft_config.base_model_name_or_path
    if not base_id:
        raise ValueError("base_model_id is required when adapter config has no base path")
    if base_id in ("tiny", "tiny-qwen3", "tiny-random"):
        base_model, tokenizer = load_tiny_model()
    else:
        base_model = AutoModelForCausalLM.from_pretrained(base_id)
        tokenizer = AutoTokenizer.from_pretrained(base_id)
    peft_model = PeftModel.from_pretrained(base_model, str(adapter_dir))
    merged = peft_model.merge_and_unload()
    out_dir.mkdir(parents=True, exist_ok=True)
    merged.save_pretrained(str(out_dir))
    tokenizer.save_pretrained(str(out_dir))
    # Copy the tiny chat template if it lives in the adapter dir.
    template_path = adapter_dir / "chat_template.jinja"
    if template_path.exists() and not (out_dir / "chat_template.jinja").exists():
        (out_dir / "chat_template.jinja").write_text(
            template_path.read_text(encoding="utf-8"), encoding="utf-8"
        )
    return str(out_dir)


def save_final_model(model: Any, tokenizer: Any, out_dir: str | Path) -> str:
    """Save a model, merging LoRA adapters first when present."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    from peft import PeftModel

    target = model
    if isinstance(model, PeftModel):
        target = model.merge_and_unload()
    target.save_pretrained(str(out_dir))
    tokenizer.save_pretrained(str(out_dir))
    return str(out_dir)
