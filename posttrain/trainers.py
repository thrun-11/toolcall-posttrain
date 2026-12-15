"""TRL trainer builders (SFT / DPO / GRPO) with state + resume markers.

TRL API notes: pinned trl==1.20.0 / transformers==5.27.1 uses
`processing_class`, `SFTConfig/DPOConfig/GRPOConfig` and text-column datasets.
Version-guarded helpers keep older/newer signatures from breaking.
"""

from __future__ import annotations

import copy
import inspect
import json
from dataclasses import fields
from pathlib import Path
from typing import Any, Callable

import yaml

from posttrain.data import make_dpo_dataset, make_grpo_dataset, make_sft_dataset
from posttrain.model import (
    load_model_and_tokenizer,
    load_tiny_model,
    save_final_model,
)
from posttrain.reward import score_generation

ROOT = Path(__file__).resolve().parents[1]
TRAIN_PATH = ROOT / "data" / "tickets" / "train.jsonl"


def load_config(path: str | Path) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle) or {}
    if not isinstance(data, dict):
        raise ValueError(f"{path}: expected a YAML mapping")
    return data


def write_state(
    state_dir: str | Path,
    stage: str,
    step: int,
    status: str,
    **extra: Any,
) -> dict[str, Any]:
    state_dir = Path(state_dir)
    state_dir.mkdir(parents=True, exist_ok=True)
    state = {"stage": stage, "step": int(step), "status": status}
    state.update(extra)
    tmp = state_dir / "state.json.tmp"
    tmp.write_text(json.dumps(state, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    tmp.replace(state_dir / "state.json")
    return state


def resume_or_skip(state_dir: str | Path, stage: str) -> dict[str, Any]:
    """Skip a completed stage or resume from the latest checkpoint-N dir."""
    state_dir = Path(state_dir)
    state = None
    state_path = state_dir / "state.json"
    if state_path.exists():
        try:
            state = json.loads(state_path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            state = None
    if (
        isinstance(state, dict)
        and state.get("stage") == stage
        and state.get("status") in ("completed", "complete", "done")
    ):
        return {"skip": True, "state": state, "resume_from_checkpoint": None}
    checkpoints = []
    if state_dir.exists():
        for child in state_dir.iterdir():
            if child.is_dir() and child.name.startswith("checkpoint-"):
                suffix = child.name.split("-", 1)[1]
                if suffix.isdigit():
                    checkpoints.append((int(suffix), child))
    resume_from = (
        str(max(checkpoints, key=lambda item: item[0])[1]) if checkpoints else None
    )
    return {"skip": False, "state": state, "resume_from_checkpoint": resume_from}


def _peft_config(cfg: dict[str, Any]):
    if not cfg.get("lora"):
        return None
    from peft import LoraConfig

    target_modules = cfg.get("target_modules") or [
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "gate_proj",
        "up_proj",
        "down_proj",
    ]
    return LoraConfig(
        r=int(cfg.get("lora_r", 16)),
        lora_alpha=int(cfg.get("lora_alpha", 32)),
        lora_dropout=float(cfg.get("lora_dropout", 0.05)),
        target_modules=list(target_modules),
        bias="none",
        task_type="CAUSAL_LM",
    )


def _load_model_for_stage(cfg: dict[str, Any]):
    model_id = str(cfg.get("model_id", "tiny"))
    seed = int(cfg.get("seed", 0))
    if model_id in ("tiny", "tiny-qwen3", "tiny-random"):
        return load_tiny_model(seed=seed)
    path = Path(model_id)
    if path.is_dir():
        from transformers import AutoModelForCausalLM, AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(str(path))
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        try:
            model = AutoModelForCausalLM.from_pretrained(str(path), dtype="float32")
        except TypeError:
            model = AutoModelForCausalLM.from_pretrained(str(path), torch_dtype="float32")
        return model, tokenizer
    return load_model_and_tokenizer(
        model_id,
        quantize_4bit=bool(cfg.get("quantize_4bit", False)),
        lora=False,
    )


def _config_kwargs(config_cls: Any, cfg: dict[str, Any], output_dir: Path) -> dict[str, Any]:
    field_names = {f.name for f in fields(config_cls)}
    kwargs: dict[str, Any] = {}
    for key, value in cfg.items():
        if key in field_names and value is not None:
            kwargs[key] = value
    if "max_length" in cfg and "max_length" not in field_names:
        if "max_seq_length" in field_names:
            kwargs["max_seq_length"] = cfg["max_length"]
    kwargs["output_dir"] = str(output_dir)
    kwargs.setdefault("report_to", "none")
    kwargs.setdefault("logging_steps", 1)
    kwargs.setdefault("save_strategy", "no")
    kwargs.setdefault("disable_tqdm", True)
    kwargs.setdefault("seed", int(cfg.get("seed", 0)))
    return kwargs


def _trainer_init(cls: Any, tokenizer: Any, kwargs: dict[str, Any]) -> dict[str, Any]:
    params = inspect.signature(cls.__init__).parameters
    if "processing_class" in params:
        kwargs["processing_class"] = tokenizer
    elif "tokenizer" in params:
        kwargs["tokenizer"] = tokenizer
    return kwargs


def _loss_history(trainer: Any) -> list[dict[str, Any]]:
    history = []
    for entry in trainer.state.log_history:
        if isinstance(entry, dict) and "loss" in entry:
            history.append(
                {
                    "step": entry.get("step"),
                    "loss": float(entry["loss"]),
                }
            )
    return history


def _finish_stage(
    trainer: Any,
    tokenizer: Any,
    output_dir: Path,
    stage: str,
    decision: dict[str, Any],
    dataset_size: int,
    train_output: Any,
) -> dict[str, Any]:
    final_dir = output_dir / "final_model"
    save_final_model(trainer.model, tokenizer, final_dir)
    history = _loss_history(trainer)
    loss = getattr(train_output, "training_loss", None)
    if loss is not None:
        loss = float(loss)
    state = write_state(
        output_dir,
        stage,
        int(getattr(trainer.state, "global_step", 0)),
        "completed",
        train_loss=loss,
        final_model=str(final_dir),
        dataset_size=dataset_size,
        resumed_from=decision.get("resume_from_checkpoint"),
        loss_history=history,
    )
    return {
        "stage": stage,
        "status": "completed",
        "skipped": False,
        "state": state,
        "history": history,
    }


def run_sft(cfg: dict[str, Any]) -> dict[str, Any]:
    from trl import SFTConfig, SFTTrainer

    output_dir = Path(cfg["output_dir"])
    decision = resume_or_skip(output_dir, "sft")
    if decision["skip"]:
        return {
            "stage": "sft",
            "status": "completed",
            "skipped": True,
            "state": decision["state"],
        }
    model, tokenizer = _load_model_for_stage(cfg)
    dataset_path = cfg.get("dataset_path", str(TRAIN_PATH))
    dataset = make_sft_dataset(
        dataset_path,
        tokenizer,
        limit=cfg.get("limit"),
        max_message_chars=cfg.get("max_message_chars"),
    )
    if len(dataset) == 0:
        raise ValueError("empty SFT dataset")
    args = SFTConfig(**_config_kwargs(SFTConfig, cfg, output_dir))
    peft_cfg = _peft_config(cfg)
    write_state(output_dir, "sft", 0, "running", dataset_size=len(dataset))
    try:
        init_kwargs: dict[str, Any] = {
            "model": model,
            "args": args,
            "train_dataset": dataset,
        }
        if peft_cfg is not None:
            init_kwargs["peft_config"] = peft_cfg
        trainer = SFTTrainer(**_trainer_init(SFTTrainer, tokenizer, init_kwargs))
        train_output = trainer.train(
            resume_from_checkpoint=decision["resume_from_checkpoint"]
        )
    except Exception as exc:
        write_state(output_dir, "sft", 0, "failed", error=str(exc))
        raise
    return _finish_stage(
        trainer, tokenizer, output_dir, "sft", decision, len(dataset), train_output
    )


def run_dpo(cfg: dict[str, Any]) -> dict[str, Any]:
    from trl import DPOConfig, DPOTrainer

    output_dir = Path(cfg["output_dir"])
    decision = resume_or_skip(output_dir, "dpo")
    if decision["skip"]:
        return {
            "stage": "dpo",
            "status": "completed",
            "skipped": True,
            "state": decision["state"],
        }
    model, tokenizer = _load_model_for_stage(cfg)
    dataset_path = cfg.get("dataset_path", str(TRAIN_PATH))
    dataset = make_dpo_dataset(
        dataset_path,
        tokenizer,
        seed=int(cfg.get("seed", 0)),
        limit=cfg.get("limit"),
        max_tickets=cfg.get("max_tickets"),
    )
    if len(dataset) == 0:
        raise ValueError("empty DPO dataset")
    args = DPOConfig(**_config_kwargs(DPOConfig, cfg, output_dir))
    peft_cfg = _peft_config(cfg)
    write_state(output_dir, "dpo", 0, "running", dataset_size=len(dataset))
    try:
        init_kwargs: dict[str, Any] = {
            "model": model,
            "args": args,
            "train_dataset": dataset,
        }
        if peft_cfg is not None:
            init_kwargs["peft_config"] = peft_cfg
            init_kwargs["ref_model"] = None
        else:
            init_kwargs["ref_model"] = copy.deepcopy(model)
        trainer = DPOTrainer(**_trainer_init(DPOTrainer, tokenizer, init_kwargs))
        train_output = trainer.train(
            resume_from_checkpoint=decision["resume_from_checkpoint"]
        )
    except Exception as exc:
        write_state(output_dir, "dpo", 0, "failed", error=str(exc))
        raise
    return _finish_stage(
        trainer, tokenizer, output_dir, "dpo", decision, len(dataset), train_output
    )


def make_grpo_reward(order_ids_set: set[str] | None = None) -> Callable[..., list[float]]:
    """TRL 1.20 GRPO reward callable using extra `ticket_json` columns."""

    def reward_fn(
        prompts: Any = None,
        completions: Any = None,
        ticket_json: Any = None,
        **_: Any,
    ) -> list[float]:
        completions = completions or []
        tickets = ticket_json or []
        rewards: list[float] = []
        for index, completion in enumerate(completions):
            if isinstance(completion, str):
                text = completion
            elif isinstance(completion, list) and completion:
                last = completion[-1]
                text = last.get("content", "") if isinstance(last, dict) else str(last)
            else:
                text = str(completion)
            if index < len(tickets):
                ticket = json.loads(tickets[index]) if isinstance(tickets[index], str) else tickets[index]
                rewards.append(
                    float(score_generation(text, ticket, order_ids_set)["total"])
                )
            else:
                rewards.append(0.0)
        return rewards

    return reward_fn


def run_grpo(
    cfg: dict[str, Any],
    reward_fn: Callable[..., list[float]] | None = None,
) -> dict[str, Any]:
    from trl import GRPOConfig, GRPOTrainer

    output_dir = Path(cfg["output_dir"])
    decision = resume_or_skip(output_dir, "grpo")
    if decision["skip"]:
        return {
            "stage": "grpo",
            "status": "completed",
            "skipped": True,
            "state": decision["state"],
        }
    model, tokenizer = _load_model_for_stage(cfg)
    dataset_path = cfg.get("dataset_path", str(TRAIN_PATH))
    dataset = make_grpo_dataset(
        dataset_path,
        tokenizer,
        limit=cfg.get("limit"),
        max_message_chars=cfg.get("max_message_chars"),
    )
    if len(dataset) == 0:
        raise ValueError("empty GRPO dataset")
    reward_fn = reward_fn or make_grpo_reward()
    args_kwargs = _config_kwargs(GRPOConfig, cfg, output_dir)
    args_kwargs.setdefault("num_generations", 2)
    args_kwargs.setdefault("max_completion_length", 16)
    args_kwargs.setdefault("temperature", 0.8)
    args_kwargs.setdefault("use_vllm", False)
    args = GRPOConfig(**args_kwargs)
    peft_cfg = _peft_config(cfg)
    write_state(output_dir, "grpo", 0, "running", dataset_size=len(dataset))
    try:
        init_kwargs: dict[str, Any] = {
            "model": model,
            "reward_funcs": reward_fn,
            "args": args,
            "train_dataset": dataset,
        }
        if peft_cfg is not None:
            init_kwargs["peft_config"] = peft_cfg
        trainer = GRPOTrainer(**_trainer_init(GRPOTrainer, tokenizer, init_kwargs))
        train_output = trainer.train(
            resume_from_checkpoint=decision["resume_from_checkpoint"]
        )
    except Exception as exc:
        write_state(output_dir, "grpo", 0, "failed", error=str(exc))
        raise
    return _finish_stage(
        trainer, tokenizer, output_dir, "grpo", decision, len(dataset), train_output
    )
