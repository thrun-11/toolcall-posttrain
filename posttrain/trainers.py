"""TRL trainer builders (SFT / DPO / GRPO) with state + resume markers.

TRL API notes: pinned trl==1.20.0 / transformers==5.27.1 uses
`processing_class`, `SFTConfig/DPOConfig/GRPOConfig` and text-column datasets.
Version-guarded helpers keep older/newer signatures from breaking.
"""

from __future__ import annotations

import copy
import inspect
import json
import random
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
from posttrain.reward import reward_hacking_metrics, score_generation, score_trajectory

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
    # HF ids and local merged model dirs both load through the same path:
    # CPU -> float32, CUDA -> bf16/fp16 (or NF4 when quantize_4bit=True).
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
    extra: dict[str, Any] | None = None,
    cfg: dict[str, Any] | None = None,
) -> dict[str, Any]:
    final_dir = output_dir / "final_model"
    adapter_dir = output_dir / "adapter"
    try:
        from peft import PeftModel

        if isinstance(trainer.model, PeftModel):
            trainer.model.save_pretrained(str(adapter_dir))
            tokenizer.save_pretrained(str(adapter_dir))
    except Exception as exc:  # noqa: BLE001 - adapter snapshot is best-effort
        extra = dict(extra or {})
        extra["adapter_save_error"] = f"{type(exc).__name__}: {exc}"
    save_final_model(trainer.model, tokenizer, final_dir)
    history = _loss_history(trainer)
    loss = getattr(train_output, "training_loss", None)
    if loss is not None:
        loss = float(loss)
    versions: dict[str, str] = {}
    try:
        import torch

        versions["torch"] = getattr(torch, "__version__", "")
        versions["cuda"] = str(bool(torch.cuda.is_available()))
        if torch.cuda.is_available():
            versions["gpu"] = str(torch.cuda.get_device_name(0))
    except Exception:  # noqa: BLE001
        pass
    try:
        import accelerate, datasets, peft, transformers, trl

        versions.update(
            {
                "transformers": transformers.__version__,
                "trl": trl.__version__,
                "peft": peft.__version__,
                "datasets": datasets.__version__,
                "accelerate": accelerate.__version__,
            }
        )
    except Exception:  # noqa: BLE001
        pass
    try:
        import bitsandbytes

        versions["bitsandbytes"] = bitsandbytes.__version__
    except Exception:  # noqa: BLE001
        pass
    snapshot = {
        "stage": stage,
        "config": dict(cfg or {}),
        "dataset_size": dataset_size,
        "final_model": str(final_dir),
        "adapter": str(adapter_dir) if adapter_dir.exists() else None,
        "versions": versions,
    }
    (output_dir / "config_used.json").write_text(
        json.dumps(snapshot, indent=2, sort_keys=True, default=str) + "\n",
        encoding="utf-8",
    )
    state = write_state(
        output_dir,
        stage,
        int(getattr(trainer.state, "global_step", 0)),
        "completed",
        train_loss=loss,
        final_model=str(final_dir),
        adapter=str(adapter_dir) if adapter_dir.exists() else None,
        dataset_size=dataset_size,
        resumed_from=decision.get("resume_from_checkpoint"),
        loss_history=history,
        config_path=str(output_dir / "config_used.json"),
        **(extra or {}),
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
        trainer, tokenizer, output_dir, "sft", decision, len(dataset), train_output, cfg=cfg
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
        trainer, tokenizer, output_dir, "dpo", decision, len(dataset), train_output, cfg=cfg
    )


def make_grpo_reward(
    order_ids_set: set[str] | None = None,
    log_rows: list[dict[str, Any]] | None = None,
    order_ids_file: list[str] | None = None,
) -> Callable[..., list[float]]:
    """TRL 1.20 GRPO reward callable using extra `ticket_json` columns.

    Supports both legacy single-turn completions and multi-turn rollouts:
    when the rollout function supplies `tool_call_texts` and `final_answers`
    extra columns, the tool-call turn is scored on call validity/name/args/format
    and `facts_complete` is scored on the final answer generated after the
    simulated tool response. When `log_rows` is supplied, compact per-completion
    reward-hacking telemetry rows are appended for each scored generation.
    """

    def reward_fn(
        prompts: Any = None,
        completions: Any = None,
        ticket_json: Any = None,
        tool_call_texts: Any = None,
        final_answers: Any = None,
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
            has_tool_text = (
                isinstance(tool_call_texts, (list, tuple))
                and index < len(tool_call_texts)
                and tool_call_texts[index] is not None
            )
            if has_tool_text:
                tool_text = str(tool_call_texts[index])
                final_answer = ""
                if isinstance(final_answers, (list, tuple)) and index < len(final_answers):
                    final_answer = "" if final_answers[index] is None else str(final_answers[index])
            else:
                tool_text, final_answer = None, None
            if index < len(tickets):
                ticket = json.loads(tickets[index]) if isinstance(tickets[index], str) else tickets[index]
                if has_tool_text:
                    scored = score_trajectory(tool_text, final_answer, ticket, order_ids_set)
                else:
                    scored = score_generation(text, ticket, order_ids_set)
                rewards.append(float(scored["total"]))
                if log_rows is not None:
                    log_rows.append(
                        {
                            "ticket_id": ticket.get("id") if isinstance(ticket, dict) else None,
                            "tool_calls": int(len(scored.get("tool_calls") or [])),
                            "call_count": int(scored.get("call_count", 0)),
                            "invalid_json": bool(scored.get("invalid_json")),
                            "empty_call": bool(scored.get("empty_call")),
                            "reply_tokens": int(scored.get("reply_tokens", 0)),
                            "response_tokens": int(scored.get("response_tokens", 0)),
                            "valid_call": float(scored["valid_call"]),
                            "tool_name_exact": float(scored["tool_name_exact"]),
                            "args_exact": float(scored["args_exact"]),
                            "facts_complete": float(scored["facts_complete"]),
                            "format_ok": float(scored["format_ok"]),
                            "penalties": float(scored["penalties"]),
                            "total": float(scored["total"]),
                            "multi_turn": bool(has_tool_text),
                        }
                    )
            else:
                rewards.append(0.0)
        return rewards

    return reward_fn


def _apply_chat_template_ids(tokenizer: Any, messages: list[dict[str, Any]], add_generation_prompt: bool) -> list[int] | None:
    kwargs: dict[str, Any] = {
        "tokenize": True,
        "add_generation_prompt": add_generation_prompt,
        "return_dict": False,
    }
    template = getattr(tokenizer, "chat_template", "") or ""
    if isinstance(template, str) and "enable_thinking" in template:
        kwargs["enable_thinking"] = False
    for attempt_kwargs in (kwargs, {k: v for k, v in kwargs.items() if k != "enable_thinking"}):
        try:
            out = tokenizer.apply_chat_template(messages, **attempt_kwargs)
        except Exception:  # noqa: BLE001
            continue
        if isinstance(out, dict):
            out = out.get("input_ids")
        if hasattr(out, "tolist"):
            out = out.tolist()
        if isinstance(out, list) and out and isinstance(out[0], list):
            out = out[0]
        if isinstance(out, (list, tuple)) and out:
            return [int(x) for x in out]
    return None


def _tool_suffix_ids(
    tokenizer: Any, calls: list[dict[str, Any]], tool_messages: list[dict[str, Any]]
) -> list[int]:
    """Token diff for appending simulated tool results after a tool-call turn."""
    from posttrain.format import render_messages

    openai_calls = [
        {
            "type": "function",
            "function": {"name": c.get("name"), "arguments": c.get("arguments", {})},
        }
        for c in calls
    ]
    direct_calls = [
        {"name": c.get("name"), "arguments": c.get("arguments", {})} for c in calls
    ]
    for style in (direct_calls, openai_calls):
        prefix_msgs = [
            {"role": "user", "content": "dummy"},
            {"role": "assistant", "content": "", "tool_calls": style},
        ]
        try:
            prefix_text = render_messages(
                prefix_msgs, tokenizer, tools=None, add_generation_prompt=False
            ).rstrip()
            full_text = render_messages(
                prefix_msgs + tool_messages,
                tokenizer,
                tools=None,
                add_generation_prompt=True,
            )
        except Exception:  # noqa: BLE001
            continue
        if prefix_text and full_text.startswith(prefix_text):
            suffix_text = full_text[len(prefix_text):]
            suffix_ids = _tokenize_no_special(tokenizer, suffix_text)
            if suffix_ids:
                return suffix_ids
    eos_ids = set()
    for attr in ("eos_token_id",):
        val = getattr(tokenizer, attr, None)
        if isinstance(val, int):
            eos_ids.add(val)
        elif isinstance(val, (list, tuple)):
            eos_ids.update(int(x) for x in val if isinstance(x, int))
    for style in (openai_calls, direct_calls):
        prefix_msgs = [
            {"role": "user", "content": "dummy"},
            {"role": "assistant", "content": "", "tool_calls": style},
        ]
        prefix = _apply_chat_template_ids(tokenizer, prefix_msgs, False)
        full = _apply_chat_template_ids(tokenizer, prefix_msgs + tool_messages, True)
        if not prefix or not full:
            continue
        while prefix and not tokenizer.decode(prefix[-1:]).strip():
            prefix = prefix[:-1]
        if prefix and full[: len(prefix)] == prefix:
            suffix = full[len(prefix):]
            if suffix and suffix[0] in eos_ids:
                suffix = suffix[1:]
            return suffix
    return []


def _tokenize_no_special(tokenizer: Any, text: str) -> list[int]:
    try:
        out = tokenizer(text, add_special_tokens=False, return_tensors=None)
        if hasattr(out, "keys") and "input_ids" in out:
            ids = out["input_ids"]
        elif isinstance(out, dict):
            ids = out.get("input_ids", out)
        else:
            ids = out
    except Exception:  # noqa: BLE001
        ids = tokenizer.encode(text, add_special_tokens=False)
    if hasattr(ids, "tolist"):
        ids = ids.tolist()
    if isinstance(ids, list) and ids and isinstance(ids[0], list):
        ids = ids[0]
    return [int(x) for x in ids]


def make_multiturn_rollout(
    tokenizer: Any,
    prompt_to_ticket: dict[str, dict[str, Any]],
    *,
    max_tool_tokens: int = 128,
    max_answer_tokens: int = 96,
    temperature: float = 0.9,
    top_p: float = 0.95,
    max_tool_calls: int = 3,
):
    """TRL 1.20 `rollout_func`: sample tool call, simulate tools, sample final answer.

    Returns prompt ids, concatenated completion ids (tool-call tokens + tool-result
    tokens + final-answer tokens), an `env_mask` zeroing the tool-result tokens in
    the loss, and extra columns (`tool_call_texts`, `final_answers`) scored by
    `make_grpo_reward`.
    """

    def rollout(prompts: list[Any], trainer: Any) -> dict[str, Any]:
        import torch

        from posttrain.parser import parse_generation
        from posttrain.tools import run_tool
        from tools.fixtures import canonical_json

        model = trainer.model
        device = next(model.parameters()).device if hasattr(model, "parameters") else torch.device("cpu")
        pad_id = getattr(tokenizer, "pad_token_id", None)
        if pad_id is None:
            pad_id = tokenizer.eos_token_id
        eos_id = tokenizer.eos_token_id
        was_training = getattr(model, "training", False)
        if hasattr(model, "eval"):
            model.eval()

        prompt_ids_list = [
            _tokenize_no_special(tokenizer, p if isinstance(p, str) else str(p)) for p in prompts
        ]

        def _batched_generate(prefix_ids: list[list[int]], max_new_tokens: int) -> list[list[int]]:
            if not prefix_ids:
                return []
            width = max(len(ids) for ids in prefix_ids)
            input_ids = [
                [pad_id] * (width - len(ids)) + list(ids) for ids in prefix_ids
            ]
            attention = [
                [0] * (width - len(ids)) + [1] * len(ids) for ids in prefix_ids
            ]
            gen_kwargs = {
                "input_ids": torch.tensor(input_ids, dtype=torch.long, device=device),
                "attention_mask": torch.tensor(attention, dtype=torch.long, device=device),
                "max_new_tokens": int(max(1, max_new_tokens)),
                "do_sample": True,
                "temperature": float(temperature),
                "top_p": float(top_p),
                "pad_token_id": pad_id,
                "eos_token_id": eos_id,
            }
            with torch.no_grad():
                output = model.generate(**gen_kwargs)
            sequences = getattr(output, "sequences", output)
            if hasattr(sequences, "detach"):
                sequences = sequences.detach().cpu()
            if hasattr(sequences, "tolist"):
                sequences = sequences.tolist()
            return [list(row[width:]) for row in sequences]

        gen1_ids_list = _batched_generate(prompt_ids_list, max_tool_tokens)
        gen1_texts = [
            tokenizer.decode(ids, skip_special_tokens=True) for ids in gen1_ids_list
        ]

        parsed_list = [parse_generation(text) for text in gen1_texts]
        calls_list = [p["tool_calls"][:max_tool_calls] for p in parsed_list]

        phase2_rows: list[dict[str, Any]] = []
        for index, calls in enumerate(calls_list):
            if not calls:
                continue
            tool_messages = []
            for call in calls:
                try:
                    result = run_tool(call["name"], call.get("arguments", {}))
                except Exception as exc:  # noqa: BLE001 - mirror eval failure handling
                    result = {"error": f"{type(exc).__name__}: {exc}"}
                tool_messages.append(
                    {
                        "role": "tool",
                        "name": call.get("name"),
                        "content": canonical_json(result),
                    }
                )
            suffix_ids = _tool_suffix_ids(tokenizer, calls, tool_messages)
            prefix_ids = list(prompt_ids_list[index]) + list(gen1_ids_list[index]) + list(suffix_ids)
            phase2_rows.append(
                {
                    "index": index,
                    "suffix_ids": list(suffix_ids),
                    "prefix_ids": prefix_ids,
                }
            )

        gen2_by_index: dict[int, list[int]] = {}
        if phase2_rows:
            gen2_ids_list = _batched_generate(
                [row["prefix_ids"] for row in phase2_rows], max_answer_tokens
            )
            for row, gen2_ids in zip(phase2_rows, gen2_ids_list):
                gen2_by_index[row["index"]] = gen2_ids

        completion_ids_list: list[list[int]] = []
        env_mask_list: list[list[int]] = []
        final_answers: list[str] = []
        for index, calls in enumerate(calls_list):
            gen1_ids = list(gen1_ids_list[index])
            if index in gen2_by_index:
                suffix_ids = phase2_rows[[r["index"] for r in phase2_rows].index(index)]["suffix_ids"]
                gen2_ids = list(gen2_by_index[index])
                completion = gen1_ids + suffix_ids + gen2_ids
                mask = (
                    [1] * len(gen1_ids)
                    + [0] * len(suffix_ids)
                    + [1] * len(gen2_ids)
                )
                final_text = tokenizer.decode(gen2_ids, skip_special_tokens=True)
            else:
                completion = gen1_ids
                mask = [1] * len(gen1_ids)
                final_text = parsed_list[index].get("reply") or gen1_texts[index]
            if not completion:
                completion = [eos_id]
                mask = [0]
            completion_ids_list.append(completion)
            env_mask_list.append(mask)
            final_answers.append((final_text or "").strip())

        if was_training and hasattr(model, "train"):
            model.train()
        return {
            "prompt_ids": [list(ids) for ids in prompt_ids_list],
            "completion_ids": completion_ids_list,
            "logprobs": [[0.0] * len(ids) for ids in completion_ids_list],
            "env_mask": env_mask_list,
            "tool_call_texts": gen1_texts,
            "final_answers": final_answers,
        }

    return rollout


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
    telemetry_rows: list[dict[str, Any]] = []
    if reward_fn is None:
        reward_fn = make_grpo_reward(log_rows=telemetry_rows)
    multiturn = bool(cfg.get("multiturn", False))
    rollout_fn = None
    if multiturn:
        prompt_to_ticket: dict[str, dict[str, Any]] = {}
        for row in dataset:
            prompt_to_ticket[str(row["prompt"])] = json.loads(row["ticket_json"])
        rollout_fn = make_multiturn_rollout(
            tokenizer,
            prompt_to_ticket,
            max_tool_tokens=int(cfg.get("max_tool_tokens", 128)),
            max_answer_tokens=int(cfg.get("max_answer_tokens", 96)),
            temperature=float(cfg.get("temperature", 0.9)),
            top_p=float(cfg.get("top_p", 0.95)),
        )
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
        if rollout_fn is not None:
            init_kwargs["rollout_func"] = rollout_fn
        trainer = GRPOTrainer(**_trainer_init(GRPOTrainer, tokenizer, init_kwargs))
        train_output = trainer.train(
            resume_from_checkpoint=decision["resume_from_checkpoint"]
        )
    except Exception as exc:
        write_state(output_dir, "grpo", 0, "failed", error=str(exc))
        raise
    extra: dict[str, Any] = {}
    if telemetry_rows:
        telemetry_path = output_dir / "reward_telemetry.jsonl"
        telemetry_path.write_text(
            "".join(json.dumps(row, sort_keys=True) + "\n" for row in telemetry_rows),
            encoding="utf-8",
        )
        extra["reward_telemetry_path"] = str(telemetry_path)
        extra["reward_telemetry"] = reward_hacking_metrics(telemetry_rows)
    return _finish_stage(
        trainer,
        tokenizer,
        output_dir,
        "grpo",
        decision,
        len(dataset),
        train_output,
        extra=extra,
        cfg=cfg,
    )
