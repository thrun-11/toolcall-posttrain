# Project B — Post-training a small open LLM for support tool-calling

**Date:** 2026-12-15
**Repo:** `~/Projects/toolcall-posttrain` (branch `main`)
**Related:** Project A (`~/Projects/ondevice-support-agent`, HEAD `e4f2930`) — source of the shared eval harness.

## 1. Intent and why

Project A measures on-device support tool-calling with Apple's Foundation Model (zero-shot,
few-shot, distilled Core ML router + hybrid routing). Project B asks the complementary
question: how far can a small *open* LLM be pushed on the **same task** using the standard
post-training stack — SFT, then DPO, then GRPO with verifiable rewards — and what does
reward hacking look like on tool-calling?

Both projects must be directly comparable. Project B reuses Project A's `eval/metrics.py` and
`eval/report.py` unchanged and evaluates on the **same 600-ticket eval set**
(`data/tickets/eval.jsonl`). Project A reference numbers:

| Project A configuration | Tool-call accuracy |
|---|---|
| Apple Foundation Model zero-shot | 48.5% |
| Apple Foundation Model few-shot | 49.7% |
| Hybrid routing (router coverage) | 80.3% @ 60% coverage |
| Distilled Core ML classifier | 99.7% gold / 71.5% pseudo |

## 2. Goals

1. Build a deterministic, simulator-backed SFT dataset from `data/tickets/train.jsonl` gold labels.
2. Train `Qwen/Qwen3-1.7B` with LoRA/QLoRA through three stages: SFT → DPO → GRPO
   (verifiable rewards), each saving a merged adapter and a scored eval report.
3. Quantize the final merged model (4-bit bitsandbytes / GGUF llama.cpp) and measure
   accuracy delta plus throughput (tokens/s, p50/p95 latency).
4. Produce a reward-hacking analysis of GRPO (tool-call rate, invalid-JSON rate, empty calls,
   length, reward component decomposition).
5. Evaluate every stage on the 600-ticket eval set with Project A's harness and emit
   `reports/<stage>.json` + a single comparison table against Project A.

## 3. Non-goals / anti-goals

- No changes to Project A metrics; harness imported, not forked. No iOS/Core ML/ANE work.
- No training on eval tickets or `data/tickets/unlabeled.jsonl`.
- No fabricated numbers; unrun stages are reported as `pending`, never guessed.
- No artifact binaries in git (`artifacts/*`, `runs/`, `checkpoints/`, `*.gguf` ignored).

## 4. Constraints

- **Compute:** Colab 200 CU budget, L4 preferred (~1.5 CU/hr); target **≤ 60–80 CU**, hard stop 120 CU.
- **Ephemeral sessions:** checkpoint to Google Drive after every stage; scripts resumable.
- **Data leakage:** fixed split checked by ticket id and message hash in tests.
- **Honesty:** if Colab GPU is unavailable/capacity-limited, fallback is local tiny-model dry-runs
  plus ready-to-run notebooks/RUNBOOK whose GPU stages are marked **pending**, no fake metrics.
- **Environment:** Python 3.12 `.venv` locally (CPU/MPS), same pinned requirements on Colab.

## 5. Model choices

- **Primary:** `Qwen/Qwen3-1.7B` (native tool-call template, small enough for QLoRA on L4).
- **Fallback:** `Qwen/Qwen2.5-1.5B-Instruct` if Qwen3 template/tool-parser/TRL issues arise;
  the chosen model and reason are recorded in `configs/model.yaml` and the report.
- **Adaptation:** LoRA (r=16, alpha=32, target q/k/v/o/gate/up/down proj), 4-bit QLoRA on
  Colab; full-precision LoRA available for tiny smoke tests. Adapters are merged for eval
  and quantization.

## 6. Data contract

**SFT traces** (from `data/tickets/train.jsonl`, 2400 rows, 4 gold tool schemas):
- Prompt: system prompt listing the 4 tools (`lookup_order`, `check_refund_eligibility`,
  `search_products`, `escalate_to_human`) and their JSON-schema parameters, followed by the
  ticket `message`.
- Assistant turn 1: native chat-template tool call(s) matching `gold.tool_calls` exactly.
- Tool turn: results from `tools/fixtures.py` simulator (`lookup_order`,
  `check_refund_eligibility`, `search_products`, `escalate_to_human`), serialized canonically.
- Assistant turn 2: final answer text containing all `gold.final_answer_facts`; abstain
  categories (`escalation`, `unanswerable`) produce an escalation call and a non-nil reply.
- Format: `apply_chat_template(..., tools=..., tokenize=False)` — no hand-rolled markers.
- Eval 600 tickets (`data/tickets/eval.jsonl`) are **never** used for SFT/DPO/GRPO prompts
  or preferences.

**DPO pairs** (programmatic, `(chosen, rejected)` sharing the prompt):
- wrong argument value (e.g., `ORD-1002` → `ORD-1001`, wrong refund reason),
- hallucinated/unknown tool name,
- wrong tool order or extra call,
- missing tool call (direct answer / abstain where a call is required),
- wrong final-answer fact (missing date/status) or malformed JSON.

**GRPO inputs:** prompt-only tickets from train split; sampling with temperature 0.7–1.0,
G rollouts per prompt (G=4 or 8).

## 7. Verifiable reward definition (GRPO)

`R = 1.0 * valid_call + 0.5 * tool_name_exact + 1.0 * args_exact + 0.5 * facts_complete
     + 0.2 * format_ok - shaping_penalties`

- `valid_call`: every emitted tool call parses as JSON and matches a known tool schema.
- `tool_name_exact` / `args_exact`: match `gold.tool_calls` by name and canonical args.
- `facts_complete`: all `gold.final_answer_facts` present case-insensitively in reply.
- `format_ok`: native tool-call template used, no extra prose before call, 1–3 calls.
- penalties: invalid JSON (−0.5), empty/hallucinated args (−0.5), >3 calls (−0.3),
  reply > 200 tokens (−0.2), missing final answer after tool result (−0.3).

**Reward-hacking telemetry** logged per training step and reported per eval run:
tool-call rate, invalid-JSON rate, empty-call rate, mean response length, per-component
reward means, and agreement between reward and `eval/metrics.py` success.

## 8. Eval contract

- Generation wrapper writes JSONL with keys: `ticket_id`, `config`, `reply`, `tool_calls`,
  `latency_ms`, `prompt_tokens`, `response_tokens`, `error`.
- Tool-calling loop: model emits call → simulator returns result → model emits final reply
  (max 2 model turns). Latency measured per ticket end-to-end.
- Scoring: `python -m eval.report --tickets data/tickets/eval.jsonl --predictions <file>
  --out reports/<stage>.json --markdown`, then `python -m eval.report compare --out
  reports/comparison.md reports/*.json`.
- Stages: `base`, `sft`, `sft_dpo`, `sft_dpo_grpo`, `quantized`.
- Comparison table adds Project A reference rows (static constants from §1) and includes
  tool accuracy, abstain recall, false-escalation rate, hallucination rate, p95 latency.

## 9. Quantization and throughput

- Merge LoRA adapter → 4-bit (bitsandbytes NF4 local/Colab, and/or AWQ/GPTQ) and/or
  GGUF (llama.cpp q4_k_m via `llama-cpp-python` or exported file).
- Measure accuracy delta vs unquantized on the 600-ticket eval and throughput:
  tokens/s, p50/p95 latency, peak GPU memory.

## 10. Experiment matrix

| ID | Model | Method | Eval | Purpose |
|---|---|---|---|---|
| B0 | Qwen3-1.7B base | none | 600 | baseline |
| B1 | + LoRA | SFT | 600 | format/behavior learning |
| B2 | B1 | + DPO | 600 | preference alignment |
| B3 | B2 | + GRPO | 600 | verifiable-reward RL |
| B4 | B3 merged | 4-bit / GGUF | 600 | quantized delta + throughput |
| B5 | tiny random Qwen config (local CPU/MPS) | SFT→DPO→GRPO smoke | 20-ticket subset | pipeline correctness |

## 11. Risks and mitigations

- **TRL API drift** (SFTTrainer/DPOTrainer/GRPOTrainer args change): pin versions in
  `requirements-colab.txt`, wrap trainer builders in `posttrain/trainers.py`, smoke-test on
  tiny model locally.
- **L4 memory capacity**: QLoRA 4-bit, batch size 1–2 + grad accumulation, gradient
  checkpointing, shorter max_seq_len; checkpoint every N steps.
- **Reward hacking**: component decomposition, invalid-JSON/empty-call penalties, held-out
  scorer (`eval/metrics.py`) as ground truth for reward-fitness correlation.
- **Colab automation limits** (no unattended GPU guarantee, session disconnects): notebooks
  are idempotent, checkpoint to Drive after each stage, RUNBOOK documents manual resume;
  honest fallback to local smoke tests + marked-pending GPU stages.
- **Eval leakage**: tests assert disjoint ticket ids and no eval text in train traces.

## 12. Deliverables

- Repo with `posttrain/`, `configs/`, `scripts/`, `colab/`, `tests/`, `docs/`.
- Passing pytest suite covering format builder, parser, reward edge cases, eval
  integration, leakage, and tiny-model smoke.
- `reports/<stage>.json`, `reports/comparison.md`, reward-hacking report, quantization
  throughput table.
- README with real numbers only, and 3 resume bullets.
