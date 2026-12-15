# Project B Implementation Plan — Tool-call post-training

- **Goal:** Post-train a small open LLM (`Qwen/Qwen3-1.7B`) for support tool-calling via
  SFT → DPO → GRPO (verifiable rewards), analyze reward hacking, quantize, and benchmark on
  the same 600-ticket eval set as Project A using Project A's `eval/metrics.py`.
- **Spec:** `docs/superpowers/specs/2026-12-15-toolcall-posttrain-design.md`
- **Architecture:** `posttrain/` (format, parser, reward, trainers, generate, quantize) →
  `scripts/` CLI entrypoints → `configs/` YAML → `reports/` summaries; Colab notebooks call
  the same scripts. Shared harness is `eval/metrics.py`, `eval/report.py`, `tools/fixtures.py`.
- **Tech stack:** Python 3.12, torch, transformers, peft, trl, datasets, accelerate,
  bitsandbytes (Colab GPU), matplotlib optional, pytest; llama.cpp optional for GGUF.
- **Commit convention:** `git -c user.name="Tharun SM" -c user.email="tharun.v4ch@gmail.com" commit`.

## Global Constraints

- Never train on `data/tickets/eval.jsonl` or `unlabeled.jsonl`; assert id + message-hash disjointness.
- Eval predictions follow Project A's JSONL schema: `ticket_id, config, reply, tool_calls,
  latency_ms, prompt_tokens, response_tokens, error`.
- All generation parsing must handle malformed output without raising (return error field).
- No fabricated numbers. Unrun GPU stages report `pending`; reports only from real runs.
- `.gitignore` already excludes `.venv/`, `artifacts/*`, `runs/`, `checkpoints/`, `*.gguf`;
  `reports/` stays tracked.
- Keep `eval/`, `tools/`, `data/` semantics unchanged; T1 fixes only test `ROOT` path and commits them.
- Local smoke tests must run CPU-only in < 60s using a tiny random config (no downloads).

## Review Focus — 5 failure modes

1. **Malformed generations / tool-call JSON:** parser must tolerate code fences, extra prose,
   truncated JSON, unknown tools → `error`/empty `tool_calls`, never crash eval.
2. **Empty calls / reward hacking:** model emitting no calls or empty args cannot score
   above a valid call; penalties and telemetry (rates, length, reward components) are tested.
3. **Eval leakage:** train traces, DPO pairs and GRPO prompts contain zero eval ticket ids
   or messages; tests hash-check across splits.
4. **Tool-parser mismatch Python↔model format:** the chat-template renderer and the parser
   round-trip the same message structure using the model's own `apply_chat_template`.
5. **Interrupted Colab runs / checkpoint resume:** every trainer saves checkpoints + a
   `state.json` stage marker; restarting resumes from last stage, skipping completed stages;
   Drive upload after each stage; deterministic seeds.

## T1 — Shared harness baseline + provenance commit

- **Files:** `tests/test_metrics_provenance.py`, `tests/test_report_provenance.py`
  (`ROOT = Path(__file__).resolve().parents[1]` — copied from Project A where tests were
  nested one level deeper), `.gitignore` already present.
- **Test:** `.venv/bin/python -m pytest tests -q` → all pass (36 tests).
- **Command:** `git add .gitignore eval tools data tests && git commit -m
  "chore: import shared eval harness from Project A"`.
- **Note:** verify `data/tickets/eval.jsonl` has 600 rows and `train.jsonl` 2400; record
  checksums in `data/MANIFEST.md` (no regeneration).

## T2 — Tool-call chat format builder + simulator tool results

- **Files:** `posttrain/__init__.py`, `posttrain/tools.py`, `posttrain/format.py`,
  `tests/test_format.py`.
- **Interfaces:**
  - `posttrain/tools.py`: `TOOL_SCHEMAS: list[dict]` (4 OpenAI-style function schemas),
    `run_tool(name: str, arguments: dict, orders=None, products=None) -> dict` dispatching
    to `tools.fixtures` functions with `AS_OF_DATE="2026-12-15"` and fixture JSON loaded once.
  - `posttrain/format.py`: `build_sft_trace(ticket, tokenizer) -> dict` returning `messages`;
    `render_messages(messages, tokenizer, tools=TOOL_SCHEMAS) -> str`;
    `build_prompt(ticket, tokenizer) -> str`; `assert_disjoint(train, eval)`.
  - Uses `tokenizer.apply_chat_template(..., tools=..., tokenize=False)` (Qwen3 tool format
    via `<tool_call>{"name":...,"arguments":...}</tool_call>`), never hand-written markers.
- **Tests:** SFT trace for each of 4 tool families contains 4 messages (system, user,
  assistant call, tool, assistant final — 5 if counting system), final answer contains all
  gold `final_answer_facts`; simulator results match `gold` expectations; eval/train id +
  `sha256(message)` sets disjoint; rendered prompt includes tool names as JSON.

## T3 — Generation parser (model text → `tool_calls` + `reply`)

- **Files:** `posttrain/parser.py`, `tests/test_parser.py`.
- **Interfaces:** `parse_generation(text: str, known_tools=TOOL_NAMES) -> dict` with keys
  `tool_calls: list[{"name":str,"arguments":dict}]`, `reply: str`, `invalid_calls: int`,
  `parse_error: str | None`.
- **Rules:** extract `<tool_call>...</tool_call>` (Qwen) and JSON code fences / bare
  `{"name":..., "arguments":...}` fallback; reject unknown tool names and non-dict args
  (count `invalid_calls`, skip); remaining non-tool text after last tool block is `reply`.
- **Tests:** round-trip builder output → parser recovers exact `gold.tool_calls`; code-fence
  JSON; extra prose before call; truncated/malformed JSON → no crash, `invalid_calls>0`;
  unknown tool rejected; empty text → empty calls/reply; multi-call order preserved.

## T4 — Verifiable reward + reward-hacking edge tests

- **Files:** `posttrain/reward.py`, `tests/test_reward.py`.
- **Interfaces:**
  - `verify_call(call, gold, order_ids) -> dict` (valid, name_exact, args_exact).
  - `score_generation(text, ticket, order_ids) -> dict` with components
    `valid_call, tool_name_exact, args_exact, facts_complete, format_ok, penalties, total`,
    weights `1.0, 0.5, 1.0, 0.5, 0.2` and penalties per spec §7.
  - `reward_hacking_metrics(rows) -> dict` (tool_call_rate, invalid_json_rate,
    empty_call_rate, mean_response_tokens, component means).
  - `build_dpo_pairs(tickets, tokenizer, seed) -> list[dict]` generating the 5 corruption
    types (wrong arg, hallucinated tool, wrong order/extra, missing call, wrong fact/JSON)
    with deterministic seed.
- **Tests:** perfect generation yields max score (~3.2); wrong arg lowers args_exact but
  keeps valid_call; empty calls score ≤ format-only (< any valid call); JSON garbage gets
  penalty and no tool credit; extra 4 calls penalized; long reply penalized; DPO pairs all
  have `prompt/chosen/rejected` and chosen != rejected and no eval ids; metrics rates match
  hand-built fixture rows.

## T5 — Eval prediction converter + scoring integration tests

- **Files:** `posttrain/predict.py`, `tests/test_predict_integration.py`.
- **Interfaces:** `write_prediction_row(ticket_id, config, parsed, reply, meta) -> dict`;
  `run_generate(model, tokenizer, tickets, config_name, ...) -> list[dict]` (2-turn loop:
  prompt → call → simulator result → final reply; catches exceptions → `error` string,
  null latency); `score_predictions(tickets_path, predictions_path, report_out, markdown=True)
  -> summary` calling `eval.report.build_summary` + `format_markdown`; asserts every ticket
  covered exactly once.
- **Tests:** fake model producing deterministic strings for a 20-ticket eval subset →
  predictions cover all ids with exact schema keys; `eval.report.build_summary` runs and
  `reports/tmp.json` is written; error row is counted as failure and excluded from latency
  percentiles; missing ticket triggers coverage error; no-eval-id leakage in train builder.

## T6 — SFT/DPO/GRPO trainer builders + configs + tiny-model local smoke

- **Files:** `configs/model.yaml`, `configs/sft.yaml`, `configs/dpo.yaml`, `configs/grpo.yaml`,
  `posttrain/model.py`, `posttrain/trainers.py`, `posttrain/data.py`,
  `tests/test_trainers_smoke.py`.
- **Interfaces:**
  - `model.py`: `load_model_and_tokenizer(model_id, quantize_4bit: bool, lora: bool)` and
    `load_tiny_model()` building a random `Qwen2Config`/`Qwen3Config`-compatible tiny model
    (hidden 32, 2 layers, 2 heads) with a local tokenizer stub from existing tokenizer files
    or `PreTrainedTokenizerFast`; `merge_and_save(adapter_dir, out_dir)`.
  - `data.py`: `make_sft_dataset(path, tokenizer)`, `make_dpo_dataset(...)`,
    `make_grpo_dataset(...)` returning HF `Dataset`s with prompt-only columns for GRPO.
  - `trainers.py`: `run_sft(cfg)`, `run_dpo(cfg)`, `run_grpo(cfg, reward_fn)`; each creates
    TRL `SFTTrainer` / `DPOTrainer` / `GRPOTrainer` with version-guarded kwargs, saves
    `state.json` (`stage`, `step`, `status`) and checkpoints; `resume_or_skip(state_dir, stage)`.
  - Trainer CLI: `scripts/train.py --config configs/<x>.yaml --stage sft|dpo|grpo`.
- **Tests (CPU, tiny model, ≤60s total):** one SFT step decreases loss or runs cleanly on 8
  traces; DPO step runs on 4 pairs; GRPO step runs with CPU-compatible reward on 2 prompts
  (or skipped with explicit reason if TRL GRPO requires GPU, recorded in report);
  `resume_or_skip` returns skip after completed state; model/tokenizer tiny load works offline.
- **Command:** `.venv/bin/python -m pytest tests/test_trainers_smoke.py -q`.

## T7 — Local tiny dry-run end-to-end + reports

- **Files:** `scripts/dry_run.py`, `reports/tiny_dry_run.json` (or markdown),
  `tests/test_dry_run.py`.
- **Flow:** tiny model → SFT (few steps) → DPO (few steps) → GRPO (if available) → generate
  20-ticket eval subset → `reports/tiny_*.json` → `eval.report compare`. Validates entire
  pipeline + comparison table generation locally without GPU.
- **Tests:** running `scripts/dry_run.py --tiny --limit 20 --outdir artifacts/tiny` exits 0,
  writes predictions JSONL and summary JSONs; comparison md contains all stage names;
  deterministic seed produces same ticket order.

## T8 — Colab notebook / runbook scripts + budget

- **Files:** `colab/ProjectB_ToolCall_Posttrain.ipynb`, `colab/setup.sh`,
  `colab/RUNBOOK.md`, `requirements-colab.txt`, `scripts/colab_stage.py`.
- **Notebook cells:** install deps (pinned trl/transformers/peft/bitsandbytes); mount Drive;
  repo clone/upload; dataset sanity + hashes; stage selector (base eval → SFT → eval → DPO →
  eval → GRPO → eval → quantize + throughput eval); checkpoint save to Drive after each
  stage; resume-from-state cell; reward-hacking plots; artifact download/zip; explicit CU
  budget tracker (`colab_budget.json`: est. CU = GPU hours × rate, L4 1.5 CU/hr, stop > 80).
- **RUNBOOK:** exact click-by-click steps (L4 runtime, secrets/Drive, time estimates per stage,
  disconnect recovery: re-run from resume cell; known failure fixes for TRL API/vLLM/bitandbytes).
- **Test:** `python scripts/colab_stage.py --dry-list` prints stages/configs; notebook JSON
  is valid (`nbformat` or `json.load`) and contains required cells; `tests/test_colab_artifacts.py`
  checks RUNBOOK has resume + budget sections and configs referenced exist.

## T9 — Colab execution (gated, honest fallback) + quantize/throughput

- **Files:** `posttrain/quantize.py`, `scripts/benchmark.py`, `reports/quantization.json`.
- **Interfaces:** `quantize_bnb(model, load_in_4bit=True)` (NF4), optional GGUF export
  script (`scripts/export_gguf.sh`), `benchmark_throughput(model, tokenizer, tickets,
  max_new_tokens) -> dict` (tokens/s, p50/p95 latency, peak memory); `scripts/eval_stage.py`
  runs generation on 600 eval + calls `eval.report` → `reports/<stage>.json`.
- **Execution:** try Colab L4 per RUNBOOK T8 for B0–B4 with ≤80 CU and per-stage Drive
  checkpoints. If GPU unavailable/capacity blocked: DO NOT fabricate; record
  `reports/colab_status.json` with `status: "pending"`, reason, and leave B0–B4 marked
  pending in comparison/README. Quantization code covered by unit tests on tiny model
  (skip bnb if no CUDA; assert config/arguments via mocks).
- **Tests:** mock-based tests for quantize kwargs, benchmark stats, eval_stage writing
  reports + exit codes.

## T10 — Reports, comparison vs Project A, README, resume bullets

- **Files:** `reports/comparison.md`, `reports/reward_hacking.md`, `reports/throughput.md`,
  `README.md`, `scripts/make_reports.py`.
- **Content:** real numbers only from `reports/*.json`; comparison table with Project A static
  baselines (48.5% / 49.7% / 80.3% @ 60% / 99.7% gold, 71.5% pseudo) and Project B stages
  (base/SFT/SFT+DPO/SFT+DPO+GRPO/quantized) plus pending markers; reward-hacking section
  (tool-call rate, invalid JSON, empty calls, length, reward decomposition); quantization
  accuracy delta + tokens/s/latency; limitations; 3 resume bullets grounded in measured
  results (or pipeline/dry-run evidence if GPU stages pending); reproduce commands.
- **Tests:** `scripts/make_reports.py --check` verifies every number in README/comparison
  exists in report JSONs (no hand-typed metrics), pending rows have no fabricated accuracy,
  comparison contains all 5 Project B stages + 4 Project A reference rows.

## Final verification

- `.venv/bin/python -m pytest tests -q` green.
- `git status --short` clean; `reports/` tracked; artifacts ignored.
- All reports traceable to a predictions JSONL + command; pending stages explicitly marked.
