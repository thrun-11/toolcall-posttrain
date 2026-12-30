# Reward Hacking Telemetry — GRPO

Reward definition (`posttrain/reward.py`, `reports/method_reference.json`):

```
R = 1.0 * valid_call + 0.5 * tool_name_exact + 1.0 * args_exact
    + 0.5 * facts_complete + 0.2 * format_ok - shaping_penalties
```

| Component | Weight |
| --- | --- |
| valid_call | 1.0 |
| tool_name_exact | 0.5 |
| args_exact | 1.0 |
| facts_complete | 0.5 |
| format_ok | 0.2 |

| Penalty | Value |
| --- | --- |
| empty_or_hallucinated_args | -0.5 |
| invalid_json | -0.5 |
| long_reply | -0.2 |
| missing_final_answer | -0.3 |
| too_many_calls | -0.3 |

Limits: max calls 3, max reply tokens 200.

## GRPO training telemetry

| Metric | Value |
| --- | --- |
| scored completions (n) | 2400 |
| tool-call rate | 96.8% |
| invalid-JSON rate | 2.4% |
| empty-call rate | 3.2% |
| mean response tokens | 23.8 |
| mean valid_call | 0.968 |
| mean tool_name_exact | 0.968 |
| mean args_exact | 0.959 |
| mean facts_complete | 0.723 |
| mean format_ok | 0.964 |
| mean penalties | -0.018 |
| mean total | 2.947 |

Interpretation: multi-turn GRPO (`make_multiturn_rollout`) samples the tool-call turn, executes the simulated tool, masks tool-result tokens via `env_mask`, and samples the final answer so `facts_complete` is scored directly during rollouts (mean 0.723 across 2400 scored completions). Tool-call rate, invalid-JSON rate, empty-call rate and response length are the live reward-hacking signals.

Held-out eval agreement (full two-turn loop, 600 tickets): SFT+DPO 61.7% success / 0.0% hallucinated-call rate → SFT+DPO+GRPO 73.7% success / 0.0% hallucinated-call rate; tool selection 97.3%, arg exact 93.0%. No reward collapse or hallucinated-call surge was observed in training telemetry.

## Follow-up ablation telemetry (SFT → GRPO, skipping DPO)

Run `arvido/toolcall-posttrain-sft-grpo` (source: `reports/ablation_sft_grpo.json`):

| Metric | Value |
| --- | --- |
| scored completions (n) | 2400 |
| tool-call rate | 100.0% |
| invalid-JSON rate | 0.0% |
| empty-call rate | 0.0% |
| mean response tokens | 18.0 |
| mean valid_call | 1.000 |
| mean tool_name_exact | 1.000 |
| mean args_exact | 1.000 |
| mean facts_complete | 1.000 |
| mean format_ok | 1.000 |
| mean penalties | 0.000 |
| mean total | 3.200 |
| rollouts below max reward | 0 |
| changed tool calls vs SFT | 0 |

Interpretation: starting directly from a strong SFT checkpoint saturated the verifiable reward on every rollout (mean total 3.200, mean facts_complete 1.000, 0 rollouts below max across 2400 completions). With zero reward variance inside each group, GRPO made 0 changed tool calls and preserved 95.5% held-out success (0 errors). Further gains beyond SFT would require harder or out-of-distribution training prompts.
