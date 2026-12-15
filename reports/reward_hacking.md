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
| scored completions (n) | 640 |
| tool-call rate | 99.1% |
| invalid-JSON rate | 0.2% |
| empty-call rate | 0.9% |
| mean response tokens | 7.9 |
| mean valid_call | 0.991 |
| mean tool_name_exact | 0.991 |
| mean args_exact | 0.991 |
| mean facts_complete | 0.000 |
| mean format_ok | 0.991 |
| mean penalties | -0.298 |
| mean total | 2.377 |

Interpretation / limitation: GRPO reward callables score single-turn completions
(the assistant tool-call turn), so `facts_complete` and `final_answer` cannot be earned
during rollouts — hence mean facts_complete 0.000 while the full two-turn eval loop
reaches the success rate in `reports/final-comparison.md`. Tool-call rate, invalid-JSON
rate, empty-call rate and length are the live reward-hacking signals; component means
show the policy mostly maximizes tool-name/args/format rewards without spamming calls.

Held-out eval agreement (full two-turn loop, 600 tickets): SFT+DPO 81.0% success / 0.0% hallucinated-call rate → SFT+DPO+GRPO 81.5% success / 0.0% hallucinated-call rate; tool selection 97.5%, arg exact 91.8%. No reward collapse or hallucinated-call surge was observed in training telemetry.
