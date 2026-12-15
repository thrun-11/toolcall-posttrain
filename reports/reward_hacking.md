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

**Status: PENDING** — GRPO stage has not reported telemetry yet.

When GRPO runs, `posttrain/trainers.py::make_grpo_reward` logs one compact row per
scored completion to `<output_dir>/reward_telemetry.jsonl` and stores aggregated
metrics in `state.json[reward_telemetry]`: tool-call rate, invalid-JSON rate,
empty-call rate, mean response tokens, and mean of every reward component.
Unit tests cover the reward edge cases and metrics aggregation; no numbers are
fabricated while the stage is pending.
