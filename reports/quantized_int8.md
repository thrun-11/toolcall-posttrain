| Run | N | Errors | Success | Tool Selection | Arg Exact | Hallucinated Call | Abstain Recall | False Escalation | Final Answer | p50 Latency (ms) | p95 Latency (ms) | Prompt Tokens | Response Tokens | order_status | refund_eligibility | product_search | escalation | unanswerable |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| quantized_int8 | 600 | 62 | 72.5% | 94.7% | 88.3% | 0.0% | 96.2% | 0.8% | 85.0% | 1517.6 | 3626.2 | 1052.9 | 60.6 | 36.7% | 61.7% | 83.3% | 92.5% | 88.3% |

Best success rate: quantized_int8 (72.5%).
Best per category: order_status=quantized_int8 (36.7%), refund_eligibility=quantized_int8 (61.7%), product_search=quantized_int8 (83.3%), escalation=quantized_int8 (92.5%), unanswerable=quantized_int8 (88.3%).
