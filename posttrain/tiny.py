"""Offline tiny tokenizer used by local tests and dry-runs (no downloads)."""

from __future__ import annotations

from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
from transformers import PreTrainedTokenizerFast

SPECIAL_TOKENS = [
    "<unk>",
    "<|endoftext|>",
    "<|im_start|>",
    "<|im_end|>",
    "<tool_call>",
    "</tool_call>",
    "<tool_response>",
    "</tool_response>",
]

# Qwen3-like ChatML template: tool schemas are injected into the system turn and
# assistant tool calls are serialized as canonical JSON inside <tool_call> tags.
TINY_CHAT_TEMPLATE = """{%- for message in messages %}
{%- if loop.first and message['role'] == 'system' %}
{{- '<|im_start|>system\\n' + (message['content'] or '') }}
{%- if tools %}
{{- '\\n\\n# Tools\\n\\nYou may call one or more functions to assist with the user query.\\nYou are provided with function signatures within <tools></tools> XML tags:\\n<tools>' }}
{%- for tool in tools %}
{{- '\\n' + (tool | tojson) }}
{%- endfor %}
{{- '\\n</tools>\\n\\nFor each function call, return a json object with function name and arguments within <tool_call></tool_call> XML tags:\\n<tool_call>\\n{"name": <function-name>, "arguments": <args-json-object>}\\n</tool_call>' }}
{%- endif %}
{{- '<|im_end|>\\n' }}
{%- elif message['role'] == 'system' %}
{{- '<|im_start|>system\\n' + (message['content'] or '') + '<|im_end|>\\n' }}
{%- elif message['role'] == 'user' %}
{{- '<|im_start|>user\\n' + (message['content'] or '') + '<|im_end|>\\n' }}
{%- elif message['role'] == 'assistant' %}
{{- '<|im_start|>assistant\\n' }}
{%- if message['content'] %}
{{- message['content'] }}
{%- endif %}
{%- if message['tool_calls'] %}
{%- for tool_call in message['tool_calls'] %}
{%- if tool_call['function'] is defined %}
{{- '\\n<tool_call>\\n' + (tool_call['function'] | tojson) + '\\n</tool_call>' }}
{%- else %}
{{- '\\n<tool_call>\\n' + (tool_call | tojson) + '\\n</tool_call>' }}
{%- endif %}
{%- endfor %}
{%- endif %}
{{- '<|im_end|>\\n' }}
{%- elif message['role'] == 'tool' %}
{{- '<|im_start|>user\\n<tool_response>\\n' + (message['content'] or '') + '\\n</tool_response><|im_end|>\\n' }}
{%- endif %}
{%- endfor %}
{%- if add_generation_prompt %}
{{- '<|im_start|>assistant\\n' }}
{%- endif %}
"""


def build_tiny_tokenizer(vocab_size: int = 320) -> PreTrainedTokenizerFast:
    """Build a small byte-level BPE tokenizer with a tool-aware chat template."""
    tokenizer = Tokenizer(models.BPE(unk_token="<unk>"))
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()
    alphabet = "".join(chr(i) for i in range(32, 127)) + "\n\t"
    corpus = " ".join(
        [
            alphabet,
            "You are a helpful customer support assistant. Use the provided tools.",
            "lookup_order check_refund_eligibility search_products escalate_to_human",
            "order_id reason query status shipped delivered processing cancelled returned",
            "ORD-1001 ORD-1002 ORD-1003 ORD-1004 ORD-1005 ORD-1006 ORD-1007 ORD-1008",
            "2026-12-15 2026-12-18 2026-12-19 damaged wrong_item late_delivery changed_mind",
        ]
        * 4
    )
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        special_tokens=SPECIAL_TOKENS,
        initial_alphabet=list(set(alphabet)),
    )
    tokenizer.train_from_iterator([corpus], trainer=trainer)
    fast = PreTrainedTokenizerFast(
        tokenizer_object=tokenizer,
        unk_token="<unk>",
        eos_token="<|endoftext|>",
        pad_token="<|endoftext|>",
        additional_special_tokens=[
            "<|im_start|>",
            "<|im_end|>",
            "<tool_call>",
            "</tool_call>",
            "<tool_response>",
            "</tool_response>",
        ],
    )
    fast.chat_template = TINY_CHAT_TEMPLATE
    return fast
