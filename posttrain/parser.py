"""Robust generation parser: model text -> tool_calls + final reply.

Handles the native Qwen-style `<tool_call>...</tool_call>` blocks as well as
JSON code fences and bare tool-call JSON. Malformed output never raises; it is
reported through `invalid_calls` and `parse_error`.
"""

from __future__ import annotations

import json
import re
from typing import Any, Iterable

from posttrain.tools import TOOL_NAMES

SPECIAL_TOKEN_RE = re.compile(r"<\|[^|>]*\|>")
TOOL_BLOCK_RE = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.DOTALL)
FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL | re.IGNORECASE)
BARE_CALL_START_RE = re.compile(r'\{\s*"(?:name|tool_calls|function)"\s*:')


def _make_call(
    name: Any, arguments: Any, known: set[str]
) -> tuple[dict[str, Any] | None, str | None]:
    if not isinstance(name, str) or name not in known:
        return None, f"unknown tool: {name!r}"
    if isinstance(arguments, str):
        try:
            arguments = json.loads(arguments)
        except json.JSONDecodeError:
            return None, f"invalid arguments JSON for {name}"
    if not isinstance(arguments, dict):
        return None, f"arguments must be a dict for {name}"
    return {"name": name, "arguments": arguments}, None


def _calls_from_obj(
    obj: Any, known: set[str]
) -> tuple[list[dict[str, Any]], list[str]]:
    calls: list[dict[str, Any]] = []
    errors: list[str] = []
    if isinstance(obj, list):
        for item in obj:
            sub_calls, sub_errors = _calls_from_obj(item, known)
            calls.extend(sub_calls)
            errors.extend(sub_errors)
        return calls, errors
    if not isinstance(obj, dict):
        return [], ["tool call JSON must be an object or list"]
    if "tool_calls" in obj and isinstance(obj.get("tool_calls"), list):
        return _calls_from_obj(obj["tool_calls"], known)
    if isinstance(obj.get("function"), dict) and "name" in obj["function"]:
        fn = obj["function"]
        call, error = _make_call(fn.get("name"), fn.get("arguments"), known)
    elif "name" in obj:
        call, error = _make_call(obj.get("name"), obj.get("arguments"), known)
    else:
        return [], ["JSON object is not a tool call"]
    if error:
        return [], [error]
    return [call], []


def _parse_tool_content(
    content: str, known: set[str]
) -> tuple[list[dict[str, Any]], list[str]]:
    text = content.strip()
    if not text:
        return [], ["empty tool_call block"]
    try:
        obj = json.loads(text)
    except json.JSONDecodeError as exc:
        # Qwen2.5 style fallback: function name on the first line, args JSON next.
        lines = text.splitlines()
        if len(lines) >= 2:
            name = lines[0].strip()
            try:
                args = json.loads("\n".join(lines[1:]).strip())
            except json.JSONDecodeError:
                args = None
            if isinstance(args, dict):
                call, error = _make_call(name, args, known)
                if error is None:
                    return [call], []
                return [], [error]
        return [], [f"malformed JSON in tool_call: {exc.msg}"]
    return _calls_from_obj(obj, known)


def _mask_spans(text: str, spans: list[tuple[int, int]]) -> str:
    chars = list(text)
    for start, end in spans:
        for index in range(max(0, start), min(len(chars), end)):
            if chars[index] != "\n":
                chars[index] = " "
    return "".join(chars)


def parse_generation(
    text: str, known_tools: Iterable[str] = TOOL_NAMES
) -> dict[str, Any]:
    """Parse a model completion into validated tool calls and a reply."""
    if not isinstance(text, str):
        return {
            "tool_calls": [],
            "reply": "",
            "invalid_calls": 0,
            "parse_error": "generation is not a string",
        }
    known = set(known_tools)
    cleaned = SPECIAL_TOKEN_RE.sub("", text)
    if not cleaned.strip():
        return {"tool_calls": [], "reply": "", "invalid_calls": 0, "parse_error": None}

    # Each event: (start, end, calls, errors)
    events: list[tuple[int, int, list[dict[str, Any]], list[str]]] = []

    # 1) Native <tool_call>...</tool_call> blocks.
    spans: list[tuple[int, int]] = []
    for match in TOOL_BLOCK_RE.finditer(cleaned):
        calls, errors = _parse_tool_content(match.group(1), known)
        events.append((match.start(), match.end(), calls, errors))
        spans.append((match.start(), match.end()))
    masked = _mask_spans(cleaned, spans)

    # 2) Unclosed <tool_call> (e.g. truncated generation).
    open_match = re.search(r"<tool_call>", masked)
    if open_match:
        remainder = masked[open_match.end():].strip()
        if remainder.startswith("</tool_call>"):
            remainder = remainder[len("</tool_call>"):].strip()
        calls, errors = _parse_tool_content(remainder, known)
        if not errors:
            # A complete JSON payload even without the closing tag is usable.
            events.append((open_match.start(), len(cleaned), calls, []))
        else:
            events.append(
                (open_match.start(), len(cleaned), [], [f"unclosed tool_call: {errors[0]}"])
            )
        spans.append((open_match.start(), len(cleaned)))
        masked = _mask_spans(cleaned, spans)

    # 3) JSON code fences.
    fence_spans: list[tuple[int, int]] = []
    for match in FENCE_RE.finditer(masked):
        content = match.group(1).strip()
        looks_tool = any(key in content for key in ('"name"', '"arguments"', '"tool_calls"'))
        if not looks_tool:
            continue
        try:
            obj = json.loads(content)
        except json.JSONDecodeError as exc:
            events.append(
                (
                    match.start(),
                    match.end(),
                    [],
                    [f"malformed JSON in code fence: {exc.msg}"],
                )
            )
        else:
            calls, errors = _calls_from_obj(obj, known)
            events.append((match.start(), match.end(), calls, errors))
        fence_spans.append((match.start(), match.end()))
    if fence_spans:
        spans.extend(fence_spans)
        masked = _mask_spans(cleaned, spans)

    # 4) Bare tool-call JSON objects outside fences/tool blocks.
    decoder = json.JSONDecoder()
    cursor = 0
    while True:
        match = BARE_CALL_START_RE.search(masked, cursor)
        if not match:
            break
        start = match.start()
        try:
            obj, end = decoder.raw_decode(masked, start)
        except json.JSONDecodeError as exc:
            events.append(
                (start, len(cleaned), [], [f"malformed JSON: {exc.msg}"])
            )
            spans.append((start, len(cleaned)))
            masked = _mask_spans(cleaned, spans)
            break
        calls, errors = _calls_from_obj(obj, known)
        events.append((start, end, calls, errors))
        spans.append((start, end))
        masked = _mask_spans(cleaned, spans)
        cursor = end

    events.sort(key=lambda event: event[0])
    all_calls: list[dict[str, Any]] = []
    all_errors: list[str] = []
    for _start, _end, calls, errors in events:
        all_calls.extend(calls)
        all_errors.extend(errors)
    last_end = max((event[1] for event in events), default=0)
    reply = masked[last_end:].strip() if events else masked.strip()
    return {
        "tool_calls": all_calls,
        "reply": reply,
        "invalid_calls": len(all_errors),
        "parse_error": all_errors[0] if all_errors else None,
    }
