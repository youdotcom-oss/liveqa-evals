"""Prompt truncation so a long agentic loop never overflows the model window.

The reference harness truncates at the API boundary: before each model call, if
the transcript's estimated token count exceeds ``context_window - reserve``, the
oldest search content is shortened until the transcript fits. System text and
the original question are never touched, and the transcript is otherwise left in
conversation order.
"""

from __future__ import annotations

import json
from typing import Any

import litellm
import tiktoken

DEFAULT_CONTEXT_WINDOW_TOKENS = 1_000_000
FALLBACK_ENCODING = "cl100k_base"
MAX_TRUNCATION_PASSES = 5


def _encoding(model_name: str | None) -> tiktoken.Encoding:
    if model_name:
        try:
            return tiktoken.encoding_for_model(model_name)
        except KeyError:
            pass
    return tiktoken.get_encoding(FALLBACK_ENCODING)


def context_window(model_id: str) -> int:
    """The provider-documented max input tokens for a model, 1M if unknown."""
    try:
        info = litellm.get_model_info(model_id)
        window = info.get("max_input_tokens") or info.get("max_tokens")
        if window:
            return int(window)
    except Exception:  # noqa: BLE001 - fall back to the default below
        pass
    return DEFAULT_CONTEXT_WINDOW_TOKENS


def _count(text: str, model_name: str | None) -> int:
    if not text:
        return 0
    return len(_encoding(model_name).encode(text))


def transcript_tokens(messages: list[dict[str, Any]], model_name: str | None = None) -> int:
    """Rough token count for the whole transcript, as sent to the model."""
    if not messages:
        return 0
    return len(_encoding(model_name).encode(json.dumps(messages, default=str, ensure_ascii=False)))


def truncate_messages(
    messages: list[dict[str, Any]], model_id: str, reserve: int
) -> tuple[list[dict[str, Any]], int]:
    """Shorten the transcript to fit ``context_window - reserve`` tokens.

    Returns ``(messages, truncated_blocks)``. The system message and the first
    user message are never shortened; everything else loses content oldest-first.
    """
    if not messages:
        return messages, 0

    budget = max(1, context_window(model_id) - max(0, reserve))
    if transcript_tokens(messages, model_id) <= budget:
        return messages, 0

    trimmed = [dict(message) for message in messages]
    truncated = 0

    # The overflow is measured on the serialized transcript but paid for in
    # message content, and the two counts are close rather than equal -- JSON
    # punctuation and keys are in one and not the other. So one pass can leave
    # the transcript still over budget. Re-measure and go again until it fits
    # or there is nothing left to give.
    for _ in range(MAX_TRUNCATION_PASSES):
        overflow = transcript_tokens(trimmed, model_id) - budget
        if overflow <= 0:
            break
        shrunk = _shrink_once(trimmed, overflow, model_id)
        if shrunk == 0:
            break  # everything shortenable is already empty
        truncated += shrunk

    return trimmed, truncated


def _shrink_once(trimmed: list[dict[str, Any]], overflow: int, model_id: str) -> int:
    """Shorten oldest-first until ``overflow`` tokens are recovered.

    The system message and the first user message are never touched: they carry
    the instructions and the question, and a transcript that has lost either is
    not answering the same thing any more.

    Returns how many messages were shortened.
    """
    touched = 0
    seen_user = False
    for message in trimmed:
        if overflow <= 0:
            break
        role = message.get("role")
        if role == "system":
            continue
        if role == "user" and not seen_user:
            seen_user = True
            continue
        content = message.get("content")
        if not isinstance(content, str) or not content:
            continue

        current = _count(content, model_id)
        touched += 1
        if current <= overflow:
            message["content"] = ""
            overflow -= current
        else:
            enc = _encoding(model_id)
            message["content"] = enc.decode(enc.encode(content)[: current - overflow])
            overflow = 0
    return touched
