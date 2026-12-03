"""Context-window truncation tests - keyless, offline."""

from __future__ import annotations

from liveqa_evals import context


def test_short_transcript_is_untouched():
    messages = [
        {"role": "system", "content": "be brief"},
        {"role": "user", "content": "the question"},
    ]
    fitted, truncated = context.truncate_messages(messages, "gpt-6-luna", 8192)
    assert fitted == messages
    assert truncated == 0


def test_oldest_content_is_shortened_to_fit(monkeypatch):
    # Force a tiny context window so the transcript definitely overflows.
    monkeypatch.setattr(context, "context_window", lambda model_id: 100)
    messages = [
        {"role": "system", "content": "S" * 10},
        {"role": "user", "content": "Q" * 10},
        {"role": "tool", "tool_call_id": "c0", "content": "R" * 100},
        {"role": "tool", "tool_call_id": "c1", "content": "R" * 100},
    ]
    fitted, truncated = context.truncate_messages(messages, "gpt-6-luna", 0)
    # System and first user message survive verbatim.
    assert fitted[0]["content"] == "S" * 10
    assert fitted[1]["content"] == "Q" * 10
    # At least one tool body got shorter; system and question were never touched.
    assert truncated >= 1
    assert any(len(m["content"]) < 100 for m in fitted if m.get("role") == "tool")


def test_system_and_first_user_are_never_shortened(monkeypatch):
    monkeypatch.setattr(context, "context_window", lambda model_id: 10)
    messages = [
        {"role": "system", "content": "S" * 50},
        {"role": "user", "content": "Q" * 50},
    ]
    fitted, _ = context.truncate_messages(messages, "gpt-6-luna", 0)
    # Even when hopelessly over budget, these two are left alone.
    assert fitted[0]["content"] == "S" * 50
    assert fitted[1]["content"] == "Q" * 50


def test_context_window_reads_known_model():
    window = context.context_window(
        "fireworks_ai/accounts/fireworks/models/deepseek-v4p1-flash-1017"
    )
    assert window > 0


def test_transcript_tokens_nonnegative():
    assert context.transcript_tokens([]) == 0
    assert context.transcript_tokens([{"role": "user", "content": "hello"}]) > 0


def test_truncation_actually_gets_under_budget(monkeypatch):
    """One pass can leave the transcript over budget, so it re-measures.

    Overflow is counted on the serialized transcript but recovered from message
    content, and those two counts differ by the JSON punctuation around them.
    """
    monkeypatch.setattr(context, "context_window", lambda model_id: 1000)
    messages = [
        {"role": "system", "content": "instructions"},
        {"role": "user", "content": "the question"},
    ]
    for i in range(12):
        messages.append({"role": "assistant", "content": f"thinking {i} " * 40})
        messages.append({"role": "tool", "tool_call_id": f"c{i}", "content": f"result {i} " * 60})

    assert context.transcript_tokens(messages, "some-model") > 1000
    trimmed, touched = context.truncate_messages(messages, "some-model", 50)

    assert touched > 0
    assert context.transcript_tokens(trimmed, "some-model") <= 1000 - 50
    # The instructions and the question survive: a transcript that lost either
    # is no longer answering the same thing.
    assert trimmed[0]["content"] == "instructions"
    assert trimmed[1]["content"] == "the question"


def test_an_unreachable_budget_returns_the_best_it_can_rather_than_raising(monkeypatch):
    """There is a floor, and it is the message envelopes themselves.

    Truncation empties content; it never drops a message, because removing a
    tool result while its assistant tool_call stays would leave the transcript
    malformed and the provider would reject it. So a budget smaller than the
    serialized skeleton cannot be met. The loop stops when nothing more can be
    given, and the caller gets the shortest transcript available instead of an
    exception -- the caps in this harness are soft everywhere else too.
    """
    monkeypatch.setattr(context, "context_window", lambda model_id: 400)
    messages = [{"role": "system", "content": "instructions"}, {"role": "user", "content": "q"}]
    for i in range(12):
        messages.append({"role": "tool", "tool_call_id": f"c{i}", "content": f"result {i} " * 60})

    trimmed, _ = context.truncate_messages(messages, "some-model", 50)

    before = context.transcript_tokens(messages, "some-model")
    after = context.transcript_tokens(trimmed, "some-model")
    assert after < before  # it gave what it could
    assert trimmed[0]["content"] == "instructions"
    assert trimmed[1]["content"] == "q"


def test_truncation_stops_when_nothing_is_left_to_shorten(monkeypatch):
    monkeypatch.setattr(context, "context_window", lambda model_id: 10)
    messages = [
        {"role": "system", "content": "a very long set of instructions " * 50},
        {"role": "user", "content": "a very long question " * 50},
    ]
    # Impossible to satisfy, but it must return rather than loop.
    trimmed, _ = context.truncate_messages(messages, "some-model", 5)
    assert trimmed[0]["content"].startswith("a very long set of instructions")
