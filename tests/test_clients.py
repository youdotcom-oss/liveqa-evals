"""Client tests against a faked litellm response - no keys, no network."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from liveqa_evals import clients
from liveqa_evals.config import LLMSpec


def make_spec(**overrides: object) -> LLMSpec:
    base = dict(
        name="m",
        id="m/id",
        provider="p",
        reasoning_effort=None,
        max_tokens=None,
        model_call_timeout_s=None,
    )
    base.update(overrides)
    return LLMSpec(**base)


def fake_response(content="ok", tool_calls=(), usage=()) -> object:
    tool_call_objs = [
        SimpleNamespace(id=t[0], function=SimpleNamespace(name=t[1], arguments=t[2]))
        for t in tool_calls
    ]
    message = SimpleNamespace(content=content, tool_calls=tool_call_objs)
    usage_obj = {
        "prompt_tokens": usage[0] if usage else 0,
        "completion_tokens": usage[1] if len(usage) > 1 else 0,
    }
    return SimpleNamespace(choices=[SimpleNamespace(message=message)], usage=usage_obj)


def test_plain_text_reply(monkeypatch):
    monkeypatch.setattr(clients.litellm, "completion", lambda **kw: fake_response(content="42"))
    client = clients.ChatCompletionsClient(make_spec(), "k", default_timeout_s=180)
    reply = client.call([{"role": "user", "content": "q"}], tools=None)
    assert reply.content == "42"
    assert reply.tool_calls == ()


def test_tool_calls_are_parsed_and_arguments_decoded(monkeypatch):
    captured: dict = {}

    def fake(**kwargs):
        captured.update(kwargs)
        return fake_response(content=None, tool_calls=[("call_1", "web_search", '{"query": "x"}')])

    monkeypatch.setattr(clients.litellm, "completion", fake)
    client = clients.ChatCompletionsClient(make_spec(), "k", default_timeout_s=180)
    reply = client.call([], tools=[{"type": "function"}], tool_choice="auto")

    assert reply.tool_calls[0].name == "web_search"
    assert reply.tool_calls[0].arguments == {"query": "x"}
    assert captured["tool_choice"] == "auto"
    assert captured["tools"] == [{"type": "function"}]


def test_spec_fields_are_forwarded(monkeypatch):
    captured: dict = {}
    monkeypatch.setattr(
        clients.litellm, "completion", lambda **kw: captured.update(kw) or fake_response()
    )
    spec = make_spec(reasoning_effort="max", max_tokens=32768, model_call_timeout_s=600)
    clients.ChatCompletionsClient(spec, "k", default_timeout_s=180).call([], None)

    assert captured["reasoning_effort"] == "max"
    assert captured["max_tokens"] == 32768
    assert captured["timeout"] == 600


def test_default_timeout_used_when_spec_omits_it(monkeypatch):
    captured: dict = {}
    monkeypatch.setattr(
        clients.litellm, "completion", lambda **kw: captured.update(kw) or fake_response()
    )
    clients.ChatCompletionsClient(make_spec(), "k", default_timeout_s=180).call([], None)
    assert captured["timeout"] == 180


def test_reasoning_effort_and_max_tokens_omitted_when_unset(monkeypatch):
    captured: dict = {}
    monkeypatch.setattr(
        clients.litellm, "completion", lambda **kw: captured.update(kw) or fake_response()
    )
    clients.ChatCompletionsClient(make_spec(), "k", default_timeout_s=180).call([], None)
    assert "reasoning_effort" not in captured
    assert "max_tokens" not in captured


def test_error_is_wrapped(monkeypatch):
    def boom(**kwargs):
        raise RuntimeError("provider down")

    monkeypatch.setattr(clients.litellm, "completion", boom)
    client = clients.ChatCompletionsClient(make_spec(), "k", default_timeout_s=180)
    with pytest.raises(clients.ClientError):
        client.call([], None)


def test_completion_fn_adapts_a_client_for_the_grader():
    class PlainClient:
        def call(self, messages, tools=None, **kwargs):
            assert messages[0] == {"role": "system", "content": "sys"}
            assert messages[1] == {"role": "user", "content": "usr"}
            assert tools is None
            return clients.ModelReply(content="grade text")

    assert clients.completion_fn(PlainClient())("sys", "usr") == "grade text"


def fake_responses_response(content_text="answer", tool_calls=(), usage=None):
    """A minimal Responses-shaped litellm result: a message item plus tool calls."""
    output = [SimpleNamespace(type="message", content=[SimpleNamespace(text=content_text)])]
    for call_id, name, arguments in tool_calls:
        output.append(
            SimpleNamespace(type="function_call", call_id=call_id, name=name, arguments=arguments)
        )
    usage = usage if usage is not None else {"input_tokens": 10, "output_tokens": 5}
    return SimpleNamespace(output=output, usage=usage)


def test_responses_translates_system_into_instructions(monkeypatch):
    captured: dict = {}
    monkeypatch.setattr(
        clients.litellm,
        "responses",
        lambda **kw: captured.update(kw) or fake_responses_response(),
    )
    client = clients.ResponsesClient(make_spec(), "k", default_timeout_s=180)
    client.call(
        [
            {"role": "system", "content": "be brief"},
            {"role": "user", "content": "the question"},
        ],
        tools=None,
    )
    assert captured["instructions"] == "be brief"
    assert captured["input"] == [{"role": "user", "content": "the question"}]


def test_responses_translates_tool_round_trip_items(monkeypatch):
    captured: dict = {}
    monkeypatch.setattr(
        clients.litellm,
        "responses",
        lambda **kw: captured.update(kw) or fake_responses_response(content_text=""),
    )
    client = clients.ResponsesClient(make_spec(), "k", default_timeout_s=180)
    client.call(
        [
            {"role": "user", "content": "q"},
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {"id": "c1", "function": {"name": "web_search", "arguments": '{"query": "x"}'}}
                ],
            },
            {"role": "tool", "tool_call_id": "c1", "content": "results"},
        ],
        tools=[{"type": "function", "function": {"name": "web_search"}}],
    )
    assert {
        "type": "function_call",
        "call_id": "c1",
        "name": "web_search",
        "arguments": '{"query": "x"}',
    } in captured["input"]
    assert {"type": "function_call_output", "call_id": "c1", "output": "results"} in captured[
        "input"
    ]


def test_responses_parses_tool_calls_and_text(monkeypatch):
    monkeypatch.setattr(
        clients.litellm,
        "responses",
        lambda **kw: fake_responses_response(
            content_text="the answer",
            tool_calls=[("c9", "web_search", '{"query": "x"}')],
        ),
    )
    client = clients.ResponsesClient(make_spec(), "k", default_timeout_s=180)
    reply = client.call([{"role": "user", "content": "q"}], tools=[{}])
    assert reply.content == "the answer"
    assert reply.tool_calls[0].name == "web_search"
    assert reply.tool_calls[0].arguments == {"query": "x"}
    assert reply.input_tokens == 10
    assert reply.output_tokens == 5


def test_responses_sets_reasoning_and_max_output_tokens(monkeypatch):
    captured: dict = {}
    monkeypatch.setattr(
        clients.litellm,
        "responses",
        lambda **kw: captured.update(kw) or fake_responses_response(),
    )
    spec = make_spec(reasoning_effort="max", max_tokens=32768)
    clients.ResponsesClient(spec, "k", default_timeout_s=180).call(
        [{"role": "user", "content": "q"}], tools=None
    )
    assert captured["reasoning"] == {"effort": "max"}
    assert captured["max_output_tokens"] == 32768


def test_from_spec_routes_openai_to_responses_everything_else_to_chat():
    openai = make_spec(provider="openai")
    fireworks = make_spec(provider="fireworks")
    anthropic = make_spec(provider="anthropic")
    assert isinstance(
        clients.from_spec(openai, "k", default_timeout_s=180), clients.ResponsesClient
    )
    assert isinstance(
        clients.from_spec(fireworks, "k", default_timeout_s=180), clients.ChatCompletionsClient
    )
    assert isinstance(
        clients.from_spec(anthropic, "k", default_timeout_s=180), clients.ChatCompletionsClient
    )


def test_responses_flattens_chat_tool_schema(monkeypatch):
    captured: dict = {}
    monkeypatch.setattr(
        clients.litellm, "responses", lambda **kw: captured.update(kw) or fake_responses_response()
    )
    client = clients.ResponsesClient(make_spec(), "k", default_timeout_s=180)
    client.call(
        [{"role": "user", "content": "q"}],
        tools=[
            {
                "type": "function",
                "function": {"name": "web_search", "parameters": {"type": "object"}},
            }
        ],
    )
    assert captured["tools"] == [
        {
            "type": "function",
            "name": "web_search",
            "description": None,
            "parameters": {"type": "object"},
        }
    ]


def _captured_request(monkeypatch, spec, tools):
    captured: dict = {}
    monkeypatch.setattr(
        clients.litellm, "completion", lambda **kw: captured.update(kw) or fake_response()
    )
    clients.ChatCompletionsClient(spec, "k", default_timeout_s=180).call([], tools)
    return captured


def test_fireworks_gets_parallel_tool_calls_through_the_allowlist(monkeypatch):
    spec = make_spec(provider="fireworks", reasoning_effort="max")
    captured = _captured_request(monkeypatch, spec, [{"type": "function"}])
    assert captured["parallel_tool_calls"] is True
    assert captured["allowed_openai_params"] == ["parallel_tool_calls"]


def test_reasoning_effort_is_never_forced_through_untranslated(monkeypatch):
    """litellm maps reasoning_effort per provider; Anthropic turns it into
    `thinking`. Allowlisting it sends it raw, and Anthropic rejects the request
    with "reasoning_effort: Extra inputs are not permitted" -- so the parameter
    must travel as an ordinary kwarg, never in the passthrough allowlist."""
    spec = make_spec(provider="fireworks", reasoning_effort="max")
    captured = _captured_request(monkeypatch, spec, [{"type": "function"}])
    assert "reasoning_effort" not in captured["allowed_openai_params"]
    assert captured["reasoning_effort"] == "max"


@pytest.mark.parametrize("provider", ["anthropic", "google"])
def test_other_providers_get_no_passthrough_allowlist(monkeypatch, provider):
    spec = make_spec(provider=provider, reasoning_effort="max")
    captured = _captured_request(monkeypatch, spec, [{"type": "function"}])
    assert "allowed_openai_params" not in captured
    assert "parallel_tool_calls" not in captured
    assert captured["reasoning_effort"] == "max"


def test_a_tool_free_call_sends_no_tool_parameters(monkeypatch):
    spec = make_spec(provider="fireworks", reasoning_effort="max")
    captured = _captured_request(monkeypatch, spec, None)
    assert "tools" not in captured
    assert "parallel_tool_calls" not in captured
    assert "allowed_openai_params" not in captured


def _search_loop_messages() -> list[dict]:
    """A conversation three tool results deep, as the agent loop builds it."""
    messages: list[dict] = [{"role": "user", "content": "q"}]
    for i in range(3):
        messages.append({"role": "assistant", "content": None, "tool_calls": [{"id": f"c{i}"}]})
        messages.append({"role": "tool", "tool_call_id": f"c{i}", "content": f"result {i}"})
    return messages


def _sent_messages(monkeypatch, spec, messages, tools):
    captured: dict = {}
    monkeypatch.setattr(
        clients.litellm, "completion", lambda **kw: captured.update(kw) or fake_response()
    )
    clients.ChatCompletionsClient(spec, "k", default_timeout_s=180).call(messages, tools)
    return captured["messages"]


def test_anthropic_search_loop_marks_the_newest_tool_results_for_caching(monkeypatch):
    sent = _sent_messages(
        monkeypatch,
        make_spec(provider="anthropic"),
        _search_loop_messages(),
        [{"type": "function"}],
    )
    marked = [m["tool_call_id"] for m in sent if "cache_control" in m]
    assert marked == ["c1", "c2"]
    assert all(m["cache_control"] == {"type": "ephemeral"} for m in sent if "cache_control" in m)


def test_cache_markers_never_mutate_the_callers_messages(monkeypatch):
    messages = _search_loop_messages()
    messages[2]["cache_control"] = {"type": "ephemeral"}  # a stale marker from an earlier turn
    sent = _sent_messages(
        monkeypatch, make_spec(provider="anthropic"), messages, [{"type": "function"}]
    )
    assert "cache_control" not in messages[4] and "cache_control" not in messages[6]
    assert messages[2]["cache_control"] == {"type": "ephemeral"}
    assert "cache_control" not in sent[2]  # stale marker dropped from the request


@pytest.mark.parametrize("provider", ["openai", "fireworks", "google"])
def test_only_anthropic_gets_cache_markers(monkeypatch, provider):
    sent = _sent_messages(
        monkeypatch, make_spec(provider=provider), _search_loop_messages(), [{"type": "function"}]
    )
    assert not any("cache_control" in m for m in sent)


def test_anthropic_call_without_tools_sends_no_cache_markers(monkeypatch):
    sent = _sent_messages(
        monkeypatch, make_spec(provider="anthropic"), _search_loop_messages(), None
    )
    assert not any("cache_control" in m for m in sent)


def test_openai_style_cache_fields_are_read():
    usage = {
        "prompt_tokens": 1000,
        "completion_tokens": 50,
        "prompt_tokens_details": {"cached_tokens": 400, "cache_write_tokens": 100},
    }
    assert clients._usage_fields(usage) == (1000, 50, 400, 100)


def test_anthropic_cache_creation_counts_as_a_cache_write():
    """litellm spells Anthropic's cache write `cache_creation_tokens`.

    Missing it is silent: those tokens would be costed at the uncached input
    rate, and nothing about the reported numbers would look wrong.
    """
    usage = SimpleNamespace(
        prompt_tokens=1000,
        completion_tokens=50,
        prompt_tokens_details=SimpleNamespace(cached_tokens=400, cache_creation_tokens=100),
    )
    assert clients._usage_fields(usage) == (1000, 50, 400, 100)


def test_anthropic_top_level_cache_totals_are_a_fallback():
    usage = SimpleNamespace(
        prompt_tokens=1000,
        completion_tokens=50,
        cache_read_input_tokens=400,
        cache_creation_input_tokens=100,
    )
    assert clients._usage_fields(usage) == (1000, 50, 400, 100)


def test_responses_api_cache_fields_are_read():
    usage = {
        "input_tokens": 1000,
        "output_tokens": 50,
        "input_tokens_details": {"cached_tokens": 400},
    }
    assert clients._usage_fields(usage) == (1000, 50, 400, 0)


def test_usage_without_any_cache_breakdown_is_all_uncached():
    assert clients._usage_fields({"prompt_tokens": 7, "completion_tokens": 3}) == (7, 3, 0, 0)


class _Flaky:
    """Fails with `error` for the first `fail_times` calls, then succeeds."""

    def __init__(self, error, fail_times):
        self.error = error
        self.fail_times = fail_times
        self.calls = 0

    def __call__(self, **kwargs):
        self.calls += 1
        if self.calls <= self.fail_times:
            raise self.error
        return fake_response(content="recovered")


def _timeout_error():
    return clients.litellm.Timeout(message="hung", model="m", llm_provider="fireworks_ai")


def test_a_timed_out_call_is_retried_and_recovers(monkeypatch):
    """A hang is a bad moment, not a wrong answer.

    A serverless endpoint can hang past the timeout on one turn while an
    identical request moments later returns in seconds. Surfacing the first
    failure would score the model down for its provider, not its knowledge.
    """
    monkeypatch.setattr(clients.time, "sleep", lambda _s: None)
    flaky = _Flaky(_timeout_error(), fail_times=1)
    monkeypatch.setattr(clients.litellm, "completion", flaky)

    spec = make_spec(provider="fireworks")
    reply = clients.ChatCompletionsClient(spec, "k", default_timeout_s=180, max_retries=2).call(
        [], None
    )
    assert reply.content == "recovered"
    assert flaky.calls == 2


def test_retries_are_bounded(monkeypatch):
    monkeypatch.setattr(clients.time, "sleep", lambda _s: None)
    flaky = _Flaky(_timeout_error(), fail_times=99)
    monkeypatch.setattr(clients.litellm, "completion", flaky)

    spec = make_spec(provider="fireworks")
    with pytest.raises(clients.ClientError):
        clients.ChatCompletionsClient(spec, "k", default_timeout_s=180, max_retries=2).call(
            [], None
        )
    assert flaky.calls == 3  # the first attempt plus two retries


def test_a_bad_request_is_not_retried(monkeypatch):
    """Retrying a request the provider rejected just wastes the timeout."""
    monkeypatch.setattr(clients.time, "sleep", lambda _s: None)
    flaky = _Flaky(ValueError("reasoning_effort: Extra inputs are not permitted"), fail_times=99)
    monkeypatch.setattr(clients.litellm, "completion", flaky)

    spec = make_spec(provider="fireworks")
    with pytest.raises(clients.ClientError):
        clients.ChatCompletionsClient(spec, "k", default_timeout_s=180, max_retries=2).call(
            [], None
        )
    assert flaky.calls == 1


def test_retryable_classification():
    assert clients.is_retryable(_timeout_error())
    assert clients.is_retryable(type("E", (Exception,), {"status_code": 503})())
    assert not clients.is_retryable(type("E", (Exception,), {"status_code": 400})())
    assert not clients.is_retryable(ValueError("bad schema"))


def test_the_responses_client_retries_too(monkeypatch):
    monkeypatch.setattr(clients.time, "sleep", lambda _s: None)
    calls = {"n": 0}

    def flaky(**kwargs):
        calls["n"] += 1
        if calls["n"] == 1:
            raise _timeout_error()
        return SimpleNamespace(
            output=[SimpleNamespace(type="message", content=[SimpleNamespace(text="ok")])],
            usage={},
        )

    monkeypatch.setattr(clients.litellm, "responses", flaky)
    spec = make_spec(provider="openai")
    reply = clients.ResponsesClient(spec, "k", default_timeout_s=180, max_retries=2).call([], None)
    assert reply.content == "ok"
    assert calls["n"] == 2


def test_the_retryable_exception_list_is_not_silently_empty():
    """These classes are looked up by name on litellm at import.

    If litellm renames one, the lookup yields nothing and retries quietly stop
    happening for that failure mode -- which would look like the provider got
    worse, not like we stopped retrying.
    """
    assert clients.RETRYABLE_EXCEPTIONS
    assert clients.litellm.Timeout in clients.RETRYABLE_EXCEPTIONS


def test_chat_completions_reasoning_tokens_are_read():
    usage = {"completion_tokens": 900, "completion_tokens_details": {"reasoning_tokens": 700}}
    assert clients._reasoning_tokens(usage) == 700


def test_responses_api_reasoning_tokens_are_read():
    usage = {"output_tokens": 900, "output_tokens_details": {"reasoning_tokens": 650}}
    assert clients._reasoning_tokens(usage) == 650


def test_reasoning_tokens_default_to_zero_when_not_reported():
    assert clients._reasoning_tokens({"completion_tokens": 900}) == 0
    assert clients._reasoning_tokens({"completion_tokens_details": None}) == 0


def test_reasoning_tokens_reach_the_model_reply(monkeypatch):
    def fake(**kwargs):
        response = fake_response(usage=(100, 500))
        response.usage["completion_tokens_details"] = {"reasoning_tokens": 420}
        return response

    monkeypatch.setattr(clients.litellm, "completion", fake)
    reply = clients.ChatCompletionsClient(make_spec(), "k", default_timeout_s=180).call([], None)
    assert reply.output_tokens == 500
    assert reply.reasoning_tokens == 420
