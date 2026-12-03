"""Model clients: one ABC and the wire formats the benchmark speaks.

A model is addressed by its resolved id (a litellm identifier) and spoken to in
the wire format its provider expects: OpenAI's reasoning models go through the
Responses API, everything else through chat completions. litellm is the
transport underneath, but request construction and response walking are done
here explicitly rather than left to litellm's normalisation, so a change in how
one format is parsed cannot silently leak into the others.

``messages`` is this package's neutral conversation shape -- a list of
``system`` / ``user`` / ``assistant`` (with ``tool_calls``) / ``tool`` dicts.
Each client translates that shape into its provider's request and back.
"""

from __future__ import annotations

import json
import random
import time
from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import litellm

from liveqa_evals.config import LLMSpec


class ClientError(Exception):
    """Raised when a model call fails in a way the caller should surface."""


# Status codes that mean "the server was busy", not "the request was wrong".
RETRYABLE_STATUS_CODES = frozenset({408, 429, 500, 502, 503, 504})

RETRYABLE_EXCEPTIONS: tuple[type[BaseException], ...] = tuple(
    exc
    for exc in (
        getattr(litellm, name, None)
        for name in (
            "Timeout",
            "APIConnectionError",
            "InternalServerError",
            "ServiceUnavailableError",
            "RateLimitError",
        )
    )
    if isinstance(exc, type) and issubclass(exc, BaseException)
)

RETRY_BASE_DELAY_S = 1.0
RETRY_MAX_DELAY_S = 8.0


def is_retryable(error: Exception) -> bool:
    """Whether a failed model call is worth sending again unchanged.

    A serverless endpoint can hang past the timeout or return a 5xx on one turn
    while an identical request moments later returns in seconds. Treating that
    as a failed question scores the model down for its provider having a bad
    moment, so transient failures are retried and only the persistent ones
    surface.
    """
    if isinstance(error, RETRYABLE_EXCEPTIONS):
        return True
    status = getattr(error, "status_code", None)
    return status in RETRYABLE_STATUS_CODES


def call_with_retry(send: Callable[[], Any], name: str, max_retries: int) -> Any:
    """Send a model call, retrying transient failures with jittered backoff.

    Each retry pays the full timeout again, so this is a bounded wait measured
    in minutes rather than a cheap loop -- which is why the retry count is small
    and lives in config next to the timeout it compounds with.
    """
    attempt = 0
    while True:
        attempt += 1
        try:
            return send()
        except Exception as exc:  # noqa: BLE001 - re-raised below unless retryable
            if attempt > max_retries or not is_retryable(exc):
                raise ClientError(f"{name} call failed: {exc}") from exc
            ceiling = min(RETRY_MAX_DELAY_S, RETRY_BASE_DELAY_S * 2 ** (attempt - 1))
            time.sleep(random.uniform(0.0, ceiling))


@dataclass(frozen=True)
class ToolCall:
    """One tool invocation requested by the model."""

    id: str
    name: str
    arguments: dict[str, Any]


@dataclass(frozen=True)
class ModelReply:
    """One model turn: the text it wrote and the tools it asked to run.

    ``content`` is empty string, not ``None``, so a turn that emitted only tool
    calls is still an empty final answer rather than an error.
    """

    content: str
    tool_calls: tuple[ToolCall, ...] = ()
    input_tokens: int = 0
    output_tokens: int = 0
    cached_input_tokens: int = 0
    cache_write_tokens: int = 0
    # The part of ``output_tokens`` the provider says was reasoning. Already
    # billed inside output, so it never enters the cost; it is reported only.
    reasoning_tokens: int = 0
    latency_ms: float = 0.0


class ModelClient(ABC):
    """A model that can answer a turn, optionally by invoking tools.

    ``tool_choice`` is one of ``"auto"``, ``"none"`` or ``"required"`` -- neutral
    across wire formats -- and each client passes it through natively.
    """

    @property
    def model_id(self) -> str:
        """The resolved provider model id, for context-window lookups."""
        return self.spec.id

    @abstractmethod
    def call(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None,
        *,
        tool_choice: str = "auto",
    ) -> ModelReply: ...


def _safe_args(raw: Any) -> dict[str, Any]:
    """Arguments arrive as a JSON string; some servers return them pre-parsed."""
    if isinstance(raw, dict):
        return raw
    if isinstance(raw, str):
        try:
            return json.loads(raw) if raw.strip() else {}
        except json.JSONDecodeError:
            return {}
    return {}


# Anthropic allows at most four cache breakpoints per request; the published
# runs used two, moved forward each turn to the newest tool results.
MAX_CACHE_BREAKPOINTS = 2


def _with_cache_markers(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Return a copy of ``messages`` with ephemeral cache markers on the newest tool results.

    Anthropic caches a prompt prefix only when asked to, unlike OpenAI and
    Gemini which cache on their own. In the search loop every turn re-sends the
    whole conversation, so marking the newest tool results lets the next turn
    read everything before them from the cache. Older markers are dropped so the
    request stays under the provider's breakpoint cap. The caller's list and
    message dicts are left untouched.
    """
    marked = [{k: v for k, v in m.items() if k != "cache_control"} for m in messages]
    tool_indices = [i for i, m in enumerate(marked) if m.get("role") == "tool"]
    for index in tool_indices[-MAX_CACHE_BREAKPOINTS:]:
        marked[index]["cache_control"] = {"type": "ephemeral"}
    return marked


class ChatCompletionsClient(ModelClient):
    """OpenAI-compatible chat completions: Anthropic, Fireworks, Gemini.

    Anthropic is spoken to in this shape too: litellm emits its Messages API
    underneath and maps the parameters on the way. So three providers ride one
    wire shape, and a new provider that speaks it joins this class.
    """

    def __init__(
        self,
        spec: LLMSpec,
        api_key: str,
        *,
        default_timeout_s: float,
        max_retries: int = 2,
    ) -> None:
        self.spec = spec
        self.api_key = api_key
        self.default_timeout_s = default_timeout_s
        self.max_retries = max_retries

    def call(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None,
        *,
        tool_choice: str = "auto",
    ) -> ModelReply:
        params: dict[str, Any] = {
            "model": self.spec.id,
            "messages": messages,
            "api_key": self.api_key,
            "timeout": self.spec.model_call_timeout_s or self.default_timeout_s,
        }
        if tools and self.spec.provider == "anthropic":
            params["messages"] = _with_cache_markers(messages)
        if tools:
            params["tools"] = tools
            params["tool_choice"] = tool_choice
            # The open-weight providers accept parallel tool calls but litellm's
            # config for them omits the parameter, so it needs an explicit
            # passthrough allowlist or litellm drops it. Issuing searches in
            # parallel is score-determining, so it has to reach the provider.
            #
            # The allowlist is deliberately limited to this one parameter, and
            # to this one provider. It means "send this through untranslated",
            # which is right for a parameter the provider understands and wrong
            # for anything litellm needs to map -- `reasoning_effort` on
            # Anthropic becomes `thinking`, and forcing it through raw gets the
            # request rejected outright.
            if self.spec.provider == "fireworks":
                params["parallel_tool_calls"] = True
                params["allowed_openai_params"] = ["parallel_tool_calls"]
        if self.spec.reasoning_effort is not None:
            params["reasoning_effort"] = self.spec.reasoning_effort
        if self.spec.max_tokens is not None:
            params["max_tokens"] = self.spec.max_tokens

        started = time.monotonic()
        response = call_with_retry(
            lambda: litellm.completion(**params), self.spec.name, self.max_retries
        )
        elapsed_ms = (time.monotonic() - started) * 1000

        message = response.choices[0].message
        tool_calls = tuple(
            ToolCall(
                id=getattr(tc, "id", None) or f"call_{index}",
                name=tc.function.name,
                arguments=_safe_args(tc.function.arguments),
            )
            for index, tc in enumerate(getattr(message, "tool_calls", None) or [])
        )
        usage = response.usage or {}
        input_tokens, output_tokens, cached_input, cache_write = _usage_fields(usage)

        return ModelReply(
            content=message.content or "",
            tool_calls=tool_calls,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            cached_input_tokens=cached_input,
            cache_write_tokens=cache_write,
            reasoning_tokens=_reasoning_tokens(usage),
            latency_ms=elapsed_ms,
        )


def _responses_instructions_and_input(
    messages: list[dict[str, Any]],
) -> tuple[str | None, list[dict[str, Any]]]:
    """Translate the neutral messages into Responses ``instructions`` + ``input``.

    System turns combine into ``instructions``; user, tool and assistant tool
    turns become Responses input items in conversation order.
    """
    instructions: str | None = None
    input_items: list[dict[str, Any]] = []
    for message in messages:
        role = message.get("role")
        content = message.get("content")
        if role == "system":
            if content:
                instructions = f"{instructions}\n{content}" if instructions else content
        elif role == "user":
            input_items.append({"role": "user", "content": content or ""})
        elif role == "assistant":
            tool_calls = message.get("tool_calls") or []
            if tool_calls:
                for tc in tool_calls:
                    input_items.append(
                        {
                            "type": "function_call",
                            "call_id": tc.get("id"),
                            "name": tc["function"]["name"],
                            "arguments": tc["function"].get("arguments", "{}"),
                        }
                    )
            elif content:
                input_items.append({"role": "assistant", "content": content})
        elif role == "tool":
            input_items.append(
                {
                    "type": "function_call_output",
                    "call_id": message.get("tool_call_id"),
                    "output": message.get("content", ""),
                }
            )
    return instructions, input_items


def _responses_text(response: Any) -> str:
    """Join the text from a Responses output, ignoring reasoning and tool items."""
    parts: list[str] = []
    for item in getattr(response, "output", None) or []:
        if getattr(item, "type", None) not in ("message", "output_message"):
            continue
        content = getattr(item, "content", None)
        if isinstance(content, str):
            parts.append(content)
        elif content:
            for block in content:
                if isinstance(block, str):
                    parts.append(block)
                else:
                    text = getattr(block, "text", None)
                    if text is None and isinstance(block, dict):
                        text = block.get("text")
                    if text:
                        parts.append(text)
    return "\n".join(parts)


def _value(usage: Any, *names: str) -> int:
    """First non-null attribute/key among ``names`` on a dict or litellm object."""
    for name in names:
        if isinstance(usage, dict):
            if name in usage and usage[name] is not None:
                return int(usage[name] or 0)
        else:
            value = getattr(usage, name, None)
            if value is not None:
                return int(value or 0)
    return 0


def _details(usage: Any, parent: str, child: str) -> int:
    if isinstance(usage, dict):
        details = usage.get(parent) or {}
        return int(details.get(child) or 0) if isinstance(details, dict) else 0
    details = getattr(usage, parent, None)
    if details is None:
        return 0
    return int(getattr(details, child, 0) or 0)


def _first_detail(usage: Any, pairs: tuple[tuple[str, str], ...]) -> int:
    for parent, child in pairs:
        value = _details(usage, parent, child)
        if value:
            return value
    return 0


def _usage_fields(usage: Any) -> tuple[int, int, int, int]:
    """Return (input, output, cached_input, cache_write) from a litellm usage.

    Providers disagree about where the cache breakdown lives and what to call
    it. Chat completions nest it under ``prompt_tokens_details``, the Responses
    API under ``input_tokens_details``, and a cache write is ``cache_write_tokens``
    in one place and ``cache_creation_tokens`` in another -- Anthropic also
    repeats both totals at the top level of the usage object.

    Every spelling is probed because the consequence of missing one is silent:
    tokens that were billed at the cache-write rate get costed at the uncached
    input rate instead, and nothing about the output looks wrong.

    ``prompt_tokens`` includes the cached and cache-write counts, so the caller
    subtracts them to get the uncached remainder.
    """
    input_tokens = _value(usage, "prompt_tokens", "input_tokens")
    output_tokens = _value(usage, "completion_tokens", "output_tokens")
    cached_input = _first_detail(
        usage,
        (("prompt_tokens_details", "cached_tokens"), ("input_tokens_details", "cached_tokens")),
    ) or _value(usage, "cache_read_input_tokens")
    cache_write = _first_detail(
        usage,
        (
            ("prompt_tokens_details", "cache_write_tokens"),
            ("prompt_tokens_details", "cache_creation_tokens"),
            ("input_tokens_details", "cache_write_tokens"),
        ),
    ) or _value(usage, "cache_creation_input_tokens")
    return input_tokens, output_tokens, cached_input, cache_write


def _reasoning_tokens(usage: Any) -> int:
    """The reasoning share of the output tokens, or 0 when the provider does not say.

    Chat completions nest it under ``completion_tokens_details``, the Responses
    API under ``output_tokens_details``. Zero means "not reported" as much as
    "none", so it is a floor on how much the model reasoned, not a proof.
    """
    return _first_detail(
        usage,
        (
            ("completion_tokens_details", "reasoning_tokens"),
            ("output_tokens_details", "reasoning_tokens"),
        ),
    )


def _responses_tools(tools: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Flatten chat-completions tool schemas to the Responses shape.

    Chat tools nest the function under ``function``; Responses wants ``name``,
    ``description`` and ``parameters`` at the top level of each item.
    """
    translated: list[dict[str, Any]] = []
    for tool in tools:
        fn = tool.get("function") or tool
        translated.append(
            {
                "type": "function",
                "name": fn.get("name"),
                "description": fn.get("description"),
                "parameters": fn.get("parameters"),
            }
        )
    return translated


class ResponsesClient(ModelClient):
    """OpenAI's Responses API, used for the OpenAI reasoning models."""

    def __init__(
        self,
        spec: LLMSpec,
        api_key: str,
        *,
        default_timeout_s: float,
        max_retries: int = 2,
    ) -> None:
        self.spec = spec
        self.api_key = api_key
        self.default_timeout_s = default_timeout_s
        self.max_retries = max_retries

    def call(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None,
        *,
        tool_choice: str = "auto",
    ) -> ModelReply:
        instructions, input_items = _responses_instructions_and_input(messages)
        params: dict[str, Any] = {
            "model": self.spec.id,
            "input": input_items,
            "api_key": self.api_key,
            "timeout": self.spec.model_call_timeout_s or self.default_timeout_s,
        }
        if instructions:
            params["instructions"] = instructions
        if tools:
            params["tools"] = _responses_tools(tools)
            params["tool_choice"] = tool_choice
        if self.spec.reasoning_effort is not None:
            params["reasoning"] = {"effort": self.spec.reasoning_effort}
        if self.spec.max_tokens is not None:
            params["max_output_tokens"] = self.spec.max_tokens

        started = time.monotonic()
        response = call_with_retry(
            lambda: litellm.responses(**params), self.spec.name, self.max_retries
        )
        elapsed_ms = (time.monotonic() - started) * 1000

        tool_calls = tuple(
            ToolCall(
                id=getattr(item, "call_id", None) or getattr(item, "id", None) or f"call_{index}",
                name=item.name,
                arguments=_safe_args(getattr(item, "arguments", None)),
            )
            for index, item in enumerate(getattr(response, "output", None) or [])
            if getattr(item, "type", None) == "function_call"
        )
        usage = getattr(response, "usage", None) or {}
        input_tokens, output_tokens, cached_input, cache_write = _usage_fields(usage)

        return ModelReply(
            content=_responses_text(response),
            tool_calls=tool_calls,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            cached_input_tokens=cached_input,
            cache_write_tokens=cache_write,
            reasoning_tokens=_reasoning_tokens(usage),
            latency_ms=elapsed_ms,
        )


def from_spec(
    spec: LLMSpec, api_key: str, *, default_timeout_s: float, max_retries: int = 2
) -> ModelClient:
    """Build the client for a benchmark subject, by its provider's wire format.

    OpenAI reasoning models use the Responses API; Anthropic, Fireworks and
    Gemini use chat completions (litellm emits Messages for Anthropic
    underneath).
    """
    if spec.provider == "openai":
        return ResponsesClient(
            spec, api_key, default_timeout_s=default_timeout_s, max_retries=max_retries
        )
    return ChatCompletionsClient(
        spec, api_key, default_timeout_s=default_timeout_s, max_retries=max_retries
    )


def chat_client(
    spec: LLMSpec, api_key: str, *, default_timeout_s: float, max_retries: int = 2
) -> ChatCompletionsClient:
    """A chat-completions client, for callers that always want that format.

    The grader uses this: it is a single tool-free turn, and the pinned grader
    model is verified over chat completions.
    """
    return ChatCompletionsClient(
        spec, api_key, default_timeout_s=default_timeout_s, max_retries=max_retries
    )


def completion_fn(client: ModelClient) -> Callable[[str, str], str]:
    """Adapt a client to the plain ``(system, user) -> text`` the grader wants."""

    def complete(system: str, user: str) -> str:
        messages = [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ]
        return client.call(messages, tools=None).content

    return complete
