"""The tool-calling loop that turns a question into a final answer.

Nothing in this module decides what the model is allowed to do -- the caps and
prompts come from config. It only executes the loop: call the model, run the
tools it asks for, repeat until it answers or the budget is spent.

The caps are soft. Hitting either budget -- the iteration budget or the
search-query budget -- forces one final tool-free call with a nudge; neither
raises.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

from liveqa_evals import context
from liveqa_evals.clients import ModelClient, ModelReply
from liveqa_evals.config import Config
from liveqa_evals.search import NO_RESULTS, WEB_SEARCH_TOOL_NAME, SearchBackend, SearchResult


@dataclass(frozen=True)
class AgentOutcome:
    """What one row's loop produced, for reporting and grading."""

    answer: str
    model_calls: int
    search_calls: int
    input_tokens: int
    output_tokens: int
    cached_input_tokens: int
    cache_write_tokens: int
    latency_ms: float
    search_cost_usd: float
    reasoning_tokens: int = 0


def _execute_search(backend: SearchBackend, arguments: dict[str, Any]) -> SearchResult:
    query = str(arguments.get("query", "")).strip()
    if not query:
        return SearchResult(text=NO_RESULTS)
    overrides = {key: value for key, value in arguments.items() if key != "query"}
    return backend.search(query, **overrides)


def run_agent(
    client: ModelClient,
    backend: SearchBackend | None,
    cfg: Config,
    question: str,
    arm: str,
) -> AgentOutcome:
    """Run one question through the loop for one arm.

    ``arm`` is ``"search"`` or ``"no_search"``. With ``"no_search"`` no tools
    are offered and the model answers from training alone; the loop still runs,
    it just has nothing to call.
    """
    agent_cfg = cfg.agent
    search_arm = arm == "search" and backend is not None

    prompt_name = agent_cfg["prompts"]["system_search" if search_arm else "system_no_search"]
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": cfg.prompt(prompt_name)},
        {"role": "user", "content": question},
    ]

    tools = [backend.tool_spec()] if search_arm else None

    max_iters = int(agent_cfg.get("max_tool_iterations", 30))
    max_queries = int(agent_cfg.get("max_search_queries", 30))
    force_first = bool(agent_cfg.get("force_first_search", False))
    reserve = int(agent_cfg.get("context_reserve_tokens", 8192))
    nudge = cfg.prompt(agent_cfg["prompts"]["final_answer_nudge"])

    model_calls = 0
    search_calls = 0
    input_tokens = 0
    output_tokens = 0
    cached_input_tokens = 0
    cache_write_tokens = 0
    reasoning_tokens = 0
    latency_ms = 0.0
    search_cost_usd = 0.0

    # Tool-allowed turns. The model either calls tools or answers.
    nudge_appended = False
    for iteration in range(max_iters):
        tool_choice = "auto"
        if iteration == 0 and force_first and tools:
            tool_choice = "required"
        if tools and search_calls >= max_queries:
            # Search-query budget spent: force a final answer with the same nudge
            # the reference applies on either budget (queries or turns).
            tool_choice = "none"
            if not nudge_appended:
                messages.append({"role": "user", "content": nudge})
                nudge_appended = True

        messages = context.truncate_messages(messages, client.model_id, reserve)[0]
        reply = client.call(messages, tools, tool_choice=tool_choice)
        model_calls += 1
        input_tokens += reply.input_tokens
        output_tokens += reply.output_tokens
        cached_input_tokens += reply.cached_input_tokens
        cache_write_tokens += reply.cache_write_tokens
        reasoning_tokens += reply.reasoning_tokens
        latency_ms += reply.latency_ms

        if not reply.tool_calls or not tools:
            return AgentOutcome(
                answer=reply.content,
                model_calls=model_calls,
                search_calls=search_calls,
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                cached_input_tokens=cached_input_tokens,
                cache_write_tokens=cache_write_tokens,
                reasoning_tokens=reasoning_tokens,
                latency_ms=latency_ms,
                search_cost_usd=search_cost_usd,
            )

        # The model asked for tools. Run them and hand the results back.
        messages.append(_assistant_tool_message(reply))
        for tool_call in reply.tool_calls:
            if tool_call.name == WEB_SEARCH_TOOL_NAME:
                assert backend is not None  # search_arm guarantees it
                result = _execute_search(backend, tool_call.arguments)
                content = result.text
                search_calls += 1
                search_cost_usd += result.cost_usd
            else:
                content = f"Unknown tool {tool_call.name!r}."
            messages.append({"role": "tool", "tool_call_id": tool_call.id, "content": content})

    # Budget spent without an answer: force one tool-free turn.
    if not nudge_appended:
        messages.append({"role": "user", "content": nudge})
    messages = context.truncate_messages(messages, client.model_id, reserve)[0]
    reply = client.call(messages, tools, tool_choice="none")
    model_calls += 1
    input_tokens += reply.input_tokens
    output_tokens += reply.output_tokens
    cached_input_tokens += reply.cached_input_tokens
    cache_write_tokens += reply.cache_write_tokens
    reasoning_tokens += reply.reasoning_tokens
    latency_ms += reply.latency_ms

    return AgentOutcome(
        answer=reply.content,
        model_calls=model_calls,
        search_calls=search_calls,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        cached_input_tokens=cached_input_tokens,
        cache_write_tokens=cache_write_tokens,
        reasoning_tokens=reasoning_tokens,
        latency_ms=latency_ms,
        search_cost_usd=search_cost_usd,
    )


def _assistant_tool_message(reply: ModelReply) -> dict[str, Any]:
    return {
        "role": "assistant",
        "content": reply.content or None,
        "tool_calls": [
            {
                "id": tc.id,
                "type": "function",
                "function": {"name": tc.name, "arguments": json.dumps(tc.arguments)},
            }
            for tc in reply.tool_calls
        ],
    }
