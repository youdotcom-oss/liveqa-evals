"""Agent-loop tests with fake clients and backends - no keys, no network."""

from __future__ import annotations

from typing import Any

from liveqa_evals import agent
from liveqa_evals import search as search_mod
from liveqa_evals.clients import ModelReply, ToolCall


class FakeConfig:
    """Just enough of Config for the loop; prompts come back as their names."""

    def __init__(self, **overrides: Any) -> None:
        self.agent = {
            "max_tool_iterations": 3,
            "max_search_queries": 3,
            "force_first_search": False,
            "context_reserve_tokens": 8192,
            "prompts": {
                "system_search": "sys_search",
                "system_no_search": "sys_nosearch",
                "final_answer_nudge": "nudge",
            },
            **overrides,
        }

    def prompt(self, name: str) -> str:
        return f"[{name}]"


class FakeClient:
    """Replays scripted replies and records every call."""

    model_id = "test-model"  # the loop reads this for context-window lookups

    def __init__(self, replies: list[ModelReply]) -> None:
        self._replies = list(replies)
        self.calls: list[dict[str, Any]] = []

    def call(self, messages, tools=None, *, tool_choice: Any = "auto") -> ModelReply:
        self.calls.append({"messages": messages, "tools": tools, "tool_choice": tool_choice})
        return self._replies.pop(0) if self._replies else ModelReply(content="")


class FakeBackend:
    def tool_spec(self) -> dict[str, Any]:
        return {"type": "function", "function": {"name": "web_search", "parameters": {}}}

    def search(self, query: str, **overrides: Any) -> search_mod.SearchResult:
        return search_mod.SearchResult(text=f"results for {query}", cost_usd=0.005)


def search_call(query: str = "q") -> ModelReply:
    return ModelReply(
        content="", tool_calls=(ToolCall(id="c1", name="web_search", arguments={"query": query}),)
    )


def test_answers_immediately():
    client = FakeClient([ModelReply(content="the answer")])
    outcome = agent.run_agent(client, FakeBackend(), FakeConfig(), "q?", "search")
    assert outcome.answer == "the answer"
    assert outcome.model_calls == 1
    assert outcome.search_calls == 0
    assert client.calls[0]["tools"] is not None


def test_calls_search_then_answers():
    client = FakeClient([search_call(), ModelReply(content="the answer")])
    outcome = agent.run_agent(client, FakeBackend(), FakeConfig(), "q?", "search")
    assert outcome.answer == "the answer"
    assert outcome.search_calls == 1
    assert outcome.search_cost_usd == 0.005
    assert outcome.model_calls == 2


def test_no_search_arm_offers_no_tools():
    client = FakeClient([ModelReply(content="from memory")])
    outcome = agent.run_agent(client, None, FakeConfig(), "q?", "no_search")
    assert outcome.answer == "from memory"
    assert client.calls[0]["tools"] is None


def test_budget_exhaustion_forces_tool_free_final_call():
    # Three tool-allowed turns never answer, then the forced final call does.
    replies = [search_call()] * 3 + [ModelReply(content="forced answer")]
    client = FakeClient(replies)
    outcome = agent.run_agent(client, FakeBackend(), FakeConfig(), "q?", "search")

    assert outcome.answer == "forced answer"
    assert outcome.model_calls == 4  # max_iters + 1
    assert client.calls[-1]["tool_choice"] == "none"
    # The nudge is the last user message before the final call.
    assert client.calls[-1]["messages"][-1] == {"role": "user", "content": "[nudge]"}


def test_empty_final_turn_is_an_empty_answer_not_an_error():
    replies = [search_call()] * 3 + [ModelReply(content="")]
    client = FakeClient(replies)
    outcome = agent.run_agent(client, FakeBackend(), FakeConfig(), "q?", "search")
    assert outcome.answer == ""
    assert outcome.model_calls == 4


def test_search_query_budget_forces_final_answer():
    # max_search_queries=1: after one search the query budget is spent, so the
    # next turn is forced tool-free with the shared nudge (matches the reference).
    client = FakeClient([search_call(), ModelReply(content="done")])
    outcome = agent.run_agent(
        client, FakeBackend(), FakeConfig(max_search_queries=1), "q?", "search"
    )
    assert outcome.search_calls == 1
    assert outcome.answer == "done"
    assert client.calls[1]["tool_choice"] == "none"
    assert client.calls[1]["messages"][-1] == {"role": "user", "content": "[nudge]"}


def test_force_first_search_forces_the_tool_on_turn_one():
    client = FakeClient([search_call(), ModelReply(content="done")])
    agent.run_agent(client, FakeBackend(), FakeConfig(force_first_search=True), "q?", "search")
    assert client.calls[0]["tool_choice"] == "required"


def test_reasoning_tokens_are_summed_across_turns():
    first = ModelReply(
        content="",
        tool_calls=(ToolCall(id="c1", name="web_search", arguments={"query": "q"}),),
        output_tokens=300,
        reasoning_tokens=200,
    )
    last = ModelReply(content="the answer", output_tokens=400, reasoning_tokens=250)
    outcome = agent.run_agent(
        FakeClient([first, last]), FakeBackend(), FakeConfig(), "q?", "search"
    )
    assert outcome.output_tokens == 700
    assert outcome.reasoning_tokens == 450
