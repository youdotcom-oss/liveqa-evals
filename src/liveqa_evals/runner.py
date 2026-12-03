"""Run one row end to end: load, search-loop, grade, record.

This is the atomic unit of the benchmark. Fan-out over models x arms x lanes x
rows lands here in a later phase; keeping the single-row path separate leaves
that addition mechanical rather than a rewrite of the loop.
"""

from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import replace
from datetime import UTC, datetime

from liveqa_evals import __version__, agent, grader, results
from liveqa_evals import search as search_mod
from liveqa_evals.clients import chat_client, completion_fn, from_spec
from liveqa_evals.config import Config, LLMSpec
from liveqa_evals.dataset import Row


class RunError(Exception):
    """Raised when a row cannot be run: a missing key, a bad lane, and so on."""


def _key(cfg: Config, provider: str) -> str:
    var = cfg.env_var_for(provider)
    value = os.environ.get(var)
    if not value:
        raise RunError(f"{var} is not set (provider {provider}); set it in .env")
    return value


def run_row(
    cfg: Config,
    model: LLMSpec,
    row: Row,
    arm: str,
) -> results.RowResult:
    """Run one (model, arm, row) and grade it.

    The live wiring lives here; unit tests exercise the agent loop and the
    grader directly against fakes, not this function.
    """
    default_timeout = float(cfg.agent.get("model_call_timeout_s", 180))
    max_retries = int(cfg.agent.get("model_call_max_retries", 2))

    subject = from_spec(
        model,
        _key(cfg, model.provider),
        default_timeout_s=default_timeout,
        max_retries=max_retries,
    )

    backend = None
    if arm == "search":
        backend = search_mod.from_config(cfg, _key(cfg, cfg.search["provider"]))

    outcome = agent.run_agent(subject, backend, cfg, row.question, arm)

    grader_spec = cfg.grader()
    judge = chat_client(
        grader_spec,
        _key(cfg, grader_spec.provider),
        default_timeout_s=default_timeout,
        max_retries=max_retries,
    )
    rubric = cfg.prompt(cfg.data["grader"]["prompt"])
    grade = grader.grade(completion_fn(judge), rubric, row.question, row.answer, outcome.answer)

    rate = cfg.prices.for_model(model.name)
    model_cost = results.token_cost(
        rate,
        outcome.input_tokens,
        outcome.cached_input_tokens,
        outcome.cache_write_tokens,
        outcome.output_tokens,
    )
    # Cost is model tokens plus search; the search component is also stored on its own.
    cost_usd = (model_cost + outcome.search_cost_usd) if model_cost is not None else None

    return results.RowResult(
        row_id=row.id,
        model_id=model.id,
        model_name=model.name,
        arm=arm,
        question=row.question,
        target=row.answer,
        category=row.category,
        predicted_answer=outcome.answer,
        letter=grade.letter,
        verdict=grade.verdict,
        model_calls=outcome.model_calls,
        search_calls=outcome.search_calls,
        input_tokens=outcome.input_tokens,
        output_tokens=outcome.output_tokens,
        latency_ms=outcome.latency_ms,
        search_cost_usd=outcome.search_cost_usd,
        cached_input_tokens=outcome.cached_input_tokens,
        cache_write_tokens=outcome.cache_write_tokens,
        reasoning_tokens=outcome.reasoning_tokens,
        cost_usd=cost_usd,
    )


def provenance(
    cfg: Config,
    lane: str,
    snapshot_date: str,
    snapshot_config: str,
    skipped_models: dict[str, str] | None = None,
) -> results.RunProvenance:
    """Assemble the arm-independent facts a reader needs to compare runs."""
    agent_cfg = cfg.agent
    return results.RunProvenance(
        harness_version=__version__,
        grader_id=cfg.grader().id,
        prompts={
            "grader": cfg.data["grader"]["prompt"],
            "system_search": agent_cfg["prompts"]["system_search"],
            "system_no_search": agent_cfg["prompts"]["system_no_search"],
            "final_answer_nudge": agent_cfg["prompts"]["final_answer_nudge"],
        },
        lane=lane,
        snapshot_date=snapshot_date,
        snapshot_config=snapshot_config,
        search_backend=cfg.search.get("backend", ""),
        expose_search_params=bool(cfg.search.get("expose_search_params", False)),
        prices_as_of=cfg.prices.as_of,
        timestamp=datetime.now(UTC).isoformat(),
        skipped_models=dict(skipped_models or {}),
    )


def errored_row(model: LLMSpec, arm: str, row: Row, message: str) -> results.RowResult:
    """A placeholder row for a task that raised before it could be graded."""
    return results.RowResult(
        row_id=row.id,
        model_id=model.id,
        model_name=model.name,
        arm=arm,
        question=row.question,
        target=row.answer,
        category=row.category,
        predicted_answer="",
        letter="",
        verdict="error",
        model_calls=0,
        search_calls=0,
        input_tokens=0,
        output_tokens=0,
        latency_ms=0.0,
        search_cost_usd=0.0,
        cost_usd=None,
        error=message,
    )


def run_rows(
    cfg: Config,
    models: list[LLMSpec],
    arms: list[str],
    rows: list[Row],
    *,
    concurrency: int,
    repeats: int = 1,
) -> tuple[list[results.RowResult], list[str]]:
    """Run every (model, arm, row), fanned out over ``concurrency`` workers.

    Each row runs ``repeats`` times; the repeat index is stamped onto the result
    so the caller can aggregate a mean and standard error. One row failing does
    not abort the run -- it becomes an ``error`` verdict and the message is
    returned so the caller can report it. Results are returned in the same
    (repeat, model, arm, row) order they were submitted.
    """
    jobs = [
        (model, arm, row, repeat)
        for repeat in range(repeats)
        for model in models
        for arm in arms
        for row in rows
    ]
    collected: list[results.RowResult | None] = [None] * len(jobs)
    errors: list[str] = []

    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        future_to_index = {
            pool.submit(run_row, cfg, model, row, arm): index
            for index, (model, arm, row, _repeat) in enumerate(jobs)
        }
        for future in as_completed(future_to_index):
            index = future_to_index[future]
            model, arm, row, repeat = jobs[index]
            try:
                collected[index] = replace(future.result(), repeat=repeat)
            except Exception as exc:  # noqa: BLE001 - per-row guard, reported by caller
                message = f"{model.name} [{arm}] {row.id} (repeat {repeat}): {exc}"
                errors.append(message)
                collected[index] = replace(errored_row(model, arm, row, str(exc)), repeat=repeat)

    return [result for result in collected if result is not None], errors
