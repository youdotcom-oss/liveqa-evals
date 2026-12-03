"""The records a run produces, and the provenance that travels with them.

Provenance is a first-class part of the result, not a convenience field added
on export. Two runs look comparable only under the same grader, snapshot and
harness; recording them alongside the scores makes a mistaken comparison
structurally awkward rather than merely discouraged.
"""

from __future__ import annotations

import json
import math
import statistics
from collections import Counter
from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass(frozen=True)
class RunProvenance:
    """Everything a reader needs to know what a set of numbers actually means."""

    harness_version: str
    grader_id: str
    prompts: dict[str, str]  # role -> prompt file name, so prompt versions travel too
    lane: str
    snapshot_date: str
    snapshot_config: str
    search_backend: str
    expose_search_params: bool
    prices_as_of: str | None
    timestamp: str
    # Models that were selected but had no API key, as name -> the env var that
    # would have supplied it. Recorded so a reader of this file can tell a model
    # that was never run from one that scored badly.
    skipped_models: dict[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class RowResult:
    """One graded row: the question, what the model wrote, and how it was judged."""

    row_id: str
    model_id: str
    model_name: str
    arm: str
    question: str
    target: str
    category: str | None
    predicted_answer: str
    letter: str
    verdict: str
    model_calls: int
    search_calls: int
    input_tokens: int
    output_tokens: int
    latency_ms: float
    search_cost_usd: float
    cost_usd: float | None  # None means unpriced, which reports blank -- never zero
    cached_input_tokens: int = 0
    cache_write_tokens: int = 0
    reasoning_tokens: int = 0  # reported share of output_tokens; 0 also means not reported
    error: str | None = None  # set when the row could not be run; verdict is then "error"
    repeat: int = 0  # 0-based repeat index when a run repeats rows for a mean + SE

    @property
    def is_correct(self) -> bool:
        return self.verdict == "correct"


@dataclass(frozen=True)
class RunOutput:
    """A whole run: the provenance plus every row, ready to write out."""

    provenance: RunProvenance
    rows: list[RowResult]


def run_output_as_dict(output: RunOutput) -> dict[str, Any]:
    """Serialize a run in a stable, readable shape."""
    return {
        "provenance": asdict(output.provenance),
        "rows": [asdict(row) for row in output.rows],
    }


def write_json(output: RunOutput, path: str) -> None:
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(run_output_as_dict(output), handle, indent=2)
        handle.write("\n")


def _money(value: float | None) -> str:
    """Render a dollar figure the way the README promises: blank, never $0.00."""
    if value is None:
        return "—"
    return f"${value:.4f}"


def token_cost(
    rate: dict[str, float] | None,
    input_tokens: int,
    cached_input_tokens: int,
    cache_write_tokens: int,
    output_tokens: int,
) -> float | None:
    """Model-token cost in dollars from a rates entry; None when unpriced.

    A model with no rate entry reports blank, never $0.00. A priced model splits
    input into uncached / cached-read / cache-write and bills each at its own rate.
    """
    if not rate:
        return None
    uncached = max(0, input_tokens - cached_input_tokens - cache_write_tokens)
    cached_rate = rate.get("cached_input", rate.get("input", 0.0))
    cache_write_rate = rate.get("cache_write", 0.0)
    cost = (
        uncached * rate.get("input", 0.0)
        + cached_input_tokens * cached_rate
        + cache_write_tokens * cache_write_rate
        + output_tokens * rate.get("output", 0.0)
    )
    return cost / 1_000_000


def render_table(output: RunOutput) -> str:
    """A compact human table for one run.

    Meant for a single model over a few rows; suite-scale aggregation and
    standard errors arrive with the runner, not here.
    """
    if not output.rows:
        return "(no rows)"

    header = (
        f"{'row':<24} {'arm':<10} {'verdict':<14} {'calls':>5} "
        f"{'tok_in':>7} {'tok_out':>8} {'cost':>8}"
    )
    body = [
        f"{row.row_id:<24} {row.arm:<10} {row.verdict:<14} {row.model_calls:>5} "
        f"{row.input_tokens:>7} {row.output_tokens:>8} {_money(row.cost_usd):>8}"
        for row in output.rows
    ]
    return "\n".join([header, "-" * len(header), *body])


@dataclass(frozen=True)
class Summary:
    """Per (model, arm) totals for one run."""

    model_name: str
    arm: str
    correct: int
    incorrect: int
    not_attempted: int
    error: int
    repeats: int
    mean_accuracy_pct: float | None
    standard_error_pct: float | None
    total_cost_usd: float | None

    @property
    def scored(self) -> int:
        """Every question put to the model, including ones that failed to run.

        A question the model declined, or that timed out or failed, counts as
        wrong rather than being dropped from the denominator. Excluding failures
        would quietly reward a model for falling over on the questions it found
        hardest, and would score a run against a smaller set than it was asked.
        """
        return self.correct + self.incorrect + self.not_attempted + self.error

    @property
    def accuracy(self) -> float | None:
        if self.scored == 0:
            return None
        return self.correct / self.scored


def summarize(rows: list[RowResult]) -> list[Summary]:
    """Group rows by (model, arm) into accuracy/cost totals, in first-seen order.

    With ``repeats > 1``, accuracy is the mean of the per-repeat percentages
    plus a standard error (stdev / sqrt(repeats)). Pooling every row into one
    total instead would give a slightly different number and no measure of how
    much it moves between runs.
    """
    grouped: dict[tuple[str, str], Counter] = {}
    per_repeat: dict[tuple[str, str], dict[int, dict[str, int]]] = {}
    priced_cost: dict[tuple[str, str], float] = {}
    # Groups holding a row that ran but could not be priced. Their total is
    # reported blank rather than as a sum of the rows that happened to have a
    # rate, which would be a real-looking figure that is quietly too low.
    # An errored row does not count: it failed before spending anything.
    partly_priced: set[tuple[str, str]] = set()
    order: list[tuple[str, str]] = []
    for row in rows:
        key = (row.model_name, row.arm)
        if key not in grouped:
            grouped[key] = Counter()
            per_repeat[key] = {}
            order.append(key)
        grouped[key][row.verdict] += 1
        repeat = per_repeat[key].setdefault(row.repeat, {"correct": 0, "scored": 0})
        if row.verdict == "correct":
            repeat["correct"] += 1
        repeat["scored"] += 1
        if row.cost_usd is not None:
            priced_cost[key] = priced_cost.get(key, 0.0) + row.cost_usd
        elif row.verdict != "error":
            partly_priced.add(key)

    summaries = []
    for name, arm in order:
        counts = grouped[(name, arm)]
        pcts = [
            r["correct"] / r["scored"] * 100
            for r in per_repeat[(name, arm)].values()
            if r["scored"] > 0
        ]
        mean = statistics.fmean(pcts) if pcts else None
        se = statistics.stdev(pcts) / math.sqrt(len(pcts)) if len(pcts) > 1 else None
        summaries.append(
            Summary(
                model_name=name,
                arm=arm,
                correct=counts.get("correct", 0),
                incorrect=counts.get("incorrect", 0),
                not_attempted=counts.get("not_attempted", 0),
                error=counts.get("error", 0),
                repeats=len(per_repeat[(name, arm)]),
                mean_accuracy_pct=mean,
                standard_error_pct=se,
                total_cost_usd=(
                    None if (name, arm) in partly_priced else priced_cost.get((name, arm))
                ),
            )
        )
    return summaries


def render_summary(rows: list[RowResult]) -> str:
    """A per-model, per-arm accuracy (mean ± SE) and cost table for the whole run."""
    summaries = summarize(rows)
    if not summaries:
        return "(no rows)"

    width = max(len(s.model_name) for s in summaries) + 2
    header = (
        f"{'model':<{width}} {'arm':<10} {'correct':>8} {'accuracy':>13} {'err':>4} {'cost':>9}"
    )
    body = []
    for s in summaries:
        acc = _accuracy_cell(s)
        body.append(
            f"{s.model_name:<{width}} {s.arm:<10} "
            f"{f'{s.correct}/{s.scored}':>8} {acc:>13} {s.error:>4} "
            f"{_money(s.total_cost_usd):>9}"
        )
    return "\n".join([header, "-" * len(header), *body])


def _accuracy_cell(s: Summary) -> str:
    if s.mean_accuracy_pct is None:
        return "—"
    if s.repeats > 1 and s.standard_error_pct is not None:
        return f"{s.mean_accuracy_pct:.2f}±{s.standard_error_pct:.2f}%"
    return f"{s.mean_accuracy_pct:.2f}%"
