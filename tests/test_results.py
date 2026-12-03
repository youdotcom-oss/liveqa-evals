"""Result-record tests - provenance travels, and cost renders blank, never zero."""

from __future__ import annotations

import json

import pytest

from liveqa_evals import results
from liveqa_evals.results import RowResult, RunOutput, RunProvenance


def make_row(**overrides: object) -> RowResult:
    base = dict(
        row_id="r0",
        model_id="m/id",
        model_name="m",
        arm="search",
        question="q",
        target="a",
        category=None,
        predicted_answer="a",
        letter="A",
        verdict="correct",
        model_calls=1,
        search_calls=0,
        input_tokens=100,
        output_tokens=10,
        latency_ms=50.0,
        search_cost_usd=0.0,
        cost_usd=None,
    )
    base.update(overrides)
    return RowResult(**base)


def make_provenance() -> RunProvenance:
    return RunProvenance(
        harness_version="1.0.0",
        grader_id="gpt-6-luna",
        prompts={"grader": "liveqa_grader_v1", "system_search": "web_search_v1"},
        lane="deep",
        snapshot_date="2026-11-23",
        snapshot_config="liveqa-deep-2026-11-23",
        search_backend="you_highlights",
        expose_search_params=True,
        prices_as_of="2026-12-01",
        timestamp="2026-12-02T00:00:00+00:00",
    )


def test_unpriced_cost_renders_blank_not_zero():
    assert results._money(None) == "—"


def test_priced_cost_renders_as_dollars():
    assert results._money(1.5) == "$1.5000"


def test_provenance_and_rows_serialize_together():
    output = RunOutput(provenance=make_provenance(), rows=[make_row()])
    data = json.loads(json.dumps(results.run_output_as_dict(output)))
    assert data["provenance"]["grader_id"] == "gpt-6-luna"
    assert data["provenance"]["snapshot_date"] == "2026-11-23"
    assert data["rows"][0]["verdict"] == "correct"
    assert data["rows"][0]["cost_usd"] is None


def test_table_renders_blank_cost_and_headers():
    output = RunOutput(
        provenance=make_provenance(),
        rows=[make_row(), make_row(row_id="r1", verdict="incorrect", letter="B")],
    )
    table = results.render_table(output)
    assert "verdict" in table
    assert "correct" in table
    assert "incorrect" in table
    assert "—" in table  # unpriced cost renders blank


def test_verdict_helpers():
    assert make_row(verdict="correct").is_correct
    assert not make_row(verdict="incorrect").is_correct


def test_a_failed_row_counts_as_wrong_not_as_a_row_that_never_happened():
    rows = [
        make_row(model_name="a", arm="search", verdict="correct", row_id="r1"),
        make_row(model_name="a", arm="search", verdict="incorrect", row_id="r2"),
        make_row(model_name="a", arm="search", verdict="not_attempted", row_id="r3"),
        make_row(model_name="a", arm="search", verdict="error", row_id="r4"),
    ]
    summaries = results.summarize(rows)
    assert len(summaries) == 1
    summary = summaries[0]
    assert summary.correct == 1
    assert summary.incorrect == 1
    assert summary.not_attempted == 1
    assert summary.error == 1
    # The published methodology: a question that was declined, timed out or
    # failed to run counts as wrong. Dropping failures would reward a model for
    # falling over on the questions it found hardest.
    assert summary.scored == 4
    assert summary.accuracy == 0.25
    assert summary.mean_accuracy_pct == pytest.approx(25.0)


def test_summary_renders_an_accuracy_table():
    rows = [
        make_row(model_name="a", arm="search", verdict="correct"),
        make_row(model_name="a", arm="search", verdict="incorrect"),
        make_row(model_name="b", arm="no_search", verdict="correct", row_id="r9"),
    ]
    table = results.render_summary(rows)
    assert "a" in table
    assert "b" in table
    assert "50.00%" in table  # model a is 1/2 graded


def test_token_cost_is_blank_when_unpriced():
    assert results.token_cost(None, 1000, 0, 0, 100) is None


def test_token_cost_splits_cache_tiers():
    rate = {"input": 4.0, "cached_input": 0.2, "cache_write": 5.0, "output": 20.0}
    # 1M uncached + 1M cached + 1M cache-write + 1M output
    cost = results.token_cost(rate, 3_000_000, 1_000_000, 1_000_000, 1_000_000)
    assert cost == pytest.approx(4.0 + 0.2 + 5.0 + 20.0)


def test_token_cost_without_cache_write_tier():
    rate = {"input": 0.30, "cached_input": 0.006, "output": 1.20}
    # 2M input, 1M of it cached, no cache-write tier; uncached = 1M
    cost = results.token_cost(rate, 2_000_000, 1_000_000, 0, 1_000_000)
    assert cost == pytest.approx(0.30 + 0.006 + 1.20)


def test_token_cost_clamps_uncached_at_zero():
    rate = {"input": 4.0, "cached_input": 0.2, "output": 20.0}
    # cached exceeds total (odd data); uncached is clamped, not negative
    cost = results.token_cost(rate, 1_000_000, 5_000_000, 0, 0)
    assert cost == pytest.approx(1.0)  # 5M cached * $0.20/M


def test_summary_renders_cost_column():
    rows = [
        make_row(model_name="a", arm="search", verdict="correct", cost_usd=0.125),
        make_row(model_name="a", arm="search", verdict="incorrect", cost_usd=0.075),
    ]
    table = results.render_summary(rows)
    assert "$0.2000" in table  # total cost for model a


def test_summary_reports_mean_and_se_over_repeats():
    rows = [
        make_row(model_name="m", arm="search", row_id="r1", verdict="correct", repeat=0),
        make_row(model_name="m", arm="search", row_id="r2", verdict="correct", repeat=0),
        make_row(model_name="m", arm="search", row_id="r1", verdict="correct", repeat=1),
        make_row(model_name="m", arm="search", row_id="r2", verdict="incorrect", repeat=1),
        make_row(model_name="m", arm="search", row_id="r1", verdict="correct", repeat=2),
        make_row(model_name="m", arm="search", row_id="r2", verdict="correct", repeat=2),
    ]
    summary = results.summarize(rows)[0]
    # per-repeat accuracies: 100%, 50%, 100%
    assert summary.repeats == 3
    assert summary.mean_accuracy_pct == pytest.approx(100 / 3 + 50 / 3 + 100 / 3)
    assert summary.standard_error_pct == pytest.approx(16.667, abs=0.05)
