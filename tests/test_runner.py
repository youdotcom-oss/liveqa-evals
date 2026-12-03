"""Runner fan-out tests - keyless, against a faked row function."""

from __future__ import annotations

from liveqa_evals import results, runner
from liveqa_evals.config import LLMSpec
from liveqa_evals.dataset import Row


def make_row(model_id="m/id", row_id="r1", arm="search", verdict="correct") -> results.RowResult:
    return results.RowResult(
        row_id=row_id,
        model_id=model_id,
        model_name="m",
        arm=arm,
        question="q",
        target="a",
        category=None,
        predicted_answer="x",
        letter="A",
        verdict=verdict,
        model_calls=1,
        search_calls=0,
        input_tokens=0,
        output_tokens=0,
        latency_ms=0.0,
        search_cost_usd=0.0,
        cost_usd=None,
    )


def test_errored_row_records_the_failure():
    model = LLMSpec(name="m", id="m/id", provider="p")
    row = Row(id="r1", question="q", answer="a")
    errored = runner.errored_row(model, "search", row, "provider down")
    assert errored.verdict == "error"
    assert errored.error == "provider down"
    assert not errored.is_correct


def test_run_rows_collects_errors_and_preserves_order(monkeypatch):
    model = LLMSpec(name="m", id="m/id", provider="p")
    rows = [Row(id="r1", question="q1", answer="a1"), Row(id="r2", question="q2", answer="a2")]
    arms = ["search", "no_search"]

    def fake_run_row(cfg, m, row, arm):
        if arm == "no_search" and row.id == "r2":
            raise RuntimeError("boom")
        return make_row(row_id=row.id, arm=arm)

    monkeypatch.setattr(runner, "run_row", fake_run_row)
    out, errors = runner.run_rows(None, [model], arms, rows, concurrency=4)

    # Order is model -> arm -> row, so arm outer and row inner.
    assert [(r.row_id, r.arm, r.verdict) for r in out] == [
        ("r1", "search", "correct"),
        ("r2", "search", "correct"),
        ("r1", "no_search", "correct"),
        ("r2", "no_search", "error"),
    ]
    assert len(errors) == 1
    assert "boom" in errors[0]
    assert out[3].error == "boom"


def test_run_rows_stamps_repeats_in_order(monkeypatch):
    model = LLMSpec(name="m", id="m/id", provider="p")
    rows = [Row(id="r1", question="q1", answer="a1")]
    arms = ["search"]

    def fake_run_row(cfg, m, row, arm):
        return make_row(row_id=row.id, arm=arm)

    monkeypatch.setattr(runner, "run_row", fake_run_row)
    out, errors = runner.run_rows(None, [model], arms, rows, concurrency=2, repeats=3)

    assert errors == []
    assert len(out) == 3
    assert [r.repeat for r in out] == [0, 1, 2]
    assert {r.row_id for r in out} == {"r1"}
