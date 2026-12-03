#!/usr/bin/env python3
"""Rebuild the published accuracy tables from the committed reference runs.

Reads every graded answer under ``results/<date>/raw/`` and recomputes the
per-round accuracy, the mean across runs and its standard error, then checks
each figure against the published numbers recorded in ``summary.json``.

No API keys, no network, no spend: the grades are already in the files. This is
the check that our published tables follow from the data we published with them,
and it is meant to be run by someone who does not trust us.

    python scripts/reproduce_tables.py

Exits non-zero if any recomputed figure disagrees with the published one.
"""

from __future__ import annotations

import argparse
import json
import math
import pathlib
import statistics
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
SCORED = ("correct", "incorrect", "not_attempted", "error")
LANES = ("standard", "deep")
TOLERANCE_PCT = 0.02  # the published figures are rounded to 2 decimals


def load_rows(raw_dir: pathlib.Path) -> list[dict]:
    rows = []
    for path in sorted(raw_dir.rglob("*.jsonl")):
        with path.open(encoding="utf-8") as handle:
            rows.extend(json.loads(line) for line in handle if line.strip())
    return rows


def score(rows: list[dict]) -> dict:
    """Per-round accuracy, the mean of those rounds, and the standard error.

    A question that failed to run counts as wrong rather than being dropped:
    excluding failures would score a run against a smaller set than it was
    asked, and flatter whichever model fell over most.

    Accuracy is the mean of the per-round percentages rather than a pooled
    total, which is what the standard error here describes.
    """
    unknown = {r["verdict"] for r in rows} - set(SCORED)
    if unknown:
        # Dropping rows we do not recognise would quietly shrink the
        # denominator and make the tables agree for the wrong reason.
        raise ValueError(f"unrecognised verdict(s) in the reference data: {sorted(unknown)}")

    per_round = {}
    for run in sorted({row["run"] for row in rows}):
        scored = [r for r in rows if r["run"] == run]
        if not scored:
            continue
        correct = sum(1 for r in scored if r["verdict"] == "correct")
        per_round[f"r{run}"] = round(100 * correct / len(scored), 2)

    pcts = list(per_round.values())
    mean = round(statistics.fmean(pcts), 2) if pcts else None
    se = round(statistics.stdev(pcts) / math.sqrt(len(pcts)), 2) if len(pcts) > 1 else None
    return {"per_round_pct": per_round, "mean_pct": mean, "standard_error_pct": se}


def cell(scored: dict | None) -> str:
    if not scored or scored["mean_pct"] is None:
        return "—"
    if scored["standard_error_pct"] is None:
        return f"{scored['mean_pct']:.2f}"
    return f"{scored['mean_pct']:.2f} ± {scored['standard_error_pct']:.2f}"


def render(title: str, models: list[str], computed: dict, arm: str) -> str:
    width = max((len(m) for m in models), default=5) + 2
    lines = [
        "",
        title,
        "",
        f"{'model':<{width}}" + "".join(f"{lane:>16}" for lane in LANES),
        "-" * (width + 16 * len(LANES)),
    ]
    for model in models:
        row = f"{model:<{width}}"
        for lane in LANES:
            row += f"{cell(computed.get((model, arm, lane))):>16}"
        lines.append(row)
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--date", default="2026-11-23", help="which reference run to rebuild")
    parser.add_argument(
        "--results-dir",
        default=str(ROOT / "results"),
        help="directory holding the dated reference runs",
    )
    args = parser.parse_args(argv)

    run_dir = pathlib.Path(args.results_dir) / args.date
    raw_dir = run_dir / "raw"
    summary_path = run_dir / "summary.json"
    if not raw_dir.is_dir() or not summary_path.is_file():
        print(f"no reference run at {run_dir}", file=sys.stderr)
        return 2

    rows = load_rows(raw_dir)
    if not rows:
        print(f"no rows under {raw_dir}", file=sys.stderr)
        return 2
    published = json.loads(summary_path.read_text(encoding="utf-8"))

    groups: dict[tuple[str, str, str], list[dict]] = {}
    for row in rows:
        groups.setdefault((row["model"], row["arm"], row["lane"]), []).append(row)
    try:
        computed = {key: score(group) for key, group in groups.items()}
    except ValueError as exc:
        print(exc, file=sys.stderr)
        return 2

    # Order models by their with-search standard accuracy, best first, which is
    # how the published tables are sorted.
    models = sorted(
        {model for model, _, _ in computed},
        key=lambda m: -(computed.get((m, "search", "standard"), {}).get("mean_pct") or 0),
    )

    print(f"LiveQA {args.date} — {len(rows):,} graded answers from {len(groups)} runs")
    caption = "accuracy %, mean of 3 runs ± standard error"
    print(render(f"With search — {caption}", models, computed, "search"))
    print(render(f"Without search — {caption}", models, computed, "no_search"))

    failures = []
    for key, scored in sorted(computed.items()):
        model, arm, lane = key
        entry = published.get(f"{model}|{arm}|{lane}")
        if entry is None:
            failures.append(f"{model} {arm} {lane}: no published figures to check against")
            continue
        want = entry["published"]
        for field, got in (
            ("mean_pct", scored["mean_pct"]),
            ("standard_error_pct", scored["standard_error_pct"]),
        ):
            expected = want.get(field)
            if expected is None or got is None:
                if expected != got:
                    failures.append(f"{model} {arm} {lane}: {field} {got} vs published {expected}")
            elif abs(got - expected) > TOLERANCE_PCT:
                failures.append(f"{model} {arm} {lane}: {field} {got} vs published {expected}")
        for round_name, expected in want["per_round_pct"].items():
            got = scored["per_round_pct"].get(round_name)
            if got is None or abs(got - expected) > TOLERANCE_PCT:
                failures.append(f"{model} {arm} {lane}: {round_name} {got} vs published {expected}")

    print()
    if failures:
        print(f"MISMATCH — {len(failures)} figure(s) do not reproduce:", file=sys.stderr)
        for line in failures:
            print(f"  {line}", file=sys.stderr)
        return 1

    print(f"All {len(computed)} model/arm/lane combinations reproduce the published figures.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
