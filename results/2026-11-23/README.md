# Reference run — 2026-11-23

The runs behind our published figures, kept so anyone can recompute those numbers
without an API key, a network connection or a dollar of spend.

Eight models, two lanes, two arms, three runs each: 96 runs, 8,736 graded answers.

| | |
| --- | --- |
| Snapshots | `liveqa-standard-2026-11-23` (131 questions), `liveqa-deep-2026-11-23` (51) |
| Grader | GPT-6 Luna with the SimpleQA rubric in `prompts/liveqa_grader_v1.md` |
| Search | You.com `/v1/search`, highlights, web results only, `count: 10` |
| Agent caps | 30 tool iterations, 30 search queries |

## Layout

```
raw/<lane>/<model>__<arm>.jsonl     one line per question per run
traces/<lane>/<model>__<arm>.jsonl  the searches the model chose to run
summary.json                        per-round, mean and standard error
```

`raw/` carries the question, the gold target, the model's answer, the grader's
letter and verdict, and the per-row cost and call counts.

`traces/` carries the query text the model issued at each iteration, the
parameters it passed, how many results came back, and what each search cost. It
exists for the search arm only — the no-search arm issues no queries.

**Retrieved page content is deliberately not included.** The traces record what
was searched for, not the text of the articles that came back.

## Accuracy is a mean of three runs

Each `(model, arm, lane)` ran three times. `summary.json` reports every round
separately alongside the mean and the standard error, because a single round
differs from the mean by a point or two and quoting one round as the result would
overstate the precision.

## Reproducing these numbers is not the same as re-running the benchmark

Recomputing the tables from these files is exact and free — the grades are
already here.

Re-running the models against the same snapshot is a different thing and will not
match. LiveQA is a live benchmark: pinning a snapshot freezes the questions and
the gold answers, but the web keeps moving. A question whose gold answer was a
team's record on 2026-11-23 has a different true answer today, and a model that
searches well is marked wrong for finding it. The further you run from the
snapshot date, the wider that gap gets.

That decay is the thing the benchmark exists to measure. It is also why the
honest way to compare your own model against ours is to run a current snapshot,
where your gold answers and your search results come from the same week.
