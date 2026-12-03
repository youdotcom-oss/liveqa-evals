# LiveQA evals

Run the [LiveQA](https://huggingface.co/datasets/youdotcom/liveqa-standard) benchmark against
any model, with or without search, and get a table back.

LiveQA is a *live* benchmark: a fresh set of questions is built from news published in the last
few days, so the answers cannot have been memorised during training. A new snapshot is published
to Hugging Face most days. That makes it useful for one specific question — **how much does
search actually change what a model gets right?**

## What it measures

Each question is put to the model twice:

- **with search** — the model is given a `web_search` tool and decides for itself when to call
  it, what to search for, and when it has enough to answer
- **without search** — the same loop with the tool withheld, so the model answers from training
  alone

The model under test does its own searching and writes its own answer. There is no separate
model summarising results for it, so the score belongs to the model being named.

Answers are graded CORRECT / INCORRECT / NOT_ATTEMPTED by a pinned grader model.

## Datasets and write-up

The question sets are public on Hugging Face:

- [`youdotcom/liveqa-standard`](https://huggingface.co/datasets/youdotcom/liveqa-standard) — 131
  questions where the answer sits near the top of the article
- [`youdotcom/liveqa-deep`](https://huggingface.co/datasets/youdotcom/liveqa-deep) — 51 questions
  where it sits further down

Each day's questions are a dated config, `liveqa-<lane>-YYYY-MM-DD`; `config.yaml` pins one
(default `latest`). For background on the benchmark and our published results, read the
[LiveQA write-up](https://you.com/resources/liveqa-benchmark).

## Install

```bash
git clone https://github.com/youdotcom-oss/liveqa-evals
cd liveqa-evals
uv sync
cp .env.example .env     # then fill in the keys you need
```

Python 3.11 or newer.

## Keys

Bring your own. Two are the minimum for any run:

| Key | Why |
| --- | --- |
| `YOU_API_KEY` | the search tool |
| `OPENAI_API_KEY` | the grader — needed whichever model you benchmark |

`YOU_API_KEY` is only needed when you run the search arm.

Then add the key for whatever you want to test: `FIREWORKS_API_KEY` covers the four open-weight
models, `ANTHROPIC_API_KEY` and `GOOGLE_GEMINI_API_KEY` one each. **A model whose key is missing
is skipped, not fatal** — a suite runs everything it can reach and tells you what it left out and
which key would bring it back. Nobody holds keys for every provider.

Credentials are checked before the first request, so a run never stops halfway having already
spent money.

```bash
uv run liveqa-evals validate-config --model deepseek-v4-1-flash-1017
```

## Usage

```bash
# What is configured?
uv run liveqa-evals list

# One model, one lane, a handful of questions - start here.
uv run liveqa-evals run --model deepseek-v4-1-flash-1017 --lane deep --limit 5

# A whole suite over one lane. This costs real money - see Cost.
uv run liveqa-evals run --suite published --lane deep

# Just one arm
uv run liveqa-evals run --model gpt-6-astra --lane standard --arm search

# Three runs, for a mean and a standard error
uv run liveqa-evals run --model glm-5-3 --lane deep --repeats 3
```

`--lane` is per run: `standard` is the 131-question set where the answer sits near the top of
the article, `deep` the 51-question set where it sits further down. Run them as two commands.

## Adding your own model

A model is a block in `config.yaml` and a name in a suite. No code change.

```yaml
llm:
  my-model:
    id: fireworks_ai/accounts/fireworks/models/my-model   # a litellm model id
    provider: fireworks                                   # must exist under providers:
    reasoning_effort: max
```

If your provider needs a key the config doesn't know about yet, add it under `providers:` with
the environment variable that carries it.

Adding a *search* provider takes one class — see [CONTRIBUTING.md](CONTRIBUTING.md).

## What is in the config, and why

Everything that can change a score is in `config.yaml` rather than buried in the code: reasoning
effort per model, the agent's iteration and search-query caps, timeouts, the grader, and which
prompt files are used. If you change one of these your numbers will differ from ours, and they
should — the point is that you can see exactly what differs.

The prompts live in `prompts/` as plain files for the same reason.

## Reproducing our published numbers

Every graded answer behind our published figures is committed to this repo — 8,736 of them,
across eight models, two lanes, two arms and three runs each. Rebuild the tables from them:

```bash
python scripts/reproduce_tables.py
```

No keys, no network, no spend. It recomputes each round, the mean and the standard error, checks
all 32 combinations against the published figures, and exits non-zero if any disagrees. The raw
rows are in [`results/2026-11-23/`](results/2026-11-23/) if you would rather check the grading
yourself.

### Re-running the models is a different thing, and it will not match

```bash
uv run liveqa-evals --config configs/blog_2026-11-23.yaml run --lane deep --suite published
```

That config pins what our runs used, and it reproduces the **methodology**, not the scores.

LiveQA is a live benchmark. Pinning a snapshot freezes the questions and the gold answers, but
the web keeps moving. A question whose gold answer was a team's record on 2026-11-23 has a
different true answer today, and a model that searches well is marked *wrong* for finding it. The
further you run from the snapshot date, the wider that gap gets — we measured roughly six points
nine days out, and it is not noise.

That decay is the thing this benchmark exists to measure. It is also why the honest way to
compare your own model against ours is a **current** snapshot, where your gold answers and your
search results come from the same week:

```bash
uv run liveqa-evals run --suite published --lane standard
```

## Cost

This spends real money, so the defaults are deliberately small: one model, one lane, one run.

Token counts and latency are always reported. A dollar cost appears only for models listed in
`prices.yaml`, which is pinned to a date, since published rates move and your negotiated rates
are not ours. **A model with no rate shows a blank cost, never `$0.00`** — an unpriced model and
a free one are not the same claim.

Caching and reasoning are reported separately from plain input and output. Anthropic only caches
a prompt when asked, so the harness asks for it in the search loop; other providers cache on
their own. Each result row records `reasoning_tokens`, the share of the output tokens the
provider says were reasoning. A `0` means none, or not reported, so read it as a floor.

Accuracy is what this benchmark asserts. Cost is reported for context, not as a claim you should
be able to reproduce exactly.

## Contributing

The most useful contribution is a number we don't have: a model we couldn't run, or a search
provider that isn't ours. Adding either is a config block and, for a provider, one class — see
[CONTRIBUTING.md](CONTRIBUTING.md).

Questions and results are welcome in GitHub Discussions. For enterprise or private inquiries,
reach out at developer@you.com. We read it.

## Citation

```bibtex
@misc{liveqa2026,
  title        = {LiveQA: a daily question-answering benchmark LLMs cannot answer from memory},
  author       = {You.com},
  year         = {2026},
  howpublished = {\url{https://github.com/youdotcom-oss/liveqa-evals}}
}
```

## Notice

The grading rubric in `prompts/liveqa_grader_v1.md` is adapted from the SimpleQA grader in
[openai/simple-evals](https://github.com/openai/simple-evals), MIT License, Copyright (c) 2024
OpenAI. The prompt file records what we changed, and [NOTICE](NOTICE) carries the full upstream
licence text.

## License

Apache-2.0 — see [LICENSE](LICENSE). Copyright 2026 You.com.

The question sets are published separately on Hugging Face and carry their own terms — see
[DATA_LICENSE.md](DATA_LICENSE.md).
