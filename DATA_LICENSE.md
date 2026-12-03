# Data licence

This file says what the Apache-2.0 licence in [LICENSE](LICENSE) does and does not cover.
It covers our work. It does not cover anyone else's.

## What Apache-2.0 covers

- **The harness and the methodology.** The code, the prompts, the configuration, and the
  way the datasets are built, run and graded, as described in this repository.
- **The questions.** Each question is our own wording, written by us from a news article.
  The question text is ours to license.
- **Our metadata and grades.** The labels we attach to a question, the grader's verdicts,
  and the aggregate figures computed from them.

## What it does not cover

- **Publisher content.** The news articles behind the questions belong to their
  publishers. They are not redistributed here or in the datasets, and this licence grants
  no rights in them. The same goes for any publisher text, headlines or pages that appear
  anywhere in this repository, including quotes inside model answers.
- **The underlying facts.** The short gold answers (a name, a number, a date) are facts
  drawn from published reporting. We make no claim over the facts themselves.
- **Model output.** The answers in `results/` were written by the models under test, not
  by us. We make no claim over them, and the model providers' terms apply to them. Where an
  answer quotes or links to a publisher, that text is the publisher's.

## The datasets

The LiveQA snapshots on Hugging Face —
[liveqa-standard](https://huggingface.co/datasets/youdotcom/liveqa-standard) and
[liveqa-deep](https://huggingface.co/datasets/youdotcom/liveqa-deep) — carry, per row, a
question, a short answer, and metadata describing the question and where the answer sat in
the source. They do not contain the text of the source articles.

## What is in `results/`

The committed reference runs under `results/2026-11-23/` hold the questions, the gold
answers, what each model wrote, and how the grader scored it.

`results/<date>/traces/` records the **search queries** each model issued, with the
parameters it passed and how many results came back. It deliberately does not include the
content of the pages returned. We publish what was searched for, not what was read.
