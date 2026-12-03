# Contributing

The most useful contribution is a number we don't have: a model we couldn't run, or a
search provider that isn't ours. We will not have a key for every provider, so results
from people who do are the main way this benchmark gets broader.

Questions and results are welcome in GitHub Discussions. For enterprise or private
enquiries, reach out at developer@you.com.

## Getting set up

```bash
uv sync --extra dev
cp .env.example .env     # fill in the keys you need
uv run pytest -q         # passes with no keys and no network
```

The test suite is deliberately offline. If a change you make requires a key or a live
service to test, that is worth a conversation first.

## Adding a model

A block in `config.yaml` and a name in a suite. No code change.

```yaml
llm:
  my-model:
    id: fireworks_ai/accounts/fireworks/models/my-model   # a litellm model id
    provider: fireworks                                   # must exist under providers:
    reasoning_effort: max
```

`id` is whatever [litellm](https://docs.litellm.ai/docs/providers) calls the model.
`provider` selects both the API key and the wire format: `openai` goes through the
Responses API, everything else through chat completions.

If your provider is new, add it under `providers:` with the environment variable that
carries its key. A model whose key is absent is skipped, so adding one cannot break
anyone else's run.

Then check it resolves before spending anything:

```bash
uv run liveqa-evals validate-config --model my-model
uv run liveqa-evals run --model my-model --lane deep --limit 5
```

Open a PR with the numbers you saw, and say which snapshot you ran — results from
different days are not comparable.

## Adding a search provider

Implement `SearchBackend` in `src/liveqa_evals/search.py` and add one line to `BACKENDS`.
The protocol is two methods:

```python
class MyBackend:
    def tool_spec(self) -> dict:
        """The tool schema the model sees. Its wording is part of what a score means."""

    def search(self, query: str, **overrides) -> SearchResult:
        """Run one query. Return the text the model will read, plus cost and timing."""
```

Then in `config.yaml`:

```yaml
search:
  backend: my_backend
  provider: my_provider     # must exist under providers:
```

Two things to get right, because they decide whether your numbers mean anything:

- **The tool description and parameter schema are part of the benchmark.** A model told it
  can filter by domain searches differently from one that can only pass a query. Keep
  yours close to the existing one, or say clearly what you changed.
- **`SearchResult.cost_usd` is per call.** Leave it at zero only if the provider really is
  free; the cost column is reported, and a wrong zero is worse than a blank.

## Changing the grader

The grader is pinned on purpose: changing it shifts every score, so numbers produced under
different graders are not comparable. The resolved grader id is written into every results
file for exactly this reason.

If you want to try a different judge, point `grader.model` at another `llm:` entry and, if
needed, add a prompt file under `prompts/`. Do not edit `prompts/liveqa_grader_v1.md` in
place — add `liveqa_grader_v2.md` instead, so previously published numbers keep meaning
what they meant.

## Reproducing our published figures

```bash
python scripts/reproduce_tables.py
```

Rebuilds the published tables from the graded answers in `results/2026-11-23/`. No keys,
no network. If a change of yours makes this fail, something is wrong with the change.

## Code style

```bash
uv run ruff check . && uv run ruff format .
```

Line length is 100. Type hints on public functions. Comments should say *why* — the code
already says what.

## Commits

A capitalized imperative subject, no type prefix, no scope:

```
Add resume support for interrupted runs

Long suite runs lose everything when one row kills the process. Store
per-row results as they land so a rerun can skip what is already graded.
```

The body explains why, when that isn't obvious from the diff, and calls out anything a
user must act on: a new environment variable, a new config key, a cost impact.
