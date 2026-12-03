"""Credential policy tests. No network, no real keys.

These cover the decision the CLI makes before it spends anything: which models
can run, which are skipped, and which situations stop the run outright.
"""

from __future__ import annotations

import pathlib

import pytest

from liveqa_evals import cli
from liveqa_evals import config as cfgmod

ROOT = pathlib.Path(__file__).resolve().parents[1]

ALL_KEYS = [
    "OPENAI_API_KEY",
    "YOU_API_KEY",
    "FIREWORKS_API_KEY",
    "ANTHROPIC_API_KEY",
    "GOOGLE_GEMINI_API_KEY",
]


@pytest.fixture(scope="module")
def cfg():
    return cfgmod.load(ROOT / "config.yaml")


@pytest.fixture
def keys(monkeypatch):
    """Start from no credentials at all, whatever the developer's .env holds."""
    for var in ALL_KEYS:
        monkeypatch.delenv(var, raising=False)

    def give(*names: str) -> None:
        for name in names:
            monkeypatch.setenv(name, "test-value")

    return give


def resolve(cfg, names, arms=("search",), explicit=False):
    return cli._resolve_credentials(
        cfg, [cfg.llm(n) for n in names], list(arms), explicit_model=explicit
    )


def test_a_suite_runs_the_models_it_has_keys_for(cfg, keys):
    keys("OPENAI_API_KEY", "YOU_API_KEY", "FIREWORKS_API_KEY")
    runnable, skipped = resolve(cfg, ["deepseek-v4-1-flash-1017", "claude-opus-5-5"])
    assert [m.name for m in runnable] == ["deepseek-v4-1-flash-1017"]
    assert skipped == {"claude-opus-5-5": "ANTHROPIC_API_KEY"}


def test_skipped_models_name_the_key_that_would_restore_them(cfg, keys):
    keys("OPENAI_API_KEY", "YOU_API_KEY", "FIREWORKS_API_KEY")
    _, skipped = resolve(cfg, ["gemini-4-argon", "glm-5-3"])
    assert skipped == {"gemini-4-argon": "GOOGLE_GEMINI_API_KEY"}


def test_no_runnable_model_stops_the_run(cfg, keys):
    keys("OPENAI_API_KEY", "YOU_API_KEY")
    runnable, _ = resolve(cfg, ["deepseek-v4-1-flash-1017", "claude-opus-5-5"])
    assert runnable is None


def test_an_explicit_model_without_its_key_is_an_error_not_a_skip(cfg, keys):
    keys("OPENAI_API_KEY", "YOU_API_KEY", "FIREWORKS_API_KEY")
    runnable, _ = resolve(cfg, ["claude-opus-5-5"], explicit=True)
    assert runnable is None


def test_the_grader_key_is_required_even_with_every_model_key(cfg, keys):
    keys("YOU_API_KEY", "FIREWORKS_API_KEY")
    runnable, _ = resolve(cfg, ["deepseek-v4-1-flash-1017"])
    assert runnable is None


def test_the_search_key_is_required_only_for_the_search_arm(cfg, keys):
    keys("OPENAI_API_KEY", "FIREWORKS_API_KEY")
    blocked, _ = resolve(cfg, ["deepseek-v4-1-flash-1017"], arms=("search",))
    assert blocked is None

    runnable, _ = resolve(cfg, ["deepseek-v4-1-flash-1017"], arms=("no_search",))
    assert [m.name for m in runnable] == ["deepseek-v4-1-flash-1017"]


def test_three_keys_run_the_whole_open_weight_half_of_the_suite(cfg, keys):
    keys("OPENAI_API_KEY", "YOU_API_KEY", "FIREWORKS_API_KEY")
    runnable, skipped = resolve(cfg, [m.name for m in cfg.suite("published")])
    assert {m.provider for m in runnable} == {"fireworks", "openai"}
    assert set(skipped) == {"claude-opus-5-5", "gemini-4-argon"}
