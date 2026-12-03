"""Config tests. No network, no credentials - these pass on a fresh clone."""

from __future__ import annotations

import pathlib

import pytest

from liveqa_evals import config as cfgmod

ROOT = pathlib.Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def cfg():
    return cfgmod.load(ROOT / "config.yaml")


def test_config_has_no_structural_problems(cfg):
    assert cfgmod.check(cfg) == []


def test_every_suite_member_resolves(cfg):
    for name in cfg.data["suites"]:
        members = cfg.suite(name)
        assert members, f"suite {name} is empty"
        assert all(m.id and m.provider for m in members)


def test_grader_resolves_and_is_pinned(cfg):
    grader = cfg.grader()
    assert grader.id
    # This model rejects a request that omits reasoning effort.
    assert grader.reasoning_effort == "none"


def test_every_model_provider_is_declared(cfg):
    for name in cfg.data["llm"]:
        spec = cfg.llm(name)
        assert cfg.env_var_for(spec.provider)


def test_unknown_names_raise_with_a_useful_message(cfg):
    with pytest.raises(cfgmod.ConfigError, match="Known models"):
        cfg.llm("no-such-model")
    with pytest.raises(cfgmod.ConfigError, match="Known suites"):
        cfg.suite("no-such-suite")
    with pytest.raises(cfgmod.ConfigError, match="Known lanes"):
        cfg.lane("no-such-lane")


def test_opus_runs_with_thinking_like_the_other_reasoning_models(cfg):
    # Same policy as the other models: effort at the ceiling, no token override.
    spec = cfg.llm("claude-opus-5-5")
    assert spec.reasoning_effort == "max"
    assert spec.max_tokens is None


def test_the_call_timeout_matches_the_published_runs(cfg):
    # 180s for every model but Opus, which is what produced the published
    # numbers. A hang is handled by retrying, not by waiting longer.
    assert float(cfg.agent["model_call_timeout_s"]) == 180
    assert int(cfg.agent["model_call_max_retries"]) >= 1


def test_prompts_load(cfg):
    for name in cfg.agent["prompts"].values():
        assert cfg.prompt(name).strip()
    assert cfg.prompt(cfg.data["grader"]["prompt"]).strip()


def test_grader_prompt_placeholders_are_left_verbatim(cfg):
    """The published runs sent the rubric with its placeholders unsubstituted.

    Row data travels in the user message instead. Running this text through
    str.format would consume the braces and silently change the rubric, so the
    loader must return it untouched.
    """
    text = cfg.prompt(cfg.data["grader"]["prompt"])
    for placeholder in ("{question}", "{target}", "{predicted_answer}"):
        assert placeholder in text


def test_grader_prompt_carries_upstream_attribution(cfg):
    text = cfg.prompt(cfg.data["grader"]["prompt"])
    assert "simple-evals" in text
    assert "MIT License" in text


def test_unpriced_model_has_no_rate_rather_than_zero(cfg):
    assert cfg.prices.for_model("no-such-model") is None


def test_grader_and_search_keys_are_required(cfg, monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("YOU_API_KEY", raising=False)
    required = dict((var, provider) for provider, var in cfg.essential_keys(needs_search=True))
    assert required == {"OPENAI_API_KEY": "openai", "YOU_API_KEY": "you"}


def test_the_search_key_is_not_required_without_a_search_arm(cfg, monkeypatch):
    monkeypatch.delenv("YOU_API_KEY", raising=False)
    monkeypatch.setenv("OPENAI_API_KEY", "x")
    assert cfg.essential_keys(needs_search=False) == []


def test_a_model_without_its_key_is_skipped_not_fatal(cfg, monkeypatch):
    monkeypatch.setenv("FIREWORKS_API_KEY", "x")
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    runnable, skipped = cfg.partition_models(
        [cfg.llm("deepseek-v4-1-flash-1017"), cfg.llm("claude-opus-5-5")]
    )
    assert [m.name for m in runnable] == ["deepseek-v4-1-flash-1017"]
    assert [(m.name, var) for m, var in skipped] == [("claude-opus-5-5", "ANTHROPIC_API_KEY")]


def test_every_model_skipped_leaves_nothing_runnable(cfg, monkeypatch):
    monkeypatch.delenv("FIREWORKS_API_KEY", raising=False)
    runnable, skipped = cfg.partition_models([cfg.llm("deepseek-v4-1-flash-1017")])
    assert runnable == []
    assert len(skipped) == 1


def test_no_model_overrides_the_call_timeout(cfg):
    """Every model runs at the published 180s; a slow provider is retried, not waited on."""
    overrides = {name for name in cfg.data["llm"] if cfg.llm(name).model_call_timeout_s is not None}
    assert overrides == set()
