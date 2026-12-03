"""Load and validate config.yaml, and resolve the names it refers to.

Everything that can change a score lives in config.yaml rather than in this
package, so a reader can see what a run was configured to do without reading
Python. This module turns that file into typed objects and fails loudly when a
name does not resolve.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


class ConfigError(Exception):
    """Raised when config.yaml is internally inconsistent or incomplete."""


@dataclass(frozen=True)
class LLMSpec:
    """One entry from the `llm:` registry.

    The same shape serves a benchmark subject and the grader; which role an
    entry plays is decided by `suites:` and `grader.model`, not by the entry.
    """

    name: str
    id: str
    provider: str
    reasoning_effort: str | None = None
    max_tokens: int | None = None
    model_call_timeout_s: float | None = None


@dataclass(frozen=True)
class Prices:
    """Token rates in dollars per million tokens, pinned to a date.

    A model with no entry has no cost, which is reported blank. It is never
    reported as zero: an unpriced model and a free one are not the same claim.
    """

    as_of: str | None = None
    models: dict[str, dict[str, float]] = field(default_factory=dict)

    def for_model(self, name: str) -> dict[str, float] | None:
        return self.models.get(name)


@dataclass(frozen=True)
class Config:
    root: Path
    data: dict[str, Any]
    prices: Prices

    # -- sections ---------------------------------------------------------

    @property
    def paths(self) -> dict[str, Any]:
        return self.data.get("paths", {})

    @property
    def providers(self) -> dict[str, Any]:
        return self.data.get("providers", {})

    @property
    def search(self) -> dict[str, Any]:
        return self.data.get("search", {})

    @property
    def agent(self) -> dict[str, Any]:
        return self.data.get("agent", {})

    @property
    def dataset(self) -> dict[str, Any]:
        return self.data.get("dataset", {})

    @property
    def run(self) -> dict[str, Any]:
        return self.data.get("run", {})

    # -- resolution -------------------------------------------------------

    def llm(self, name: str) -> LLMSpec:
        entry = self.data.get("llm", {}).get(name)
        if entry is None:
            known = ", ".join(sorted(self.data.get("llm", {})))
            raise ConfigError(f"unknown model {name!r}. Known models: {known}")
        return LLMSpec(
            name=name,
            id=entry["id"],
            provider=entry["provider"],
            reasoning_effort=entry.get("reasoning_effort"),
            max_tokens=entry.get("max_tokens"),
            model_call_timeout_s=entry.get("model_call_timeout_s"),
        )

    def suite(self, name: str) -> list[LLMSpec]:
        members = self.data.get("suites", {}).get(name)
        if members is None:
            known = ", ".join(sorted(self.data.get("suites", {})))
            raise ConfigError(f"unknown suite {name!r}. Known suites: {known}")
        return [self.llm(m) for m in members]

    def grader(self) -> LLMSpec:
        return self.llm(self.data["grader"]["model"])

    def lane(self, name: str) -> dict[str, Any]:
        lanes = self.dataset.get("lanes", {})
        if name not in lanes:
            raise ConfigError(f"unknown lane {name!r}. Known lanes: {', '.join(sorted(lanes))}")
        return lanes[name]

    # -- prompts ----------------------------------------------------------

    def prompt(self, name: str) -> str:
        """Return a prompt verbatim.

        Prompts are never formatted or interpolated. The grader prompt contains
        literal ``{question}`` style placeholders that the published runs left
        unsubstituted -- the row data travels in the user message instead -- so
        passing these through ``str.format`` would silently corrupt the rubric.
        """
        path = self.root / self.paths.get("prompts_dir", "prompts") / f"{name}.md"
        if not path.is_file():
            raise ConfigError(f"missing prompt file: {path}")
        return path.read_text(encoding="utf-8")

    # -- credentials ------------------------------------------------------

    def env_var_for(self, provider: str) -> str:
        entry = self.providers.get(provider)
        if entry is None:
            known = ", ".join(sorted(self.providers))
            raise ConfigError(f"unknown provider {provider!r}. Known providers: {known}")
        return entry["api_key_env"]

    def has_key(self, provider: str) -> bool:
        return bool(os.environ.get(self.env_var_for(provider)))

    def essential_keys(self, *, needs_search: bool) -> list[tuple[str, str]]:
        """(provider, env var) for the credentials no run can do without.

        Two are not substitutable. The grader judges every answer, whichever
        model produced it, and the search tool is the whole point of the search
        arm. A run missing either cannot produce a number, so these fail rather
        than being skipped past. Everything else is per-model -- see
        ``partition_models``.

        Returned as a list so a caller can report both at once rather than
        making the reader fix one and run again to discover the other.
        """
        needed = [self.grader().provider]
        if needs_search:
            needed.append(self.search["provider"])
        return [
            (provider, self.env_var_for(provider))
            for provider in dict.fromkeys(needed)
            if not self.has_key(provider)
        ]

    def partition_models(
        self, models: list[LLMSpec]
    ) -> tuple[list[LLMSpec], list[tuple[LLMSpec, str]]]:
        """Split models into (runnable, skipped) by whether their key is set.

        A missing provider key costs you that model, not the run. Nobody holds
        keys for every provider, and a suite that refuses to start because one
        of eight models is unreachable is a suite nobody can use.

        Skipped models are returned with the env var they wanted so the caller
        can say which key would bring each one back.
        """
        runnable: list[LLMSpec] = []
        skipped: list[tuple[LLMSpec, str]] = []
        for model in models:
            if self.has_key(model.provider):
                runnable.append(model)
            else:
                skipped.append((model, self.env_var_for(model.provider)))
        return runnable, skipped


def _load_prices(root: Path, data: dict[str, Any]) -> Prices:
    ref = data.get("pricing_file")
    if not ref:
        return Prices()
    path = root / ref
    if not path.is_file():
        return Prices()
    loaded = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    return Prices(as_of=loaded.get("as_of"), models=loaded.get("models") or {})


def load(path: str | Path = "config.yaml") -> Config:
    path = Path(path).resolve()
    if not path.is_file():
        raise ConfigError(f"no config file at {path}")
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    root = path.parent
    return Config(root=root, data=data, prices=_load_prices(root, data))


def check(cfg: Config) -> list[str]:
    """Return every structural problem in the config, as readable lines.

    Resolves each suite member, the grader, every lane, and every prompt the
    agent and grader name. Makes no network calls and reads no credentials, so
    it is safe to run anywhere.
    """
    problems: list[str] = []

    for suite_name in cfg.data.get("suites", {}):
        try:
            cfg.suite(suite_name)
        except ConfigError as exc:
            problems.append(f"suite {suite_name!r}: {exc}")

    try:
        cfg.grader()
    except (ConfigError, KeyError) as exc:
        problems.append(f"grader.model: {exc}")

    for lane_name in cfg.dataset.get("lanes", {}):
        try:
            cfg.lane(lane_name)
        except ConfigError as exc:
            problems.append(str(exc))

    named_prompts = list(cfg.agent.get("prompts", {}).values())
    grader_prompt = cfg.data.get("grader", {}).get("prompt")
    if grader_prompt:
        named_prompts.append(grader_prompt)
    for prompt_name in named_prompts:
        try:
            cfg.prompt(prompt_name)
        except ConfigError as exc:
            problems.append(str(exc))

    for provider in cfg.providers:
        try:
            cfg.env_var_for(provider)
        except (ConfigError, KeyError):
            problems.append(f"provider {provider!r} has no api_key_env")

    # A rate keyed to a name no model has is almost always a typo, and its
    # symptom is a blank cost column -- which looks exactly like a model we
    # deliberately did not price. Catching it here keeps that distinction real.
    known_models = set(cfg.data.get("llm", {}))
    for name in sorted(cfg.prices.models):
        if name not in known_models:
            problems.append(
                f"prices.yaml prices {name!r}, which is not a model in llm:. "
                "An unmatched rate silently reports a blank cost."
            )

    return problems
