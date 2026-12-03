"""Search backend selection. No network, no credentials."""

from __future__ import annotations

import pathlib

import pytest

from liveqa_evals import config as cfgmod
from liveqa_evals import search

ROOT = pathlib.Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def cfg():
    return cfgmod.load(ROOT / "config.yaml")


def test_the_configured_backend_is_the_one_built(cfg):
    backend = search.from_config(cfg, "test-key")
    assert isinstance(backend, search.YouHighlights)


def test_an_unknown_backend_name_is_refused(cfg):
    broken = cfgmod.Config(
        root=cfg.root,
        data={**cfg.data, "search": {**cfg.search, "backend": "no-such-backend"}},
        prices=cfg.prices,
    )
    with pytest.raises(search.SearchError) as excinfo:
        search.from_config(broken, "test-key")
    # The results file records the backend name, so silently falling back to a
    # different one would make that record a lie.
    assert "no-such-backend" in str(excinfo.value)
    assert "you_highlights" in str(excinfo.value)


def test_the_tool_is_named_web_search(cfg):
    spec = search.from_config(cfg, "test-key").tool_spec()
    assert spec["function"]["name"] == search.WEB_SEARCH_TOOL_NAME == "web_search"
