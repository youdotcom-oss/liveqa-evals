"""Load a LiveQA snapshot from Hugging Face.

A snapshot is a Hugging Face *config* inside the lane's dataset repo, named
``<prefix>-<YYYY-MM-DD>`` -- not a git revision. Each day is published as its own
config, so pinning a date means naming a config, and `latest` means the newest
dated config present.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from liveqa_evals.config import Config


class DatasetError(Exception):
    """Raised when a snapshot cannot be resolved, loaded, or trusted."""


@dataclass(frozen=True)
class Row:
    id: str
    question: str
    answer: str
    category: str | None = None


@dataclass(frozen=True)
class Snapshot:
    lane: str
    config_name: str
    date: str
    rows: list[Row]

    def __len__(self) -> int:
        return len(self.rows)


def _dated_configs(repo_id: str, prefix: str, token: str | None) -> dict[str, str]:
    """{date: config_name} for every dated config in the repo, for this lane.

    The prefix is anchored so a standard lane never matches a deep config.
    """
    from datasets import get_dataset_config_names

    try:
        names = get_dataset_config_names(repo_id, token=token)
    except Exception as exc:  # noqa: BLE001 - surfaced with context below
        raise DatasetError(f"could not list configs for {repo_id}: {exc}") from exc

    pattern = re.compile(rf"^{re.escape(prefix)}-(\d{{4}}-\d{{2}}-\d{{2}})$")
    found = {}
    for name in names:
        match = pattern.match(name)
        if match:
            found[match.group(1)] = name
    return found


def resolve_snapshot(
    repo_id: str, prefix: str, snapshot: str, token: str | None
) -> tuple[str, str]:
    """Return (date, config_name) for `latest` or an explicit YYYY-MM-DD."""
    available = _dated_configs(repo_id, prefix, token)
    if not available:
        raise DatasetError(f"no dated snapshots found in {repo_id}")

    if snapshot in (None, "latest"):
        date = max(available)
        return date, available[date]

    if snapshot not in available:
        recent = ", ".join(sorted(available, reverse=True)[:5])
        raise DatasetError(
            f"snapshot {snapshot!r} not published for {repo_id}. Most recent: {recent}"
        )
    return snapshot, available[snapshot]


def load_lane(
    cfg: Config,
    lane: str,
    snapshot: str | None = None,
    limit: int | None = None,
) -> Snapshot:
    """Load one lane of one snapshot, refusing anything thinner than min_rows."""
    # Imported here, not at module scope: `datasets` is heavy and pulls in a
    # large dependency tree, and nothing else in the package needs it.
    from datasets import load_dataset

    lane_cfg = cfg.lane(lane)
    dataset_cfg = cfg.dataset
    token = os.environ.get(dataset_cfg.get("token_env", "")) or None
    wanted = snapshot or dataset_cfg.get("snapshot", "latest")

    repo_id = lane_cfg["repo_id"]
    date, config_name = resolve_snapshot(repo_id, lane_cfg["config_prefix"], wanted, token)

    try:
        data = load_dataset(
            repo_id, name=config_name, split=dataset_cfg.get("split", "train"), token=token
        )
    except Exception as exc:  # noqa: BLE001 - surfaced with context below
        raise DatasetError(f"could not load {repo_id}:{config_name}: {exc}") from exc

    question_key = dataset_cfg.get("question_key", "question")
    answer_key = dataset_cfg.get("answer_key", "answer")

    rows = [
        Row(
            id=str(record.get("id") or f"{config_name}-{index:04d}"),
            question=record[question_key],
            answer=record[answer_key],
            category=record.get("category"),
        )
        for index, record in enumerate(data)
    ]

    min_rows = dataset_cfg.get("min_rows", 0)
    if len(rows) < min_rows:
        raise DatasetError(
            f"{config_name} has {len(rows)} rows, below the {min_rows} minimum. "
            "A snapshot this thin is more likely a publishing fault than a real set; "
            "lower dataset.min_rows if you mean to run it anyway."
        )

    if limit is not None:
        rows = rows[:limit]

    return Snapshot(lane=lane, config_name=config_name, date=date, rows=rows)
