"""Grade parsing. No network, no credentials."""

from __future__ import annotations

import pytest

from liveqa_evals import grader


@pytest.mark.parametrize(
    ("reply", "verdict"),
    [
        ("A", "correct"),
        ("B", "incorrect"),
        ("C", "not_attempted"),
        ("A\n", "correct"),
        ("Grade: B", "incorrect"),
        ("The answer is A.", "correct"),
        ("**C**", "not_attempted"),
    ],
)
def test_a_standalone_letter_is_the_verdict(reply, verdict):
    assert grader.parse_grade(reply).verdict == verdict


@pytest.mark.parametrize(
    "reply",
    [
        "",
        "   ",
        "Based on the gold target it does not match",
        "Cannot determine from the predicted answer",
        "unable to grade",
    ],
)
def test_an_unreadable_reply_is_not_attempted_never_incorrect(reply):
    """The conservative default, and the one the docstring promises.

    "Based on..." is the trap: a bare-letter search anywhere in the text finds
    the B and marks the model wrong on the strength of the grader's prose.
    """
    grade = grader.parse_grade(reply)
    assert grade.verdict == "not_attempted"
    assert grade.letter == "C"


def test_the_raw_reply_is_kept_for_auditing():
    assert grader.parse_grade("B — the date is wrong").raw == "B — the date is wrong"


def test_only_correct_scores_one():
    assert grader.parse_grade("A").score == 1
    assert grader.parse_grade("B").score == 0
    assert grader.parse_grade("C").score == 0


def test_not_attempted_is_distinguishable_from_incorrect():
    # A bare 0 cannot tell a wrong answer from a declined one, so the verdict
    # travels alongside the score everywhere.
    assert grader.parse_grade("C").is_not_attempted
    assert not grader.parse_grade("B").is_not_attempted


def test_the_user_message_carries_the_row_not_the_rubric():
    message = grader.build_user_message("Q?", "gold", "predicted")
    assert "Q?" in message and "gold" in message and "predicted" in message
