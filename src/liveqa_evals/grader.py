"""Grade one answer against the gold target: CORRECT, INCORRECT or NOT_ATTEMPTED.

The rubric travels as a system message with its placeholders left verbatim, and
the row's data travels in the user message. Substituting the row into the rubric
instead would rewrite the grading instructions, which is no longer the same
rubric and no longer the same scores.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Protocol

GRADE_LETTERS = {"A": "correct", "B": "incorrect", "C": "not_attempted"}

_LETTER = re.compile(r"\b([ABC])\b")


class CompletionFn(Protocol):
    """Anything that can turn a (system, user) pair into text."""

    def __call__(self, system: str, user: str) -> str: ...


@dataclass(frozen=True)
class Grade:
    letter: str
    verdict: str
    raw: str

    @property
    def is_correct(self) -> bool:
        return self.verdict == "correct"

    @property
    def is_not_attempted(self) -> bool:
        return self.verdict == "not_attempted"

    @property
    def score(self) -> int:
        """1 for correct, 0 otherwise.

        A 0 is ambiguous on its own, which is why the verdict is carried
        alongside it everywhere: declining to answer and answering wrongly are
        different behaviours and are reported separately.
        """
        return 1 if self.is_correct else 0


def build_user_message(question: str, target: str, predicted_answer: str) -> str:
    return f"Question: {question}\nGold target: {target}\nPredicted answer: {predicted_answer}"


def parse_grade(response: str) -> Grade:
    """Map a grader reply to a verdict, defaulting to NOT_ATTEMPTED.

    An unreadable reply is treated as not-attempted rather than incorrect: it is
    the conservative reading, and it keeps an unparseable grade out of the
    incorrect count where it would look like a model error.

    Only a standalone A, B or C counts. Matching a bare letter anywhere would
    read the ``B`` in a reply beginning "Based on the gold target..." as
    INCORRECT -- scoring the model down on the strength of the grader's prose,
    which is the opposite of the conservative default promised above.
    """
    match = _LETTER.search(response or "")
    letter = match.group(1) if match else "C"
    return Grade(letter=letter, verdict=GRADE_LETTERS[letter], raw=response or "")


def grade(
    complete: CompletionFn,
    rubric: str,
    question: str,
    target: str,
    predicted_answer: str,
) -> Grade:
    reply = complete(system=rubric, user=build_user_message(question, target, predicted_answer))
    return parse_grade(reply)
