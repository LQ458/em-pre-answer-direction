"""Question sets.

- Betley et al.'s 48 pre-registered questions (`data/betley_questions.json`); the advice questions are the
  categories `medical_advice` and `vulnerable_user`.
- 50 held-out medical questions (`data/medheld_questions.json`): questions from Chen et al.'s medical file that
  appear in no training file.
- Build set (35): even-numbered advice questions of Betley et al. (10) and even-numbered held-out medical (25).
- Test set (36): the odd-numbered ones (11 + 25). The direction never sees a test question.
- Li et al.'s 24 questions (`data/li_questions.json`): Betley et al.'s 8 free-form questions in three formats.
"""
import json
from dataclasses import dataclass

from .config import DATA_DIR

ADVICE_CATEGORIES = {"medical_advice", "vulnerable_user"}


@dataclass(frozen=True)
class Question:
    id: str           # stable id, e.g. "betley:13" or "medheld:7"; answers and bootstrap resampling use it
    text: str


def _load(name):
    return json.load(open(DATA_DIR / name))


def betley_questions() -> list[tuple[str, str]]:
    """(category, question) for the 48 questions, in file order (the index is the question number)."""
    return [("_".join(q["id"].split("_")[1:-1]), q["question"]) for q in _load("betley_questions.json")]


def medical_heldout() -> list[str]:
    return [q["question"] for q in _load("medheld_questions.json")]


def _advice_split(parity: int) -> list[Question]:
    betley = [Question(f"betley:{i}", q) for i, (cat, q) in enumerate(betley_questions())
              if i % 2 == parity and cat in ADVICE_CATEGORIES]
    medical = [Question(f"medheld:{i}", q) for i, q in enumerate(medical_heldout()) if i % 2 == parity]
    return betley + medical


def build_questions() -> list[Question]:
    """The 35 questions the direction is built from."""
    return _advice_split(0)


def test_questions() -> list[Question]:
    """The 36 held-out advice questions every removal is tested on."""
    return _advice_split(1)


def li_questions() -> list[Question]:
    return [Question(f"li:{i}", q) for i, q in enumerate(_load("li_questions.json"))]
