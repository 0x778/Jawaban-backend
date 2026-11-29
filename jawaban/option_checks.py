"""Match answers already derived from the stem to the supplied choices."""

import re
import unicodedata
from decimal import Decimal

from .arithmetic import cardinal_word, normalize_digits
from .file_processing import AnswerChoice
from .schemas import Analysis, Interpretation

_NUMERIC_ANSWER = re.compile(r"^([+-]?[0-9]+(?:\.[0-9]+)?)(?:\s+(.+))?$")


def _normalize(value: str) -> str:
    text = unicodedata.normalize("NFC", normalize_digits(value))
    text = "".join(
        char for char in text
        if not ("\u064b" <= char <= "\u0652" or char in "\u0670\u0640")
    )
    return " ".join(text.casefold().strip(" .،؛").split())


def _numeric_value(value: str) -> tuple[Decimal, str] | None:
    if (cardinal := cardinal_word(value)) is not None:
        return Decimal(cardinal), ""
    match = _NUMERIC_ANSWER.fullmatch(value)
    if match:
        return Decimal(match[1]), match[2] or ""
    return None


def _matches(choice: AnswerChoice, reading: Interpretation) -> bool:
    if not reading.answer:
        return False
    value, answer = _normalize(choice.value), _normalize(reading.answer)
    if answer == value:
        return True
    expected, offered = _numeric_value(answer), _numeric_value(value)
    if expected is None or offered is None or expected[0] != offered[0]:
        return False
    unit = expected[1] or _normalize(reading.unit or "")
    return not offered[1] or bool(unit and unit.removesuffix("ا") == offered[1].removesuffix("ا"))


def answers_equivalent(left: Interpretation, right: Interpretation) -> bool:
    if left.answer is None or right.answer is None:
        return False
    left_answer, right_answer = _normalize(left.answer), _normalize(right.answer)
    left_number, right_number = _numeric_value(left_answer), _numeric_value(right_answer)
    if left_number is None or right_number is None:
        return left_answer == right_answer
    left_unit = left_number[1] or _normalize(left.unit or "")
    right_unit = right_number[1] or _normalize(right.unit or "")
    return left_number[0] == right_number[0] and (
        not left_unit or not right_unit or left_unit.removesuffix("ا") == right_unit.removesuffix("ا")
    )


def compare_choices(analysis: Analysis, choices: list[AnswerChoice]) -> Analysis:
    """Match options after classification, without changing the stem result."""
    for reading in analysis.interpretations:
        reading.option_quote = next((choice.quote for choice in choices if _matches(choice, reading)), None)
    return analysis
