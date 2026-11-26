"""A narrow deterministic check for duplicate correct arithmetic choices."""

import re
from decimal import Decimal, InvalidOperation

from .arithmetic import VerificationError, calculate, normalize_digits, numeric_tokens
from .schemas import Analysis, Interpretation, Operand, Step

_OPTION = re.compile(r"^(أ|ب|ج|د|هـ|ه|A|B|C|D)[).:-]\s*(.+)$", re.IGNORECASE)
_EXPRESSION = re.compile(r"([0-9]+(?:\.[0-9]+)?)\s*([+\-×*÷/])\s*([0-9]+(?:\.[0-9]+)?)")
_WORDS = {
    "صفر": 0, "واحد": 1, "واحدة": 1, "اثنان": 2, "اثنين": 2,
    "اثنتان": 2, "اثنتين": 2, "ثلاثة": 3, "ثلاث": 3,
    "أربعة": 4, "اربعة": 4, "أربع": 4, "خمسة": 5, "خمس": 5,
    "ستة": 6, "ست": 6, "سبعة": 7, "سبع": 7,
    "ثمانية": 8, "ثمان": 8, "تسعة": 9, "تسع": 9, "عشرة": 10, "عشر": 10,
}
_OPERATIONS = {"+": "add", "-": "subtract", "×": "multiply", "*": "multiply", "÷": "divide", "/": "divide"}


def _choice_number(value: str) -> Decimal | None:
    cleaned = normalize_digits(value).strip().strip(".، ")
    if cleaned in _WORDS:
        return Decimal(_WORDS[cleaned])
    if not re.fullmatch(r"[0-9]+(?:\.[0-9]+)?", cleaned):
        return None
    try:
        return Decimal(cleaned)
    except InvalidOperation:
        return None


def duplicate_correct_options(problem: str) -> Analysis | None:
    """Recognize two equivalent correct choices for one explicit binary expression."""
    if re.search(r"اختر\s+(?:جميع|كل)|(?:حدّد|حدد)\s+(?:جميع|كل)", problem):
        return None
    choices: list[tuple[str, str, str]] = []
    stem_lines: list[str] = []
    for raw_line in problem.splitlines():
        line = raw_line.strip()
        match = _OPTION.match(line)
        if match:
            choices.append((match.group(1), match.group(2), line))
        elif not choices:
            stem_lines.append(line)
    if len(choices) < 2:
        return None
    stem = "\n".join(stem_lines)
    stem = re.sub(r"^\s*(?:س(?:ؤال)?\s*)?[0-9٠-٩۰-۹]+[).:-]\s*", "", stem)
    normalized = normalize_digits(stem)
    matches = list(_EXPRESSION.finditer(normalized))
    if len(matches) != 1 or len(numeric_tokens(stem)) != 2:
        return None
    left, operator, right = matches[0].groups()
    try:
        step = Step(op=_OPERATIONS[operator], left=Operand(literal=left), right=Operand(literal=right))
        answer = calculate([step], problem)
    except (VerificationError, ValueError):
        return None
    correct = [(label, quote) for label, value, quote in choices if _choice_number(value) == Decimal(answer)]
    if len(correct) != 2:
        return None
    interpretations = [
        Interpretation(id=label, meaning=f"الخيار {label} صحيح", justification=f"قيمة هذا الخيار تساوي ناتج {left} {operator} {right}.",
                       answer=answer, option_quote=quote)
        for label, quote in correct
    ]
    return Analysis(status="ambiguous", ambiguous_phrase=correct[0][1], ambiguity_source="answer_options",
                    interpretations=interpretations, missing_fact=None, clarification_question=None,
                    explanation="طلب السؤال إجابة واحدة، لكن خيارين منفصلين يمثلان القيمة الصحيحة نفسها.")
