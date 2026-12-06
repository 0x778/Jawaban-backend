import re
import unicodedata
from decimal import Decimal, InvalidOperation, localcontext
from .schemas import Step

_DIGITS = str.maketrans("٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹٫٬", "01234567890123456789.,")
_NUMBER = re.compile(r"[+-]?(?:[0-9]{1,9})(?:\.[0-9]{1,6})?\Z")
_TOKENS = re.compile(r"[0-9]+(?:\.[0-9]+)?")
_ARABIC_MARKS = re.compile(r"[\u0640\u064b-\u0652\u0670]")
_DUAL = re.compile(r"(?:[\u0621-\u064a]{3,}(?:ان|ين)|(?:[بل]?|من|عن|كلا|كلتا)هما)")
_CARDINALS = {
    "صفر": 0, "واحد": 1, "واحدا": 1, "واحدة": 1, "أحد": 1, "أحدا": 1, "إحدى": 1,
    "اثنان": 2, "اثنين": 2, "اثنتان": 2, "اثنتين": 2, "اثنا": 2, "اثني": 2, "اثنتا": 2, "اثنتي": 2,
    "ثلاثة": 3, "ثلاث": 3, "أربعة": 4, "اربعة": 4, "أربع": 4, "أربعا": 4,
    "خمسة": 5, "خمس": 5, "ستة": 6, "ست": 6, "سبعة": 7, "سبع": 7,
    "ثمانية": 8, "ثماني": 8, "ثمان": 8, "تسعة": 9, "تسع": 9, "عشرة": 10, "عشر": 10,
    "مئة": 100, "مائة": 100, "ألف": 1000,
}
for tens, stem in enumerate(("عشر", "ثلاث", "أربع", "خمس", "ست", "سبع", "ثمان", "تسع"), 2):
    _CARDINALS[stem + "ون"] = _CARDINALS[stem + "ين"] = tens * 10
_FRACTION_DENOMINATORS = {"نصف": 2, "ثلث": 3, "ربع": 4, "خمس": 5, "سدس": 6, "سبع": 7, "ثمن": 8, "تسع": 9, "عشر": 10}
MAX_ABS = Decimal("1000000000")

class VerificationError(ValueError):
    pass

def normalize_digits(value: str) -> str:
    return value.translate(_DIGITS)

def _word_form(value: str) -> str:
    return " ".join(_ARABIC_MARKS.sub("", unicodedata.normalize("NFC", value)).split())


def cardinal_word(value: str) -> int | None:
    word = _word_form(value)
    if word in _CARDINALS:
        return _CARDINALS[word]
    first, _, rest = word.partition(" ")
    units = _CARDINALS.get(first)
    if units is not None and 1 <= units <= 9:
        if rest in {"عشر", "عشرة"}:
            return 10 + units
        if rest.startswith("و") and (tens := _CARDINALS.get(rest[1:].strip())) in range(20, 100, 10):
            return units + tens
    return None


def _quoted_number_matches(quote: str, value: Decimal, *, divisor: bool) -> bool:
    word = _word_form(quote)
    if value in numeric_tokens(quote) or value == cardinal_word(word) or value == cardinal_word(word.rpartition(" ")[0]):
        return True
    if value == 2 and (_DUAL.fullmatch(word) or word in {"ضعف", "ضعفي", "ضاعف", "مضاعفة"}):
        return True
    denominator = _FRACTION_DENOMINATORS.get(word)
    return denominator is not None and (
        (divisor and value == denominator) or value == Decimal(1) / denominator
    )


def numeric_tokens(value: str) -> list[Decimal]:
    normalized = re.sub(r"(?<=[0-9]),(?=[0-9]{3}(?:[^0-9]|$))", "", normalize_digits(value))
    return [Decimal(x) for x in _TOKENS.findall(normalized)]

def number(value: str) -> Decimal:
    normalized = normalize_digits(value)
    if not _NUMBER.fullmatch(normalized):
        raise VerificationError("invalid numeric literal")
    try:
        result = Decimal(normalized)
    except InvalidOperation as exc:
        raise VerificationError("invalid numeric literal") from exc
    if not result.is_finite() or abs(result) > MAX_ABS:
        raise VerificationError("numeric bound exceeded")
    return result

def calculate(steps: list[Step], problem: str) -> str:
    if not 1 <= len(steps) <= 8:
        raise VerificationError("invalid step count")
    source_numbers = numeric_tokens(problem)
    values: list[Decimal] = []
    with localcontext() as ctx:
        ctx.prec = 28
        ctx.rounding = "ROUND_HALF_EVEN"
        for step in steps:
            operands = []
            for index, operand in enumerate((step.left, step.right)):
                if (operand.literal is None) == (operand.ref is None):
                    raise VerificationError("operand needs one source")
                if operand.literal is not None:
                    value = number(operand.literal)
                    quote = operand.literal_quote
                    if quote is not None:
                        if not quote.strip() or quote not in problem or not _quoted_number_matches(
                            quote, value, divisor=step.op == "divide" and index == 1,
                        ):
                            raise VerificationError("literal quote does not support its value")
                    elif value not in source_numbers and not (step.op == "percentage_of" and value == 100):
                        raise VerificationError("literal absent from problem")
                else:
                    if operand.literal_quote is not None:
                        raise VerificationError("step reference cannot carry a literal quote")
                    if isinstance(operand.ref, bool) or operand.ref < 0 or operand.ref >= len(values):
                        raise VerificationError("invalid step reference")
                    value = values[operand.ref]
                operands.append(value)
            left, right = operands
            if step.op == "add": result = left + right
            elif step.op == "subtract": result = left - right
            elif step.op == "multiply": result = left * right
            elif step.op == "divide":
                if right == 0: raise VerificationError("division by zero")
                result = left / right
            elif step.op == "percentage_of": result = left * right / Decimal(100)
            else: raise VerificationError("unknown operation")
            if not result.is_finite() or abs(result) > MAX_ABS:
                raise VerificationError("result out of bounds")
            values.append(result)
    answer = values[-1].quantize(Decimal("0.000001"))
    return format(answer, "f").rstrip("0").rstrip(".") if "." in format(answer, "f") else format(answer, "f")
