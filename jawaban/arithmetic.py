import re
from decimal import Decimal, InvalidOperation, localcontext
from .schemas import Step

_DIGITS = str.maketrans("٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹٫٬", "01234567890123456789.,")
_NUMBER = re.compile(r"[+-]?(?:[0-9]{1,9})(?:\.[0-9]{1,6})?\Z")
_TOKENS = re.compile(r"[0-9]+(?:\.[0-9]+)?")
MAX_ABS = Decimal("1000000000")

class VerificationError(ValueError):
    pass

def normalize_digits(value: str) -> str:
    return value.translate(_DIGITS)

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
            for operand in (step.left, step.right):
                if (operand.literal is None) == (operand.ref is None):
                    raise VerificationError("operand needs one source")
                if operand.literal is not None:
                    value = number(operand.literal)
                    if value not in source_numbers and not (step.op == "percentage_of" and value == 100):
                        raise VerificationError("literal absent from problem")
                else:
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
