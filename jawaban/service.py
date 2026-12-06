from collections import Counter
import re
import unicodedata
from pydantic import ValidationError
from .arithmetic import VerificationError, calculate, numeric_tokens
from .file_processing import question_parts
from .provider import Provider, ServiceError
from .schemas import (
    Analysis, FileQuestion, Interpretation, ProposedAnalysis, ProposedInterpretation, ProposedRewrite,
    ProposedStemAnalysis, RequestedQuantity, MAX_PROBLEM_LENGTH,
)
from .option_checks import answers_equivalent, compare_choices


_NUMBER_PREFIX_RE = re.compile(r"^(?:س(?:ؤال)?\s*)?[0-9٠-٩۰-۹]+[).:،-]\s*")
_DIACRITICS_RE = re.compile(r"[\u0640\u064b-\u0652\u0670]")


def _has_text(value: str | None) -> bool:
    return bool(value and value.strip())


_ALIF_MAP = str.maketrans("أإآىة", "ااايه")


def _norm_quote(value: str) -> str:
    text = unicodedata.normalize("NFC", value)
    text = _DIACRITICS_RE.sub("", text).translate(_ALIF_MAP).strip(" .،؛…")
    return " ".join(text.split())


def _quote_in_stem(quote: str, stem: str) -> bool:
    """Match verbatim substrings, allowing minor whitespace/diacritic variations."""
    if not quote or not quote.strip():
        return False
    if quote in stem:
        return True
    norm_q = _norm_quote(quote)
    return len(norm_q) >= 2 and norm_q in _norm_quote(stem)

def _content_words(value: str) -> Counter[str]:
    normalized = "".join(c for c in unicodedata.normalize("NFKD", value.lower()) if not unicodedata.combining(c))
    return Counter(word for word in re.findall(r"[^\W\d_]+", normalized) if len(word) >= 3)

def _evaluate_reading(item: ProposedInterpretation, problem: str) -> Interpretation:
    if not all(_has_text(value) for value in (item.id, item.meaning, item.justification)):
        raise VerificationError("incomplete interpretation")
    if item.option_quote is not None and item.option_quote not in problem:
        raise VerificationError("option quote absent from problem")
    answer = calculate(item.steps, problem) if item.steps else (item.answer.strip() if _has_text(item.answer) else None)
    return Interpretation(id=item.id, meaning=item.meaning, justification=item.justification,
                          answer=answer, unit=item.unit, option_quote=item.option_quote)


def _validated_analysis(
    proposed: ProposedAnalysis | ProposedStemAnalysis, problem: str, result: list[Interpretation],
) -> Analysis:
    status = proposed.status
    items = proposed.interpretations
    if not _has_text(proposed.explanation):
        raise VerificationError("explanation required")
    if status == "clear":
        if len(items) != 1 or proposed.ambiguous_phrase is not None or proposed.ambiguity_source is not None or proposed.missing_fact is not None or proposed.clarification_question is not None:
            raise VerificationError("invalid clear fields")
    elif status == "ambiguous":
        if len(items) != 2 or not _has_text(proposed.ambiguous_phrase) or not _quote_in_stem(proposed.ambiguous_phrase, problem) or proposed.missing_fact is not None or proposed.clarification_question is not None:
            raise VerificationError("invalid ambiguity fields")
        if proposed.ambiguity_source == "answer_options":
            if not all(_has_text(item.option_quote) and item.option_quote in problem for item in items):
                raise VerificationError("answer-option ambiguity needs exact option quotes")
    elif status == "missing_information":
        if items or proposed.ambiguous_phrase is not None or proposed.ambiguity_source is not None or not _has_text(proposed.missing_fact) or not _has_text(proposed.clarification_question):
            raise VerificationError("invalid missing information fields")
    elif status == "unsupported":
        if items or proposed.ambiguous_phrase is not None or proposed.ambiguity_source is not None or proposed.missing_fact is not None or proposed.clarification_question is not None:
            raise VerificationError("invalid unsupported fields")
    if status == "ambiguous" and (result[0].id == result[1].id or result[0].meaning.strip() == result[1].meaning.strip()):
        raise VerificationError("interpretations must differ")
    if status == "ambiguous" and proposed.ambiguity_source == "answer_options" and result[0].option_quote == result[1].option_quote and result[0].answer == result[1].answer:
        raise VerificationError("one ambiguous option needs two different answers")
    if status == "ambiguous" and proposed.ambiguity_source != "answer_options":
        if not all(item.answer is not None for item in result) or answers_equivalent(*result):
            raise VerificationError("stem ambiguity requires different final answers")
    return Analysis(status=status, ambiguous_phrase=proposed.ambiguous_phrase, ambiguity_source=proposed.ambiguity_source,
                    interpretations=result,
                    missing_fact=proposed.missing_fact, clarification_question=proposed.clarification_question,
                    explanation=proposed.explanation)

def verify(proposed: ProposedAnalysis | ProposedStemAnalysis, problem: str) -> Analysis:
    return _validated_analysis(proposed, problem, [_evaluate_reading(item, problem) for item in proposed.interpretations])


def _same_target(requested: RequestedQuantity, candidate: RequestedQuantity) -> bool:
    def normalize(value: str) -> str:
        return " ".join(unicodedata.normalize("NFKC", value).casefold().split())

    for fixed, resolved in ((requested.quantity, candidate.quantity), (requested.applies_to, candidate.applies_to)):
        if not resolved or not normalize(resolved):
            return False
        if fixed is not None and normalize(fixed) != normalize(resolved):
            return False
    return candidate.scope != "unspecified" and (requested.scope == "unspecified" or requested.scope == candidate.scope)


def verify_stem(proposed: ProposedStemAnalysis, stem: str, *, corrective: bool = False) -> Analysis:
    if proposed.ambiguity_source == "answer_options":
        raise VerificationError("stem analysis cannot classify answer choices")
    if corrective:
        valid_constraints = [c for c in proposed.explicit_constraints if _quote_in_stem(c, stem)]
        valid_open = [o for o in proposed.open_phrases if _quote_in_stem(o, stem)]
        if len(valid_constraints) != len(proposed.explicit_constraints) or len(valid_open) != len(proposed.open_phrases):
            proposed = proposed.model_copy(update={"explicit_constraints": valid_constraints, "open_phrases": valid_open})
    elif any(not _quote_in_stem(quote, stem) for quote in (*proposed.explicit_constraints, *proposed.open_phrases)):
        raise VerificationError("constraints and open phrases need verbatim stem quotes")
    if proposed.status in {"missing_information", "unsupported"}:
        return verify(proposed, stem)

    target = proposed.target
    quote = proposed.requested_quote
    if target is None or any(value is not None and not value.strip() for value in (target.quantity, target.applies_to)):
        raise VerificationError("requested target must name fixed fields and leave unresolved fields null")
    if not quote or not _quote_in_stem(quote, stem):
        raise VerificationError("requested quantity needs a verbatim stem quote")

    readings = [
        item for item in proposed.interpretations
        if _quote_in_stem(item.stem_quote, stem)
        and not item.contradicts_stem and not item.intermediate_only
        and item.option_quote is None and _same_target(target, item.target)
    ]
    if not 1 <= len(readings) <= 2:
        raise VerificationError("expected one or two grounded readings")
    if len(readings) == 1 and proposed.open_phrases and proposed.status == "clear" and not corrective:
        raise VerificationError("test the alternative for each open phrase before returning clear")

    verified = []
    for item in readings:
        if item.requires_calculation and not item.steps:
            raise VerificationError("a calculated answer needs executable steps")
        reading = _evaluate_reading(item, stem)
        if not reading.answer:
            raise VerificationError("grounded reading needs a final answer")
        reading.stem_quote = item.stem_quote
        reading.target = item.target
        verified.append(reading)

    if len(verified) == 2 and answers_equivalent(*verified):
        readings = readings[:1]
        verified = verified[:1]
    updates = {"interpretations": readings}
    if len(readings) == 1:
        updates.update(status="clear", ambiguous_phrase=None, ambiguity_source=None)
        if proposed.status != "clear" or len(proposed.interpretations) != 1:
            updates["explanation"] = readings[0].justification
    else:
        updates.update(status="ambiguous", ambiguity_source="question")
    return _validated_analysis(proposed.model_copy(update=updates), stem, verified)


class AnalysisService:
    def __init__(self, provider: Provider):
        self.provider = provider

    async def _review_clear(self, proposed: ProposedStemAnalysis, stem: str, analysis: Analysis) -> Analysis:
        reviewer = getattr(self.provider, "find_alternative", None)
        if reviewer is None or proposed.target is None:
            return analysis
        accepted = analysis.interpretations[0]
        original = next(item for item in proposed.interpretations if item.id == accepted.id)
        try:
            review = await reviewer(stem, accepted, proposed.target)
            if review.ambiguous_phrase is not None and review.alternative is not None:
                challenged = proposed.model_copy(update={
                    "status": "ambiguous",
                    "ambiguity_source": "question",
                    "ambiguous_phrase": review.ambiguous_phrase,
                    "interpretations": [original, review.alternative],
                    "explanation": "يدعم المتن قراءتين تؤديان إلى جوابين مختلفين.",
                })
                result = verify_stem(challenged, stem)
                if result.status == "ambiguous":
                    return result
        except (ServiceError, ValueError):
            # A failed review does not discard an already verified stem answer.
            pass
        return analysis

    async def analyze(self, problem: str) -> Analysis:
        stem, choices = question_parts(problem)
        for corrective in (False, True):
            try:
                proposed = await self.provider.analyze(stem, corrective=corrective)
                if isinstance(proposed, ProposedStemAnalysis):
                    analysis = verify_stem(proposed, stem, corrective=corrective)
                    if analysis.status == "clear":
                        analysis = await self._review_clear(proposed, stem, analysis)
                else:
                    if not isinstance(proposed, ProposedAnalysis):
                        proposed = ProposedAnalysis.model_validate(proposed)
                    if proposed.ambiguity_source == "answer_options":
                        raise VerificationError("stem analysis cannot classify answer choices")
                    analysis = verify(proposed, stem)
                return compare_choices(analysis, choices)
            except (ValueError, ValidationError, VerificationError):
                if corrective:
                    raise ServiceError("analysis_unavailable")
        raise ServiceError("analysis_unavailable")

    async def analyze_file(self, problems: list[str]) -> list[FileQuestion]:
        questions = []
        for number, problem in enumerate(problems, 1):
            try:
                analysis = await self.analyze(problem)
                result = FileQuestion(number=number, problem=problem, analysis=analysis)
            except ServiceError as exc:
                result = FileQuestion(number=number, problem=problem, error_code=exc.code)
            questions.append(result)
        return questions

    async def rewrite(self, problem: str, intended_meaning: str):
        clean_problem = _NUMBER_PREFIX_RE.sub("", problem).strip()
        for corrective in (False, True):
            try:
                proposed = await self.provider.rewrite(problem, intended_meaning, corrective=corrective)
                if not isinstance(proposed, ProposedRewrite):
                    proposed = ProposedRewrite.model_validate(proposed)
                revised = proposed.rewritten_problem.strip()
                clean_revised = _NUMBER_PREFIX_RE.sub("", revised).strip()
                if not revised or len(revised) > MAX_PROBLEM_LENGTH:
                    raise VerificationError("invalid rewrite length")
                original_numbers = Counter(numeric_tokens(clean_problem))
                revised_numbers = Counter(numeric_tokens(clean_revised))
                allowed_numbers = Counter(numeric_tokens(intended_meaning))
                if original_numbers - revised_numbers or revised_numbers - original_numbers - allowed_numbers:
                    raise VerificationError("rewrite changed numeric facts")
                original_words = _content_words(clean_problem)
                revised_words = _content_words(clean_revised)
                if original_words and sum((original_words & revised_words).values()) / sum(original_words.values()) < 0.55:
                    raise VerificationError("rewrite discarded context")
                return revised, await self.analyze(clean_revised)
            except (ValueError, ValidationError, VerificationError):
                if corrective:
                    raise ServiceError("analysis_unavailable")
        raise ServiceError("analysis_unavailable")
