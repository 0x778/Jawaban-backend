from collections import Counter
import re
import unicodedata
from pydantic import ValidationError
from .arithmetic import VerificationError, calculate, numeric_tokens
from .provider import Provider, ServiceError
from .schemas import Analysis, FileQuestion, Interpretation, ProposedAnalysis, ProposedRewrite, MAX_PROBLEM_LENGTH
from .option_checks import duplicate_correct_options


_NUMBER_PREFIX_RE = re.compile(r"^(?:س(?:ؤال)?\s*)?[0-9٠-٩۰-۹]+[).:،-]\s*")

def _has_text(value: str | None) -> bool:
    return bool(value and value.strip())

def _content_words(value: str) -> Counter[str]:
    normalized = "".join(c for c in unicodedata.normalize("NFKD", value.lower()) if not unicodedata.combining(c))
    return Counter(word for word in re.findall(r"[^\W\d_]+", normalized) if len(word) >= 3)

def verify(proposed: ProposedAnalysis, problem: str) -> Analysis:
    status = proposed.status
    items = proposed.interpretations
    if not _has_text(proposed.explanation):
        raise VerificationError("explanation required")
    if status == "clear":
        if len(items) != 1 or proposed.ambiguous_phrase is not None or proposed.ambiguity_source is not None or proposed.missing_fact is not None or proposed.clarification_question is not None:
            raise VerificationError("invalid clear fields")
    elif status == "ambiguous":
        if len(items) != 2 or not _has_text(proposed.ambiguous_phrase) or proposed.ambiguous_phrase not in problem or proposed.missing_fact is not None or proposed.clarification_question is not None:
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
    result = []
    for item in items:
        if not all(_has_text(x) for x in (item.id, item.meaning, item.justification)):
            raise VerificationError("incomplete interpretation")
        if item.option_quote is not None and item.option_quote not in problem:
            raise VerificationError("option quote absent from problem")
        answer = calculate(item.steps, problem) if item.steps else (item.answer.strip() if _has_text(item.answer) else None)
        result.append(Interpretation(id=item.id, meaning=item.meaning, justification=item.justification,
                                     answer=answer, unit=item.unit, option_quote=item.option_quote))
    if status == "ambiguous" and (result[0].id == result[1].id or result[0].meaning.strip() == result[1].meaning.strip()):
        raise VerificationError("interpretations must differ")
    if status == "ambiguous" and proposed.ambiguity_source == "answer_options" and result[0].option_quote == result[1].option_quote and result[0].answer == result[1].answer:
        raise VerificationError("one ambiguous option needs two different answers")
    if status == "ambiguous" and proposed.ambiguity_source != "answer_options" and all(item.steps for item in items) and result[0].answer == result[1].answer:
        raise VerificationError("arithmetic interpretations must have different answers")
    return Analysis(status=status, ambiguous_phrase=proposed.ambiguous_phrase, ambiguity_source=proposed.ambiguity_source,
                    interpretations=result,
                    missing_fact=proposed.missing_fact, clarification_question=proposed.clarification_question,
                    explanation=proposed.explanation)

class AnalysisService:
    def __init__(self, provider: Provider):
        self.provider = provider

    async def analyze(self, problem: str) -> Analysis:
        checked_options = duplicate_correct_options(problem)
        if checked_options is not None:
            return checked_options
        for corrective in (False, True):
            try:
                proposed = await self.provider.analyze(problem, corrective=corrective)
                if not isinstance(proposed, ProposedAnalysis):
                    proposed = ProposedAnalysis.model_validate(proposed)
                return verify(proposed, problem)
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
