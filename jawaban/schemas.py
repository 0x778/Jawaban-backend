from typing import Literal
from pydantic import BaseModel, ConfigDict, Field

MAX_PROBLEM_LENGTH = 1000

class AnalyzeRequest(BaseModel):
    problem: str = Field(min_length=1, max_length=MAX_PROBLEM_LENGTH)

class RewriteRequest(AnalyzeRequest):
    intended_meaning: str = Field(min_length=1, max_length=500)

class RequestedQuantity(BaseModel):
    quantity: str | None
    applies_to: str | None
    scope: Literal["total", "per_unit", "other", "unspecified"]

class Interpretation(BaseModel):
    id: str
    meaning: str
    justification: str
    answer: str | None = None
    unit: str | None = None
    option_quote: str | None = None
    stem_quote: str | None = None
    target: RequestedQuantity | None = None

class Analysis(BaseModel):
    status: Literal["clear", "ambiguous", "missing_information", "unsupported"]
    ambiguous_phrase: str | None
    ambiguity_source: Literal["question", "answer_options"] | None = None
    interpretations: list[Interpretation]
    missing_fact: str | None
    clarification_question: str | None
    explanation: str

class RewriteResponse(BaseModel):
    rewritten_problem: str
    analysis: Analysis

class FileQuestion(BaseModel):
    number: int
    problem: str
    analysis: Analysis | None = None
    error_code: Literal["model_timeout", "model_rate_limited", "analysis_unavailable"] | None = None

class FileAnalysisResponse(BaseModel):
    filename: str
    total_questions: int
    clear_questions: int
    review_questions: int
    failed_questions: int = 0
    questions: list[FileQuestion]

class Operand(BaseModel):
    model_config = ConfigDict(extra="forbid")
    literal: str | None = None
    ref: int | None = None
    literal_quote: str | None = None

class Step(BaseModel):
    model_config = ConfigDict(extra="forbid")
    op: Literal["add", "subtract", "multiply", "divide", "percentage_of"]
    left: Operand
    right: Operand

class ProposedInterpretation(BaseModel):
    model_config = ConfigDict(extra="forbid")
    id: str
    meaning: str
    justification: str
    # Arithmetic is optional for questions whose answers are textual or use other reasoning.
    steps: list[Step] = Field(default_factory=list, max_length=8)
    answer: str | None = None
    unit: str | None = None
    option_quote: str | None = None

class ProposedAnalysis(BaseModel):
    model_config = ConfigDict(extra="forbid")
    status: Literal["clear", "ambiguous", "missing_information", "unsupported"]
    ambiguous_phrase: str | None
    ambiguity_source: Literal["question", "answer_options"] | None = None
    interpretations: list[ProposedInterpretation]
    missing_fact: str | None
    clarification_question: str | None
    explanation: str

class ProposedStemInterpretation(ProposedInterpretation):
    stem_quote: str
    target: RequestedQuantity
    contradicts_stem: bool
    intermediate_only: bool
    requires_calculation: bool

class ProposedStemAnalysis(BaseModel):
    model_config = ConfigDict(extra="forbid")
    requested_quote: str | None
    target: RequestedQuantity | None
    explicit_constraints: list[str]
    open_phrases: list[str]
    interpretations: list[ProposedStemInterpretation]
    status: Literal["clear", "ambiguous", "missing_information", "unsupported"]
    ambiguous_phrase: str | None
    ambiguity_source: Literal["question", "answer_options"] | None = None
    missing_fact: str | None
    clarification_question: str | None
    explanation: str

class AlternativeReview(BaseModel):
    ambiguous_phrase: str | None
    alternative: ProposedStemInterpretation | None

class ProposedRewrite(BaseModel):
    model_config = ConfigDict(extra="forbid")
    rewritten_problem: str
