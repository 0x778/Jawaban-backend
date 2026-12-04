import os
from pathlib import Path
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from pydantic import field_validator
from .provider import GroqProvider, GeminiProvider, Provider, ServiceError
from .schemas import Analysis, AnalyzeRequest, RewriteRequest, RewriteResponse, FileAnalysisResponse
from .service import AnalysisService
from .file_processing import MAX_FILE_BYTES, FileInputError, extract_text, split_questions

load_dotenv(Path(__file__).resolve().parent.parent / ".env", override=False)

class ValidAnalyzeRequest(AnalyzeRequest):
    @field_validator("problem")
    @classmethod
    def nonblank(cls, value: str) -> str:
        if not value.strip(): raise ValueError("problem must not be blank")
        return value

class ValidRewriteRequest(RewriteRequest):
    @field_validator("problem", "intended_meaning")
    @classmethod
    def nonblank(cls, value: str) -> str:
        if not value.strip(): raise ValueError("field must not be blank")
        return value

def get_default_provider() -> Provider:
    provider_type = os.getenv("LLM_PROVIDER", "").strip().lower()
    gemini_key = os.getenv("GEMINI_API_KEY", "").strip() or os.getenv("GOOGLE_API_KEY", "").strip()
    if provider_type == "gemini" or (gemini_key and provider_type != "groq"):
        return GeminiProvider()
    return GroqProvider()

def create_app(service: AnalysisService | None = None) -> FastAPI:
    app = FastAPI(title="Jawaban API", version="0.1.0")
    app.state.service = service or AnalysisService(get_default_provider())
    origins = [x.strip() for x in os.getenv("CORS_ORIGINS", "").split(",") if x.strip()]
    if origins:
        app.add_middleware(CORSMiddleware, allow_origins=origins, allow_methods=["GET", "POST"], allow_headers=["Content-Type"])

    @app.get("/health")
    async def health():
        return {"status": "ok"}

    @app.post("/api/analyze", response_model=Analysis)
    async def analyze(request: ValidAnalyzeRequest):
        try:
            return await app.state.service.analyze(request.problem)
        except ServiceError as exc:
            raise HTTPException(status_code=503 if exc.code == "analysis_unavailable" else 429 if exc.code == "model_rate_limited" else 504,
                                detail={"code": exc.code, "message": "تعذّر إكمال الطلب الآن."}) from None

    @app.post("/api/rewrite", response_model=RewriteResponse)
    async def rewrite(request: ValidRewriteRequest):
        try:
            revised, analysis = await app.state.service.rewrite(request.problem, request.intended_meaning)
            return RewriteResponse(rewritten_problem=revised, analysis=analysis)
        except ServiceError as exc:
            raise HTTPException(status_code=503 if exc.code == "analysis_unavailable" else 429 if exc.code == "model_rate_limited" else 504,
                                detail={"code": exc.code, "message": "تعذّر إكمال الطلب الآن."}) from None

    @app.post("/api/analyze-file", response_model=FileAnalysisResponse)
    async def analyze_file(file: UploadFile = File(...)):
        try:
            data = await file.read(MAX_FILE_BYTES + 1)
            problems = split_questions(extract_text(file.filename or "", data))
        except FileInputError as exc:
            raise HTTPException(status_code=exc.status_code, detail={"code": exc.code, "message": exc.message}) from None
        finally:
            await file.close()

        questions = await app.state.service.analyze_file(problems)
        failed = sum(question.analysis is None for question in questions)
        if failed == len(questions):
            code = questions[0].error_code or "analysis_unavailable"
            raise HTTPException(status_code=503 if code == "analysis_unavailable" else 429 if code == "model_rate_limited" else 504,
                                detail={"code": code, "message": "تعذّر إكمال الطلب الآن."}) from None
        clear = sum(question.analysis is not None and question.analysis.status == "clear" for question in questions)
        return FileAnalysisResponse(filename=file.filename or "", total_questions=len(questions),
                                    clear_questions=clear, review_questions=len(questions) - clear - failed,
                                    failed_questions=failed, questions=questions)
    return app

app = create_app()
