from io import BytesIO
import json

import httpx
from docx import Document
from fastapi.testclient import TestClient

from jawaban.main import create_app
from jawaban.file_processing import split_questions
from jawaban.provider import GroqProvider, ServiceError
from jawaban.service import AnalysisService


def analysis(status: str):
    if status == "clear":
        interpretations = [{"id": "one", "meaning": "سؤال واضح", "justification": "النص محدد", "answer": "نعم", "steps": []}]
    else:
        interpretations = []
    return {"status": status, "ambiguous_phrase": None, "interpretations": interpretations,
            "missing_fact": "حقيقة ناقصة" if status == "missing_information" else None,
            "clarification_question": "ما الحقيقة الناقصة؟" if status == "missing_information" else None,
            "explanation": "شرح"}


class Fake:
    def __init__(self, outputs):
        self.outputs = list(outputs)
        self.problems = []

    async def analyze(self, problem, corrective=False):
        self.problems.append(problem)
        result = self.outputs.pop(0)
        if isinstance(result, Exception):
            raise result
        return result


def test_txt_upload_returns_all_questions_and_counts():
    fake = Fake([analysis("clear"), analysis("missing_information")])
    api = TestClient(create_app(AnalysisService(fake)))
    body = "1. ما الصيغة الكيميائية للماء؟\n2. اشترت سارة دفترًا. كم دفعت؟".encode()
    response = api.post("/api/analyze-file", files={"file": ("exam.txt", body, "text/plain")})
    assert response.status_code == 200
    data = response.json()
    assert data["total_questions"] == 2
    assert data["clear_questions"] == 1
    assert data["review_questions"] == 1
    assert len(data["questions"]) == 2
    assert len(fake.problems) == 2


def test_docx_upload_and_file_errors():
    document = Document()
    document.add_paragraph("ما الصيغة الكيميائية للماء؟")
    buffer = BytesIO()
    document.save(buffer)
    api = TestClient(create_app(AnalysisService(Fake([analysis("clear")]))))
    response = api.post("/api/analyze-file", files={"file": ("exam.docx", buffer.getvalue())})
    assert response.status_code == 200
    assert response.json()["questions"][0]["problem"] == "ما الصيغة الكيميائية للماء؟"

    for filename, body, expected_code, status_code in [
        ("exam.png", b"image", "unsupported_file_type", 415),
        ("exam.pdf", b"not a pdf", "file_unreadable", 422),
        ("exam.txt", b"x" * (5 * 1024 * 1024 + 1), "file_too_large", 413),
    ]:
        result = api.post("/api/analyze-file", files={"file": (filename, body)})
        assert result.status_code == status_code
        assert result.json()["detail"]["code"] == expected_code


def test_file_model_error_is_not_a_classification():
    api = TestClient(create_app(AnalysisService(Fake([ServiceError("model_rate_limited")]))))
    response = api.post("/api/analyze-file", files={"file": ("exam.txt", "ما الصيغة الكيميائية للماء؟".encode())})
    assert response.status_code == 429
    assert response.json()["detail"]["code"] == "model_rate_limited"


def test_file_continues_after_a_question_times_out():
    fake = Fake([analysis("clear"), ServiceError("model_timeout"), analysis("missing_information")])
    api = TestClient(create_app(AnalysisService(fake)))
    body = "\n".join(f"{i}. ما صيغة الماء؟" for i in range(1, 4)).encode()
    response = api.post("/api/analyze-file", files={"file": ("exam.txt", body, "text/plain")})
    assert response.status_code == 200
    result = response.json()
    assert result["clear_questions"] == 1
    assert result["review_questions"] == 1
    assert result["failed_questions"] == 1
    assert result["questions"][1]["analysis"] is None
    assert result["questions"][1]["error_code"] == "model_timeout"
    assert result["questions"][2]["analysis"]["status"] == "missing_information"


def test_upload_sends_one_question_per_request_in_order(monkeypatch):
    calls = []

    def handler(request):
        payload = json.loads(request.content)
        schema_name = payload["response_format"]["json_schema"]["name"]
        if schema_name == "AlternativeReview":
            data = json.loads(payload["messages"][1]["content"])
            assert data["stem"] == calls[-1]
            return httpx.Response(200, json={"choices": [{
                "finish_reason": "stop",
                "message": {"content": '{"ambiguous_phrase":null,"alternative":null}'},
            }]})
        assert schema_name == "ProposedStemAnalysis"
        problem = payload["messages"][1]["content"]
        assert isinstance(problem, str)
        calls.append(problem)
        result = analysis("clear")
        result["explanation"] = problem
        target = {"quantity": "الصيغة الكيميائية", "applies_to": "الماء", "scope": "other"}
        result.update(target=target, requested_quote="ما الصيغة الكيميائية للماء؟", explicit_constraints=[], open_phrases=[])
        result["interpretations"][0].update(
            target=target, stem_quote="للماء", contradicts_stem=False, intermediate_only=False,
            requires_calculation=False,
        )
        return httpx.Response(200, json={"choices": [{
            "finish_reason": "stop",
            "message": {"content": json.dumps(result, ensure_ascii=False)},
        }]})

    monkeypatch.setenv("GROQ_API_KEY", "test-key")
    provider = GroqProvider(transport=httpx.MockTransport(handler))
    api = TestClient(create_app(AnalysisService(provider)))
    problems = [f"{i}. ما الصيغة الكيميائية للماء؟" for i in range(1, 11)]
    response = api.post("/api/analyze-file", files={"file": ("exam.txt", "\n".join(problems).encode())})
    assert response.status_code == 200
    result = response.json()
    assert calls == problems
    assert result["clear_questions"] == 10
    assert result["failed_questions"] == 0
    assert [question["number"] for question in result["questions"]] == list(range(1, 11))
    assert [question["analysis"]["explanation"] for question in result["questions"]] == problems


def test_upload_retries_only_the_question_that_failed_verification():
    invalid = analysis("clear")
    invalid["interpretations"][0]["option_quote"] = "أ) عبارة غير موجودة"
    fake = Fake([analysis("clear"), invalid, analysis("clear")])
    api = TestClient(create_app(AnalysisService(fake)))
    problems = ["1. ما صيغة الماء؟", "2. ما جمع كتاب؟"]
    response = api.post("/api/analyze-file", files={"file": ("exam.txt", "\n".join(problems).encode())})
    assert response.status_code == 200
    assert response.json()["clear_questions"] == 2
    assert fake.problems == [*problems, problems[1]]


def test_choices_and_answer_key_stay_with_the_question():
    text = "1. ما ناتج ٢ + ٢؟\n\nالخيارات:\nأ) ٤\nب) أربعة\nالإجابة النموذجية: أ\n\n2. ما صيغة الماء؟"
    questions = split_questions(text)
    assert len(questions) == 2
    assert "ب) أربعة" in questions[0]
    assert "الإجابة النموذجية: أ" in questions[0]
    assert questions[1].startswith("2.")
