import asyncio
import json

import httpx
import pytest
from fastapi.testclient import TestClient

from jawaban.main import create_app
from jawaban.provider import GroqProvider, ServiceError
from jawaban.service import AnalysisService


def configured(monkeypatch, handler):
    monkeypatch.setenv("GROQ_API_KEY", "test-key")
    monkeypatch.delenv("GROQ_MODEL", raising=False)
    return GroqProvider(transport=httpx.MockTransport(handler))


def completion(content, finish_reason="stop"):
    return httpx.Response(200, json={"choices": [{
        "finish_reason": finish_reason,
        "message": {"content": json.dumps(content, ensure_ascii=False)},
    }]})


def test_groq_analysis_request_and_response(monkeypatch):
    def handler(request):
        assert str(request.url) == "https://api.groq.com/openai/v1/chat/completions"
        assert request.headers["authorization"] == "Bearer test-key"
        body = json.loads(request.content)
        assert body["model"] == "openai/gpt-oss-120b"
        assert body["include_reasoning"] is False
        assert body["response_format"]["type"] == "json_schema"
        format_options = body["response_format"]["json_schema"]
        assert format_options["strict"] is True
        schema = format_options["schema"]
        for obj in (schema, *schema["$defs"].values()):
            assert obj["additionalProperties"] is False
            assert set(obj["required"]) == set(obj["properties"])
        assert body["messages"][1]["content"] == "اشترى خالد ٣ دفاتر. كم دفع؟"
        return completion({
            "status": "missing_information", "ambiguous_phrase": None,
            "ambiguity_source": None, "interpretations": [], "missing_fact": "ثمن الدفتر",
            "clarification_question": "كم ثمن الدفتر؟", "explanation": "الثمن غير مذكور",
            "target": None, "requested_quote": None, "explicit_constraints": [], "open_phrases": [],
        })

    provider = configured(monkeypatch, handler)
    result = asyncio.run(provider.analyze("اشترى خالد ٣ دفاتر. كم دفع؟"))
    assert result.status == "missing_information"


def test_groq_rewrite_response(monkeypatch):
    provider = configured(monkeypatch, lambda request: completion({"rewritten_problem": "سؤال واضح"}))
    result = asyncio.run(provider.rewrite("سؤال", "المقصود"))
    assert result.rewritten_problem == "سؤال واضح"


def test_groq_error_mapping_and_invalid_output(monkeypatch):
    for status, code in [(429, "model_rate_limited"), (504, "model_timeout"), (401, "analysis_unavailable")]:
        provider = configured(monkeypatch, lambda request: httpx.Response(status))
        with pytest.raises(ServiceError) as exc:
            asyncio.run(provider.analyze("سؤال"))
        assert exc.value.code == code
    provider = configured(monkeypatch, lambda request: completion({"status": "clear"}))
    with pytest.raises(ValueError):
        asyncio.run(provider.analyze("سؤال"))
    provider = configured(monkeypatch, lambda request: completion({"rewritten_problem": "سؤال"}, "length"))
    with pytest.raises(ValueError):
        asyncio.run(provider.rewrite("سؤال", "المقصود"))
    provider = configured(monkeypatch, lambda request: (_ for _ in ()).throw(httpx.ReadTimeout("timeout")))
    with pytest.raises(ServiceError) as exc:
        asyncio.run(provider.analyze("سؤال"))
    assert exc.value.code == "model_timeout"


def test_groq_retries_after_provider_delay(monkeypatch):
    from unittest.mock import AsyncMock

    sleep = AsyncMock()
    monkeypatch.setattr("jawaban.provider.asyncio.sleep", sleep)
    replies = iter([
        httpx.Response(429, headers={"Retry-After": "2"}),
        completion({"rewritten_problem": "سؤال واضح"}),
    ])
    provider = configured(monkeypatch, lambda request: next(replies))

    result = asyncio.run(provider.rewrite("سؤال", "المقصود"))
    assert result.rewritten_problem == "سؤال واضح"
    sleep.assert_awaited_once_with(2)


def stem_reading(identifier, target, quote, answer, meaning, *, intermediate=False, contradicts=False, steps=()):
    return {
        "id": identifier, "meaning": meaning, "answer": answer, "justification": meaning,
        "target": target, "stem_quote": quote, "contradicts_stem": contradicts,
        "intermediate_only": intermediate, "requires_calculation": bool(steps),
        "steps": list(steps), "unit": None, "option_quote": None,
    }


def literal(value, quote=None):
    return {"literal": str(value), "literal_quote": quote}


def step(op, left, right):
    return {"op": op, "left": left, "right": right}


def analyze_multiple_choice(
    monkeypatch, stem, choices, model_key, quote, target, readings, requested_quote, constraints, *, alternative=None,
):
    def handler(request):
        payload = json.loads(request.content)
        if payload["response_format"]["json_schema"]["name"] == "AlternativeReview":
            review_data = json.loads(payload["messages"][1]["content"])
            assert review_data["stem"] == stem
            assert set(review_data) == {"stem", "requested_target", "proposed_reading"}
            return completion({"ambiguous_phrase": quote if alternative else None, "alternative": alternative})
        assert payload["messages"][1]["content"] == stem
        return completion({
            "status": "clear" if alternative else "ambiguous",
            "ambiguous_phrase": None if alternative else quote,
            "ambiguity_source": None if alternative else "question",
            "target": target, "requested_quote": requested_quote, "interpretations": readings,
            "explicit_constraints": constraints, "open_phrases": [] if alternative else [quote],
            "missing_fact": None, "clarification_question": None, "explanation": "تحليل المتن",
        })

    app = create_app(AnalysisService(configured(monkeypatch, handler)))
    problem = f"{stem}\nالخيارات: {choices}\nالإجابة النموذجية: {model_key}"
    response = TestClient(app).post("/api/analyze", json={"problem": problem})
    assert response.status_code == 200
    return response.json()


@pytest.mark.parametrize("choices", ["20, 60, 80", "7, 80, 42"])
def test_q6_total_rejects_per_person_and_transport_subtotal(monkeypatch, choices):
    stem = "دفع كل واحد من أربعة أصدقاء ١٥ ريالًا للنقل و٥ ريالات للدخول. كم دفع الأربعة معًا؟"
    target = {"quantity": "المبلغ المدفوع للنقل والدخول", "applies_to": "الأصدقاء الأربعة", "scope": "total"}
    per_person = step("add", literal(15), literal(5))
    readings = [
        stem_reading("per_person", {**target, "scope": "per_unit"}, "كل واحد", "20", "تكلفة الفرد"),
        stem_reading("transport", target, "١٥ ريالًا للنقل", "60", "مجموع النقل فقط", intermediate=True),
        stem_reading("total", target, "الأربعة معًا", "20", "أربعة أضعاف مجموع ١٥ و٥",
                     steps=[per_person, step("multiply", {"ref": 0}, literal(4, "أربعة"))]),
    ]
    result = analyze_multiple_choice(
        monkeypatch, stem, choices, "80", "كل واحد", target, readings, "كم دفع الأربعة معًا؟",
        ["كل واحد من أربعة أصدقاء", "١٥ ريالًا للنقل و٥ ريالات للدخول"],
    )
    assert result["status"] == "clear"
    assert result["ambiguous_phrase"] is None
    assert [(item["answer"], item["option_quote"], item["stem_quote"]) for item in result["interpretations"]] == [
        ("80", "80", "الأربعة معًا"),
    ]


@pytest.mark.parametrize("choices", ["120, 60, 40", "60, 210, 120"])
def test_q9_hourly_rate_scope_keeps_both_totals_for_the_two_workers(monkeypatch, choices):
    stem = "استأجر صاحب متجر عاملين لمدة ثلاث ساعات بأجرة ٢٠ ريالًا للساعة. كم يدفع لهما معًا؟"
    target = {"quantity": "المبلغ الذي يدفعه صاحب المتجر", "applies_to": "العاملان", "scope": "total"}
    quote = "بأجرة ٢٠ ريالًا للساعة"
    base = step("multiply", literal(20), literal(3, "ثلاث ساعات"))
    each = stem_reading("each", target, quote, None, "٢٠ ريالًا لكل عامل في الساعة لمدة ثلاث ساعات",
                        steps=[base, step("multiply", {"ref": 0}, literal(2, "عاملين"))])
    joint = stem_reading("joint", target, quote, None, "٢٠ ريالًا للاثنين في الساعة لمدة ثلاث ساعات", steps=[base])
    result = analyze_multiple_choice(
        monkeypatch, stem, choices, "120", quote, target, [each], "كم يدفع لهما معًا؟",
        ["لمدة ثلاث ساعات", "كم يدفع لهما معًا؟"], alternative=joint,
    )
    assert result["status"] == "ambiguous"
    assert result["ambiguity_source"] == "question"
    assert {item["answer"] for item in result["interpretations"]} == {"60", "120"}
    assert all(
        item["target"] == target and item["stem_quote"] == quote and item["option_quote"] == item["answer"]
        for item in result["interpretations"]
    )


def test_ticket_total_rejects_per_student_cost_and_equivalent_methods(monkeypatch):
    stem = "اشترى ٣ طلاب تذكرتين لكل طالب بسعر ٧ دنانير للتذكرة. ما ثمن جميع التذاكر؟"
    target = {"quantity": "ثمن التذاكر", "applies_to": "الطلاب الثلاثة", "scope": "total"}
    quote = "تذكرتين لكل طالب"
    readings = [
        stem_reading("one", {**target, "scope": "per_unit"}, quote, "14", "ثمن تذاكر طالب واحد"),
        stem_reading("tickets_first", target, quote, None, "أحسب عدد جميع التذاكر ثم أضرب في ثمن الواحدة",
                     steps=[step("multiply", literal(3), literal(2, "تذكرتين")),
                            step("multiply", {"ref": 0}, literal(7))]),
        stem_reading("cost_first", target, quote, None, "أحسب تكلفة طالب واحد ثم أضرب في عدد الطلاب",
                     steps=[step("multiply", literal(7), literal(2, "تذكرتين")),
                            step("multiply", {"ref": 0}, literal(3))]),
    ]
    result = analyze_multiple_choice(
        monkeypatch, stem, "14, 21, 42", "42", quote, target, readings, "ما ثمن جميع التذاكر؟", [quote],
    )
    assert result["status"] == "clear"
    assert [item["answer"] for item in result["interpretations"]] == ["42"]


@pytest.mark.parametrize("choices", ["140, 280, 35", "280, 160, 140"])
def test_rate_scope_is_independent_of_distractors_for_other_rates(monkeypatch, choices):
    stem = "عمل فنيان ٤ ساعات مقابل ٣٥ دينارًا في الساعة. كم بلغ أجرهما الإجمالي؟"
    target = {"quantity": "الأجر", "applies_to": "الفنيان", "scope": "total"}
    quote = "مقابل ٣٥ دينارًا في الساعة"
    base = step("multiply", literal(35), literal(4))
    readings = [
        stem_reading("joint", target, quote, None, "المعدل للفريق في الساعة", steps=[base]),
        stem_reading("each", target, quote, None, "المعدل لكل فني في الساعة",
                     steps=[base, step("multiply", {"ref": 0}, literal(2, "فنيان"))]),
    ]
    result = analyze_multiple_choice(
        monkeypatch, stem, choices, "280", quote, target, readings, "كم بلغ أجرهما الإجمالي؟", ["٤ ساعات"],
    )
    assert result["status"] == "ambiguous"
    assert {item["answer"] for item in result["interpretations"]} == {"140", "280"}


@pytest.mark.parametrize("choices", ["سوداء، خضراء، زرقاء", "خضراء، حمراء، سوداء"])
def test_open_referent_can_resolve_differently_per_reading(monkeypatch, choices):
    stem = "سلّمت ندى سارة حقيبتها. حقيبة ندى سوداء وحقيبة سارة خضراء. ما لون الحقيبة التي تسلمتها سارة؟"
    target = {"quantity": "لون الحقيبة", "applies_to": None, "scope": "other"}
    readings = [
        stem_reading("nada", {**target, "applies_to": "حقيبة ندى"}, "حقيبتها", "سوداء", "الضمير يعود إلى ندى"),
        stem_reading("sara", {**target, "applies_to": "حقيبة سارة"}, "حقيبتها", "خضراء", "الضمير يعود إلى سارة"),
        stem_reading("blue", {**target, "applies_to": "حقيبة ندى"}, "حقيبة ندى سوداء", "زرقاء", "لون مخالف للنص",
                     contradicts=True),
    ]
    result = analyze_multiple_choice(
        monkeypatch, stem, choices, "سوداء", "حقيبتها", target, readings, "ما لون الحقيبة التي تسلمتها سارة؟",
        ["حقيبة ندى سوداء", "حقيبة سارة خضراء"],
    )
    assert result["status"] == "ambiguous"
    assert {(item["target"]["applies_to"], item["answer"]) for item in result["interpretations"]} == {
        ("حقيبة ندى", "سوداء"), ("حقيبة سارة", "خضراء"),
    }


def test_gemini_falls_back_on_rate_limit_and_cools_down_model(monkeypatch):
    from jawaban.provider import GeminiProvider

    monkeypatch.setenv("GEMINI_API_KEY", "test-gemini-key")
    monkeypatch.setenv("GEMINI_MODEL", "gemini-3.5-flash")
    monkeypatch.setenv("GEMINI_FALLBACK_MODELS", "gemini-3.5-flash-lite,gemini-3.1-flash-lite")
    monkeypatch.delenv("GROQ_API_KEY", raising=False)

    models_called = []

    def handler(request):
        payload = json.loads(request.content)
        models_called.append(payload["model"])
        if payload["model"] == "gemini-3.5-flash":
            return httpx.Response(429, json={"error": {"code": 429}})
        return completion({"rewritten_problem": "سؤال واضح"})

    provider = GeminiProvider(transport=httpx.MockTransport(handler))
    first = asyncio.run(provider.rewrite("2. سؤال", "المقصود"))
    second = asyncio.run(provider.rewrite("3. سؤال", "المقصود"))
    assert first.rewritten_problem == "سؤال واضح"
    assert second.rewritten_problem == "سؤال واضح"
    # Second call skips cooled-down gemini-3.5-flash and goes straight to gemini-3.5-flash-lite
    assert models_called == ["gemini-3.5-flash", "gemini-3.5-flash-lite", "gemini-3.5-flash-lite"]


def test_corrective_verify_stem_tolerates_diacritics_and_open_phrases(monkeypatch):
    from jawaban.schemas import ProposedStemAnalysis
    from jawaban.service import verify_stem

    stem = "دفع كل واحد من أربعة أصدقاء ١٥ ريالًا للنقل."
    target = {"quantity": "المبلغ", "applies_to": "الأصدقاء", "scope": "total"}
    proposed = ProposedStemAnalysis.model_validate({
        "requested_quote": "دفع كل واحد من اربعة اصدقاء",
        "target": target,
        "explicit_constraints": ["١٥ ريالا للنقل"],
        "open_phrases": ["كل واحد"],
        "interpretations": [
            stem_reading("total", target, "١٥ ريالا للنقل", "60", "حساب الإجمالي",
                         steps=[step("multiply", literal(15), literal(4, "أربعة"))]),
        ],
        "status": "clear",
        "ambiguous_phrase": None,
        "ambiguity_source": None,
        "missing_fact": None,
        "clarification_question": None,
        "explanation": "سؤال واضح",
    })
    res = verify_stem(proposed, stem, corrective=True)
    assert res.status == "clear"
    assert res.interpretations[0].answer == "60"
