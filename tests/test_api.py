import pytest
from fastapi.testclient import TestClient
from jawaban.main import create_app
from jawaban.provider import ServiceError
from jawaban.service import AnalysisService

ORIGINAL = "اشترت هند قميصًا بـ٨٠ ريالًا وحزامًا بـ٢٠ ريالًا بخصم ١٠٪. كم دفعت؟"
REVISED = "اشترت هند قميصًا بـ٨٠ ريالًا وحزامًا بـ٢٠ ريالًا، ثم حصلت على خصم ١٠٪ من إجمالي الفاتورة. كم دفعت؟"

def lit(x): return {"literal": str(x)}
def ref(x): return {"ref": x}
def step(op, a, b): return {"op": op, "left": a, "right": b}
def item(id, meaning, steps): return {"id": id, "meaning": meaning, "justification": "يدعمه نص المسألة", "steps": steps, "unit": "ريال"}

def proposed(status, items=None, quote=None, fact=None, question=None):
    return {"status": status, "ambiguous_phrase": quote, "interpretations": items or [], "missing_fact": fact,
            "clarification_question": question, "explanation": "شرح موجز"}

def discount_ambiguous():
    total = step("add", lit("٨٠"), lit("٢٠"))
    return proposed("ambiguous", [
        item("whole", "الخصم على إجمالي الفاتورة", [total, step("percentage_of", ref(0), lit("١٠")), step("subtract", ref(0), ref(1))]),
        item("belt", "الخصم على الحزام فقط", [step("percentage_of", lit("٢٠"), lit("١٠")), step("subtract", lit("٢٠"), ref(0)), step("add", lit("٨٠"), ref(1))])], "بخصم ١٠٪")

def discount_clear():
    return proposed("clear", [item("whole", "الخصم على إجمالي الفاتورة", [step("add", lit("٨٠"), lit("٢٠")), step("percentage_of", ref(0), lit("١٠")), step("subtract", ref(0), ref(1))])])

class FakeProvider:
    def __init__(self, analyses=None, rewrites=None):
        self.analyses = list(analyses or [])
        self.rewrites = list(rewrites or [])
        self.analyze_calls = []
    async def analyze(self, problem, corrective=False):
        self.analyze_calls.append((problem, corrective))
        result = self.analyses.pop(0)
        if isinstance(result, Exception): raise result
        return result
    async def rewrite(self, problem, intended_meaning, corrective=False):
        result = self.rewrites.pop(0)
        if isinstance(result, Exception): raise result
        return result

def client(fake): return TestClient(create_app(AnalysisService(fake)))

def test_discount_both_answers_and_exact_quote():
    response = client(FakeProvider([discount_ambiguous()])).post("/api/analyze", json={"problem": ORIGINAL})
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "ambiguous"
    assert data["ambiguous_phrase"] == "بخصم ١٠٪"
    assert {x["answer"] for x in data["interpretations"]} == {"90", "98"}

def test_rewrite_reanalyzes_actual_text():
    fake = FakeProvider([discount_clear()], [{"rewritten_problem": REVISED}])
    response = client(fake).post("/api/rewrite", json={"problem": ORIGINAL, "intended_meaning": "الخصم على إجمالي الفاتورة"})
    assert response.status_code == 200
    assert response.json()["rewritten_problem"] == REVISED
    assert response.json()["analysis"]["status"] == "clear"
    assert response.json()["analysis"]["interpretations"][0]["answer"] == "90"
    assert fake.analyze_calls == [(REVISED, False)]

def test_clear_missing_unsupported():
    cases = [
        ("اشترت سارة ٣ أقلام، ثمن القلم ٢ ريال. كم دفعت؟", proposed("clear", [item("one", "ثلاثة أقلام", [step("multiply", lit("٣"), lit("٢"))])]), "clear"),
        ("اشترى خالد ٣ دفاتر. كم دفع؟", proposed("missing_information", fact="ثمن الدفتر الواحد", question="كم ثمن الدفتر الواحد؟"), "missing_information"),
        ("؟؟؟", proposed("unsupported"), "unsupported"),
    ]
    for problem, output, status in cases:
        response = client(FakeProvider([output])).post("/api/analyze", json={"problem": problem})
        assert response.status_code == 200
        assert response.json()["status"] == status
        if status == "missing_information": assert response.json()["interpretations"] == []

def test_invalid_quote_and_same_answers_retry_once():
    wrong_quote = discount_ambiguous(); wrong_quote["ambiguous_phrase"] = "خصم مجهول"
    same = discount_ambiguous(); same["interpretations"][1]["steps"] = same["interpretations"][0]["steps"]
    for bad in (wrong_quote, same):
        fake = FakeProvider([bad, bad])
        response = client(fake).post("/api/analyze", json={"problem": ORIGINAL})
        assert response.status_code == 503
        assert response.json()["detail"]["code"] == "analysis_unavailable"
        assert [x[1] for x in fake.analyze_calls] == [False, True]

def test_invalid_arithmetic_and_malformed_output():
    bad_division = proposed("clear", [item("x", "قسمة", [step("divide", lit("٨٠"), lit("٠"))])])
    bad_ref = proposed("clear", [item("x", "مرجع", [step("add", ref(0), lit("٢٠"))])])
    bad_op = proposed("clear", [item("x", "عملية", [step("power", lit("٨٠"), lit("٢٠"))])])
    for bad in (bad_division, bad_ref, bad_op, {"status": "clear"}):
        response = client(FakeProvider([bad, bad])).post("/api/analyze", json={"problem": ORIGINAL})
        assert response.status_code == 503

def test_timeout_quota_and_health():
    for code, http_code in (("model_timeout", 504), ("model_rate_limited", 429)):
        fake = FakeProvider([ServiceError(code)])
        api = client(fake)
        assert api.get("/health").json() == {"status": "ok"}
        response = api.post("/api/analyze", json={"problem": ORIGINAL})
        assert response.status_code == http_code
        assert response.json()["detail"]["code"] == code
        assert len(fake.analyze_calls) == 1

def test_validation_and_rewrite_numeric_guard():
    api = client(FakeProvider())
    assert api.post("/api/analyze", json={"problem": "  "}).status_code == 422
    assert api.post("/api/analyze", json={"problem": "س" * 1001}).status_code == 422
    changed = REVISED.replace("٨٠", "٨١")
    response = client(FakeProvider(rewrites=[{"rewritten_problem": changed}] * 2)).post(
        "/api/rewrite", json={"problem": ORIGINAL, "intended_meaning": "الخصم على إجمالي الفاتورة"})
    assert response.status_code == 503

def test_rewrite_exposes_remaining_ambiguity():
    fake = FakeProvider([discount_ambiguous()], [{"rewritten_problem": ORIGINAL}])
    response = client(fake).post("/api/rewrite", json={"problem": ORIGINAL, "intended_meaning": "الخصم على إجمالي الفاتورة"})
    assert response.status_code == 200
    assert response.json()["analysis"]["status"] == "ambiguous"

def test_missing_key_does_not_affect_health(monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    api = TestClient(create_app())
    assert api.get("/health").json() == {"status": "ok"}
    response = api.post("/api/analyze", json={"problem": ORIGINAL})
    assert response.status_code == 503
    assert response.json()["detail"]["code"] == "analysis_unavailable"

def test_arabic_number_normalization_and_rounding():
    from jawaban.arithmetic import calculate, numeric_tokens
    from jawaban.schemas import Step
    assert [str(x) for x in numeric_tokens("١٬٠٠٠ و ۱۲٫۵")] == ["1000", "12.5"]
    assert numeric_tokens("H₂O") == []
    steps = [Step.model_validate(step("divide", lit("١"), lit("٣")))]
    assert calculate(steps, "وزع ١ على ٣") == "0.333333"

def test_language_and_chemistry_questions():
    language = proposed("ambiguous", [
        {"id": "ahmad", "meaning": "أحمد عاد", "justification": "قد يعود الفاعل إلى أحمد", "answer": "أحمد", "steps": []},
        {"id": "omar", "meaning": "عمر عاد", "justification": "قد يعود الفاعل إلى عمر", "answer": "عمر", "steps": []},
    ], "عاد من السفر")
    response = client(FakeProvider([language])).post("/api/analyze", json={"problem": "رأى أحمد عمرًا بعد أن عاد من السفر. من عاد من السفر؟"})
    assert response.status_code == 200
    assert response.json()["status"] == "ambiguous"
    assert {x["answer"] for x in response.json()["interpretations"]} == {"أحمد", "عمر"}

    chemistry = proposed("clear", [{"id": "water", "meaning": "صيغة الماء", "justification": "الماء محدد", "answer": "H₂O", "steps": []}])
    response = client(FakeProvider([chemistry])).post("/api/analyze", json={"problem": "ما الصيغة الكيميائية للماء؟"})
    assert response.status_code == 200
    assert response.json()["interpretations"][0]["answer"] == "H₂O"

def test_textual_ambiguity_with_distinct_answers_and_rewrite():
    original = "قابلت سلمى ليلى بعد أن أنهت واجبها. من أنهت واجبها؟"
    revised = "بعد أن أنهت سلمى واجبها، قابلت ليلى. من أنهت واجبها؟"
    ambiguous = proposed("ambiguous", [
        {"id": "salma", "meaning": "سلمى أنهت واجبها", "justification": "مرجع ممكن", "answer": "سلمى", "steps": []},
        {"id": "layla", "meaning": "ليلى أنهت واجبها", "justification": "مرجع ممكن آخر", "answer": "ليلى", "steps": []},
    ], "بعد أن أنهت واجبها")
    clear = proposed("clear", [{"id": "salma", "meaning": "سلمى أنهت واجبها", "justification": "ذُكر الاسم صراحة", "answer": "سلمى", "steps": []}])
    fake = FakeProvider([ambiguous, clear], [{"rewritten_problem": revised}])
    api = client(fake)
    assert api.post("/api/analyze", json={"problem": original}).json()["status"] == "ambiguous"
    rewrite = api.post("/api/rewrite", json={"problem": original, "intended_meaning": "سلمى هي التي أنهت واجبها"})
    assert rewrite.status_code == 200
    assert rewrite.json()["analysis"]["status"] == "clear"
    assert rewrite.json()["analysis"]["interpretations"][0]["answer"] == "سلمى"

def test_rewrite_cannot_discard_nonnumeric_context():
    original = "رأى أحمد عمرًا بعد أن عاد من السفر. من عاد من السفر؟"
    fake = FakeProvider(rewrites=[{"rewritten_problem": "من عاد من السفر؟"}] * 2)
    response = client(fake).post("/api/rewrite", json={"problem": original, "intended_meaning": "أحمد عاد من السفر"})
    assert response.status_code == 503
    assert response.json()["detail"]["code"] == "analysis_unavailable"

def test_two_answer_choices_can_share_one_computed_value():
    from jawaban.arithmetic import VerificationError
    from jawaban.schemas import ProposedAnalysis
    from jawaban.service import verify
    problem = "ما ناتج ٢ + ٢؟\nأ) ٤\nب) ٤\nج) ٥"
    choices = proposed("ambiguous", [
        {"id": "a", "meaning": "الخيار أ صحيح", "justification": "٤ يساوي ناتج الجمع", "option_quote": "أ) ٤",
         "steps": [step("add", lit("٢"), lit("٢"))]},
        {"id": "b", "meaning": "الخيار ب صحيح", "justification": "٤ يساوي ناتج الجمع", "option_quote": "ب) ٤",
         "steps": [step("add", lit("٢"), lit("٢"))]},
    ], "أ) ٤")
    choices["ambiguity_source"] = "answer_options"
    result = verify(ProposedAnalysis.model_validate(choices), problem)
    assert result.ambiguity_source == "answer_options"
    assert [reading.answer for reading in result.interpretations] == ["4", "4"]
    assert [reading.option_quote for reading in result.interpretations] == ["أ) ٤", "ب) ٤"]

    wrong_quote = {**choices, "interpretations": [dict(choice) for choice in choices["interpretations"]]}
    wrong_quote["interpretations"][1]["option_quote"] = "د) ٤"
    with pytest.raises(VerificationError):
        verify(ProposedAnalysis.model_validate(wrong_quote), problem)

def test_duplicate_correct_choices_do_not_change_stem_classification():
    problem = "ما ناتج ٢ + ٢؟\nأ) ٤\nب) أربعة\nج) ٥"
    fake = FakeProvider([proposed("clear", [item("sum", "جمع العددين", [step("add", lit("٢"), lit("٢"))])])])
    response = client(fake).post("/api/analyze", json={"problem": problem})
    assert response.status_code == 200
    assert response.json()["status"] == "clear"
    assert response.json()["ambiguity_source"] is None
    assert [item["answer"] for item in response.json()["interpretations"]] == ["4"]
    assert fake.analyze_calls == [("ما ناتج ٢ + ٢؟", False)]

    multi_select = "اختر جميع الخيارات الصحيحة لناتج ٢ + ٢:\nأ) ٤\nب) أربعة\nج) ٥"
    fake = FakeProvider([proposed("clear", [{"id": "all", "meaning": "اختيار كل الصحيح", "justification": "السؤال يجيز تعدد الخيارات", "answer": "أ وب", "steps": []}])])
    response = client(fake).post("/api/analyze", json={"problem": multi_select})
    assert response.status_code == 200
    assert response.json()["status"] == "clear"
    assert len(fake.analyze_calls) == 1

def test_one_answer_choice_can_have_two_readings():
    from jawaban.arithmetic import VerificationError
    from jawaban.schemas import ProposedAnalysis
    from jawaban.service import verify

    problem = "أي كلمة تصف الجو؟\nأ) بارد أو معتدل\nب) حار"
    readings = proposed("ambiguous", [
        {"id": "cold", "meaning": "الخيار يقصد باردًا", "justification": "يذكر بارد صراحة", "answer": "بارد", "option_quote": "أ) بارد أو معتدل", "steps": []},
        {"id": "mild", "meaning": "الخيار يقصد معتدلًا", "justification": "يذكر معتدل صراحة", "answer": "معتدل", "option_quote": "أ) بارد أو معتدل", "steps": []},
    ], "أ) بارد أو معتدل")
    readings["ambiguity_source"] = "answer_options"
    result = verify(ProposedAnalysis.model_validate(readings), problem)
    assert [item.answer for item in result.interpretations] == ["بارد", "معتدل"]

    readings["interpretations"][1]["answer"] = "بارد"
    with pytest.raises(VerificationError):
        verify(ProposedAnalysis.model_validate(readings), problem)
