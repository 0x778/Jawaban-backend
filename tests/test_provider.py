import asyncio
import json

import httpx
import pytest

from jawaban.provider import GroqProvider, ServiceError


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
        assert "المسألة" in body["messages"][1]["content"]
        return completion({
            "status": "missing_information", "ambiguous_phrase": None,
            "ambiguity_source": None, "interpretations": [], "missing_fact": "ثمن الدفتر",
            "clarification_question": "كم ثمن الدفتر؟", "explanation": "الثمن غير مذكور",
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
