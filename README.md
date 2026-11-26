# جوابان backend

FastAPI backend for reviewing ambiguity in short Arabic educational questions across subjects, including mathematics, Arabic language, and chemistry. The model proposes interpretations and answers. For supported arithmetic steps, the server calculates the numeric answer itself.

## Setup

Python 3.11 or newer:

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -e '.[test]'
```

Set `GROQ_API_KEY` in the ignored backend `.env` file or server environment. Existing environment variables take precedence. `GROQ_MODEL` defaults to `openai/gpt-oss-120b`, `GROQ_REASONING_EFFORT` defaults to `medium`, and `GROQ_TIMEOUT_SECONDS` defaults to 60. `CORS_ORIGINS` is a comma-separated list of browser origins. An empty value disables cross-origin access. Keep the key on the server. See `.env.example` for all settings.

```bash
.venv/bin/uvicorn jawaban.main:app --reload
.venv/bin/python -m pytest -q
```

The API accepts at most 1,000 characters per problem and 500 per intended meaning. Blank input returns HTTP 422. OpenAPI docs are at `/docs`.

```bash
curl -s http://127.0.0.1:8000/health
curl -s http://127.0.0.1:8000/api/analyze -H 'Content-Type: application/json' -d '{"problem":"اشترت هند قميصًا بـ٨٠ ريالًا وحزامًا بـ٢٠ ريالًا بخصم ١٠٪. كم دفعت؟"}'
curl -s http://127.0.0.1:8000/api/rewrite -H 'Content-Type: application/json' -d '{"problem":"اشترت هند قميصًا بـ٨٠ ريالًا وحزامًا بـ٢٠ ريالًا بخصم ١٠٪. كم دفعت؟","intended_meaning":"الخصم على إجمالي الفاتورة"}'
curl -s http://127.0.0.1:8000/api/analyze -H 'Content-Type: application/json' -d '{"problem":"رأى أحمد عمرًا بعد أن عاد من السفر. من عاد من السفر؟"}'
curl -s http://127.0.0.1:8000/api/analyze -H 'Content-Type: application/json' -d '{"problem":"درست الماء وثاني أكسيد الكربون. ما صيغته الكيميائية؟"}'
curl -s http://127.0.0.1:8000/api/analyze-file -F 'file=@exam.txt'
```

`/api/analyze` returns `status`, `ambiguous_phrase`, `interpretations`, `missing_fact`, `clarification_question`, and `explanation`. Each interpretation includes `id`, `meaning`, `justification`, `answer`, and `unit`. `answer` is a decimal string for verified arithmetic, a model-proposed text answer for other subjects, or `null` when the question cannot be answered briefly. `/api/rewrite` returns `rewritten_problem` and a fresh `analysis` from the same pipeline. Model failures return a JSON `detail.code`: `model_timeout` (504), `model_rate_limited` (429), or `analysis_unavailable` (503). These are service errors, not classifications.

`/api/analyze-file` accepts multipart `file` with PDF (extractable text), DOCX, TXT, or MD up to 5 MiB. It splits numbered or blank-line-separated questions and analyzes at most 10 in order, with one question per Groq request. Results are returned together in the original order. It returns `filename`, `total_questions`, `clear_questions`, `review_questions`, `failed_questions`, and every question's `number`, `problem`, `analysis`, and `error_code`. If some questions fail, completed analyses are retained and the failed questions have `analysis: null` with an error code. If all questions fail, the endpoint returns a service error. Scanned PDFs need OCR before upload. File errors use stable `detail.code` values such as `unsupported_file_type`, `file_unreadable`, and `too_many_questions`. The frontend's same-origin Next.js routes forward requests to this API, so browser CORS configuration is unnecessary for the local two-server setup.

## Verification limits

Supported operations are addition, subtraction, multiplication, division, and percentage-of. Each calculation has 1–8 steps, with literals sourced from digits in the problem and references only to earlier steps. Arabic-Indic and Eastern Arabic-Indic digits are normalized for math. Literals and results are limited to absolute values of 1,000,000,000. Results use `Decimal` and round to six decimal places with `ROUND_HALF_EVEN` (the Decimal default); trailing zeros are removed. `percentage_of` computes `left × right ÷ 100`.

For ambiguous output, the quoted phrase must be an exact substring and the two meanings must differ. The model can mark `ambiguity_source` as `question` or `answer_options`. For answer-option ambiguity, both interpretations must cite exact option substrings in `option_quote`. Two distinct correct options may have the same computed value; one option with two readings must lead to different answers. A narrow deterministic check also catches duplicate correct choices for a single explicit arithmetic expression. For wording ambiguity without option quotes, two arithmetic readings must still yield different computed answers. Text answers and the linguistic or scientific plausibility of each reading are model judgments, not deterministically verified. The teacher sees the exact quote and both justifications. Rewrites are checked for retaining original numeric facts, adding numbers only if supplied in `intended_meaning`, and retaining at least 55% of original content words. This word-overlap check catches gross truncation; preservation of nonnumeric facts and units still needs teacher review. A missing fact must be explicitly supplied by the teacher before a rewrite can include its value. `unsupported` is reserved for text that cannot be treated as an understandable educational question, not for a particular school subject.

`examples/prompt_examples.json` contains fixed synthetic starter examples, pending teacher review. `examples/evaluation.json` is separate from the prompt and keeps ambiguous and clear variants together. No database or search index is needed.
