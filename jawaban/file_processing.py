"""Small, bounded text extraction for the file-upload MVP."""

from io import BytesIO
import re
from typing import NamedTuple

from docx import Document
from pypdf import PdfReader

MAX_FILE_BYTES = 5 * 1024 * 1024
MAX_QUESTIONS = 10
MAX_EXTRACTED_CHARS = 15000
SUPPORTED_EXTENSIONS = {".pdf", ".docx", ".txt", ".md"}


class FileInputError(ValueError):
    def __init__(self, code: str, message: str, status_code: int = 422):
        self.code = code
        self.message = message
        self.status_code = status_code
        super().__init__(code)


def extract_text(filename: str, data: bytes) -> str:
    extension = "." + filename.rsplit(".", 1)[-1].lower() if "." in filename else ""
    if extension not in SUPPORTED_EXTENSIONS:
        raise FileInputError("unsupported_file_type", "الملفات المدعومة: PDF وDOCX وTXT وMD.", 415)
    if not data:
        raise FileInputError("file_unreadable", "الملف فارغ أو تعذّرت قراءته.")
    if len(data) > MAX_FILE_BYTES:
        raise FileInputError("file_too_large", "الحد الأقصى لحجم الملف 5 ميجابايت.", 413)
    try:
        if extension in {".txt", ".md"}:
            text = data.decode("utf-8-sig")
        elif extension == ".pdf":
            reader = PdfReader(BytesIO(data), strict=False)
            text = "\n\n".join(page.extract_text() or "" for page in reader.pages)
        else:
            document = Document(BytesIO(data))
            text = "\n".join(paragraph.text for paragraph in document.paragraphs)
    except Exception as exc:
        raise FileInputError("file_unreadable", "تعذّر استخراج النص من الملف.") from exc
    if not text.strip():
        raise FileInputError("file_unreadable", "لم يُعثر على نص قابل للقراءة في الملف.")
    if len(text) > MAX_EXTRACTED_CHARS:
        raise FileInputError("file_too_long", "النص المستخرج طويل جدًا لهذا الإصدار.")
    return text


_NUMBERED = re.compile(r"^(?:س(?:ؤال)?\s*)?[0-9٠-٩۰-۹]+[).:،-]\s*")
_OPTION_MARKER = r"(?:[-•]\s+)?(?:[أبجده]|هـ|[A-E])[).:：-]\s*"
_OPTION = re.compile(rf"^{_OPTION_MARKER}", re.IGNORECASE)
_ANSWER_KEY_PATTERN = (
    r"(?:(?:الإجابة\s+(?:النموذجية|الصحيحة)|مفتاح الإجابة|الحل النموذجي)\b"
    r"|(?:الإجابة|الإجابات|answer key|model answer|answer)\s*(?:[:：]|$))"
)
_ANSWER_KEY = re.compile(rf"^{_ANSWER_KEY_PATTERN}", re.IGNORECASE)
_OPTIONS_HEADER_PATTERN = r"(?:الخيارات|الاختيارات|خيارات الإجابة|choices|options)\s*(?:[:：]\s*|$)"
_OPTIONS_HEADER = re.compile(rf"^{_OPTIONS_HEADER_PATTERN}", re.IGNORECASE)
_INLINE_SECTION = re.compile(
    rf"(?<=[؟?.])[^\S\r\n]+(?={_OPTION_MARKER}|{_OPTIONS_HEADER_PATTERN}|{_ANSWER_KEY_PATTERN})",
    re.IGNORECASE,
)
_QUESTION_END = re.compile(r"[؟?]\s*$")


class AnswerChoice(NamedTuple):
    quote: str
    value: str


def question_parts(problem: str) -> tuple[str, list[AnswerChoice]]:
    """Extract the stem and choices. Keep the answer key outside the stem."""
    stem_lines = []
    choices = []
    in_choices = False
    for raw_line in problem.splitlines():
        for line in _INLINE_SECTION.split(raw_line.strip(), maxsplit=1):
            if _ANSWER_KEY.match(line):
                return "\n".join(stem_lines).strip(), choices
            header = _OPTIONS_HEADER.match(line)
            if header:
                in_choices = True
                line = line[header.end():]
            if not in_choices and not _OPTION.match(line):
                stem_lines.append(line)
                continue
            in_choices = True
            line = re.split(rf"\s+(?={_ANSWER_KEY_PATTERN})", line, maxsplit=1, flags=re.IGNORECASE)[0]
            if _OPTION.match(line):
                values = re.split(rf"\s+(?={_OPTION_MARKER})", line, flags=re.IGNORECASE)
            else:
                values = re.split(r"[,،;؛]", line)
            for value in values:
                quote = value.strip()
                if quote:
                    choices.append(AnswerChoice(quote, _OPTION.sub("", quote, count=1)))
    return "\n".join(stem_lines).strip(), choices


def _is_answer_line(line: str) -> bool:
    return bool(_OPTION.match(line) or _ANSWER_KEY.match(line) or _OPTIONS_HEADER.match(line))


def split_questions(text: str) -> list[str]:
    """Split numbered/blank-line questions; keep wrapped lines and answer options together."""
    questions: list[str] = []
    current: list[str] = []

    def flush() -> None:
        if current:
            question = "\n".join(current).strip()
            if question:
                questions.append(question)
            current.clear()

    lines = text.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    for index, raw_line in enumerate(lines):
        line = raw_line.strip()
        if not line:
            next_line = next((later.strip() for later in lines[index + 1:] if later.strip()), "")
            if current and _is_answer_line(next_line):
                continue
            flush()
            continue
        numbered = bool(_NUMBERED.match(line))
        if current and (numbered or (_QUESTION_END.search(current[-1]) and not _is_answer_line(line))):
            flush()
        if not current and numbered:
            line = _NUMBERED.sub("", line, count=1).strip()
        current.append(line)
    flush()
    if not questions:
        raise FileInputError("no_questions", "لم يُعثر على سؤال قابل للتحليل.")
    if len(questions) > MAX_QUESTIONS:
        raise FileInputError("too_many_questions", "الحد الأقصى 10 أسئلة لكل ملف.")
    if any(len(question) > 1000 for question in questions):
        raise FileInputError("question_too_long", "يتجاوز أحد الأسئلة حد 1000 حرف.")
    return questions
