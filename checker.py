"""Claude (Anthropic): сверка OCR по изображению и проверка домашнего задания."""
from __future__ import annotations

import base64

import anthropic

from ocr import OCRResult
from subjects import SCALES, SUBJECT_RULES
from utils import extract_json, shrink_for_claude

MODELS = {
    "claude-sonnet-5-5": "Claude Sonnet 5.5 — баланс скорости и качества (рекомендуется)",
    "claude-opus-5-5": "Claude Opus 5.5 — максимальная точность для тяжёлого почерка",
    "claude-haiku-5-5": "Claude Haiku 5.5 — быстро и дёшево",
}
DEFAULT_MODEL = "claude-sonnet-5-5"

KZ_LETTERS = "Ә ә, Ғ ғ, Қ қ, Ң ң, Ө ө, Ұ ұ, Ү ү, Һ һ, І і"

LANG_NAME = {"kk": "казахском (қазақ тілінде)", "ru": "русском"}
WORK_LANG = {
    "auto": "казахском и/или русском (возможна смесь)",
    "kk": "казахском",
    "ru": "русском",
}


def _client(api_key: str) -> anthropic.Anthropic:
    return anthropic.Anthropic(api_key=api_key, max_retries=3, timeout=180)


def _img_block(jpeg: bytes) -> dict:
    return {
        "type": "image",
        "source": {
            "type": "base64",
            "media_type": "image/jpeg",
            "data": base64.b64encode(shrink_for_claude(jpeg)).decode(),
        },
    }


def _text_of(msg) -> str:
    return "".join(b.text for b in msg.content if getattr(b, "type", "") == "text")


# ------------------------------------------------------------ распознавание ----
RECOGNIZE_SYSTEM = f"""Ты — эксперт по распознаванию рукописного текста на кириллице,
особенно школьных тетрадей на казахском и русском языках.
Казахские буквы: {KZ_LETTERS}. Типичные ошибки OCR: ұ→у, ү→у, і→i/и, қ→к, ғ→г, ң→н, ө→о, ә→а/э, һ→h.
Правила:
1. Главный источник — САМО ИЗОБРАЖЕНИЕ. Результаты OCR — подсказки, они могут ошибаться.
2. Восстанавливай слова по контексту языка и предмета, но НЕ исправляй ошибки ученика
   (если ученик написал слово с ошибкой — сохрани ошибку как есть, это важно для проверки).
3. Неразборчивое слово/символ — пиши [?] или слово[?] если уверенность низкая. Ничего не выдумывай.
4. Сохраняй строки, нумерацию заданий, формулы (x², H₂O, √, ≠, ≤), дроби пиши как a/b.
5. Зачёркнутое ученик не считает ответом — пропускай его или пиши ~~текст~~.
Выведи ТОЛЬКО итоговый текст страницы, без комментариев."""


def recognize_page(
    api_key: str,
    model: str,
    image: bytes,
    ocr_results: list[OCRResult],
    subject_name: str,
    work_lang: str,
) -> str:
    hints = []
    for r in ocr_results:
        if r.ok:
            conf = f", средняя уверенность {r.confidence:.0%}" if r.confidence else ""
            low = ", ".join(r.low_conf_words[:40])
            low_s = f"\nСомнительные слова: {low}" if low else ""
            hints.append(f"### {r.engine}{conf}{low_s}\n```\n{r.text.strip()}\n```")
    hints_text = (
        "\n\n".join(hints)
        if hints
        else "Результатов OCR нет — распознай текст напрямую по изображению."
    )
    user = (
        f"Предмет: {subject_name}. Язык работы: {WORK_LANG.get(work_lang, WORK_LANG['auto'])}.\n\n"
        f"Результаты OCR-систем:\n{hints_text}\n\n"
        "Сверь их с изображением и выдай точный текст, написанный учеником."
    )
    msg = _client(api_key).messages.create(
        model=model,
        max_tokens=4096,
        temperature=0,
        system=RECOGNIZE_SYSTEM,
        messages=[{"role": "user", "content": [_img_block(image), {"type": "text", "text": user}]}],
    )
    return _text_of(msg).strip()


# ---------------------------------------------------------------- проверка ----
CHECK_SYSTEM = """Ты — опытный, доброжелательный учитель школы Республики Казахстан.
Проверяешь домашнюю работу ученика, распознанную с рукописи. Будь точен и справедлив.
Важно: текст получен через OCR; пометки [?] — неразборчивые места, за них НЕ снижай оценку,
а если ошибка похожа на артефакт распознавания (а не ученика) — отметь тип «возможно, OCR».
Отвечай СТРОГО одним JSON-объектом без текста вокруг."""

JSON_SCHEMA = """{
  "grade": <число>,
  "max_grade": <число>,
  "summary": "<2–4 предложения: общий вывод>",
  "errors": [
    {"fragment": "<что написал ученик>",
     "type": "<тип ошибки: орфография / вычисление / факт / ...>",
     "explanation": "<почему это ошибка + правило>",
     "correction": "<как правильно>"}
  ],
  "strengths": ["<что сделано хорошо>"],
  "recommendations": ["<что повторить/как улучшить>"],
  "corrected_text": "<полностью исправленный вариант работы>"
}"""


def check_homework(
    api_key: str,
    model: str,
    text: str,
    subject_key: str,
    subject_name: str,
    ui_lang: str,
    work_lang: str,
    scale: str,
    grade_level: int,
    task: str = "",
    images: list[bytes] | None = None,
) -> tuple[dict | None, str]:
    sc = SCALES[scale]
    task_part = f"\nУСЛОВИЕ ЗАДАНИЯ:\n{task.strip()}\n" if task.strip() else (
        "\nУсловие не дано — определи задание по самой работе.\n"
    )
    user = f"""{SUBJECT_RULES[subject_key]}

Класс: {grade_level}. Язык работы: {WORK_LANG.get(work_lang, WORK_LANG['auto'])}.
Оценивание: {sc['desc']}; max_grade = {sc['max']}.
{task_part}
РАБОТА УЧЕНИКА (распознанный текст):
\"\"\"
{text.strip()}
\"\"\"

Весь отчёт (summary, explanation, strengths, recommendations, type) пиши на {LANG_NAME[ui_lang]} языке.
Поля "fragment" и "corrected_text" — на языке самой работы.
Формат ответа:
{JSON_SCHEMA}"""

    content: list = []
    for img in (images or [])[:5]:  # изображение помогает проверить формулы/рисунки
        content.append(_img_block(img))
    content.append({"type": "text", "text": user})

    msg = _client(api_key).messages.create(
        model=model,
        max_tokens=8000,
        temperature=0.2,
        system=CHECK_SYSTEM,
        messages=[{"role": "user", "content": content}],
    )
    raw = _text_of(msg)
    data = extract_json(raw)
    if data is not None:
        data.setdefault("max_grade", sc["max"])
        for k in ("errors", "strengths", "recommendations"):
            if not isinstance(data.get(k), list):
                data[k] = []
    return data, raw


def test_anthropic(api_key: str, model: str) -> tuple[bool, str]:
    try:
        msg = _client(api_key).messages.create(
            model=model, max_tokens=10, messages=[{"role": "user", "content": "Ping"}]
        )
        return True, f"{model}: OK ({_text_of(msg)[:20]!r})"
    except anthropic.AuthenticationError:
        return False, "Invalid API key (401)"
    except anthropic.NotFoundError:
        return False, f"Model not found: {model}"
    except anthropic.APIError as e:
        return False, f"{e.__class__.__name__}: {str(e)[:200]}"
    except Exception as e:  # сеть и прочее
        return False, f"{e.__class__.__name__}: {str(e)[:200]}"
