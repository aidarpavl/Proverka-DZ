"""Вспомогательные функции: обработка изображений, PDF, разбор JSON."""
from __future__ import annotations

import io
import json
import re

from PIL import Image, ImageEnhance, ImageOps

MAX_SIDE = 3000          # Google/Azure хорошо работают до ~3–4 тыс. px
CLAUDE_MAX_SIDE = 1568   # оптимальный размер для Claude Vision
JPEG_QUALITY = 90


def load_images(uploaded_files) -> list[bytes]:
    """Превращает загруженные файлы (JPG/PNG/HEIC*/PDF) в список JPEG-байтов по страницам."""
    pages: list[bytes] = []
    for f in uploaded_files:
        data = f.getvalue()
        name = (getattr(f, "name", "") or "").lower()
        if name.endswith(".pdf") or data[:4] == b"%PDF":
            pages.extend(pdf_to_images(data))
        else:
            pages.append(preprocess(data))
    return pages


def pdf_to_images(data: bytes, scale: float = 2.5) -> list[bytes]:
    import pypdfium2 as pdfium

    out = []
    pdf = pdfium.PdfDocument(data)
    try:
        for i in range(len(pdf)):
            pil = pdf[i].render(scale=scale).to_pil()
            out.append(preprocess_pil(pil))
    finally:
        pdf.close()
    return out


def preprocess(data: bytes) -> bytes:
    img = Image.open(io.BytesIO(data))
    return preprocess_pil(img)


def preprocess_pil(img: Image.Image, max_side: int = MAX_SIDE, enhance: bool = True) -> bytes:
    """EXIF-поворот, RGB, уменьшение, лёгкое усиление контраста/резкости для рукописи."""
    img = ImageOps.exif_transpose(img)
    if img.mode != "RGB":
        img = img.convert("RGB")
    img.thumbnail((max_side, max_side), Image.LANCZOS)
    if enhance:
        img = ImageOps.autocontrast(img, cutoff=1)
        img = ImageEnhance.Contrast(img).enhance(1.25)
        img = ImageEnhance.Sharpness(img).enhance(1.4)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=JPEG_QUALITY, optimize=True)
    return buf.getvalue()


def shrink_for_claude(jpeg: bytes) -> bytes:
    img = Image.open(io.BytesIO(jpeg))
    if max(img.size) <= CLAUDE_MAX_SIDE:
        return jpeg
    img.thumbnail((CLAUDE_MAX_SIDE, CLAUDE_MAX_SIDE), Image.LANCZOS)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=JPEG_QUALITY)
    return buf.getvalue()


def extract_json(text: str) -> dict | None:
    """Достаёт JSON-объект из ответа модели (с ```json``` или без)."""
    if not text:
        return None
    m = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.S)
    candidates = [m.group(1)] if m else []
    start, end = text.find("{"), text.rfind("}")
    if start != -1 and end > start:
        candidates.append(text[start : end + 1])
    for c in candidates:
        try:
            obj = json.loads(c)
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            continue
    return None


def mask_key(key: str) -> str:
    if not key:
        return ""
    return key[:4] + "…" + key[-4:] if len(key) > 10 else "••••"
