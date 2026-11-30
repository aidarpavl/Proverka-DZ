"""OCR-движки: Google Cloud Vision API и Azure AI Document Intelligence (через REST)."""
from __future__ import annotations

import base64
import io
import time
from dataclasses import dataclass, field

import requests
from PIL import Image

TIMEOUT = 60
LOW_CONF = 0.75  # слова ниже этого порога считаются сомнительными

LANG_HINTS = {
    "auto": ["kk", "ru"],
    "kk": ["kk", "ru"],
    "ru": ["ru", "kk"],
    "en": ["en", "ru", "kk"],
}


@dataclass
class OCRResult:
    engine: str
    text: str = ""
    confidence: float | None = None          # средняя уверенность 0..1
    low_conf_words: list[str] = field(default_factory=list)
    handwritten: bool | None = None
    error: str | None = None

    @property
    def ok(self) -> bool:
        return self.error is None and bool(self.text.strip())


def _safe_error(resp: requests.Response) -> str:
    try:
        j = resp.json()
        msg = (j.get("error") or {}).get("message") or str(j)[:300]
    except ValueError:
        msg = resp.text[:300]
    return f"HTTP {resp.status_code}: {msg}"


# ---------------------------------------------------------------- Google ----
GOOGLE_URL = "https://vision.googleapis.com/v1/images:annotate"
_SA_TOKENS: dict[str, object] = {}


def _google_auth(cred) -> tuple[dict, dict]:
    """cred — строка API-ключа или dict сервисного аккаунта → (params, headers)."""
    if isinstance(cred, str):
        return {"key": cred.strip()}, {}
    # сервисный аккаунт: получаем OAuth-токен через google-auth
    from google.auth.transport.requests import Request
    from google.oauth2 import service_account

    email = cred.get("client_email", "")
    creds = _SA_TOKENS.get(email)
    if creds is None:
        info = dict(cred)
        info["private_key"] = str(info["private_key"]).replace("\\n", "\n")
        creds = service_account.Credentials.from_service_account_info(
            info, scopes=["https://www.googleapis.com/auth/cloud-platform"]
        )
        _SA_TOKENS[email] = creds
    if not creds.valid:
        creds.refresh(Request())
    return {}, {"Authorization": f"Bearer {creds.token}"}


def google_vision(image: bytes, api_key, lang: str = "auto") -> OCRResult:
    res = OCRResult(engine="Google Cloud Vision")
    body = {
        "requests": [
            {
                "image": {"content": base64.b64encode(image).decode()},
                "features": [{"type": "DOCUMENT_TEXT_DETECTION"}],
                "imageContext": {"languageHints": LANG_HINTS.get(lang, ["kk", "ru"])},
            }
        ]
    }
    try:
        params, headers = _google_auth(api_key)
    except ImportError:
        res.error = "google-auth not installed (pip install google-auth)"
        return res
    except Exception as e:
        res.error = f"Service account: {e.__class__.__name__}: {str(e)[:200]}"
        return res
    try:
        r = requests.post(GOOGLE_URL, params=params, headers=headers, json=body, timeout=TIMEOUT)
    except requests.RequestException as e:
        res.error = f"Network: {e.__class__.__name__}"
        return res
    if r.status_code != 200:
        res.error = _safe_error(r)
        return res
    resp = (r.json().get("responses") or [{}])[0]
    if "error" in resp:
        res.error = resp["error"].get("message", "unknown error")
        return res
    fta = resp.get("fullTextAnnotation") or {}
    res.text = fta.get("text", "")
    confs, low = [], []
    for page in fta.get("pages", []):
        for block in page.get("blocks", []):
            for para in block.get("paragraphs", []):
                for word in para.get("words", []):
                    c = word.get("confidence")
                    w = "".join(s.get("text", "") for s in word.get("symbols", []))
                    if c is not None:
                        confs.append(c)
                        if c < LOW_CONF and w.strip():
                            low.append(w)
    res.confidence = sum(confs) / len(confs) if confs else None
    res.low_conf_words = low
    return res


def test_google(api_key) -> tuple[bool, str]:
    img = Image.new("RGB", (200, 60), "white")
    buf = io.BytesIO()
    img.save(buf, format="JPEG")
    r = google_vision(buf.getvalue(), api_key)
    if r.error:
        return False, r.error
    return True, "Cloud Vision API OK"


# ----------------------------------------------------------------- Azure ----
AZURE_PATHS = [
    # новый API Document Intelligence
    ("documentintelligence/documentModels/prebuilt-read", "2024-11-30"),
    # старые ресурсы Form Recognizer
    ("formrecognizer/documentModels/prebuilt-read", "2023-07-31"),
]


def _azure_headers(key: str, binary: bool = False) -> dict:
    h = {"Ocp-Apim-Subscription-Key": key}
    if binary:
        h["Content-Type"] = "application/octet-stream"
    return h


def azure_read(image: bytes, api_key: str, endpoint: str, lang: str = "auto") -> OCRResult:
    res = OCRResult(engine="Azure Document Intelligence")
    endpoint = (endpoint or "").strip().rstrip("/")
    if not endpoint.startswith("https://"):
        res.error = "Endpoint must start with https://"
        return res

    op_url = None
    last_err = ""
    for path, ver in AZURE_PATHS:
        # язык не передаём: Read определяет его автоматически и лучше справляется со
        # смешанным казахско-русским текстом, чем с жёстким locale
        params = {"api-version": ver}
        try:
            r = requests.post(
                f"{endpoint}/{path}:analyze",
                params=params,
                headers=_azure_headers(api_key, binary=True),
                data=image,
                timeout=TIMEOUT,
            )
        except requests.RequestException as e:
            res.error = f"Network: {e.__class__.__name__}"
            return res
        if r.status_code == 202:
            op_url = r.headers.get("Operation-Location")
            break
        last_err = _safe_error(r)
        if r.status_code not in (404,):
            break
    if not op_url:
        res.error = last_err or "No Operation-Location"
        return res

    # опрос результата
    deadline = time.time() + 120
    data = {}
    while time.time() < deadline:
        try:
            pr = requests.get(op_url, headers=_azure_headers(api_key), timeout=TIMEOUT)
        except requests.RequestException as e:
            res.error = f"Network: {e.__class__.__name__}"
            return res
        if pr.status_code != 200:
            res.error = _safe_error(pr)
            return res
        data = pr.json()
        status = data.get("status")
        if status == "succeeded":
            break
        if status == "failed":
            res.error = str(data.get("error", "analysis failed"))[:300]
            return res
        time.sleep(float(pr.headers.get("Retry-After", 1)))
    else:
        res.error = "Timeout"
        return res

    ar = data.get("analyzeResult", {})
    res.text = ar.get("content", "")
    confs, low = [], []
    for page in ar.get("pages", []):
        for w in page.get("words", []):
            c = w.get("confidence")
            if c is not None:
                confs.append(c)
                if c < LOW_CONF and w.get("content", "").strip():
                    low.append(w["content"])
    res.confidence = sum(confs) / len(confs) if confs else None
    res.low_conf_words = low
    styles = ar.get("styles", [])
    res.handwritten = any(s.get("isHandwritten") for s in styles) if styles else None
    return res


def test_azure(api_key: str, endpoint: str) -> tuple[bool, str]:
    endpoint = (endpoint or "").strip().rstrip("/")
    if not endpoint.startswith("https://"):
        return False, "Endpoint must start with https://"
    last = ""
    for path, ver in AZURE_PATHS:
        try:
            r = requests.get(
                f"{endpoint}/{path}",
                params={"api-version": ver},
                headers=_azure_headers(api_key),
                timeout=20,
            )
        except requests.RequestException as e:
            return False, f"Network: {e.__class__.__name__}"
        if r.status_code == 200:
            return True, f"prebuilt-read OK (api {ver})"
        last = _safe_error(r)
        if r.status_code != 404:
            break
    return False, last
