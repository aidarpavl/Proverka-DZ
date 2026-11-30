"""Поиск API-ключей в Streamlit secrets / переменных окружения.

Понимает разные варианты записи в secrets.toml:

    GOOGLE_API_KEY = "AIza..."                 # плоско, разные имена
    [google]                                   # разделы
    api_key = "AIza..."
    [gcp_service_account]                      # JSON сервисного аккаунта Google
    type = "service_account"
    private_key = "-----BEGIN PRIVATE KEY-----..."
    client_email = "...@....iam.gserviceaccount.com"

Регистр имён не важен. Если имя незнакомое, ключ ищется по виду значения
(AIza… — Google, sk-ant-… — Anthropic).
"""
from __future__ import annotations

import json
import os
from collections.abc import Mapping

ALIASES = {
    "google_key": [
        "GOOGLE_API_KEY", "GOOGLE_VISION_API_KEY", "GOOGLE_CLOUD_VISION_API_KEY",
        "GOOGLE_CLOUD_API_KEY", "GOOGLE_CLOUD_VISION_KEY", "GOOGLE_VISION_KEY",
        "GOOGLE_KEY", "GCP_API_KEY", "VISION_API_KEY", "CLOUD_VISION_API_KEY",
        "GOOGLE_VISION_API", "GOOGLE_CLOUD_VISION_API", "GOOGLE_CLOUD_VISION",
    ],
    "azure_key": [
        "AZURE_DI_KEY", "AZURE_KEY", "AZURE_API_KEY", "AZURE_DOCUMENT_INTELLIGENCE_KEY",
        "AZURE_DOCUMENT_INTELLIGENCE_API_KEY", "DOCUMENT_INTELLIGENCE_KEY",
        "AZURE_FORM_RECOGNIZER_KEY", "AZURE_DI_API_KEY", "AZURE_KEY_1", "AZURE_KEY1",
    ],
    "azure_endpoint": [
        "AZURE_DI_ENDPOINT", "AZURE_ENDPOINT", "AZURE_DOCUMENT_INTELLIGENCE_ENDPOINT",
        "DOCUMENT_INTELLIGENCE_ENDPOINT", "AZURE_FORM_RECOGNIZER_ENDPOINT",
    ],
    "anthropic_key": [
        "ANTHROPIC_API_KEY", "ANTHROPIC_KEY", "CLAUDE_API_KEY", "CLAUDE_KEY",
        "ANTHROPIC_CLAUDE_API_KEY",
    ],
}
SA_REQUIRED = ("private_key", "client_email")


def _clean(v) -> str:
    """Убирает пробелы, кавычки и переносы, случайно скопированные вместе с ключом."""
    return str(v).strip().strip('"').strip("'").strip()


def flatten(secrets: Mapping) -> tuple[dict[str, str], list[dict]]:
    """→ ({ИМЯ: значение} включая РАЗДЕЛ_ИМЯ, [словари сервисных аккаунтов])."""
    flat: dict[str, str] = {}
    sa: list[dict] = []

    def walk(m: Mapping, prefix: str = ""):
        d = {str(k): m[k] for k in m.keys()}
        if all(k in d for k in SA_REQUIRED):
            sa.append({k: (v if not isinstance(v, Mapping) else dict(v)) for k, v in d.items()})
        for k, v in d.items():
            name = f"{prefix}_{k}".upper() if prefix else k.upper()
            if isinstance(v, Mapping):
                walk(v, name)
                continue
            s = _clean(v)
            if not s:
                continue
            # JSON сервисного аккаунта, вставленный строкой
            if s.startswith("{") and "private_key" in s:
                try:
                    obj = json.loads(s)
                    if all(x in obj for x in SA_REQUIRED):
                        sa.append(obj)
                        continue
                except ValueError:
                    pass
            flat[name] = s
            flat.setdefault(k.upper(), s)  # имя без раздела тоже доступно

    try:
        walk(secrets)
    except Exception:
        pass
    return flat, sa


def resolve(secrets: Mapping | None, env: Mapping | None = None) -> dict:
    """Находит все ключи. Возвращает {'google_key', 'google_sa', 'azure_key',
    'azure_endpoint', 'anthropic_key', 'found_names', 'source'}."""
    flat, sa = flatten(secrets or {})
    env = env if env is not None else os.environ
    out = {"found_names": sorted(k for k in flat if "_" in k or k.isupper()), "source": {}}

    for field, names in ALIASES.items():
        val = ""
        for n in names:
            if flat.get(n):
                val, out["source"][field] = flat[n], n
                break
        if not val:
            for n in names:
                if env.get(n):
                    val, out["source"][field] = _clean(env[n]), f"env:{n}"
                    break
        out[field] = val

    # поиск по виду значения, если имя незнакомое
    if not out["google_key"]:
        for n, v in flat.items():
            if v.startswith("AIza") and len(v) >= 30:
                out["google_key"], out["source"]["google_key"] = v, n
                break
    if not out["anthropic_key"]:
        for n, v in flat.items():
            if v.startswith("sk-ant-"):
                out["anthropic_key"], out["source"]["anthropic_key"] = v, n
                break
    if not out["azure_endpoint"]:
        for n, v in flat.items():
            if v.startswith("https://") and ("cognitiveservices" in v or "azure" in v):
                out["azure_endpoint"], out["source"]["azure_endpoint"] = v, n
                break
    if not out["azure_key"]:
        for n, v in flat.items():
            if "AZURE" in n and "ENDPOINT" not in n and not v.startswith("http"):
                out["azure_key"], out["source"]["azure_key"] = v, n
                break

    out["google_sa"] = sa[0] if sa else None
    if out["google_sa"] and not out["google_key"]:
        out["source"]["google_key"] = "service_account"
    return out
