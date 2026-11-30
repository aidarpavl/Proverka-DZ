"""
📝 Проверка домашнего задания / Үй тапсырмасын тексеру
Streamlit-приложение: распознавание рукописи (Google Cloud Vision + Azure Document
Intelligence + Claude Vision) и ИИ-проверка по 14 школьным предметам 5–11 классов. Интерфейс: kk / ru (кнопки).
Запуск:  streamlit run app.py
"""
from __future__ import annotations

import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime

import streamlit as st

import checker
import keys
import ocr
import subjects as subj
from i18n import LANGS, t
from utils import load_images, mask_key

st.set_page_config(
    page_title="Homework Checker · Тексеру",
    page_icon="📝",
    layout="centered",
    initial_sidebar_state="collapsed",
)

# ------------------------------------------------------------------ стили ----
st.markdown(
    """
<style>
.block-container {padding-top: 1.2rem; padding-bottom: 3rem; max-width: 820px;}
.stButton > button, .stDownloadButton > button {
    width: 100%; min-height: 3rem; font-size: 1.05rem; border-radius: 12px; font-weight: 600;}
.stTabs [data-baseweb="tab-list"] {gap: 2px; flex-wrap: wrap;}
.stTabs [data-baseweb="tab"] {padding: 8px 10px; font-size: 0.95rem;}
.grade-box {text-align:center; padding: 18px; border-radius: 16px;
    background: linear-gradient(135deg,#1f7a8c22,#00a6fb22); border:1px solid #00a6fb55;}
.grade-box .g {font-size: 3rem; font-weight: 800; line-height:1.1;}
.err-card {border-left: 4px solid #e63946; padding: 8px 12px; margin: 8px 0;
    background: #e639460d; border-radius: 8px;}
.err-card .fx {color:#e63946; text-decoration: line-through;}
.err-card .ok {color:#2a9d8f; font-weight:600;}
@media (max-width: 640px) {
  .block-container {padding-left: .7rem; padding-right: .7rem;}
  h1 {font-size: 1.55rem !important;}
}
</style>
""",
    unsafe_allow_html=True,
)

# --------------------------------------------------------------- состояние ----
KEY_FIELDS = ("google_key", "azure_key", "azure_endpoint", "anthropic_key")


def _load_secrets() -> tuple[dict, str]:
    """Ключи из st.secrets (любые имена/разделы) + текст ошибки чтения secrets."""
    try:
        raw = st.secrets.to_dict() if hasattr(st.secrets, "to_dict") else dict(st.secrets)
        err = ""
    except FileNotFoundError:
        raw, err = {}, ""
    except Exception as e:  # ошибка синтаксиса TOML и т.п.
        raw = {}
        err = "" if "NotFound" in e.__class__.__name__ else f"{e.__class__.__name__}: {str(e)[:200]}"
    return keys.resolve(raw), err


SECRETS, SECRETS_ERR = _load_secrets()


def _secret(name: str):
    if name == "google_key":
        return SECRETS.get("google_key") or SECRETS.get("google_sa") or ""
    return SECRETS.get(name, "")


def init_state():
    ss = st.session_state
    ss.setdefault("lang", "ru")
    ss.setdefault("model", checker.DEFAULT_MODEL)
    ss.setdefault("history", [])
    ss.setdefault("pages", [])
    ss.setdefault("pages_sig", "")
    ss.setdefault("ocr_raw", [])
    ss.setdefault("text", "")
    ss.setdefault("result", None)
    ss.setdefault("raw_answer", "")
    for k in KEY_FIELDS:
        ss.setdefault(k, "")


def get_key(name: str):
    """Ключ из сессии (вкладка «API-ключи»), иначе из st.secrets / окружения.
    Для google_key может вернуться dict сервисного аккаунта."""
    return st.session_state.get(name) or _secret(name)


init_state()
L = st.session_state.lang

# ------------------------------------------------------------------ шапка ----
# --- переключение языка интерфейса кнопками ---
st.markdown(f"<div style='font-size:.85rem;opacity:.7'>🌐 {t('ui_lang', L)}</div>", unsafe_allow_html=True)
lb1, lb2 = st.columns(2)
for col, code in zip((lb1, lb2), LANGS):
    if col.button(
        LANGS[code],
        key=f"lang_btn_{code}",
        type="primary" if code == L else "secondary",
    ) and code != L:
        st.session_state.lang = code
        st.rerun()

st.title(t("app_title", L))
st.caption(t("app_subtitle", L))

tab_check, tab_hist, tab_keys, tab_about = st.tabs(
    [t("tab_check", L), t("tab_history", L), t("tab_keys", L), t("tab_about", L)]
)


# ======================================================== вкладка: ПРОВЕРКА ====
def build_report_txt(entry: dict, lang: str) -> str:
    r = entry.get("result") or {}
    lines = [
        f"{t('app_title', lang)}",
        f"{entry['time']} · {entry['subject']} · {t('grade', lang)}: {r.get('grade', '—')}/{r.get('max_grade', '—')}",
        "",
        f"== {t('summary', lang)} ==",
        str(r.get("summary", "")),
        "",
        f"== {t('errors', lang)} ==",
    ]
    for i, e in enumerate(r.get("errors", []), 1):
        lines.append(
            f"{i}. [{e.get('type', '')}] «{e.get('fragment', '')}» → «{e.get('correction', '')}»\n   {e.get('explanation', '')}"
        )
    if not r.get("errors"):
        lines.append(t("no_errors", lang))
    for key in ("strengths", "recommendations"):
        lines += ["", f"== {t(key, lang)} =="] + [f"• {x}" for x in r.get(key, [])]
    lines += ["", f"== {t('corrected_text', lang)} ==", str(r.get("corrected_text", ""))]
    lines += ["", f"== {t('recognized_text', lang)} ==", entry.get("text", "")]
    return "\n".join(lines)


def render_result(result: dict | None, raw: str, entry: dict | None, key_prefix: str):
    if result is None:
        st.warning(t("parse_fail", L))
        st.code(raw or "", language=None)
        return
    st.subheader(t("result", L))
    st.markdown(
        f"<div class='grade-box'><div>{t('grade', L)}</div>"
        f"<div class='g'>{result.get('grade', '—')}<span style='font-size:1.4rem'> / {result.get('max_grade', '')}</span></div></div>",
        unsafe_allow_html=True,
    )
    if result.get("summary"):
        st.markdown(f"**{t('summary', L)}:** {result['summary']}")

    errors = result.get("errors", [])
    st.markdown(f"#### ❌ {t('errors', L)} ({len(errors)})")
    if not errors:
        st.success(t("no_errors", L))
    for e in errors:
        st.markdown(
            f"<div class='err-card'><b>{_esc(e.get('type', ''))}</b><br>"
            f"{t('fragment', L)}: <span class='fx'>{_esc(e.get('fragment', ''))}</span> → "
            f"{t('correction', L)}: <span class='ok'>{_esc(e.get('correction', ''))}</span><br>"
            f"<small>{_esc(e.get('explanation', ''))}</small></div>",
            unsafe_allow_html=True,
        )
    if result.get("strengths"):
        st.markdown(f"#### ✅ {t('strengths', L)}")
        st.markdown("\n".join(f"- {s}" for s in result["strengths"]))
    if result.get("recommendations"):
        st.markdown(f"#### 💡 {t('recommendations', L)}")
        st.markdown("\n".join(f"- {s}" for s in result["recommendations"]))
    if result.get("corrected_text"):
        with st.expander(f"📄 {t('corrected_text', L)}"):
            st.text(result["corrected_text"])

    if entry:
        c1, c2 = st.columns(2)
        c1.download_button(
            t("download_txt", L),
            build_report_txt(entry, L).encode("utf-8"),
            file_name=f"report_{entry['id']}.txt",
            mime="text/plain",
            key=f"{key_prefix}_txt",
        )
        c2.download_button(
            t("download_json", L),
            json.dumps(entry, ensure_ascii=False, indent=2).encode("utf-8"),
            file_name=f"report_{entry['id']}.json",
            mime="application/json",
            key=f"{key_prefix}_json",
        )


def _esc(s) -> str:
    import html

    return html.escape(str(s))


def run_ocr_for_page(img: bytes, work_lang: str, use_g: bool, use_a: bool) -> list[ocr.OCRResult]:
    jobs = []
    with ThreadPoolExecutor(max_workers=2) as ex:
        if use_g:
            jobs.append(ex.submit(ocr.google_vision, img, get_key("google_key"), work_lang))
        if use_a:
            jobs.append(
                ex.submit(
                    ocr.azure_read, img, get_key("azure_key"), get_key("azure_endpoint"), work_lang
                )
            )
        return [j.result() for j in jobs]


with tab_check:
    g1, g2 = st.columns([0.7, 1.3])
    grade_level = g1.selectbox(
        t("grade_level", L), subj.GRADES, index=subj.GRADES.index(7),
        format_func=lambda g: f"{g} {'сынып' if L == 'kk' else 'класс'}",
    )
    show_all = g2.checkbox(t("show_all_subjects", L), value=False)
    subj_keys = subj.subjects_for_grade(int(grade_level), show_all)
    subject = st.selectbox(
        t("subject", L), subj_keys, format_func=lambda k: subj.name(k, L)
    )
    topics = subj.topics_for(subject, int(grade_level))
    if topics:
        st.caption(f"📘 {t('program_topics', L)}: {topics}")

    c1, c2 = st.columns(2)
    wl_opts = ["auto", "kk", "ru", "en"]
    default_wl = subj.SUBJECTS[subject]["lang"]
    work_lang = c1.selectbox(
        t("work_lang", L),
        wl_opts,
        index=wl_opts.index(default_wl),
        format_func=lambda k: t(f"work_lang_{k}", L),
        key=f"wl_{subject}",
    )
    scale = c2.selectbox(
        t("grade_scale", L), ["5", "10", "100"], format_func=lambda k: t(f"scale_{k}", L)
    )
    task = st.text_area(t("task_text", L), placeholder=t("task_placeholder", L), height=80)

    src = st.radio(
        t("source", L), ["upload", "camera"], horizontal=True,
        format_func=lambda k: t(f"src_{k}", L),
    )
    files = []
    if src == "upload":
        files = st.file_uploader(
            t("upload_label", L),
            type=["jpg", "jpeg", "png", "webp", "bmp", "tif", "tiff", "pdf"],
            accept_multiple_files=True,
        ) or []
    else:
        shot = st.camera_input(t("camera_label", L))
        files = [shot] if shot else []

    # новые файлы → сбросить прежние результаты
    sig = hashlib.md5(b"".join(f.getvalue() for f in files)).hexdigest() if files else ""
    if sig != st.session_state.pages_sig:
        st.session_state.pages_sig = sig
        try:
            st.session_state.pages = load_images(files) if files else []
        except Exception as e:
            st.session_state.pages = []
            st.error(f"{t('engine_error', L)}: {e.__class__.__name__}: {str(e)[:200]}")
        st.session_state.ocr_raw = []
        st.session_state.text = ""
        st.session_state.pop("text_area", None)
        st.session_state.result = None

    pages = st.session_state.pages
    if pages:
        st.caption(f"{t('pages_loaded', L)}: {len(pages)}")
        cols = st.columns(min(len(pages), 4))
        for i, p in enumerate(pages):
            cols[i % len(cols)].image(p, caption=f"#{i + 1}")

    has_g = bool(get_key("google_key"))
    has_a = bool(get_key("azure_key") and get_key("azure_endpoint"))
    has_c = bool(get_key("anthropic_key"))

    st.caption(
        f"{t('ocr_engines', L)}: "
        f"Google {'✅' if has_g else '⚪'} · Azure {'✅' if has_a else '⚪'} · Claude {'✅' if has_c else '⚪'}"
    )
    with st.expander(f"⚙️ {t('ocr_engines', L)}", expanded=False):
        use_g = st.checkbox(t("use_google", L), value=has_g, disabled=not has_g)
        use_a = st.checkbox(t("use_azure", L), value=has_a, disabled=not has_a)
        use_c = st.checkbox(t("use_claude_fix", L), value=has_c, disabled=not has_c)

    if st.button(t("btn_recognize", L), type="primary"):
        if not pages:
            st.warning(t("no_image", L))
        elif not (use_g or use_a or use_c):
            st.error(t("no_keys_ocr", L))
        else:
            if not (use_g or use_a):
                st.info(t("only_claude_ocr", L))
            texts, raw_all = [], []
            prog = st.progress(0.0, text=t("recognizing", L))
            for i, img in enumerate(pages):
                results = run_ocr_for_page(img, work_lang, use_g, use_a)
                raw_all.append([r.__dict__ for r in results])
                final = ""
                if use_c:
                    try:
                        final = checker.recognize_page(
                            get_key("anthropic_key"), st.session_state.model, img,
                            results, subj.name(subject, "ru"), work_lang,
                        )
                    except Exception as e:
                        st.error(f"Claude — {t('engine_error', L)}: {e.__class__.__name__}: {str(e)[:200]}")
                if not final:  # запасной вариант — лучший OCR
                    ok = [r for r in results if r.ok]
                    ok.sort(key=lambda r: r.confidence or 0, reverse=True)
                    final = ok[0].text if ok else ""
                for r in results:
                    if r.error:
                        st.error(f"{r.engine} — {t('engine_error', L)}: {r.error}")
                texts.append(final.strip())
                prog.progress((i + 1) / len(pages), text=t("recognizing", L))
            prog.empty()
            st.session_state.ocr_raw = raw_all
            joined = "\n\n".join(
                (f"--- {i + 1} ---\n{x}" if len(texts) > 1 else x) for i, x in enumerate(texts)
            )
            st.session_state.text = joined
            st.session_state["text_area"] = joined
            st.session_state.result = None

    if st.session_state.text or st.session_state.ocr_raw:
        st.text_area(t("recognized_text", L), key="text_area", height=260)
        st.caption(t("unclear_hint", L))
        if st.session_state.ocr_raw:
            with st.expander(f"🔬 {t('raw_results', L)}"):
                for pi, page_res in enumerate(st.session_state.ocr_raw):
                    for r in page_res:
                        conf = r.get("confidence")
                        hdr = f"#{pi + 1} · {r['engine']}"
                        if conf is not None:
                            hdr += f" · {t('confidence', L)}: {conf:.0%}"
                        st.markdown(f"**{hdr}**")
                        if r.get("error"):
                            st.error(r["error"])
                        else:
                            st.text(r.get("text", ""))
                            if r.get("low_conf_words"):
                                st.caption("⚠️ " + ", ".join(r["low_conf_words"][:50]))

        if st.button(t("btn_check", L), type="primary"):
            text = st.session_state.get("text_area", "").strip()
            if not text:
                st.warning(t("no_text", L))
            elif not has_c:
                st.error(t("no_key_claude", L))
            else:
                with st.spinner(t("checking", L)):
                    try:
                        result, raw = checker.check_homework(
                            get_key("anthropic_key"), st.session_state.model, text,
                            subject, subj.name(subject, L), L, work_lang, scale,
                            int(grade_level), task, pages,
                        )
                    except Exception as e:
                        st.error(f"Claude — {t('engine_error', L)}: {e.__class__.__name__}: {str(e)[:300]}")
                        result, raw = None, None
                if raw is not None:
                    now = datetime.now()
                    entry = {
                        "id": now.strftime("%Y%m%d_%H%M%S"),
                        "time": now.strftime("%d.%m.%Y %H:%M"),
                        "subject": subj.name(subject, L),
                        "grade_level": int(grade_level),
                        "subject_key": subject,
                        "lang": L,
                        "scale": scale,
                        "task": task,
                        "text": text,
                        "result": result,
                        "raw": raw if result is None else "",
                    }
                    st.session_state.result = entry
                    st.session_state.history.insert(0, entry)

    entry = st.session_state.result
    if entry:
        st.divider()
        render_result(entry["result"], entry.get("raw", ""), entry, "cur")


# ========================================================= вкладка: ИСТОРИЯ ====
with tab_hist:
    hist = st.session_state.history
    if not hist:
        st.info(t("history_empty", L))
    else:
        c1, c2 = st.columns(2)
        c1.download_button(
            t("download_all", L),
            json.dumps(hist, ensure_ascii=False, indent=2).encode("utf-8"),
            file_name="homework_history.json",
            mime="application/json",
        )
        if c2.button(t("history_clear", L)):
            st.session_state.history = []
            st.rerun()
        for i, h in enumerate(hist):
            r = h.get("result") or {}
            with st.expander(f"{h['time']} · {h.get('grade_level', '')} · {h['subject']} · {r.get('grade', '—')}/{r.get('max_grade', '—')}"):
                render_result(h.get("result"), h.get("raw", ""), h, f"h{i}")


# ======================================================= вкладка: API-КЛЮЧИ ====
def _show(v) -> str:
    if isinstance(v, dict):
        return f"service account: {v.get('client_email', '')}"
    return mask_key(v)


def key_status(name: str) -> str:
    if st.session_state.get(name):
        return f"{t('status_set', L)} ({_show(st.session_state[name])})"
    v = _secret(name)
    if v:
        src = SECRETS["source"].get(name, "")
        return f"{t('status_secrets', L)} ({src}: {_show(v)})"
    return t("status_unset", L)


with tab_keys:
    st.info(t("keys_intro", L))
    if SECRETS_ERR:
        st.error(f"{t('secrets_error', L)}: {SECRETS_ERR}")
    with st.expander(f"🔎 {t('secrets_diag', L)}"):
        names = SECRETS.get("found_names", [])
        st.write(f"{t('secrets_found', L)}: " + (", ".join(f"`{n}`" for n in names) if names else "—"))
        if SECRETS.get("google_sa"):
            st.write(f"Google service account: `{SECRETS['google_sa'].get('client_email', '')}`")
        st.caption(t("secrets_names_hint", L))
        st.code(
            'GOOGLE_API_KEY = "AIza..."\n'
            'AZURE_DI_KEY = "..."\n'
            'AZURE_DI_ENDPOINT = "https://<name>.cognitiveservices.azure.com/"\n'
            'ANTHROPIC_API_KEY = "sk-ant-..."',
            language="toml",
        )

    # 1 — Google
    with st.container(border=True):
        st.markdown(f"### {t('key1_title', L)}")
        st.caption(key_status("google_key"))
        with st.form("f_google", clear_on_submit=True):
            g = st.text_input(t("key1_label", L), type="password", help=t("key1_help", L),
                              placeholder="AIza...")
            b1, b2, b3 = st.columns(3)
            save = b1.form_submit_button(t("btn_save", L))
            test = b2.form_submit_button(t("btn_test", L))
            clear = b3.form_submit_button(t("btn_clear_key", L))
        sa_file = st.file_uploader(t("key1_json", L), type=["json"], key="sa_json")
        if sa_file is not None:
            try:
                info = json.loads(sa_file.getvalue().decode("utf-8"))
                if not all(k in info for k in ("private_key", "client_email")):
                    raise ValueError("not a service account JSON")
                st.session_state.google_key = info
                st.success(f"{t('saved', L)} — {info['client_email']}")
            except Exception as e:
                st.error(f"JSON: {e}")
        if save and g.strip():
            st.session_state.google_key = keys._clean(g)
            st.success(t("saved", L))
        if clear:
            st.session_state.google_key = ""
            st.rerun()
        if test:
            k = keys._clean(g) or get_key("google_key")
            ok, msg = ocr.test_google(k) if k else (False, t("status_unset", L))
            (st.success if ok else st.error)(f"{t('test_ok' if ok else 'test_fail', L)} — {msg}")

    # 2 — Azure
    with st.container(border=True):
        st.markdown(f"### {t('key2_title', L)}")
        st.caption(f"{key_status('azure_key')} · Endpoint: {get_key('azure_endpoint') or '—'}")
        with st.form("f_azure", clear_on_submit=True):
            a = st.text_input(t("key2_label", L), type="password", help=t("key2_help", L))
            ep = st.text_input(t("key2_endpoint", L), value=get_key("azure_endpoint"),
                               placeholder="https://<name>.cognitiveservices.azure.com/")
            b1, b2, b3 = st.columns(3)
            save = b1.form_submit_button(t("btn_save", L))
            test = b2.form_submit_button(t("btn_test", L))
            clear = b3.form_submit_button(t("btn_clear_key", L))
        if save:
            if a.strip():
                st.session_state.azure_key = a.strip()
            if ep.strip():
                st.session_state.azure_endpoint = ep.strip()
            st.success(t("saved", L))
        if clear:
            st.session_state.azure_key = ""
            st.session_state.azure_endpoint = ""
            st.rerun()
        if test:
            k = a.strip() or get_key("azure_key")
            e = ep.strip() or get_key("azure_endpoint")
            ok, msg = ocr.test_azure(k, e) if k and e else (False, t("status_unset", L))
            (st.success if ok else st.error)(f"{t('test_ok' if ok else 'test_fail', L)} — {msg}")

    # 3 — Anthropic
    with st.container(border=True):
        st.markdown(f"### {t('key3_title', L)}")
        st.caption(key_status("anthropic_key"))
        models = list(checker.MODELS)
        st.session_state.model = st.selectbox(
            t("model", L), models,
            index=models.index(st.session_state.model) if st.session_state.model in models else 0,
            format_func=lambda m: t(checker.MODELS[m], L),
        )
        with st.form("f_anthropic", clear_on_submit=True):
            c = st.text_input(t("key3_label", L), type="password", help=t("key3_help", L),
                              placeholder="sk-ant-...")
            b1, b2, b3 = st.columns(3)
            save = b1.form_submit_button(t("btn_save", L))
            test = b2.form_submit_button(t("btn_test", L))
            clear = b3.form_submit_button(t("btn_clear_key", L))
        if save and c.strip():
            st.session_state.anthropic_key = c.strip()
            st.success(t("saved", L))
        if clear:
            st.session_state.anthropic_key = ""
            st.rerun()
        if test:
            k = c.strip() or get_key("anthropic_key")
            ok, msg = checker.test_anthropic(k, st.session_state.model) if k else (False, t("status_unset", L))
            (st.success if ok else st.error)(f"{t('test_ok' if ok else 'test_fail', L)} — {msg}")


# ========================================================== вкладка: О ПРОГРАММЕ ====
with tab_about:
    st.markdown(t("about_md", L))
    st.caption("Google Cloud Vision · Azure AI Document Intelligence · Anthropic Claude · Streamlit")
