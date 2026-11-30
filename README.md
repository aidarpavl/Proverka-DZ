# 📝 Үй тапсырмасын тексеру · Проверка домашнего задания

Мобильное веб-приложение на **Streamlit** для проверки рукописных домашних заданий
по 8 предметам: русский язык, қазақ тілі, математика, физика, химия, география, информатика, история.

- 🇰🇿/🇷🇺 Интерфейс и отчёты — на казахском и русском (переключатель вверху).
- ✍️ Распознавание почерка (даже сложного) — **ансамбль из трёх ИИ**:
  1. **Google Cloud Vision API** (`DOCUMENT_TEXT_DETECTION`, подсказки языка `kk`, `ru`);
  2. **Azure AI Document Intelligence** (`prebuilt-read`, определение рукописного текста);
  3. **Claude Vision** сверяет фото с обоими результатами, восстанавливает казахские буквы
     (Ә Ғ Қ Ң Ө Ұ Ү Һ І), нечитаемое помечает `[?]` и не исправляет ошибки ученика.
- ✅ Проверка через Claude: оценка (5 / 10 баллов / %), список ошибок с правилами и исправлением,
  сильные стороны, рекомендации, исправленный вариант. Скачивание отчёта в TXT/JSON.
- 🔑 Вкладка **«API-ключи»** с тремя ячейками + кнопка «Проверить подключение» для каждой.

Полное ТЗ — в [`SUPERPROMPT.md`](SUPERPROMPT.md).

## Структура
```
app.py            — интерфейс Streamlit (вкладки, логика)
i18n.py           — переводы kk / ru
ocr.py            — Google Cloud Vision и Azure Document Intelligence (REST)
checker.py        — Claude: сверка распознавания и проверка работы
subjects.py       — правила проверки по предметам и шкалы
utils.py          — обработка фото, PDF → изображения, разбор JSON
requirements.txt
.streamlit/config.toml
.streamlit/secrets.toml.example
```

## Локальный запуск
```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```
Откройте http://localhost:8501, перейдите во вкладку **🔑 API-ключи** и введите ключи.

## Загрузка в GitHub
```bash
git remote add origin https://github.com/<ваш-логин>/homework-checker.git
git branch -M main
git push -u origin main
```
`.streamlit/secrets.toml` в `.gitignore` — ключи в репозиторий не попадут.

## Деплой на Streamlit Community Cloud (бесплатно)
1. https://share.streamlit.io → **Create app** → выберите репозиторий, ветку `main`, файл `app.py`.
2. (Необязательно) **Advanced settings → Secrets** — вставьте содержимое `secrets.toml.example`
   со своими ключами, тогда их не нужно вводить каждый раз.
3. Откройте ссылку на телефоне → «Поделиться» → **«На экран Домой»** — приложение будет как иконка.

## Где взять ключи
| # | Сервис | Где получить |
|---|---|---|
| 1 | Google Cloud Vision | console.cloud.google.com → включить **Cloud Vision API** → Credentials → **API key** (лучше ограничить ключ только Vision API) |
| 2 | Azure Document Intelligence | portal.azure.com → создать ресурс **Document Intelligence** → Keys and Endpoint (нужны **KEY 1** и **Endpoint**) |
| 3 | Anthropic (Claude) | console.anthropic.com → API Keys |

Минимум для работы — ключ **Anthropic** (Claude распознаёт фото сам). Для самого надёжного
распознавания казахского почерка подключите все три.

## Советы по качеству распознавания
- Снимайте ровно сверху, при дневном свете, без тени от руки.
- Одна страница — одно фото; PDF разбивается на страницы автоматически.
- Для очень неразборчивого почерка выберите модель **Claude Opus 5.5**.
- Перед проверкой просмотрите распознанный текст и поправьте места с `[?]`.

## Конфиденциальность
Изображения отправляются в выбранные облачные сервисы (Google, Microsoft, Anthropic) только для
распознавания и проверки. Ключи хранятся в памяти сессии и не записываются на диск.
