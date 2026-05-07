# smartavia-rag

RAG-агент для ответов на вопросы по сайту авиакомпании Smartavia.

## Стек
- Python
- Qdrant — векторная БД
- GigaChat (cloud.ru) — LLM
- FastAPI — API для чата

## Структура проекта
- `src/rag/` — RAG-пайплайн и краулер
- `data/docs/` — собранные документы с сайта Smartavia

## Запуск
1. Установить зависимости:
   ```bash
   pip install -r requirements.txt
   ```
2. Заполнить `.env` по образцу `.env.example`
3. Поднять Qdrant: `docker-compose up -d`
4. Проиндексировать документы: `python -m src.rag.ingest`
5. Запустить API: `uvicorn src.main:app --reload`
