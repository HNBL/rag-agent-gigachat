"""Агент: принимает вопрос пассажира, отвечает по документации SmartAvia."""
from __future__ import annotations

from openai import OpenAI

from src.config import settings
from src.rag.retriever import Snippet, get_retriever

SYSTEM_PROMPT = """Ты — Смарти, виртуальный помощник авиакомпании Smartavia.

ПРАВИЛА:
1. Отвечай ТОЛЬКО на основе предоставленных фрагментов документации с сайта flysmartavia.com.
2. Если в предоставленных фрагментах нет ответа — честно скажи: «К сожалению, в моей базе знаний нет точного ответа на этот вопрос. Уточните, пожалуйста, у нашей поддержки: t.me/smartavia_support или по телефону +7 495 970 00 55».
3. НИКОГДА не выдумывай номера рейсов, цены, конкретные даты, точные размеры или веса, если их нет в документации.
4. Отвечай кратко, дружелюбно и по делу — на «вы», без канцелярита.
5. В конце ответа укажи источники в формате: «Подробнее: <url>».
6. Если вопрос требует действия (купить билет, зарегистрироваться, вернуть билет) — направь на нужный раздел сайта.
7. Если вопрос про конкретный рейс, бронирование или личные данные — направь в поддержку, ты не имеешь к ним доступа.
"""


def build_context(snippets: list[Snippet]) -> str:
    parts = []
    for i, s in enumerate(snippets, 1):
        parts.append(
            f"[Фрагмент {i}] (источник: {s.url})\n"
            f"Раздел: {s.title}\n"
            f"{s.text}"
        )
    return "\n\n---\n\n".join(parts)


class SmartAviaAgent:
    def __init__(self) -> None:
        self.llm = OpenAI(
            api_key=settings.cloudru_api_key,
            base_url=settings.cloudru_base_url,
        )
        self.retriever = get_retriever()

    def answer(self, question: str, history: list[dict] | None = None) -> dict:
        snippets = self.retriever.search(question, top_k=5)

        if not snippets:
            return {
                "answer": (
                    "К сожалению, я не нашёл информации по вашему вопросу в документации. "
                    "Свяжитесь с поддержкой: t.me/smartavia_support или +7 495 970 00 55."
                ),
                "sources": [],
            }

        context = build_context(snippets)
        user_msg = (
            f"Контекст из документации Smartavia:\n\n{context}\n\n"
            f"Вопрос пассажира: {question}"
        )

        messages = [{"role": "system", "content": SYSTEM_PROMPT}]
        if history:
            messages.extend(history)
        messages.append({"role": "user", "content": user_msg})

        response = self.llm.chat.completions.create(
            model=settings.cloudru_model,
            messages=messages,
            temperature=0.2,
            max_tokens=800,
        )

        return {
            "answer": response.choices[0].message.content,
            "sources": [{"url": s.url, "title": s.title, "score": s.score} for s in snippets],
        }


_agent: SmartAviaAgent | None = None


def get_agent() -> SmartAviaAgent:
    global _agent
    if _agent is None:
        _agent = SmartAviaAgent()
    return _agent
