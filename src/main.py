from typing import Dict, List, Optional

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.agent import get_agent
from src.config import settings

app = FastAPI(
    title="SmartAvia Bot",
    description="Чат-бот для ответов на вопросы пассажиров SmartAvia",
    version="0.1.0",
)


class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=2000)
    history: Optional[List[Dict]] = None


class ChatResponse(BaseModel):
    answer: str
    sources: List[Dict]


@app.get("/")
def health() -> dict:
    return {"status": "ok", "model": settings.cloudru_model}


@app.post("/chat", response_model=ChatResponse)
def chat(req: ChatRequest) -> ChatResponse:
    try:
        result = get_agent().answer(req.message, req.history)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    return ChatResponse(**result)
