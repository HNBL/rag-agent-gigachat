from fastapi import FastAPI
from src.config import settings

app = FastAPI(title="Airline Bot")

@app.get("/")
def health():
    return {
        "status": "ok",
        "model": settings.cloudru_model,
    }

@app.post("/chat")
def chat(payload: dict):
    return {"received": payload, "answer": "stub"}
