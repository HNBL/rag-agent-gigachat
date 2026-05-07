"""Поиск релевантных фрагментов документации."""
from __future__ import annotations

from dataclasses import dataclass

from qdrant_client import QdrantClient
from sentence_transformers import SentenceTransformer

from src.config import settings


@dataclass
class Snippet:
    text: str
    title: str
    url: str
    score: float


class Retriever:
    def __init__(self, model_name: str = "intfloat/multilingual-e5-large") -> None:
        self.encoder = SentenceTransformer(model_name)
        self.client = QdrantClient(url=settings.qdrant_url)
        self.collection = settings.qdrant_collection

    def search(self, query: str, top_k: int = 5, score_threshold: float = 0.75) -> list[Snippet]:
        # E5 требует префикс "query:" для пользовательских запросов
        vec = self.encoder.encode(
            f"query: {query}",
            normalize_embeddings=True,
        ).tolist()

        results = self.client.query_points(
            collection_name=self.collection,
            query=vec,
            limit=top_k,
            score_threshold=score_threshold,
        ).points
        return [
            Snippet(
                text=r.payload["text"],
                title=r.payload["title"],
                url=r.payload["url"],
                score=r.score,
            )
            for r in results
        ]


# одиночный экземпляр (модель грузим один раз)
_retriever: Retriever | None = None


def get_retriever() -> Retriever:
    global _retriever
    if _retriever is None:
        _retriever = Retriever()
    return _retriever
