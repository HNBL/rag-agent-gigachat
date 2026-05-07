"""Разбивает документы на чанки и индексирует их в Qdrant."""
from __future__ import annotations

import json
import uuid
from pathlib import Path

from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams
from sentence_transformers import SentenceTransformer

from src.config import settings

INPUT_FILE = Path("data/docs/smartavia_docs.jsonl")
EMBED_MODEL = "intfloat/multilingual-e5-large"  # хорошо работает с русским
CHUNK_SIZE = 600  # символов
CHUNK_OVERLAP = 100


def chunk_text(text: str, size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[str]:
    """Простой чанкинг по абзацам с переполнением."""
    paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
    chunks: list[str] = []
    buf = ""
    for para in paragraphs:
        if len(buf) + len(para) + 2 <= size:
            buf = f"{buf}\n\n{para}".strip()
        else:
            if buf:
                chunks.append(buf)
            # берём хвост предыдущего чанка для контекста
            tail = buf[-overlap:] if buf else ""
            buf = f"{tail}\n\n{para}".strip() if tail else para
    if buf:
        chunks.append(buf)
    return chunks


def main() -> None:
    if not INPUT_FILE.exists():
        raise FileNotFoundError(f"Сначала запустите crawler.py — нет {INPUT_FILE}")

    print(f"Загружаю модель эмбеддингов: {EMBED_MODEL}")
    encoder = SentenceTransformer(EMBED_MODEL)
    dim = encoder.get_sentence_embedding_dimension()

    client = QdrantClient(url=settings.qdrant_url)
    collection = settings.qdrant_collection

    # пересоздаём коллекцию
    if client.collection_exists(collection):
        client.delete_collection(collection)
    client.create_collection(
        collection_name=collection,
        vectors_config=VectorParams(size=dim, distance=Distance.COSINE),
    )

    # читаем документы
    with INPUT_FILE.open(encoding="utf-8") as f:
        docs = [json.loads(line) for line in f]

    points: list[PointStruct] = []
    for doc in docs:
        chunks = chunk_text(doc["text"])
        # E5 требует префикс "passage:" для индексируемых текстов
        embeddings = encoder.encode(
            [f"passage: {c}" for c in chunks],
            show_progress_bar=False,
            normalize_embeddings=True,
        )
        for chunk, vec in zip(chunks, embeddings):
            points.append(PointStruct(
                id=str(uuid.uuid4()),
                vector=vec.tolist(),
                payload={
                    "url": doc["url"],
                    "title": doc["title"],
                    "text": chunk,
                },
            ))

    # заливаем батчами
    BATCH = 128
    for i in range(0, len(points), BATCH):
        client.upsert(collection_name=collection, points=points[i:i + BATCH])
        print(f"  залито {min(i + BATCH, len(points))}/{len(points)}")

    print(f"\nГотово: {len(points)} чанков в коллекции '{collection}'")


if __name__ == "__main__":
    main()
