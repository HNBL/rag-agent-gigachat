"""Парсер сайта flysmartavia.com — собирает страницы FAQ и info."""
from __future__ import annotations

import asyncio
import json
import re
from pathlib import Path
from urllib.parse import urljoin, urlparse

import httpx
from bs4 import BeautifulSoup
from tenacity import retry, stop_after_attempt, wait_exponential

BASE_URL = "https://flysmartavia.com"
ALLOWED_PREFIXES = ("/faq/", "/info/", "/rules/", "/about/")
EXCLUDED_PATTERNS = (
    "/news/", "/search/", "/order/", "/check-in", "/online/",
    "/destinations-", "/feedback/", "/policy/", "/about/jobs/",
)
SEED_URLS = [
    "/faq/",
    "/info/passenger/luggage/",
    "/info/passenger/pets/",
    "/info/passenger/documentation/",
    "/info/passenger/categories/",
    "/info/little-travelers/",
    "/info/passenger/transport-safety/",
    "/info/passenger/subsidy/",
    "/info/passenger/services/",
    "/info/passenger/passenger-memo/",
    "/info/buying/conditions-fare/",
    "/info/buying/refund-exchange/",
    "/info/buying/payment/",
    "/rules/",
]
HEADERS = {
    "User-Agent": "SmartAviaBot/1.0 (educational; contact: dev@example.com)",
    "Accept-Language": "ru,en;q=0.7",
}
OUTPUT_DIR = Path("data/docs")


def is_allowed(url: str) -> bool:
    parsed = urlparse(url)
    if parsed.netloc and "flysmartavia.com" not in parsed.netloc:
        return False
    path = parsed.path
    if not any(path.startswith(p) for p in ALLOWED_PREFIXES):
        return False
    if any(p in path for p in EXCLUDED_PATTERNS):
        return False
    return True


def clean_text(html: str) -> tuple[str, str]:
    """Возвращает (заголовок, основной текст)."""
    soup = BeautifulSoup(html, "html.parser")

    # удаляем шум
    for tag in soup(["script", "style", "noscript", "header", "footer", "nav", "iframe"]):
        tag.decompose()
    for selector in [".cookies", ".subscription", ".social", ".banner"]:
        for el in soup.select(selector):
            el.decompose()

    title_tag = soup.find("h1") or soup.find("title")
    title = title_tag.get_text(strip=True) if title_tag else ""

    main = soup.find("main") or soup.find("article") or soup.body
    text = main.get_text("\n", strip=True) if main else soup.get_text("\n", strip=True)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return title, text


def extract_links(html: str, base: str) -> list[str]:
    soup = BeautifulSoup(html, "html.parser")
    links = set()
    for a in soup.find_all("a", href=True):
        href = a["href"].split("#")[0].strip()
        if not href or href.startswith("javascript:"):
            continue
        full = urljoin(base, href)
        if is_allowed(full):
            links.add(full.rstrip("/") + "/")
    return list(links)


@retry(stop=stop_after_attempt(3), wait=wait_exponential(min=1, max=10))
async def fetch(client: httpx.AsyncClient, url: str) -> str:
    resp = await client.get(url, timeout=30.0, follow_redirects=True)
    resp.raise_for_status()
    return resp.text


async def crawl(max_pages: int = 300) -> list[dict]:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    visited: set[str] = set()
    queue: list[str] = [urljoin(BASE_URL, u) for u in SEED_URLS]
    docs: list[dict] = []

    async with httpx.AsyncClient(headers=HEADERS) as client:
        while queue and len(docs) < max_pages:
            url = queue.pop(0).rstrip("/") + "/"
            if url in visited:
                continue
            visited.add(url)

            try:
                html = await fetch(client, url)
            except Exception as exc:
                print(f"[skip] {url}: {exc}")
                continue

            title, text = clean_text(html)
            if len(text) < 200:  # пропускаем пустышки
                continue

            docs.append({"url": url, "title": title, "text": text})
            print(f"[ok]   {url} — {len(text)} chars")

            # добавляем новые ссылки в очередь
            for link in extract_links(html, url):
                if link not in visited:
                    queue.append(link)

            await asyncio.sleep(0.5)  # вежливый rate-limit

    out_file = OUTPUT_DIR / "smartavia_docs.jsonl"
    with out_file.open("w", encoding="utf-8") as f:
        for doc in docs:
            f.write(json.dumps(doc, ensure_ascii=False) + "\n")
    print(f"\nГотово: {len(docs)} документов сохранено в {out_file}")
    return docs


if __name__ == "__main__":
    asyncio.run(crawl())
