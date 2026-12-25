"""Retrieve evidence, generate an extractive answer, and verify its citations."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from .gemini import MAX_EXCERPTS, GeminiClient
from .index import Hit, retrieve

if TYPE_CHECKING:
    from chromadb import Collection

NO_ANSWER = "I couldn't find enough information in the maintenance knowledge base to answer that question."


@dataclass(frozen=True)
class Excerpt:
    source: int
    text: str


@dataclass(frozen=True)
class Answer:
    excerpts: tuple[Excerpt, ...]
    retrieved: tuple[Hit, ...]


def verify_excerpts(response: object, hits: tuple[Hit, ...]) -> tuple[Excerpt, ...]:
    """Reject the entire answer when any excerpt lacks exact source support."""
    items = response.get("excerpts") if isinstance(response, dict) else None
    if not isinstance(items, list) or len(items) > MAX_EXCERPTS:
        return ()

    verified = []
    for item in items:
        if not isinstance(item, dict):
            return ()
        source, quote = item.get("source"), item.get("quote")
        if type(source) is not int or not 1 <= source <= len(hits) or not isinstance(quote, str):
            return ()
        for paragraph in hits[source - 1].chunk.paragraphs:
            if quote == paragraph:
                excerpt = Excerpt(source, paragraph)
                if excerpt not in verified:
                    verified.append(excerpt)
                break
        else:
            return ()
    return tuple(verified)


def ask(question: str, collection: Collection, gemini: GeminiClient) -> Answer:
    hits = retrieve(collection, gemini.embed_query(question))
    if not hits:
        return Answer((), ())

    sources = [
        {
            "source": rank,
            "title": hit.chunk.title,
            "section": hit.chunk.section,
            "paragraphs": hit.chunk.paragraphs,
        }
        for rank, hit in enumerate(hits, start=1)
    ]
    response = gemini.generate(question, sources)
    return Answer(verify_excerpts(response, hits), hits)
