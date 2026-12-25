"""Build and query a local, persistent ChromaDB collection."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable
from dataclasses import astuple, dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from .documents import Chunk

if TYPE_CHECKING:
    from chromadb import Collection

TOP_K = 4


class VectorStoreError(RuntimeError):
    """Chroma could not open or query the local index."""


@dataclass(frozen=True)
class Hit:
    chunk: Chunk
    similarity: float


def open_index(
    path: Path,
    chunks: tuple[Chunk, ...],
    embedding_version: str,
    embed_documents: Callable[[list[str]], list[list[float]]],
) -> Collection:
    # Initialize Chroma on the first search, inside Streamlit's resource cache.
    import chromadb

    # Version by content and embedding settings so edits never search stale vectors.
    payload = json.dumps([embedding_version, [astuple(chunk) for chunk in chunks]])
    version = hashlib.sha256(payload.encode()).hexdigest()[:20]
    try:
        client = chromadb.PersistentClient(
            path=str(path), settings=chromadb.Settings(anonymized_telemetry=False),
        )
        collection = client.get_or_create_collection(
            name=f"maintenance-{version}",
            embedding_function=None,
            configuration={"hnsw": {"space": "cosine"}},
        )
        if collection.count() != len(chunks):
            vectors = embed_documents([chunk.embedding_text for chunk in chunks])
            # A failed embedding request leaves the collection ready to retry on the next run.
            collection.upsert(
                ids=[chunk.id for chunk in chunks],
                embeddings=vectors,
                documents=[chunk.text for chunk in chunks],
                metadatas=[
                    {"filename": chunk.filename, "title": chunk.title, "section": chunk.section}
                    for chunk in chunks
                ],
            )
    except chromadb.errors.ChromaError as exc:
        raise VectorStoreError("Could not open or populate the Chroma collection") from exc
    return collection


def retrieve(collection: Collection, query_vector: list[float]) -> tuple[Hit, ...]:
    import chromadb

    try:
        results = collection.query(
            query_embeddings=[query_vector],
            n_results=min(TOP_K, collection.count()),
            include=["documents", "metadatas", "distances"],
        )
    except chromadb.errors.ChromaError as exc:
        raise VectorStoreError("Could not query the Chroma collection") from exc
    return tuple(
        Hit(Chunk(chunk_id, meta["filename"], meta["title"], meta["section"], text), 1 - distance)
        for chunk_id, text, meta, distance in zip(
            results["ids"][0],
            results["documents"][0],
            results["metadatas"][0],
            results["distances"][0],
            strict=True,
        )
    )
