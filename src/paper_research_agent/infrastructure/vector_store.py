"""Production Chroma adapter, deterministic test store, and backend factory."""

from __future__ import annotations

import math
from contextlib import suppress
from pathlib import Path

from paper_research_agent.domain.models import ChildChunk, RetrievalHit
from paper_research_agent.errors import UnsupportedBackendError


def _cosine(left: list[float], right: list[float]) -> float:
    dot = sum(a * b for a, b in zip(left, right, strict=False))
    norm = math.sqrt(sum(a * a for a in left)) * math.sqrt(sum(b * b for b in right))
    return dot / norm if norm else 0.0


class InMemoryVectorStore:
    """A complete process-local implementation used by offline tests."""

    def __init__(self) -> None:
        self._items: dict[str, tuple[ChildChunk, list[float]]] = {}

    def add_chunks(self, chunks: list[ChildChunk], embeddings: list[list[float]]) -> None:
        duplicates = {chunk.chunk_id for chunk in chunks} & self._items.keys()
        if duplicates:
            raise ValueError(f"Duplicate chunk ids: {sorted(duplicates)}")
        self.upsert_chunks(chunks, embeddings)

    def upsert_chunks(self, chunks: list[ChildChunk], embeddings: list[list[float]]) -> None:
        if len(chunks) != len(embeddings):
            raise ValueError("Chunks and embeddings must have equal lengths")
        for chunk, embedding in zip(chunks, embeddings, strict=True):
            self._items[chunk.chunk_id] = (chunk, embedding)

    def similarity_search(
        self,
        query_embedding: list[float],
        top_k: int,
        document_ids: list[str] | None = None,
    ) -> list[RetrievalHit]:
        allowed = set(document_ids or [])
        scored = [
            (chunk, _cosine(query_embedding, vector))
            for chunk, vector in self._items.values()
            if not allowed or chunk.document_id in allowed
        ]
        scored.sort(key=lambda item: (-item[1], item[0].chunk_id))
        return [
            RetrievalHit(
                chunk_id=chunk.chunk_id, document_id=chunk.document_id, text=chunk.text,
                score=score, rank=rank, source="dense", parent_id=chunk.parent_id,
                section_path=chunk.section_path, page_start=chunk.page_start,
            )
            for rank, (chunk, score) in enumerate(scored[:top_k], 1)
        ]

    def get_by_ids(self, chunk_ids: list[str]) -> list[ChildChunk]:
        return [self._items[item][0] for item in chunk_ids if item in self._items]

    def delete_by_document_id(self, document_id: str) -> None:
        for chunk_id in [key for key, (chunk, _) in self._items.items() if chunk.document_id == document_id]:
            del self._items[chunk_id]

    def count(self) -> int:
        return len(self._items)

    def health_check(self) -> bool:
        return True

    def reset_collection(self) -> None:
        self._items.clear()

    def close(self) -> None:
        self._items.clear()


class ChromaVectorStore:
    """Persistent text-vector store backed by Chroma."""

    def __init__(self, persist_directory: Path, collection_name: str = "paper_chunks") -> None:
        import chromadb

        self._client = chromadb.PersistentClient(path=str(persist_directory))
        self._collection_name = collection_name
        self._collection = self._client.get_or_create_collection(
            collection_name, metadata={"hnsw:space": "cosine"}
        )

    @staticmethod
    def _metadata(chunk: ChildChunk) -> dict[str, str | int]:
        return {
            "document_id": chunk.document_id,
            "section_id": chunk.section_id,
            "section_path": chunk.section_path,
            "page_start": chunk.page_start,
            "page_end": chunk.page_end,
            "parent_id": chunk.parent_id,
            "token_count": chunk.token_count,
            "content_type": chunk.content_type,
        }

    def add_chunks(self, chunks: list[ChildChunk], embeddings: list[list[float]]) -> None:
        if not chunks:
            return
        self._collection.add(
            ids=[chunk.chunk_id for chunk in chunks], documents=[chunk.text for chunk in chunks],
            embeddings=embeddings, metadatas=[self._metadata(chunk) for chunk in chunks],
        )

    def upsert_chunks(self, chunks: list[ChildChunk], embeddings: list[list[float]]) -> None:
        if not chunks:
            return
        self._collection.upsert(
            ids=[chunk.chunk_id for chunk in chunks], documents=[chunk.text for chunk in chunks],
            embeddings=embeddings, metadatas=[self._metadata(chunk) for chunk in chunks],
        )

    def similarity_search(
        self, query_embedding: list[float], top_k: int, document_ids: list[str] | None = None
    ) -> list[RetrievalHit]:
        where = {"document_id": {"$in": document_ids}} if document_ids else None
        result = self._collection.query(
            query_embeddings=[query_embedding], n_results=top_k, where=where,
            include=["documents", "metadatas", "distances"],
        )
        hits: list[RetrievalHit] = []
        for rank, (chunk_id, text, metadata, distance) in enumerate(
            zip(result["ids"][0], result["documents"][0], result["metadatas"][0], result["distances"][0], strict=True),
            1,
        ):
            hits.append(RetrievalHit(
                chunk_id=chunk_id, document_id=str(metadata["document_id"]), text=text,
                score=1.0 - float(distance), rank=rank, source="dense",
                parent_id=str(metadata["parent_id"]), section_path=str(metadata["section_path"]),
                page_start=int(metadata["page_start"]),
            ))
        return hits

    def get_by_ids(self, chunk_ids: list[str]) -> list[ChildChunk]:
        if not chunk_ids:
            return []
        result = self._collection.get(ids=chunk_ids, include=["documents", "metadatas"])
        return [
            ChildChunk(
                chunk_id=chunk_id, document_id=str(meta["document_id"]), section_id=str(meta["section_id"]),
                section_path=str(meta["section_path"]), page_start=int(meta["page_start"]),
                page_end=int(meta["page_end"]), parent_id=str(meta["parent_id"]),
                token_count=int(meta["token_count"]), content_type=str(meta["content_type"]), text=text,
            )
            for chunk_id, text, meta in zip(result["ids"], result["documents"], result["metadatas"], strict=True)
        ]

    def delete_by_document_id(self, document_id: str) -> None:
        self._collection.delete(where={"document_id": document_id})

    def count(self) -> int:
        return self._collection.count()

    def health_check(self) -> bool:
        try:
            self._collection.count()
            return True
        except Exception:
            return False

    def reset_collection(self) -> None:
        """Drop and recreate a corrupted collection; SQLite remains authoritative."""
        with suppress(ValueError):
            self._client.delete_collection(self._collection_name)
        self._collection = self._client.get_or_create_collection(
            self._collection_name, metadata={"hnsw:space": "cosine"}
        )

    def close(self) -> None:
        return None


class InMemoryMediaVectorIndex:
    def __init__(self) -> None:
        self._items: dict[str, tuple[str, str, list[float]]] = {}

    def upsert(self, asset_id: str, document_id: str, text: str, embedding: list[float]) -> None:
        self._items[asset_id] = (document_id, text, embedding)

    def search(
        self, query_embedding: list[float], top_k: int, document_ids: list[str] | None = None
    ) -> list[RetrievalHit]:
        allowed = set(document_ids or [])
        scored = [
            (asset_id, document_id, text, _cosine(query_embedding, vector))
            for asset_id, (document_id, text, vector) in self._items.items()
            if not allowed or document_id in allowed
        ]
        scored.sort(key=lambda item: (-item[3], item[0]))
        return [
            RetrievalHit(
                chunk_id=asset_id, document_id=document_id, text=value,
                score=score, rank=rank, source="asset_dense",
                metadata={"asset_id": asset_id},
            )
            for rank, (asset_id, document_id, value, score) in enumerate(scored[:top_k], 1)
        ]

    def delete_document(self, document_id: str) -> None:
        self._items = {
            asset_id: value for asset_id, value in self._items.items() if value[0] != document_id
        }

    def reset_collection(self) -> None:
        self._items.clear()


class ChromaMediaVectorIndex:
    """Text-only vector index for visual assets; image bytes are never embedded."""

    def __init__(self, persist_directory: Path, collection_name: str = "media_assets") -> None:
        import chromadb

        self._client = chromadb.PersistentClient(path=str(persist_directory))
        self._collection_name = collection_name
        self._collection = self._client.get_or_create_collection(
            collection_name, metadata={"hnsw:space": "cosine"}
        )

    def upsert(self, asset_id: str, document_id: str, text: str, embedding: list[float]) -> None:
        self._collection.upsert(
            ids=[asset_id], documents=[text], embeddings=[embedding],
            metadatas=[{"document_id": document_id, "asset_id": asset_id}],
        )

    def search(
        self, query_embedding: list[float], top_k: int, document_ids: list[str] | None = None
    ) -> list[RetrievalHit]:
        where = {"document_id": {"$in": document_ids}} if document_ids else None
        result = self._collection.query(
            query_embeddings=[query_embedding], n_results=top_k, where=where,
            include=["documents", "metadatas", "distances"],
        )
        return [
            RetrievalHit(
                chunk_id=asset_id, document_id=str(metadata["document_id"]), text=text,
                score=1.0 - float(distance), rank=rank, source="asset_dense",
                metadata={"asset_id": asset_id},
            )
            for rank, (asset_id, text, metadata, distance) in enumerate(zip(
                result["ids"][0], result["documents"][0], result["metadatas"][0],
                result["distances"][0], strict=True,
            ), 1)
        ]

    def delete_document(self, document_id: str) -> None:
        self._collection.delete(where={"document_id": document_id})

    def reset_collection(self) -> None:
        with suppress(ValueError):
            self._client.delete_collection(self._collection_name)
        self._collection = self._client.get_or_create_collection(
            self._collection_name, metadata={"hnsw:space": "cosine"}
        )


def create_vector_store(backend: str, path: Path, collection: str = "paper_chunks"):
    if backend == "chroma":
        return ChromaVectorStore(path, collection)
    if backend == "memory":
        return InMemoryVectorStore()
    if backend in {"milvus", "qdrant"}:
        raise UnsupportedBackendError(
            f"Vector backend '{backend}' is configured but has no adapter in this release"
        )
    raise UnsupportedBackendError(f"Unknown vector backend: {backend}")
