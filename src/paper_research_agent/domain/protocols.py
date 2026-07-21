"""Vendor-neutral service protocols."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Protocol, TypeVar

from pydantic import BaseModel

from .models import ChildChunk, Document, RetrievalHit

T = TypeVar("T", bound=BaseModel)


class LLM(Protocol):
    supports_vision: bool

    def generate(self, prompt: str, *, images: list[Path] | None = None) -> str: ...

    def generate_structured(self, prompt: str, schema: type[T]) -> T: ...


class EmbeddingModel(Protocol):
    dimension: int

    def embed_documents(self, texts: list[str]) -> list[list[float]]: ...

    def embed_query(self, text: str) -> list[float]: ...


class Reranker(Protocol):
    def rerank(self, query: str, hits: list[RetrievalHit], top_k: int) -> list[RetrievalHit]: ...


class PDFParser(Protocol):
    def parse(self, pdf_path: Path) -> tuple[Document, list[Any], list[Any]]: ...


class VectorStore(Protocol):
    def add_chunks(self, chunks: list[ChildChunk], embeddings: list[list[float]]) -> None: ...

    def upsert_chunks(self, chunks: list[ChildChunk], embeddings: list[list[float]]) -> None: ...

    def similarity_search(
        self,
        query_embedding: list[float],
        top_k: int,
        document_ids: list[str] | None = None,
    ) -> list[RetrievalHit]: ...

    def get_by_ids(self, chunk_ids: list[str]) -> list[ChildChunk]: ...

    def delete_by_document_id(self, document_id: str) -> None: ...

    def count(self) -> int: ...

    def health_check(self) -> bool: ...

    def close(self) -> None: ...

