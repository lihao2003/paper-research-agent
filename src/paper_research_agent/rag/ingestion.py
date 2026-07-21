"""End-to-end ingestion, document management, reindexing, and safe deletion."""

from __future__ import annotations

import hashlib
import re
import shutil
import uuid
from datetime import UTC, datetime
from pathlib import Path

from pydantic import BaseModel, Field

from paper_research_agent.config import Settings
from paper_research_agent.domain.models import Document, IngestionStatus, MediaAsset
from paper_research_agent.errors import DocumentNotFoundError, IndexingError
from paper_research_agent.infrastructure.search import LexicalIndex
from paper_research_agent.infrastructure.sqlite import SQLiteRepository

from .chunking import ParentChildChunker
from .pdf import PyMuPDFParser


class IngestionResult(BaseModel):
    document: Document
    duplicate: bool = False
    near_duplicate_document_ids: list[str] = Field(default_factory=list)
    section_count: int = 0
    parent_chunk_count: int = 0
    child_chunk_count: int = 0
    asset_count: int = 0


class DocumentService:
    def __init__(
        self,
        settings: Settings,
        repository: SQLiteRepository,
        parser: PyMuPDFParser,
        chunker: ParentChildChunker,
        embedding,
        vector_store,
        lexical_index: LexicalIndex,
        media_vector_index=None,
    ) -> None:
        self.settings = settings
        self.repository = repository
        self.parser = parser
        self.chunker = chunker
        self.embedding = embedding
        self.vector_store = vector_store
        self.lexical_index = lexical_index
        self.media_vector_index = media_vector_index

    @staticmethod
    def _hash_file(path: Path) -> str:
        digest = hashlib.sha256()
        with path.open("rb") as file:
            for block in iter(lambda: file.read(1024 * 1024), b""):
                digest.update(block)
        return digest.hexdigest()

    def add_document(self, source_path: Path) -> IngestionResult:
        source_path = source_path.resolve()
        if not source_path.is_file() or source_path.suffix.lower() != ".pdf":
            raise ValueError(f"Expected an existing PDF file: {source_path}")
        content_hash = self._hash_file(source_path)
        existing = self.repository.find_by_hash(content_hash)
        if existing and existing.ingestion_status == IngestionStatus.ACTIVE:
            return IngestionResult(document=existing, duplicate=True)
        if existing:
            # A killed process may leave PROCESSING/FAILED metadata and partial indexes.
            # The content-derived UUID remains stable while all partial state is cleared.
            self._clear_partial_ingestion(existing.document_id)
        document_id = str(uuid.uuid5(uuid.NAMESPACE_URL, f"paper:sha256:{content_hash}"))
        now = datetime.now(UTC)
        document = Document(
            document_id=document_id, content_hash=content_hash, filename=source_path.name,
            ingestion_status=IngestionStatus.PROCESSING, created_at=now, updated_at=now,
        )
        self.repository.add_document(document)
        stored_pdf = self.settings.paths.papers_dir / f"{document_id}.pdf"
        try:
            shutil.copy2(source_path, stored_pdf)
            parsed = self.parser.parse(stored_pdf, document_id)
            normalized_hash = hashlib.sha256(parsed.normalized_text.encode("utf-8")).hexdigest()
            near_duplicates = [
                item.document_id for item in self.repository.list_documents()
                if item.document_id != document_id and item.normalized_text_hash == normalized_hash
            ]
            document = document.model_copy(update={
                "normalized_text_hash": normalized_hash,
                "title": parsed.title,
                "authors": parsed.authors,
                "abstract": parsed.abstract,
                "page_count": parsed.page_count,
                "language": parsed.language,
                "ingestion_status": IngestionStatus.ACTIVE,
                "updated_at": datetime.now(UTC),
            })
            parents, children = self.chunker.chunk(parsed.sections)
            self._associate_assets(parsed.assets, children)
            embeddings = self.embedding.embed_documents([chunk.text for chunk in children])
            self.vector_store.upsert_chunks(children, embeddings)
            self.lexical_index.index_paper(document, parsed.sections)
            self.lexical_index.index_chunks(children)
            for asset in parsed.assets:
                section = next((item for item in parsed.sections if item.section_id == asset.section_id), None)
                representation = "\n".join([
                    document.title, section.title if section else "", asset.label, asset.caption,
                    *asset.referenced_by_text,
                ])
                self.lexical_index.index_asset(asset.asset_id, document_id, representation)
                if self.media_vector_index:
                    self.media_vector_index.upsert(
                        asset.asset_id, document_id, representation,
                        self.embedding.embed_query(representation),
                    )
            self.repository.replace_document_content(
                document, parsed.sections, parents, children, parsed.assets
            )
            self._verify(document_id, len(children))
            return IngestionResult(
                document=document, near_duplicate_document_ids=near_duplicates,
                section_count=len(parsed.sections), parent_chunk_count=len(parents),
                child_chunk_count=len(children), asset_count=len(parsed.assets),
            )
        except KeyboardInterrupt:
            self._mark_ingestion_failed(document_id)
            raise
        except Exception:
            self._mark_ingestion_failed(document_id)
            raise

    def _mark_ingestion_failed(self, document_id: str) -> None:
        self.repository.update_status(document_id, IngestionStatus.FAILED)
        self._delete_chunk_vectors_safely(document_id)
        self.lexical_index.delete_document(document_id)
        if self.media_vector_index:
            self._delete_media_vectors_safely(document_id)

    def _clear_partial_ingestion(self, document_id: str) -> None:
        self._delete_chunk_vectors_safely(document_id)
        self.lexical_index.delete_document(document_id)
        if self.media_vector_index:
            self._delete_media_vectors_safely(document_id)
        self._remove_owned(self.settings.paths.assets_dir / document_id)
        self.repository.purge_document_rows(document_id)

    def _delete_chunk_vectors_safely(self, document_id: str) -> None:
        try:
            self.vector_store.delete_by_document_id(document_id)
        except Exception:
            self._rebuild_chunk_vectors(exclude_document_id=document_id)

    def _rebuild_chunk_vectors(self, exclude_document_id: str) -> None:
        reset = getattr(self.vector_store, "reset_collection", None)
        if not reset:
            raise IndexingError("Vector store is corrupted and cannot reset its collection")
        reset()
        active_ids = [
            document.document_id
            for document in self.repository.list_documents()
            if document.ingestion_status == IngestionStatus.ACTIVE
            and document.document_id != exclude_document_id
        ]
        chunks = self.repository.get_children(active_ids) if active_ids else []
        if chunks:
            embeddings = self.embedding.embed_documents([chunk.text for chunk in chunks])
            self.vector_store.upsert_chunks(chunks, embeddings)

    def _delete_media_vectors_safely(self, document_id: str) -> None:
        try:
            self.media_vector_index.delete_document(document_id)
        except Exception:
            self._rebuild_media_vectors(exclude_document_id=document_id)

    def _rebuild_media_vectors(self, exclude_document_id: str) -> None:
        reset = getattr(self.media_vector_index, "reset_collection", None)
        if not reset:
            raise IndexingError("Media vector index is corrupted and cannot reset its collection")
        reset()
        for document in self.repository.list_documents():
            if (
                document.ingestion_status != IngestionStatus.ACTIVE
                or document.document_id == exclude_document_id
            ):
                continue
            for asset in self.repository.get_assets(document.document_id):
                representation = "\n".join([
                    document.title,
                    asset.section_path,
                    asset.label,
                    asset.caption,
                    *asset.referenced_by_text,
                ])
                self.media_vector_index.upsert(
                    asset.asset_id,
                    document.document_id,
                    representation,
                    self.embedding.embed_query(representation),
                )

    @staticmethod
    def _associate_assets(assets: list[MediaAsset], children) -> None:
        for asset in assets:
            number = re.search(r"\d+", asset.label)
            if not number:
                continue
            prefix = r"(?:fig(?:ure)?\.?|图)" if asset.asset_type == "figure" else r"(?:table|表)"
            matcher = re.compile(rf"{prefix}\s*{number.group()}", re.I)
            matched = [chunk.chunk_id for chunk in children if matcher.search(chunk.text)]
            asset.source_chunk_ids = matched

    def _verify(self, document_id: str, expected_children: int) -> None:
        stored = self.repository.get_children([document_id])
        vectors = self.vector_store.get_by_ids([chunk.chunk_id for chunk in stored])
        if len(stored) != expected_children or len(vectors) != expected_children:
            raise IndexingError(
                f"Integrity check failed for {document_id}: sqlite={len(stored)}, vector={len(vectors)}, expected={expected_children}"
            )

    def get_document(self, document_id: str) -> Document:
        return self.repository.get_document(document_id)

    def list_documents(self) -> list[Document]:
        return self.repository.list_documents()

    def search_documents(self, query: str) -> list[Document]:
        return self.repository.search_documents(query)

    def ingestion_status(self, document_id: str) -> IngestionStatus:
        return self.repository.get_document(document_id, include_deleted=True).ingestion_status

    def reindex_document(self, document_id: str) -> IngestionResult:
        document = self.repository.get_document(document_id)
        pdf_path = self.settings.paths.papers_dir / f"{document_id}.pdf"
        self._remove_owned(self.settings.paths.assets_dir / document_id)
        parsed = self.parser.parse(pdf_path, document_id)
        parents, children = self.chunker.chunk(parsed.sections)
        self._associate_assets(parsed.assets, children)
        self._delete_chunk_vectors_safely(document_id)
        self.lexical_index.delete_document(document_id)
        if self.media_vector_index:
            self._delete_media_vectors_safely(document_id)
        self.vector_store.add_chunks(children, self.embedding.embed_documents([c.text for c in children]))
        self.lexical_index.index_paper(document, parsed.sections)
        self.lexical_index.index_chunks(children)
        for asset in parsed.assets:
            representation = "\n".join([
                document.title, asset.section_path, asset.label, asset.caption,
                *asset.referenced_by_text,
            ])
            self.lexical_index.index_asset(asset.asset_id, document_id, representation)
            if self.media_vector_index:
                self.media_vector_index.upsert(
                    asset.asset_id, document_id, representation,
                    self.embedding.embed_query(representation),
                )
        updated = document.model_copy(update={"updated_at": datetime.now(UTC)})
        self.repository.replace_document_content(updated, parsed.sections, parents, children, parsed.assets)
        self._verify(document_id, len(children))
        return IngestionResult(
            document=updated, section_count=len(parsed.sections), parent_chunk_count=len(parents),
            child_chunk_count=len(children), asset_count=len(parsed.assets),
        )

    def delete_document(self, document_id: str) -> bool:
        try:
            self.repository.get_document(document_id, include_deleted=True)
        except DocumentNotFoundError:
            return False
        self.repository.update_status(document_id, IngestionStatus.DELETING)
        try:
            self._delete_chunk_vectors_safely(document_id)
            self.lexical_index.delete_document(document_id)
            if self.media_vector_index:
                self._delete_media_vectors_safely(document_id)
            for target in (
                self.settings.paths.papers_dir / f"{document_id}.pdf",
                self.settings.paths.assets_dir / document_id,
                self.settings.paths.indexes_dir / "parse_cache" / document_id,
            ):
                self._remove_owned(target)
            self.repository.update_status(document_id, IngestionStatus.DELETED)
            self.repository.purge_document_rows(document_id)
            return True
        except Exception:
            self.repository.update_status(document_id, IngestionStatus.DELETE_FAILED)
            raise

    def _remove_owned(self, target: Path) -> None:
        target = target.resolve()
        data_root = self.settings.paths.data_dir.resolve()
        if data_root not in target.parents:
            raise ValueError(f"Refusing to delete path outside project data directory: {target}")
        if target.is_dir():
            shutil.rmtree(target)
        elif target.exists():
            target.unlink()
