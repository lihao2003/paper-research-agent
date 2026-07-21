"""SQLite repositories for metadata, chunks, assets, runs, and long-term memory."""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path

from paper_research_agent.domain.models import (
    AgentState,
    ChildChunk,
    Document,
    IngestionStatus,
    MediaAsset,
    MemoryRecord,
    ParentChunk,
    Section,
)
from paper_research_agent.errors import DocumentNotFoundError


class SQLiteRepository:
    def __init__(self, database_path: Path) -> None:
        self.database_path = database_path
        database_path.parent.mkdir(parents=True, exist_ok=True)
        self.initialize()

    @contextmanager
    def connection(self) -> Iterator[sqlite3.Connection]:
        connection = sqlite3.connect(self.database_path)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys = ON")
        try:
            yield connection
            connection.commit()
        except Exception:
            connection.rollback()
            raise
        finally:
            connection.close()

    def initialize(self) -> None:
        with self.connection() as connection:
            connection.executescript(
                """
                CREATE TABLE IF NOT EXISTS documents (
                    document_id TEXT PRIMARY KEY,
                    content_hash TEXT NOT NULL UNIQUE,
                    normalized_text_hash TEXT NOT NULL,
                    filename TEXT NOT NULL,
                    title TEXT NOT NULL,
                    authors_json TEXT NOT NULL,
                    abstract TEXT NOT NULL,
                    keywords_json TEXT NOT NULL,
                    doi TEXT,
                    page_count INTEGER NOT NULL,
                    language TEXT NOT NULL,
                    ingestion_status TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS sections (
                    section_id TEXT PRIMARY KEY,
                    document_id TEXT NOT NULL REFERENCES documents(document_id) ON DELETE CASCADE,
                    title TEXT NOT NULL, section_path TEXT NOT NULL, level INTEGER NOT NULL,
                    page_start INTEGER NOT NULL, page_end INTEGER NOT NULL, text TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS parent_chunks (
                    chunk_id TEXT PRIMARY KEY,
                    document_id TEXT NOT NULL REFERENCES documents(document_id) ON DELETE CASCADE,
                    section_id TEXT NOT NULL REFERENCES sections(section_id) ON DELETE CASCADE,
                    section_path TEXT NOT NULL, page_start INTEGER NOT NULL, page_end INTEGER NOT NULL,
                    parent_id TEXT, token_count INTEGER NOT NULL, content_type TEXT NOT NULL, text TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS child_chunks (
                    chunk_id TEXT PRIMARY KEY,
                    document_id TEXT NOT NULL REFERENCES documents(document_id) ON DELETE CASCADE,
                    section_id TEXT NOT NULL REFERENCES sections(section_id) ON DELETE CASCADE,
                    section_path TEXT NOT NULL, page_start INTEGER NOT NULL, page_end INTEGER NOT NULL,
                    parent_id TEXT NOT NULL REFERENCES parent_chunks(chunk_id) ON DELETE CASCADE,
                    token_count INTEGER NOT NULL, content_type TEXT NOT NULL, text TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_children_document ON child_chunks(document_id);
                CREATE INDEX IF NOT EXISTS idx_children_parent ON child_chunks(parent_id);
                CREATE TABLE IF NOT EXISTS media_assets (
                    asset_id TEXT PRIMARY KEY,
                    document_id TEXT NOT NULL REFERENCES documents(document_id) ON DELETE CASCADE,
                    data_json TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS memories (
                    memory_id TEXT PRIMARY KEY, user_id TEXT NOT NULL, project_id TEXT NOT NULL,
                    memory_type TEXT NOT NULL, content TEXT NOT NULL, confidence REAL NOT NULL,
                    provenance_json TEXT NOT NULL, related_document_ids_json TEXT NOT NULL,
                    citation_ids_json TEXT NOT NULL, status TEXT NOT NULL,
                    created_at TEXT NOT NULL, updated_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS runs (
                    run_id TEXT PRIMARY KEY, thread_id TEXT NOT NULL, intent TEXT NOT NULL,
                    state_json TEXT NOT NULL, terminal_status TEXT, created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
                """
            )

    def find_by_hash(self, content_hash: str) -> Document | None:
        with self.connection() as connection:
            row = connection.execute(
                "SELECT * FROM documents WHERE content_hash = ? AND ingestion_status != ?",
                (content_hash, IngestionStatus.DELETED.value),
            ).fetchone()
        return self._document_from_row(row) if row else None

    def add_document(self, document: Document) -> None:
        with self.connection() as connection:
            connection.execute(
                """INSERT INTO documents VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    document.document_id,
                    document.content_hash,
                    document.normalized_text_hash,
                    document.filename,
                    document.title,
                    json.dumps(document.authors, ensure_ascii=False),
                    document.abstract,
                    json.dumps(document.keywords, ensure_ascii=False),
                    document.doi,
                    document.page_count,
                    document.language,
                    document.ingestion_status.value,
                    document.created_at.isoformat(),
                    document.updated_at.isoformat(),
                ),
            )

    def get_document(self, document_id: str, *, include_deleted: bool = False) -> Document:
        query = "SELECT * FROM documents WHERE document_id = ?"
        params: tuple[str, ...] = (document_id,)
        if not include_deleted:
            query += " AND ingestion_status NOT IN (?, ?)"
            params += (IngestionStatus.DELETED.value, IngestionStatus.DELETING.value)
        with self.connection() as connection:
            row = connection.execute(query, params).fetchone()
        if not row:
            raise DocumentNotFoundError(f"Document not found: {document_id}")
        return self._document_from_row(row)

    def list_documents(self, include_deleted: bool = False) -> list[Document]:
        query = "SELECT * FROM documents"
        if not include_deleted:
            query += " WHERE ingestion_status NOT IN ('deleted', 'deleting')"
        query += " ORDER BY created_at DESC"
        with self.connection() as connection:
            rows = connection.execute(query).fetchall()
        return [self._document_from_row(row) for row in rows]

    def search_documents(self, query: str) -> list[Document]:
        needle = f"%{query}%"
        with self.connection() as connection:
            rows = connection.execute(
                """SELECT * FROM documents WHERE ingestion_status = 'active'
                AND (title LIKE ? OR abstract LIKE ? OR authors_json LIKE ? OR keywords_json LIKE ?)
                ORDER BY updated_at DESC""",
                (needle, needle, needle, needle),
            ).fetchall()
        return [self._document_from_row(row) for row in rows]

    def update_status(self, document_id: str, status: IngestionStatus) -> None:
        with self.connection() as connection:
            cursor = connection.execute(
                "UPDATE documents SET ingestion_status = ?, updated_at = ? WHERE document_id = ?",
                (status.value, datetime.now(UTC).isoformat(), document_id),
            )
        if cursor.rowcount == 0:
            raise DocumentNotFoundError(f"Document not found: {document_id}")

    def replace_document_content(
        self,
        document: Document,
        sections: list[Section],
        parents: list[ParentChunk],
        children: list[ChildChunk],
        assets: list[MediaAsset],
    ) -> None:
        with self.connection() as connection:
            connection.execute(
                "DELETE FROM media_assets WHERE document_id = ?", (document.document_id,)
            )
            connection.execute("DELETE FROM sections WHERE document_id = ?", (document.document_id,))
            connection.executemany(
                "INSERT INTO sections VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                [
                    (s.section_id, s.document_id, s.title, s.section_path, s.level, s.page_start, s.page_end, s.text)
                    for s in sections
                ],
            )
            connection.executemany(
                "INSERT INTO parent_chunks VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                [
                    (c.chunk_id, c.document_id, c.section_id, c.section_path, c.page_start, c.page_end,
                     c.parent_id, c.token_count, c.content_type, c.text)
                    for c in parents
                ],
            )
            connection.executemany(
                "INSERT INTO child_chunks VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                [
                    (c.chunk_id, c.document_id, c.section_id, c.section_path, c.page_start, c.page_end,
                     c.parent_id, c.token_count, c.content_type, c.text)
                    for c in children
                ],
            )
            connection.executemany(
                "INSERT INTO media_assets VALUES (?, ?, ?)",
                [
                    (asset.asset_id, asset.document_id, asset.model_dump_json())
                    for asset in {item.asset_id: item for item in assets}.values()
                ],
            )
            connection.execute(
                """UPDATE documents SET normalized_text_hash=?, title=?, authors_json=?, abstract=?,
                keywords_json=?, doi=?, page_count=?, language=?, ingestion_status=?, updated_at=?
                WHERE document_id=?""",
                (
                    document.normalized_text_hash, document.title,
                    json.dumps(document.authors, ensure_ascii=False), document.abstract,
                    json.dumps(document.keywords, ensure_ascii=False), document.doi, document.page_count,
                    document.language, document.ingestion_status.value, document.updated_at.isoformat(),
                    document.document_id,
                ),
            )

    def get_children(self, document_ids: list[str] | None = None) -> list[ChildChunk]:
        query = "SELECT * FROM child_chunks"
        params: list[str] = []
        if document_ids:
            query += f" WHERE document_id IN ({','.join('?' for _ in document_ids)})"
            params.extend(document_ids)
        query += " ORDER BY document_id, page_start, chunk_id"
        with self.connection() as connection:
            rows = connection.execute(query, params).fetchall()
        return [ChildChunk.model_validate(dict(row)) for row in rows]

    def get_child(self, chunk_id: str) -> ChildChunk | None:
        with self.connection() as connection:
            row = connection.execute("SELECT * FROM child_chunks WHERE chunk_id = ?", (chunk_id,)).fetchone()
        return ChildChunk.model_validate(dict(row)) if row else None

    def get_parent(self, parent_id: str) -> ParentChunk | None:
        with self.connection() as connection:
            row = connection.execute("SELECT * FROM parent_chunks WHERE chunk_id = ?", (parent_id,)).fetchone()
        return ParentChunk.model_validate(dict(row)) if row else None

    def get_sections(self, document_id: str) -> list[Section]:
        with self.connection() as connection:
            rows = connection.execute(
                "SELECT * FROM sections WHERE document_id=? ORDER BY page_start, level", (document_id,)
            ).fetchall()
        return [Section.model_validate(dict(row)) for row in rows]

    def get_assets(self, document_id: str) -> list[MediaAsset]:
        with self.connection() as connection:
            rows = connection.execute(
                "SELECT data_json FROM media_assets WHERE document_id=? ORDER BY asset_id", (document_id,)
            ).fetchall()
        return [MediaAsset.model_validate_json(row["data_json"]) for row in rows]

    def purge_document_rows(self, document_id: str) -> None:
        with self.connection() as connection:
            connection.execute("DELETE FROM documents WHERE document_id = ?", (document_id,))
            memories = connection.execute("SELECT * FROM memories").fetchall()
            for memory in memories:
                related = json.loads(memory["related_document_ids_json"])
                if document_id not in related:
                    continue
                remaining = [item for item in related if item != document_id]
                if remaining:
                    connection.execute(
                        "UPDATE memories SET related_document_ids_json=?, status='invalidated', updated_at=? WHERE memory_id=?",
                        (json.dumps(remaining), datetime.now(UTC).isoformat(), memory["memory_id"]),
                    )
                else:
                    connection.execute("DELETE FROM memories WHERE memory_id=?", (memory["memory_id"],))

    def upsert_memory(self, memory: MemoryRecord) -> None:
        with self.connection() as connection:
            connection.execute(
                """INSERT OR REPLACE INTO memories VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    memory.memory_id, memory.user_id, memory.project_id, memory.memory_type,
                    memory.content, memory.confidence, json.dumps(memory.provenance),
                    json.dumps(memory.related_document_ids), json.dumps(memory.citation_ids), memory.status,
                    memory.created_at.isoformat(), memory.updated_at.isoformat(),
                ),
            )

    def list_memories(self, user_id: str, project_id: str) -> list[MemoryRecord]:
        with self.connection() as connection:
            rows = connection.execute(
                "SELECT * FROM memories WHERE user_id=? AND project_id=?", (user_id, project_id)
            ).fetchall()
        return [
            MemoryRecord(
                memory_id=row["memory_id"], user_id=row["user_id"], project_id=row["project_id"],
                memory_type=row["memory_type"], content=row["content"], confidence=row["confidence"],
                provenance=json.loads(row["provenance_json"]),
                related_document_ids=json.loads(row["related_document_ids_json"]),
                citation_ids=json.loads(row["citation_ids_json"]), status=row["status"],
                created_at=row["created_at"], updated_at=row["updated_at"],
            )
            for row in rows
        ]

    def save_run(self, state: AgentState) -> None:
        now = datetime.now(UTC).isoformat()
        with self.connection() as connection:
            connection.execute(
                """INSERT OR REPLACE INTO runs
                (run_id, thread_id, intent, state_json, terminal_status, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, COALESCE((SELECT created_at FROM runs WHERE run_id=?), ?), ?)""",
                (
                    state.run_id, state.thread_id, state.intent, state.model_dump_json(),
                    state.terminal_status, state.run_id, now, now,
                ),
            )

    def get_run(self, run_id: str) -> AgentState | None:
        with self.connection() as connection:
            row = connection.execute("SELECT state_json FROM runs WHERE run_id=?", (run_id,)).fetchone()
        return AgentState.model_validate_json(row["state_json"]) if row else None

    @staticmethod
    def _document_from_row(row: sqlite3.Row) -> Document:
        data = dict(row)
        data["authors"] = json.loads(data.pop("authors_json"))
        data["keywords"] = json.loads(data.pop("keywords_json"))
        return Document.model_validate(data)
