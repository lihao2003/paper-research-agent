"""Paper/chunk lexical indexes with a deterministic offline implementation."""

from __future__ import annotations

import math
import re
from collections import Counter

from paper_research_agent.domain.models import ChildChunk, Document, RetrievalHit, Section


def tokenize(text: str) -> list[str]:
    return re.findall(r"[\w\u4e00-\u9fff]+", text.lower())


class LexicalIndex:
    """Deterministic BM25 index; also acts as the no-native-dependency fallback."""

    def __init__(self) -> None:
        self._papers: dict[str, str] = {}
        self._chunks: dict[str, ChildChunk] = {}
        self._assets: dict[str, tuple[str, str]] = {}

    def index_paper(self, document: Document, sections: list[Section]) -> None:
        headings = " ".join(section.title for section in sections)
        self._papers[document.document_id] = " ".join([
            document.title, document.abstract, " ".join(document.authors),
            " ".join(document.keywords), headings,
        ])

    def index_chunks(self, chunks: list[ChildChunk]) -> None:
        self._chunks.update({chunk.chunk_id: chunk for chunk in chunks})

    def index_asset(self, asset_id: str, document_id: str, representation: str) -> None:
        self._assets[asset_id] = (document_id, representation)

    def search_assets(
        self, query: str, top_k: int, document_ids: list[str] | None = None
    ) -> list[RetrievalHit]:
        allowed = set(document_ids or [])
        corpus = {
            asset_id: text for asset_id, (document_id, text) in self._assets.items()
            if not allowed or document_id in allowed
        }
        scores = self._bm25(query, corpus)
        return [
            RetrievalHit(
                chunk_id=asset_id, document_id=self._assets[asset_id][0],
                text=self._assets[asset_id][1], score=score, rank=rank,
                source="asset_bm25", metadata={"asset_id": asset_id},
            )
            for rank, (asset_id, score) in enumerate(scores[:top_k], 1)
        ]

    def search_papers(self, query: str, top_k: int) -> list[str]:
        scores = self._bm25(query, self._papers)
        return [key for key, _ in scores[:top_k]]

    def search_chunks(
        self, query: str, top_k: int, document_ids: list[str] | None = None
    ) -> list[RetrievalHit]:
        allowed = set(document_ids or [])
        corpus = {
            chunk_id: chunk.text
            for chunk_id, chunk in self._chunks.items()
            if not allowed or chunk.document_id in allowed
        }
        scores = self._bm25(query, corpus)
        return [
            RetrievalHit(
                chunk_id=chunk_id, document_id=self._chunks[chunk_id].document_id,
                text=self._chunks[chunk_id].text, score=score, rank=rank, source="bm25",
                parent_id=self._chunks[chunk_id].parent_id,
                section_path=self._chunks[chunk_id].section_path,
                page_start=self._chunks[chunk_id].page_start,
            )
            for rank, (chunk_id, score) in enumerate(scores[:top_k], 1)
        ]

    def delete_document(self, document_id: str) -> None:
        self._papers.pop(document_id, None)
        self._chunks = {key: value for key, value in self._chunks.items() if value.document_id != document_id}
        self._assets = {key: value for key, value in self._assets.items() if value[0] != document_id}

    def contains_document(self, document_id: str) -> bool:
        return document_id in self._papers or any(
            chunk.document_id == document_id for chunk in self._chunks.values()
        )

    @staticmethod
    def _bm25(query: str, corpus: dict[str, str]) -> list[tuple[str, float]]:
        if not corpus:
            return []
        query_terms = tokenize(query)
        documents = {key: tokenize(text) for key, text in corpus.items()}
        average_length = sum(map(len, documents.values())) / len(documents)
        document_frequency = Counter(
            term for terms in documents.values() for term in set(terms)
        )
        scores: list[tuple[str, float]] = []
        for key, terms in documents.items():
            counts = Counter(terms)
            score = 0.0
            for term in query_terms:
                frequency = counts[term]
                if not frequency:
                    continue
                inverse_frequency = math.log(
                    1 + (len(documents) - document_frequency[term] + 0.5) / (document_frequency[term] + 0.5)
                )
                denominator = frequency + 1.5 * (1 - 0.75 + 0.75 * len(terms) / max(average_length, 1))
                score += inverse_frequency * frequency * 2.5 / denominator
            if score > 0:
                scores.append((key, score))
        return sorted(scores, key=lambda item: (-item[1], item[0]))


class TantivySearchIndex:
    """Persistent paper, child-chunk, and visual-asset BM25 indexes."""

    def __init__(self, index_directory) -> None:
        import tantivy

        self._tantivy = tantivy
        self.index_directory = index_directory
        self.index_directory.mkdir(parents=True, exist_ok=True)
        self._papers = self._open_index(
            "papers",
            raw_fields=("document_id",),
            text_fields=("title", "abstract", "authors", "keywords", "section_headings", "metadata"),
        )
        self._chunks = self._open_index(
            "chunks",
            raw_fields=("chunk_id", "document_id"),
            text_fields=("content", "section_path"),
            integer_fields=("page_start",),
        )
        self._assets = self._open_index(
            "assets",
            raw_fields=("asset_id", "document_id"),
            text_fields=("content",),
        )

    def _open_index(
        self,
        name: str,
        *,
        raw_fields: tuple[str, ...],
        text_fields: tuple[str, ...],
        integer_fields: tuple[str, ...] = (),
    ):
        builder = self._tantivy.SchemaBuilder()
        for field in raw_fields:
            builder.add_text_field(field, stored=True, tokenizer_name="raw")
        for field in text_fields:
            builder.add_text_field(field, stored=True)
        for field in integer_fields:
            builder.add_unsigned_field(field, stored=True, indexed=True)
        schema = builder.build()
        path = self.index_directory / name
        path.mkdir(parents=True, exist_ok=True)
        return self._tantivy.Index(schema, path=str(path), reuse=True)

    @staticmethod
    def _first(document: dict[str, list[object]], field: str, default=""):
        values = document.get(field, [])
        return values[0] if values else default

    def index_paper(self, document: Document, sections: list[Section]) -> None:
        writer = self._papers.writer()
        writer.delete_documents("document_id", document.document_id)
        writer.add_document(self._tantivy.Document(
            document_id=document.document_id,
            title=document.title,
            abstract=document.abstract,
            authors=" ".join(document.authors),
            keywords=" ".join(document.keywords),
            section_headings=" ".join(section.title for section in sections),
            metadata=" ".join(filter(None, [document.doi or "", document.language])),
        ))
        self._commit_and_close(writer, self._papers)

    def index_chunks(self, chunks: list[ChildChunk]) -> None:
        if not chunks:
            return
        writer = self._chunks.writer()
        for chunk in chunks:
            writer.delete_documents("chunk_id", chunk.chunk_id)
            document = self._tantivy.Document(
                chunk_id=chunk.chunk_id, document_id=chunk.document_id, content=chunk.text,
                section_path=chunk.section_path,
            )
            document.add_unsigned("page_start", chunk.page_start)
            writer.add_document(document)
        self._commit_and_close(writer, self._chunks)

    def index_asset(self, asset_id: str, document_id: str, representation: str) -> None:
        writer = self._assets.writer()
        writer.delete_documents("asset_id", asset_id)
        writer.add_document(self._tantivy.Document(
            asset_id=asset_id, document_id=document_id, content=representation,
        ))
        self._commit_and_close(writer, self._assets)

    def search_papers(self, query: str, top_k: int) -> list[str]:
        results = self._search(
            self._papers, query,
            ["title", "abstract", "authors", "keywords", "section_headings", "metadata"],
            top_k, None,
        )
        return [str(self._first(document, "document_id")) for _, document in results]

    def search_chunks(
        self, query: str, top_k: int, document_ids: list[str] | None = None
    ) -> list[RetrievalHit]:
        results = self._search(self._chunks, query, ["content", "section_path"], top_k, document_ids)
        return [
            RetrievalHit(
                chunk_id=str(self._first(document, "chunk_id")),
                document_id=str(self._first(document, "document_id")),
                text=str(self._first(document, "content")), score=float(score), rank=rank,
                source="tantivy_bm25", section_path=str(self._first(document, "section_path")),
                page_start=int(self._first(document, "page_start", 0)),
            )
            for rank, (score, document) in enumerate(results, 1)
        ]

    def search_assets(
        self, query: str, top_k: int, document_ids: list[str] | None = None
    ) -> list[RetrievalHit]:
        results = self._search(self._assets, query, ["content"], top_k, document_ids)
        return [
            RetrievalHit(
                chunk_id=str(self._first(document, "asset_id")),
                document_id=str(self._first(document, "document_id")),
                text=str(self._first(document, "content")), score=float(score), rank=rank,
                source="asset_tantivy_bm25",
                metadata={"asset_id": str(self._first(document, "asset_id"))},
            )
            for rank, (score, document) in enumerate(results, 1)
        ]

    def _search(self, index, query: str, fields: list[str], top_k: int, document_ids: list[str] | None):
        parsed = index.parse_query(query, default_field_names=fields)
        allowed = set(document_ids or [])
        searcher = index.searcher()
        limit = max(top_k, top_k * max(10, len(allowed)))
        result = searcher.search(parsed, limit=limit)
        output = []
        for score, address in result.hits:
            document = searcher.doc(address).to_dict()
            if allowed and str(self._first(document, "document_id")) not in allowed:
                continue
            output.append((score, document))
            if len(output) >= top_k:
                break
        return output

    def delete_document(self, document_id: str) -> None:
        for index in (self._papers, self._chunks, self._assets):
            writer = index.writer()
            writer.delete_documents("document_id", document_id)
            self._commit_and_close(writer, index)

    @staticmethod
    def _commit_and_close(writer, index) -> None:
        writer.commit()
        # Tantivy commit publishes changes but deliberately keeps the writer lock.
        # This consumes the writer, waits for merges, and releases the lock now.
        writer.wait_merging_threads()
        index.reload()

    def contains_document(self, document_id: str) -> bool:
        for index, fields in (
            (self._papers, ["title", "abstract", "authors", "keywords", "section_headings", "metadata"]),
            (self._chunks, ["content", "section_path"]),
            (self._assets, ["content"]),
        ):
            searcher = index.searcher()
            query = index.parse_query(f'document_id:"{document_id}"', default_field_names=fields)
            if searcher.search(query, limit=1).count:
                return True
        return False
