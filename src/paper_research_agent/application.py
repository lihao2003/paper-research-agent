"""Application composition root."""

from __future__ import annotations

from paper_research_agent.agent import ResearchWorkflow
from paper_research_agent.agent.tools import ResearchTools
from paper_research_agent.config import Settings, load_settings
from paper_research_agent.context import ContextCompressor
from paper_research_agent.domain.models import IngestionStatus
from paper_research_agent.infrastructure.search import LexicalIndex, TantivySearchIndex
from paper_research_agent.infrastructure.sqlite import SQLiteRepository
from paper_research_agent.infrastructure.vector_store import (
    ChromaMediaVectorIndex,
    InMemoryMediaVectorIndex,
    create_vector_store,
)
from paper_research_agent.llm import create_embedding, create_llm, create_reranker
from paper_research_agent.memory import MemoryService
from paper_research_agent.observability import RunTracer
from paper_research_agent.rag.answering import AnswerService
from paper_research_agent.rag.chunking import ParentChildChunker
from paper_research_agent.rag.ingestion import DocumentService
from paper_research_agent.rag.pdf import PyMuPDFParser
from paper_research_agent.rag.retrieval import HybridRetriever


class PaperResearchApplication:
    def __init__(
        self,
        settings: Settings | None = None,
        *,
        offline: bool = False,
        embedding=None,
        llm=None,
        reranker=None,
        vector_store=None,
    ) -> None:
        self.settings = settings or load_settings()
        self.repository = SQLiteRepository(self.settings.paths.database_path)
        self.embedding = embedding or create_embedding(self.settings, offline=offline)
        self.llm = llm or create_llm(self.settings, offline=offline)
        self.reranker = reranker or create_reranker(self.settings, offline=offline)
        self.vector_store = vector_store or create_vector_store(
            self.settings.vector_store.backend,
            self.settings.paths.chroma_dir,
            self.settings.vector_store.collection,
        )
        if self.settings.vector_store.backend == "memory":
            self.lexical_index = LexicalIndex()
            self.media_vector_index = InMemoryMediaVectorIndex()
        else:
            self.lexical_index = TantivySearchIndex(self.settings.paths.indexes_dir / "tantivy")
            self.media_vector_index = ChromaMediaVectorIndex(
                self.settings.paths.chroma_dir, "paper_media_assets"
            )
        self._hydrate_lexical_index()
        self.documents = DocumentService(
            self.settings, self.repository, PyMuPDFParser(self.settings.paths.assets_dir),
            ParentChildChunker(self.settings.chunking), self.embedding, self.vector_store,
            self.lexical_index, self.media_vector_index,
        )
        self.retriever = HybridRetriever(
            self.settings.retrieval, self.repository, self.embedding, self.vector_store,
            self.lexical_index, reranker=self.reranker,
            media_vector_index=self.media_vector_index,
        )
        self.answers = AnswerService(self.llm)
        self.memory = MemoryService(self.repository, self.embedding)
        self.context_compressor = ContextCompressor(self.settings.context)
        self.tracer = RunTracer(self.settings.paths.indexes_dir / "runs.jsonl")
        self.tools = ResearchTools(self.repository, self.retriever, self.memory)
        self.workflow = ResearchWorkflow(
            self.settings.agent, self.retriever, self.answers,
            self.settings.paths.database_path.with_name("checkpoints.sqlite3"),
            memory_service=self.memory,
            context_compressor=self.context_compressor,
            repository=self.repository,
            tracer=self.tracer,
        )

    def _hydrate_lexical_index(self) -> None:
        for document in self.repository.list_documents():
            if document.ingestion_status != IngestionStatus.ACTIVE:
                continue
            if self.lexical_index.contains_document(document.document_id):
                continue
            sections = self.repository.get_sections(document.document_id)
            self.lexical_index.index_paper(document, sections)
            self.lexical_index.index_chunks(self.repository.get_children([document.document_id]))
            for asset in self.repository.get_assets(document.document_id):
                representation = "\n".join([
                    document.title, asset.section_path, asset.label, asset.caption,
                    *asset.referenced_by_text,
                ])
                self.lexical_index.index_asset(asset.asset_id, document.document_id, representation)
                self.media_vector_index.upsert(
                    asset.asset_id, document.document_id, representation,
                    self.embedding.embed_query(representation),
                )

    def health(self) -> dict[str, object]:
        return {
            "database": self.settings.paths.database_path.exists(),
            "vector_store": self.vector_store.health_check(),
            "vector_count": self.vector_store.count(),
            "document_count": len(self.repository.list_documents()),
            "llm_provider": type(self.llm).__name__,
            "embedding_provider": type(self.embedding).__name__,
            "reranker_provider": type(self.reranker).__name__ if self.reranker else None,
        }

    def close(self) -> None:
        self.workflow.close()
        self.vector_store.close()
        self.tracer.close()
