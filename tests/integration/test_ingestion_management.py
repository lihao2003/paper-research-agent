from __future__ import annotations

import time
import uuid
from pathlib import Path

import pytest
from conftest import make_pdf

from paper_research_agent.application import PaperResearchApplication
from paper_research_agent.config import VectorStoreConfig
from paper_research_agent.domain.models import MediaAsset, MemoryRecord, Section
from paper_research_agent.errors import DocumentNotFoundError
from paper_research_agent.infrastructure.vector_store import InMemoryVectorStore
from paper_research_agent.rag.pdf import PyMuPDFParser


def test_same_pdf_uploaded_twice_is_not_duplicated(application, tmp_path: Path) -> None:
    pdf = make_pdf(tmp_path / "paper.pdf", "Stable Paper", "A retrieval method uses evidence")
    first = application.documents.add_document(pdf)
    second = application.documents.add_document(pdf)
    assert first.document.document_id == second.document.document_id
    assert second.duplicate is True
    assert len(application.documents.list_documents()) == 1
    assert application.vector_store.count() == first.child_chunk_count


def test_ingestion_reports_stages_and_releases_reranker(application, tmp_path: Path) -> None:
    class LoadedReranker:
        def __init__(self) -> None:
            self.unload_count = 0

        def unload(self) -> bool:
            self.unload_count += 1
            return True

    reranker = LoadedReranker()
    application.documents.reranker = reranker
    progress = []

    result = application.documents.add_document(
        make_pdf(tmp_path / "progress.pdf", "Progress Paper", "observable ingestion"),
        progress_callback=lambda stage, percent: progress.append((stage, percent)),
    )

    assert [stage for stage, _ in progress] == [
        "parsing", "chunking", "embedding", "indexing", "verifying", "completed"
    ]
    assert [percent for _, percent in progress] == [10, 35, 55, 75, 95, 100]
    assert reranker.unload_count == 1

    application.documents.reindex_document(result.document.document_id)
    assert reranker.unload_count == 2


def test_interrupted_ingestion_can_be_retried_safely(application, tmp_path: Path) -> None:
    pdf = make_pdf(tmp_path / "interrupted.pdf", "Interrupted Paper", "retryable ingestion")
    working_parser = application.documents.parser

    class InterruptingParser:
        def parse(self, pdf_path, document_id):
            raise KeyboardInterrupt

    application.documents.parser = InterruptingParser()
    with pytest.raises(KeyboardInterrupt):
        application.documents.add_document(pdf)
    assert application.documents.list_documents()[0].ingestion_status == "failed"

    application.documents.parser = working_parser
    retried = application.documents.add_document(pdf)
    assert retried.duplicate is False
    assert retried.document.ingestion_status == "active"


def test_corrupted_vector_delete_rebuilds_from_active_sqlite(application, tmp_path: Path) -> None:
    active = application.documents.add_document(
        make_pdf(tmp_path / "active.pdf", "Active Paper", "preserved evidence")
    )

    class CorruptOnceVectorStore(InMemoryVectorStore):
        def __init__(self):
            super().__init__()
            self.corrupted = True
            self.reset_count = 0

        def delete_by_document_id(self, document_id: str) -> None:
            if self.corrupted:
                self.corrupted = False
                raise RuntimeError("corrupted hnsw segment")
            super().delete_by_document_id(document_id)

        def reset_collection(self) -> None:
            self.reset_count += 1
            super().reset_collection()

    corrupted = CorruptOnceVectorStore()
    application.documents.vector_store = corrupted
    application.documents._delete_chunk_vectors_safely("failed-document")

    active_chunks = application.repository.get_children([active.document.document_id])
    assert corrupted.reset_count == 1
    assert corrupted.count() == len(active_chunks)
    assert corrupted.get_by_ids([chunk.chunk_id for chunk in active_chunks])


def test_hnsw_compaction_failure_rebuilds_and_retries_upsert(
    application, tmp_path: Path
) -> None:
    active = application.documents.add_document(
        make_pdf(tmp_path / "active-before-corruption.pdf", "Active", "preserved chunks")
    )

    class CorruptOnceUpsertStore(InMemoryVectorStore):
        def __init__(self) -> None:
            super().__init__()
            self.corrupted = True
            self.reset_count = 0

        def upsert_chunks(self, chunks, embeddings) -> None:
            if self.corrupted:
                self.corrupted = False
                raise RuntimeError(
                    "Error in compaction: Error constructing hnsw segment reader: "
                    "Error loading hnsw index"
                )
            super().upsert_chunks(chunks, embeddings)

        def reset_collection(self) -> None:
            self.reset_count += 1
            super().reset_collection()

    recovered = CorruptOnceUpsertStore()
    application.documents.vector_store = recovered
    progress = []
    imported = application.documents.add_document(
        make_pdf(tmp_path / "after-corruption.pdf", "Recovered", "new chunks"),
        progress_callback=lambda stage, percent: progress.append((stage, percent)),
    )

    expected_ids = [active.document.document_id, imported.document.document_id]
    expected_chunks = application.repository.get_children(expected_ids)
    assert recovered.reset_count == 1
    assert recovered.count() == len(expected_chunks)
    assert len(recovered.get_by_ids([chunk.chunk_id for chunk in expected_chunks])) == len(
        expected_chunks
    )
    assert ("repairing_index", 80) in progress


def test_long_section_figure_reference_linking_is_linear() -> None:
    document_id = "doc"
    asset = MediaAsset(
        asset_id="asset", document_id=document_id, asset_type="figure", label="Figure 1",
        page_number=1, bounding_box=(0, 0, 10, 10), image_path="asset.png",
        caption="Figure 1. Result",
    )
    section = Section(
        section_id="section", document_id=document_id, title="Results",
        section_path="Results", page_start=1, page_end=1,
        text=("long text without sentence boundaries " * 10000) + " as shown in Figure 1",
    )
    started = time.perf_counter()
    PyMuPDFParser._link_references([asset], [section], "Paper")
    assert time.perf_counter() - started < 1.0
    assert asset.referenced_by_text
    assert len(asset.referenced_by_text[0]) <= 600


def test_parent_child_relationships_are_persisted(application, tmp_path: Path) -> None:
    result = application.documents.add_document(
        make_pdf(tmp_path / "chunks.pdf", "Chunk Paper", "Semantic parent-child chunking")
    )
    children = application.repository.get_children([result.document.document_id])
    assert children
    assert all(application.repository.get_parent(child.parent_id) is not None for child in children)
    assert all(child.document_id == result.document.document_id for child in children)


def test_figure_caption_page_section_and_reference_are_linked(application, tmp_path: Path) -> None:
    result = application.documents.add_document(
        make_pdf(tmp_path / "visual.pdf", "Visual Paper", "A multimodal agent", with_figure=True)
    )
    assets = application.repository.get_assets(result.document.document_id)
    assert len(assets) == 1
    asset = assets[0]
    assert asset.label.lower().startswith("figure 1")
    assert "Accuracy and latency" in asset.caption
    assert asset.page_number == 1
    assert asset.section_id and asset.section_path
    assert Path(asset.image_path).exists()
    assert asset.bounding_box[2] > asset.bounding_box[0]
    assert asset.source_chunk_ids
    application.documents.reindex_document(result.document.document_id)
    assert len(application.repository.get_assets(result.document.document_id)) == 1


def test_duplicate_figure_label_on_page_is_consolidated(application, tmp_path: Path) -> None:
    result = application.documents.add_document(
        make_pdf(
            tmp_path / "duplicate-visual.pdf",
            "Duplicate Visual Paper",
            "A multimodal agent",
            with_figure=True,
            duplicate_figure_label=True,
        )
    )
    assets = application.repository.get_assets(result.document.document_id)
    assert len(assets) == 1
    assert assets[0].label == "Figure 1"


def test_delete_removes_everything_and_is_idempotent(application, tmp_path: Path) -> None:
    result = application.documents.add_document(
        make_pdf(tmp_path / "delete.pdf", "Delete Paper", "A method to be removed", with_figure=True)
    )
    document_id = result.document.document_id
    application.memory.remember(MemoryRecord(
        memory_id=str(uuid.uuid4()), user_id="u", project_id="p", memory_type="fact",
        content="This paper is scheduled for deletion", confidence=0.8,
        provenance=["chunk"], related_document_ids=[document_id], citation_ids=["citation"],
    ))
    stored_pdf = application.settings.paths.papers_dir / f"{document_id}.pdf"
    asset_paths = [Path(asset.image_path) for asset in application.repository.get_assets(document_id)]
    assert application.documents.delete_document(document_id) is True
    assert application.documents.delete_document(document_id) is False
    assert not stored_pdf.exists()
    assert all(not path.exists() for path in asset_paths)
    assert not application.vector_store.similarity_search(
        application.embedding.embed_query("removed"), 10, [document_id]
    )
    assert not application.lexical_index.contains_document(document_id)
    assert application.repository.list_memories("u", "p") == []
    with pytest.raises(DocumentNotFoundError):
        application.repository.get_document(document_id)


def test_production_chroma_and_tantivy_vertical_slice(settings, tmp_path: Path) -> None:
    production_settings = settings.model_copy(
        update={"vector_store": VectorStoreConfig(backend="chroma", collection="production-test")}
    )
    app = PaperResearchApplication(production_settings, offline=True)
    try:
        result = app.documents.add_document(
            make_pdf(tmp_path / "production.pdf", "Production Slice", "hybrid production retrieval")
        )
        document_id = result.document.document_id
        retrieval = app.retriever.retrieve("hybrid production", target_document_ids=[document_id])
        assert retrieval.hits
        assert {hit.document_id for hit in retrieval.hits} == {document_id}
        assert app.lexical_index.contains_document(document_id)
        app.vector_store.reset_collection()
        assert app.vector_store.count() == 0
        app.documents.reindex_document(document_id)
        assert app.vector_store.count() == result.child_chunk_count
        assert app.documents.delete_document(document_id)
        assert not app.lexical_index.contains_document(document_id)
        assert app.vector_store.count() == 0
    finally:
        app.close()
