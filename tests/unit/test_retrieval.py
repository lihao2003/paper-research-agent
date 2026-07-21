from __future__ import annotations

from pathlib import Path

from conftest import make_pdf

from paper_research_agent.config import RetrievalConfig
from paper_research_agent.domain.models import RetrievalHit
from paper_research_agent.infrastructure.search import TantivySearchIndex
from paper_research_agent.rag.fusion import reciprocal_rank_fusion
from paper_research_agent.rag.reranking import BgeReranker, LazyBgeReranker
from paper_research_agent.rag.retrieval import HybridRetriever


def hit(chunk_id: str, document_id: str, rank: int, source: str) -> RetrievalHit:
    return RetrievalHit(
        chunk_id=chunk_id, document_id=document_id, text=chunk_id, score=99,
        rank=rank, source=source,
    )


def test_rrf_is_rank_based_and_deterministic() -> None:
    dense = [hit("a", "d1", 1, "dense"), hit("b", "d1", 2, "dense")]
    bm25 = [hit("b", "d1", 1, "bm25"), hit("a", "d1", 2, "bm25")]
    first = reciprocal_rank_fusion([dense, bm25], rrf_k=60)
    second = reciprocal_rank_fusion([dense, bm25], rrf_k=60)
    assert [item.chunk_id for item in first] == ["a", "b"]
    assert first == second
    assert first[0].score == first[1].score


def test_bge_reranker_scores_sorts_and_preserves_rrf_score() -> None:
    class ScoringModel:
        def __init__(self) -> None:
            self.pairs = []

        def predict(self, pairs, **kwargs):
            self.pairs = pairs
            assert kwargs == {"batch_size": 2, "show_progress_bar": False}
            return [0.1, 0.9, 0.5]

    model = ScoringModel()
    reranker = BgeReranker.__new__(BgeReranker)
    reranker.batch_size = 2
    reranker._model = model
    hits = [
        hit("a", "d1", 1, "dense+rrf"),
        hit("b", "d1", 2, "bm25+rrf"),
        hit("c", "d1", 3, "dense+bm25+rrf"),
    ]

    reranked = reranker.rerank("research question", hits, top_k=2)

    assert model.pairs == [("research question", "a"), ("research question", "b"), ("research question", "c")]
    assert [item.chunk_id for item in reranked] == ["b", "c"]
    assert [item.rank for item in reranked] == [1, 2]
    assert [item.score for item in reranked] == [0.9, 0.5]
    assert all(item.metadata["rrf_score"] == 99 for item in reranked)
    assert all(item.source.endswith("+reranker") for item in reranked)


def test_lazy_reranker_loads_on_first_use_and_can_be_unloaded() -> None:
    created = []

    class Delegate:
        def rerank(self, query, hits, top_k):
            return hits[:top_k]

    def create_delegate():
        delegate = Delegate()
        created.append(delegate)
        return delegate

    reranker = LazyBgeReranker(factory=create_delegate)
    hits = [hit("a", "d1", 1, "dense")]

    assert reranker.loaded is False
    assert reranker.rerank("question", hits, 1) == hits
    assert reranker.loaded is True
    assert len(created) == 1
    assert reranker.unload() is True
    assert reranker.loaded is False
    assert reranker.unload() is False


def test_hybrid_retriever_reranks_larger_fusion_candidate_pool() -> None:
    class Embedding:
        def embed_query(self, query):
            return [1.0]

    class VectorStore:
        def similarity_search(self, embedding, top_k, document_ids):
            return [hit("a", "d1", 1, "dense"), hit("b", "d1", 2, "dense")]

    class LexicalIndex:
        def search_papers(self, query, top_k):
            return ["d1"]

        def search_chunks(self, query, top_k, document_ids):
            return [hit("c", "d1", 1, "bm25"), hit("d", "d1", 2, "bm25")]

    class CapturingReranker:
        def __init__(self) -> None:
            self.candidates = []

        def rerank(self, query, hits, top_k):
            self.candidates = hits
            return hits[:top_k]

    reranker = CapturingReranker()
    retriever = HybridRetriever(
        RetrievalConfig(
            dense_top_k=2,
            bm25_top_k=2,
            final_top_k=2,
            reranker_candidate_top_k=4,
            enable_reranker=True,
        ),
        repository=None,
        embedding=Embedding(),
        vector_store=VectorStore(),
        lexical_index=LexicalIndex(),
        reranker=reranker,
    )

    result = retriever.retrieve("question")

    assert len(reranker.candidates) == 4
    assert len(result.hits) == 2


def test_single_paper_retrieval_never_crosses_filter(application, tmp_path: Path) -> None:
    first = application.documents.add_document(
        make_pdf(tmp_path / "one.pdf", "Alpha", "transformer evidence retrieval")
    ).document
    second = application.documents.add_document(
        make_pdf(tmp_path / "two.pdf", "Beta", "transformer evidence retrieval")
    ).document
    result = application.retriever.retrieve("transformer evidence", target_document_ids=[first.document_id])
    assert result.hits
    assert {item.document_id for item in result.hits} == {first.document_id}
    assert second.document_id not in {item.document_id for item in result.hits}


def test_multi_paper_workflow_covers_all_targets(application, tmp_path: Path) -> None:
    first = application.documents.add_document(
        make_pdf(tmp_path / "compare1.pdf", "Method Alpha", "hybrid retrieval improves citation")
    ).document
    second = application.documents.add_document(
        make_pdf(tmp_path / "compare2.pdf", "Method Beta", "hybrid retrieval reduces latency")
    ).document
    state = application.workflow.invoke(
        "比较两篇论文的方法和实验优缺点", [first.document_id, second.document_id]
    )
    assert state.intent == "multi_paper_comparison"
    assert {item.document_id for item in state.retrieved_evidence} == {first.document_id, second.document_id}
    assert state.terminal_status in {"completed", "partial"}


def test_tantivy_indexes_papers_chunks_assets_and_deletes(application, tmp_path: Path) -> None:
    result = application.documents.add_document(
        make_pdf(tmp_path / "tantivy.pdf", "Tantivy Paper", "hybrid lexical retrieval", with_figure=True)
    )
    document = result.document
    sections = application.repository.get_sections(document.document_id)
    chunks = application.repository.get_children([document.document_id])
    assets = application.repository.get_assets(document.document_id)
    index = TantivySearchIndex(tmp_path / "tantivy-index")
    index.index_paper(document, sections)
    index.index_paper(document, sections)  # writer lock must be released between updates
    index.index_chunks(chunks)
    index.index_chunks(chunks)
    for asset in assets:
        index.index_asset(
            asset.asset_id, document.document_id,
            "\n".join([document.title, asset.section_path, asset.label, asset.caption, *asset.referenced_by_text]),
        )
    assert index.search_papers("Tantivy Paper", 5) == [document.document_id]
    assert index.search_chunks("hybrid lexical", 5, [document.document_id])
    assert index.search_assets("accuracy latency", 5, [document.document_id])[0].metadata["asset_id"] == assets[0].asset_id
    index.delete_document(document.document_id)
    assert not index.contains_document(document.document_id)


def test_visual_asset_hybrid_retrieval(application, tmp_path: Path) -> None:
    document = application.documents.add_document(
        make_pdf(tmp_path / "asset-search.pdf", "Asset Search", "visual evidence", with_figure=True)
    ).document
    result = application.retriever.retrieve_media(
        "accuracy and latency", target_document_ids=[document.document_id]
    )
    assert result.hits
    assert all(hit.document_id == document.document_id for hit in result.hits)
    assert result.hits[0].metadata["asset_id"]
