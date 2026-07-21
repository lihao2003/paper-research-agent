"""Two-level hybrid retrieval with child recall and parent expansion."""

from __future__ import annotations

import uuid

from paper_research_agent.config import RetrievalConfig
from paper_research_agent.domain.models import Citation, Evidence, RetrievalResult
from paper_research_agent.infrastructure.search import LexicalIndex
from paper_research_agent.infrastructure.sqlite import SQLiteRepository

from .fusion import reciprocal_rank_fusion


class HybridRetriever:
    def __init__(
        self,
        config: RetrievalConfig,
        repository: SQLiteRepository,
        embedding,
        vector_store,
        lexical_index: LexicalIndex,
        reranker=None,
        media_vector_index=None,
    ) -> None:
        self.config = config
        self.repository = repository
        self.embedding = embedding
        self.vector_store = vector_store
        self.lexical_index = lexical_index
        self.reranker = reranker
        self.media_vector_index = media_vector_index

    def retrieve(
        self,
        query: str,
        *,
        target_document_ids: list[str] | None = None,
        rewritten_queries: list[str] | None = None,
        hyde_query: str | None = None,
    ) -> RetrievalResult:
        targets = list(target_document_ids or [])
        if not targets:
            targets = self.lexical_index.search_papers(query, self.config.paper_top_k)
        if not targets:
            return RetrievalResult(query=query)
        queries = [query]
        if self.config.enable_query_rewrite:
            queries.extend((rewritten_queries or [])[:3])
        dense_queries = list(queries)
        if self.config.enable_hyde and hyde_query:
            dense_queries.append(hyde_query)
        ranked_lists = []
        for item in dense_queries:
            ranked_lists.append(self.vector_store.similarity_search(
                self.embedding.embed_query(item), self.config.dense_top_k, targets
            ))
        for item in queries:
            ranked_lists.append(self.lexical_index.search_chunks(item, self.config.bm25_top_k, targets))
        reranking_enabled = self.reranker is not None and self.config.enable_reranker
        fusion_top_k = (
            max(self.config.reranker_candidate_top_k, self.config.final_top_k)
            if reranking_enabled else self.config.final_top_k
        )
        fused = reciprocal_rank_fusion(
            ranked_lists, rrf_k=self.config.rrf_k, top_k=fusion_top_k,
            per_document_quota=self.config.per_document_quota if len(targets) > 1 else None,
        )
        if reranking_enabled:
            fused = self.reranker.rerank(query, fused, self.config.final_top_k)
        return RetrievalResult(
            query=query, hits=fused, candidate_document_ids=targets,
            query_variants=dense_queries,
        )

    def retrieve_media(
        self, query: str, *, target_document_ids: list[str] | None = None
    ) -> RetrievalResult:
        targets = list(target_document_ids or [])
        dense = (
            self.media_vector_index.search(
                self.embedding.embed_query(query), self.config.dense_top_k, targets or None
            )
            if self.media_vector_index else []
        )
        lexical = self.lexical_index.search_assets(query, self.config.bm25_top_k, targets or None)
        fused = reciprocal_rank_fusion(
            [dense, lexical], rrf_k=self.config.rrf_k, top_k=self.config.final_top_k,
        )
        return RetrievalResult(
            query=query, hits=fused, candidate_document_ids=targets,
            query_variants=[query],
        )

    def get_media_assets(self, query: str, document_ids: list[str] | None = None):
        result = self.retrieve_media(query, target_document_ids=document_ids)
        asset_ids = {str(hit.metadata.get("asset_id", "")) for hit in result.hits}
        assets = []
        for document_id in result.candidate_document_ids or (document_ids or []):
            assets.extend(
                asset for asset in self.repository.get_assets(document_id)
                if asset.asset_id in asset_ids
            )
        return sorted(assets, key=lambda asset: (asset.document_id, asset.page_number, asset.asset_id))

    def to_evidence(self, result: RetrievalResult) -> list[Evidence]:
        evidence: list[Evidence] = []
        for hit in result.hits:
            document = self.repository.get_document(hit.document_id)
            child = self.repository.get_child(hit.chunk_id)
            if not child:
                continue
            parent = self.repository.get_parent(child.parent_id) if self.config.enable_parent_expansion else None
            citation = Citation(
                citation_id=str(uuid.uuid5(uuid.NAMESPACE_URL, f"citation:{child.chunk_id}")),
                document_id=document.document_id, title=document.title, page=child.page_start,
                section_path=child.section_path, chunk_id=child.chunk_id,
            )
            assets = [
                asset.asset_id for asset in self.repository.get_assets(document.document_id)
                if child.chunk_id in asset.source_chunk_ids
            ]
            evidence.append(Evidence(
                evidence_id=str(uuid.uuid5(uuid.NAMESPACE_URL, f"evidence:{child.chunk_id}")),
                chunk_id=child.chunk_id, document_id=child.document_id, text=child.text,
                page=child.page_start, section_path=child.section_path, score=hit.score,
                citation=citation, parent_text=parent.text if parent else None, asset_ids=assets,
            ))
        return evidence
