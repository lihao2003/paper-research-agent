"""Rank-only reciprocal rank fusion and optional diversity quotas."""

from __future__ import annotations

from collections import defaultdict

from paper_research_agent.domain.models import RetrievalHit


def reciprocal_rank_fusion(
    ranked_lists: list[list[RetrievalHit]],
    *,
    rrf_k: int = 60,
    top_k: int | None = None,
    per_document_quota: int | None = None,
) -> list[RetrievalHit]:
    scores: dict[str, float] = defaultdict(float)
    representative: dict[str, RetrievalHit] = {}
    sources: dict[str, set[str]] = defaultdict(set)
    for ranked in ranked_lists:
        for fallback_rank, hit in enumerate(ranked, 1):
            rank = hit.rank or fallback_rank
            scores[hit.chunk_id] += 1.0 / (rrf_k + rank)
            representative.setdefault(hit.chunk_id, hit)
            sources[hit.chunk_id].add(hit.source)
    ordered = sorted(scores, key=lambda chunk_id: (-scores[chunk_id], chunk_id))
    output: list[RetrievalHit] = []
    document_counts: dict[str, int] = defaultdict(int)
    for chunk_id in ordered:
        hit = representative[chunk_id].model_copy(deep=True)
        if per_document_quota and document_counts[hit.document_id] >= per_document_quota:
            continue
        document_counts[hit.document_id] += 1
        hit.score = scores[chunk_id]
        hit.rank = len(output) + 1
        hit.source = "+".join(sorted(sources[chunk_id])) + "+rrf"
        output.append(hit)
        if top_k and len(output) >= top_k:
            break
    return output

