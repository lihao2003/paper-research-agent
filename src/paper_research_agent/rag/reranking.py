"""Cross-encoder reranking adapters."""

from __future__ import annotations

from typing import Any

from paper_research_agent.domain.models import RetrievalHit


class BgeReranker:
    """Local ``BAAI/bge-reranker-v2-m3`` cross-encoder adapter."""

    def __init__(
        self,
        model_name: str = "BAAI/bge-reranker-v2-m3",
        *,
        device: str = "cpu",
        batch_size: int = 4,
        max_length: int = 512,
    ) -> None:
        from sentence_transformers import CrossEncoder

        self.model_name = model_name
        self.batch_size = batch_size
        self._model = CrossEncoder(model_name, device=device, max_length=max_length)

    def rerank(
        self, query: str, hits: list[RetrievalHit], top_k: int
    ) -> list[RetrievalHit]:
        if not hits or top_k <= 0:
            return []

        pairs = [(query, hit.text) for hit in hits]
        raw_scores: Any = self._model.predict(
            pairs,
            batch_size=self.batch_size,
            show_progress_bar=False,
        )
        scored = list(zip(hits, (float(score) for score in raw_scores), strict=True))
        scored.sort(key=lambda item: (-item[1], item[0].rank, item[0].chunk_id))

        output: list[RetrievalHit] = []
        for rank, (original, score) in enumerate(scored[:top_k], 1):
            hit = original.model_copy(deep=True)
            hit.metadata["rrf_score"] = original.score
            hit.score = score
            hit.rank = rank
            hit.source = f"{original.source}+reranker"
            output.append(hit)
        return output
