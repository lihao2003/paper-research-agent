"""Evaluation runner with JSON/CSV export and explicit optional RAGAS integration."""

from __future__ import annotations

import csv
import json
import time
from pathlib import Path

from paper_research_agent.domain.models import EvaluationSample

from .metrics import (
    cross_document_coverage,
    hit_rate_at_k,
    ndcg_at_k,
    recall_at_k,
    reciprocal_rank_at_k,
)

ABLATIONS = {
    "dense_only": {"dense": True, "bm25": False},
    "bm25_only": {"dense": False, "bm25": True},
    "hybrid_rrf": {"dense": True, "bm25": True, "rrf": True},
    "reranker": {"reranker": True},
    "query_rewrite": {"query_rewrite": True},
    "hyde": {"hyde": True},
    "parent_expansion": {"parent_expansion": True},
    "memory": {"memory": True},
    "context_compression": {"context_compression": True},
}


class EvaluationRunner:
    def __init__(self, retriever) -> None:
        self.retriever = retriever

    def run(self, samples: list[EvaluationSample]) -> list[dict[str, object]]:
        rows: list[dict[str, object]] = []
        for sample in samples:
            started = time.perf_counter()
            result = self.retriever.retrieve(sample.question, target_document_ids=sample.target_document_ids)
            latency_ms = (time.perf_counter() - started) * 1000
            chunk_ids = [hit.chunk_id for hit in result.hits]
            document_ids = result.candidate_document_ids
            gold = set(sample.gold_chunk_ids)
            gold_documents = set(sample.gold_document_ids)
            rows.append({
                "sample_id": sample.sample_id,
                "paper_recall_at_5": recall_at_k(document_ids, gold_documents, 5),
                "paper_recall_at_10": recall_at_k(document_ids, gold_documents, 10),
                "paper_mrr_at_5": reciprocal_rank_at_k(document_ids, gold_documents, 5),
                "paper_hit_rate_at_1": hit_rate_at_k(document_ids, gold_documents, 1),
                "paper_ndcg_at_10": ndcg_at_k(document_ids, gold_documents, 10),
                "evidence_recall_at_5": recall_at_k(chunk_ids, gold, 5),
                "evidence_recall_at_10": recall_at_k(chunk_ids, gold, 10),
                "mrr_at_5": reciprocal_rank_at_k(chunk_ids, gold, 5),
                "ndcg_at_10": ndcg_at_k(chunk_ids, gold, 10),
                "cross_paper_evidence_coverage": cross_document_coverage(
                    [hit.document_id for hit in result.hits], gold_documents
                ),
                "query_latency_ms": latency_ms,
                "retrieved_chunk_ids": chunk_ids,
            })
        return rows

    @staticmethod
    def export(rows: list[dict[str, object]], output_prefix: Path) -> tuple[Path, Path]:
        json_path = output_prefix.with_suffix(".json")
        csv_path = output_prefix.with_suffix(".csv")
        json_path.parent.mkdir(parents=True, exist_ok=True)
        json_path.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
        fieldnames = sorted({key for row in rows for key in row})
        with csv_path.open("w", encoding="utf-8-sig", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=fieldnames)
            writer.writeheader()
            for row in rows:
                writer.writerow({key: json.dumps(value, ensure_ascii=False) if isinstance(value, (list, dict)) else value for key, value in row.items()})
        return json_path, csv_path

    @staticmethod
    def ragas_available() -> bool:
        try:
            import ragas  # noqa: F401
        except ImportError:
            return False
        return True

    @staticmethod
    def run_ragas(rows: list[dict[str, object]]):
        """Run optional RAGAS metrics on rows with question/answer/contexts/reference."""
        try:
            from datasets import Dataset
            from ragas import evaluate
            from ragas.metrics import (
                answer_correctness,
                answer_relevancy,
                context_precision,
                context_recall,
                faithfulness,
            )
        except ImportError as exc:
            raise RuntimeError(
                "RAGAS evaluation requires: pip install -e '.[evaluation]'"
            ) from exc
        dataset = Dataset.from_list(rows)
        metrics = [faithfulness, answer_relevancy, context_precision, context_recall]
        if all(row.get("reference") for row in rows):
            metrics.append(answer_correctness)
        return evaluate(dataset, metrics=metrics)


class BenchmarkAdapter:
    name = "base"

    def load(self, local_path: Path) -> list[EvaluationSample]:
        if not local_path.exists():
            raise FileNotFoundError(
                f"{self.name} data is not present at {local_path}. Automatic large-dataset download is disabled."
            )
        payload = json.loads(local_path.read_text(encoding="utf-8"))
        return [EvaluationSample.model_validate(item) for item in payload]


class PeerQABenchmarkAdapter(BenchmarkAdapter):
    name = "PeerQA"


class LitQA2BenchmarkAdapter(BenchmarkAdapter):
    name = "LitQA2"


class LFRQABenchmarkAdapter(BenchmarkAdapter):
    name = "LFRQA"
