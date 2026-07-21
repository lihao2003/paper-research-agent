"""Offline retrieval, citation, routing, agent, and system metrics."""

from __future__ import annotations

import math
import statistics
from collections.abc import Sequence


def recall_at_k(predicted: Sequence[str], gold: set[str], k: int) -> float:
    return len(set(predicted[:k]) & gold) / len(gold) if gold else 1.0


def hit_rate_at_k(predicted: Sequence[str], gold: set[str], k: int) -> float:
    return float(bool(set(predicted[:k]) & gold))


def reciprocal_rank_at_k(predicted: Sequence[str], gold: set[str], k: int) -> float:
    return next((1.0 / rank for rank, item in enumerate(predicted[:k], 1) if item in gold), 0.0)


def ndcg_at_k(predicted: Sequence[str], gold: set[str], k: int) -> float:
    dcg = sum(1 / math.log2(rank + 1) for rank, item in enumerate(predicted[:k], 1) if item in gold)
    ideal = sum(1 / math.log2(rank + 1) for rank in range(1, min(k, len(gold)) + 1))
    return dcg / ideal if ideal else 1.0


def citation_scores(used: set[str], expected: set[str], claims: int, cited_claims: int) -> dict[str, float]:
    return {
        "citation_precision": len(used & expected) / len(used) if used else 0.0,
        "citation_recall": len(used & expected) / len(expected) if expected else 1.0,
        "citation_coverage": cited_claims / claims if claims else 1.0,
    }


def classification_scores(predicted: Sequence[str], gold: Sequence[str]) -> dict[str, float]:
    if len(predicted) != len(gold):
        raise ValueError("Predictions and gold labels must have equal lengths")
    labels = sorted(set(predicted) | set(gold))
    f1_values = []
    for label in labels:
        true_positive = sum(p == label and g == label for p, g in zip(predicted, gold, strict=True))
        false_positive = sum(p == label and g != label for p, g in zip(predicted, gold, strict=True))
        false_negative = sum(p != label and g == label for p, g in zip(predicted, gold, strict=True))
        precision = true_positive / (true_positive + false_positive) if true_positive + false_positive else 0
        recall = true_positive / (true_positive + false_negative) if true_positive + false_negative else 0
        f1_values.append(2 * precision * recall / (precision + recall) if precision + recall else 0)
    return {
        "accuracy": sum(p == g for p, g in zip(predicted, gold, strict=True)) / max(1, len(gold)),
        "macro_f1": sum(f1_values) / max(1, len(f1_values)),
    }


def cross_document_coverage(retrieved_document_ids: Sequence[str], required: set[str]) -> float:
    return len(set(retrieved_document_ids) & required) / len(required) if required else 1.0


def percentile(values: Sequence[float], percentage: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    position = (len(ordered) - 1) * percentage
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    fraction = position - lower
    return ordered[lower] * (1 - fraction) + ordered[upper] * fraction


def latency_summary(values_ms: Sequence[float]) -> dict[str, float]:
    return {
        "mean_ms": statistics.fmean(values_ms) if values_ms else 0.0,
        "p50_ms": percentile(values_ms, 0.5),
        "p95_ms": percentile(values_ms, 0.95),
    }


def visual_detection_scores(
    predicted: Sequence[tuple[str, int, str]],
    gold: Sequence[tuple[str, int, str]],
) -> dict[str, float]:
    predicted_set, gold_set = set(predicted), set(gold)
    matched = len(predicted_set & gold_set)
    return {
        "detection_recall": matched / len(gold_set) if gold_set else 1.0,
        "label_accuracy": matched / len(predicted_set) if predicted_set else 0.0,
    }


def crop_quality(
    predicted_box: tuple[float, float, float, float],
    gold_box: tuple[float, float, float, float],
) -> dict[str, float]:
    px0, py0, px1, py1 = predicted_box
    gx0, gy0, gx1, gy1 = gold_box
    intersection = max(0.0, min(px1, gx1) - max(px0, gx0)) * max(
        0.0, min(py1, gy1) - max(py0, gy0)
    )
    predicted_area = max(0.0, px1 - px0) * max(0.0, py1 - py0)
    gold_area = max(0.0, gx1 - gx0) * max(0.0, gy1 - gy0)
    return {
        "crop_completeness": intersection / gold_area if gold_area else 0.0,
        "crop_purity": intersection / predicted_area if predicted_area else 0.0,
    }


def normalized_caption_accuracy(predicted: str, gold: str) -> float:
    def normalize(value: str) -> str:
        return " ".join(value.lower().split())

    predicted_tokens = set(normalize(predicted).split())
    gold_tokens = set(normalize(gold).split())
    return len(predicted_tokens & gold_tokens) / len(gold_tokens) if gold_tokens else 1.0


def memory_scores(retrieved_ids: Sequence[str], gold_ids: set[str], k: int) -> dict[str, float]:
    selected = set(retrieved_ids[:k])
    return {
        f"memory_precision_at_{k}": len(selected & gold_ids) / len(selected) if selected else 0.0,
        f"memory_recall_at_{k}": len(selected & gold_ids) / len(gold_ids) if gold_ids else 1.0,
    }


def compression_scores(tokens_before: int, tokens_after: int) -> dict[str, float]:
    return {
        "token_reduction_ratio": (
            (tokens_before - tokens_after) / tokens_before if tokens_before else 0.0
        )
    }
