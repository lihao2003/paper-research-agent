"""Deterministic, explainable intent routing for the top-level graph."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class IntentDecision:
    intent: str
    confidence: float


class IntentRouter:
    def route(self, query: str, document_count: int) -> IntentDecision:
        lowered = query.lower()
        if any(word in lowered for word in ("上传", "删除", "论文列表", "ingest", "delete", "list papers")):
            return IntentDecision("library_management", 0.96)
        if document_count == 0:
            return IntentDecision("clarification", 0.98)
        if any(word in lowered for word in ("对比", "比较", "区别", "versus", "compare", "comparison")):
            return IntentDecision("multi_paper_comparison", 0.92)
        if any(word in lowered for word in ("研究思路", "未来工作", "改进", "局限延伸", "research idea", "extend")):
            return IntentDecision("research_extension", 0.91)
        if any(word in lowered for word in ("详细阅读", "精读", "逐步分析", "close read", "deep reading")):
            return IntentDecision("single_paper_close_reading", 0.9)
        if document_count > 1 and not any(word in lowered for word in ("这些论文", "上述论文", "all papers")):
            return IntentDecision("clarification", 0.65)
        return IntentDecision("single_paper_qa", 0.84)

