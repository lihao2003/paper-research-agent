"""Replaceable context compression that preserves evidence identifiers."""

from __future__ import annotations

from pydantic import BaseModel

from paper_research_agent.config import ContextConfig
from paper_research_agent.domain.models import Evidence, MemoryRecord, ResearchPlan, ToolCallRecord
from paper_research_agent.rag.chunking import approximate_tokens


class CompressedContext(BaseModel):
    user_query: str
    recent_messages: list[str]
    evidence: list[Evidence]
    memories: list[MemoryRecord]
    plan: ResearchPlan | None
    unresolved_questions: list[str]
    important_decisions: list[str]
    tool_history: list[ToolCallRecord]
    tokens_before: int
    tokens_after: int


class ContextCompressor:
    def __init__(self, config: ContextConfig) -> None:
        self.config = config

    def compress(
        self,
        *,
        user_query: str,
        messages: list[str],
        evidence: list[Evidence],
        memories: list[MemoryRecord],
        plan: ResearchPlan | None,
        unresolved_questions: list[str],
        important_decisions: list[str],
        tool_history: list[ToolCallRecord],
    ) -> CompressedContext:
        tokens_before = approximate_tokens("\n".join([
            user_query, *messages, *(item.text for item in evidence),
            *(item.content for item in memories), *(item.outcome for item in tool_history),
        ]))
        useful_tools = [item for item in tool_history if item.outcome and item.outcome not in {"ok", "success"}]
        unique_evidence: dict[str, Evidence] = {}
        for item in sorted(evidence, key=lambda value: (-value.score, value.chunk_id)):
            unique_evidence.setdefault(item.chunk_id, item)
        selected_evidence = self._fit_evidence(list(unique_evidence.values()), self.config.evidence_token_budget)
        selected_memories = self._fit_memories(memories, self.config.memory_token_budget)
        recent = messages[-self.config.recent_message_count :]
        context = CompressedContext(
            user_query=user_query,
            recent_messages=recent,
            evidence=selected_evidence,
            memories=selected_memories,
            plan=plan,
            unresolved_questions=unresolved_questions,
            important_decisions=important_decisions,
            tool_history=useful_tools,
            tokens_before=tokens_before,
            tokens_after=0,
        )
        # IDs stay inside the Pydantic Evidence/Citation objects; text-only compression never rewrites them.
        context.tokens_after = approximate_tokens(context.model_dump_json())
        return context

    @staticmethod
    def _fit_evidence(items: list[Evidence], budget: int) -> list[Evidence]:
        selected: list[Evidence] = []
        used = 0
        for item in items:
            cost = approximate_tokens(item.text)
            if selected and used + cost > budget:
                continue
            selected.append(item)
            used += cost
        return selected

    @staticmethod
    def _fit_memories(items: list[MemoryRecord], budget: int) -> list[MemoryRecord]:
        selected: list[MemoryRecord] = []
        used = 0
        for item in sorted(items, key=lambda value: (-value.confidence, value.memory_id)):
            cost = approximate_tokens(item.content)
            if selected and used + cost > budget:
                continue
            selected.append(item)
            used += cost
        return selected

