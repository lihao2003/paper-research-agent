"""Evidence-aware episodic and semantic memory with conflict handling."""

from __future__ import annotations

import uuid
from datetime import UTC, datetime

from paper_research_agent.domain.models import MemoryRecord


class MemoryService:
    def __init__(self, repository, embedding) -> None:
        self.repository = repository
        self.embedding = embedding

    def remember(self, memory: MemoryRecord) -> MemoryRecord:
        if memory.memory_type == "fact" and (not memory.provenance or not memory.citation_ids):
            raise ValueError("A fact requires evidence provenance and citation_ids")
        if memory.memory_type == "open_question" and memory.status == "active":
            memory.status = "unresolved"
        existing = self.repository.list_memories(memory.user_id, memory.project_id)
        duplicate = next(
            (item for item in existing if item.memory_type == memory.memory_type and self._normalized(item.content) == self._normalized(memory.content)),
            None,
        )
        if duplicate:
            merged = duplicate.model_copy(update={
                "confidence": max(duplicate.confidence, memory.confidence),
                "provenance": list(dict.fromkeys([*duplicate.provenance, *memory.provenance])),
                "related_document_ids": list(dict.fromkeys([
                    *duplicate.related_document_ids, *memory.related_document_ids,
                ])),
                "citation_ids": list(dict.fromkeys([*duplicate.citation_ids, *memory.citation_ids])),
                "updated_at": datetime.now(UTC),
            })
            self.repository.upsert_memory(merged)
            return merged
        conflicts = [item for item in existing if self._is_conflict(item, memory)]
        if conflicts:
            memory.status = "conflicting"
            for item in conflicts:
                self.repository.upsert_memory(item.model_copy(update={
                    "status": "conflicting", "updated_at": datetime.now(UTC),
                }))
        self.repository.upsert_memory(memory)
        return memory

    def record_episode(
        self,
        *,
        user_id: str,
        project_id: str,
        question: str,
        task_type: str,
        document_ids: list[str],
        plan: str,
        conclusion: str,
        unresolved: list[str],
        citation_ids: list[str],
    ) -> MemoryRecord:
        content = (
            f"Question: {question}\nTask: {task_type}\nPlan: {plan}\nConclusion: {conclusion}\n"
            f"Unresolved: {'; '.join(unresolved) or 'none'}"
        )
        return self.remember(MemoryRecord(
            memory_id=str(uuid.uuid4()), user_id=user_id, project_id=project_id,
            memory_type="episodic", content=content, confidence=1.0,
            provenance=citation_ids, related_document_ids=document_ids,
            citation_ids=citation_ids,
        ))

    def retrieve(self, query: str, user_id: str, project_id: str, top_k: int = 5) -> list[MemoryRecord]:
        candidates = [
            item for item in self.repository.list_memories(user_id, project_id)
            if item.status not in {"invalidated", "resolved"}
        ]
        if not candidates:
            return []
        query_vector = self.embedding.embed_query(query)
        vectors = self.embedding.embed_documents([item.content for item in candidates])
        scored = [
            (sum(a * b for a, b in zip(query_vector, vector, strict=False)), item)
            for item, vector in zip(candidates, vectors, strict=True)
        ]
        scored.sort(key=lambda pair: (-pair[0], pair[1].memory_id))
        return [item for _, item in scored[:top_k]]

    @staticmethod
    def _normalized(text: str) -> str:
        return " ".join(text.lower().split())

    @classmethod
    def _is_conflict(cls, left: MemoryRecord, right: MemoryRecord) -> bool:
        if left.memory_type != right.memory_type or left.memory_type not in {"fact", "decision", "preference"}:
            return False
        left_text, right_text = cls._normalized(left.content), cls._normalized(right.content)
        negations = (" not ", " no ", "不", "无")

        def polarity(text: str) -> tuple[bool, str]:
            padded = f" {text} "
            negative = any(marker in padded for marker in negations)
            normalized = padded
            for marker in negations:
                normalized = normalized.replace(marker, " ")
            return negative, " ".join(normalized.split())

        left_negative, left_base = polarity(left_text)
        right_negative, right_base = polarity(right_text)
        return left_base == right_base and left_negative != right_negative
