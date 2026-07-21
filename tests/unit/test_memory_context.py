from __future__ import annotations

import uuid
from pathlib import Path

from paper_research_agent.config import ContextConfig
from paper_research_agent.context import ContextCompressor
from paper_research_agent.domain.models import Citation, Evidence, MemoryRecord
from paper_research_agent.infrastructure.sqlite import SQLiteRepository
from paper_research_agent.llm.fakes import FakeEmbedding
from paper_research_agent.memory import MemoryService


def test_long_term_memory_requires_source_and_confidence(tmp_path: Path) -> None:
    service = MemoryService(SQLiteRepository(tmp_path / "memory.sqlite3"), FakeEmbedding())
    record = MemoryRecord(
        memory_id=str(uuid.uuid4()), user_id="u", project_id="p", memory_type="fact",
        content="The method uses hybrid retrieval", confidence=0.9,
        provenance=["chunk-1"], related_document_ids=["doc-1"], citation_ids=["citation-1"],
    )
    stored = service.remember(record)
    assert stored.provenance == ["chunk-1"]
    assert stored.confidence == 0.9
    assert service.retrieve("hybrid retrieval", "u", "p")[0].memory_id == record.memory_id

    conflict = record.model_copy(update={
        "memory_id": str(uuid.uuid4()),
        "content": "The method not uses hybrid retrieval",
    })
    service.remember(conflict)
    assert {item.status for item in service.repository.list_memories("u", "p")} == {"conflicting"}

    question = MemoryRecord(
        memory_id=str(uuid.uuid4()), user_id="u", project_id="p", memory_type="open_question",
        content="Does the method generalize?", confidence=0.5,
    )
    assert service.remember(question).status == "unresolved"


def test_context_compression_preserves_citation_identity() -> None:
    citation = Citation(
        citation_id=str(uuid.uuid4()), document_id="doc", title="Title", page=3,
        section_path="Method", chunk_id="chunk",
    )
    evidence = Evidence(
        evidence_id="e", chunk_id="chunk", document_id="doc", text="evidence " * 50,
        page=3, section_path="Method", score=1, citation=citation,
    )
    compressor = ContextCompressor(ContextConfig(evidence_token_budget=100))
    output = compressor.compress(
        user_query="question", messages=["old"] * 20, evidence=[evidence, evidence],
        memories=[], plan=None, unresolved_questions=["open"], important_decisions=["keep IDs"],
        tool_history=[],
    )
    assert len(output.evidence) == 1
    assert output.evidence[0].citation.citation_id == citation.citation_id
    assert output.evidence[0].chunk_id == "chunk"
    assert output.tokens_after <= output.tokens_before
