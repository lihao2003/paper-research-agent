"""Strongly typed domain objects shared across all layers."""

from __future__ import annotations

from datetime import UTC, datetime
from enum import StrEnum
from typing import Any, Literal

from pydantic import BaseModel, Field


def utc_now() -> datetime:
    return datetime.now(UTC)


class IngestionStatus(StrEnum):
    PENDING = "pending"
    PROCESSING = "processing"
    ACTIVE = "active"
    FAILED = "failed"
    DELETING = "deleting"
    DELETE_FAILED = "delete_failed"
    DELETED = "deleted"


class Document(BaseModel):
    document_id: str
    content_hash: str
    normalized_text_hash: str = ""
    filename: str
    title: str = ""
    authors: list[str] = Field(default_factory=list)
    abstract: str = ""
    keywords: list[str] = Field(default_factory=list)
    doi: str | None = None
    page_count: int = 0
    language: str = "unknown"
    ingestion_status: IngestionStatus = IngestionStatus.PENDING
    created_at: datetime = Field(default_factory=utc_now)
    updated_at: datetime = Field(default_factory=utc_now)


class Section(BaseModel):
    section_id: str
    document_id: str
    title: str
    section_path: str
    level: int = 1
    page_start: int
    page_end: int
    text: str


class ParentChunk(BaseModel):
    chunk_id: str
    document_id: str
    section_id: str
    section_path: str
    page_start: int
    page_end: int
    parent_id: str | None = None
    token_count: int
    content_type: str = "text"
    text: str


class ChildChunk(BaseModel):
    chunk_id: str
    document_id: str
    section_id: str
    section_path: str
    page_start: int
    page_end: int
    parent_id: str
    token_count: int
    content_type: str = "text"
    text: str


class MediaAsset(BaseModel):
    asset_id: str
    document_id: str
    asset_type: Literal["figure", "table"]
    label: str
    page_number: int
    bounding_box: tuple[float, float, float, float]
    image_path: str
    caption: str
    caption_bbox: tuple[float, float, float, float] | None = None
    section_id: str | None = None
    section_path: str = ""
    source_chunk_ids: list[str] = Field(default_factory=list)
    referenced_by_text: list[str] = Field(default_factory=list)
    asset_group_id: str | None = None
    continuation_of: str | None = None
    extraction_status: Literal["success", "uncertain", "failed"] = "success"
    created_at: datetime = Field(default_factory=utc_now)


class Citation(BaseModel):
    citation_id: str
    document_id: str
    title: str
    page: int
    section_path: str
    chunk_id: str
    asset_id: str | None = None
    figure_table_label: str | None = None


class RetrievalHit(BaseModel):
    chunk_id: str
    document_id: str
    text: str
    score: float
    rank: int
    source: str
    parent_id: str | None = None
    section_path: str = ""
    page_start: int = 0
    metadata: dict[str, Any] = Field(default_factory=dict)


class RetrievalResult(BaseModel):
    query: str
    hits: list[RetrievalHit] = Field(default_factory=list)
    candidate_document_ids: list[str] = Field(default_factory=list)
    query_variants: list[str] = Field(default_factory=list)


class Evidence(BaseModel):
    evidence_id: str
    chunk_id: str
    document_id: str
    text: str
    page: int
    section_path: str
    score: float
    citation: Citation
    parent_text: str | None = None
    asset_ids: list[str] = Field(default_factory=list)


class PlanStep(BaseModel):
    step_id: str
    description: str
    target_document_ids: list[str] = Field(default_factory=list)
    status: Literal["pending", "running", "completed", "failed", "skipped"] = "pending"
    result: str | None = None


class ResearchPlan(BaseModel):
    objective: str
    steps: list[PlanStep]
    completion_criteria: list[str] = Field(default_factory=list)


class MemoryRecord(BaseModel):
    memory_id: str
    user_id: str
    project_id: str
    memory_type: Literal["episodic", "fact", "decision", "preference", "method_relation", "open_question"]
    content: str
    confidence: float = Field(ge=0, le=1)
    provenance: list[str] = Field(default_factory=list)
    related_document_ids: list[str] = Field(default_factory=list)
    citation_ids: list[str] = Field(default_factory=list)
    status: Literal["active", "unresolved", "resolved", "conflicting", "invalidated"] = "active"
    created_at: datetime = Field(default_factory=utc_now)
    updated_at: datetime = Field(default_factory=utc_now)


class ToolCallRecord(BaseModel):
    tool_name: str
    arguments: dict[str, Any] = Field(default_factory=dict)
    outcome: str = ""
    duration_ms: float = 0


class AgentState(BaseModel):
    run_id: str = ""
    thread_id: str = ""
    user_query: str
    intent: str = "clarification"
    intent_confidence: float = 0
    target_document_ids: list[str] = Field(default_factory=list)
    sub_questions: list[str] = Field(default_factory=list)
    rewritten_queries: list[str] = Field(default_factory=list)
    plan: ResearchPlan | None = None
    current_step: int = 0
    retrieved_evidence: list[Evidence] = Field(default_factory=list)
    selected_evidence: list[Evidence] = Field(default_factory=list)
    evidence_sufficient: bool = False
    memory_context: list[MemoryRecord] = Field(default_factory=list)
    tool_history: list[ToolCallRecord] = Field(default_factory=list)
    retry_count: int = 0
    replan_count: int = 0
    agent_step_count: int = 0
    draft_answer: str = ""
    citation_check_result: dict[str, Any] = Field(default_factory=dict)
    terminal_status: Literal["completed", "partial", "needs_clarification", "failed"] | None = None
    errors: list[str] = Field(default_factory=list)


class EvaluationSample(BaseModel):
    sample_id: str
    question: str
    intent: str
    target_document_ids: list[str] = Field(default_factory=list)
    gold_document_ids: list[str] = Field(default_factory=list)
    gold_chunk_ids: list[str] = Field(default_factory=list)
    gold_evidence: list[str] = Field(default_factory=list)
    reference_answer: str | None = None
    expected_citations: list[str] = Field(default_factory=list)
    required_comparison_dimensions: list[str] = Field(default_factory=list)
    requires_visual_evidence: bool = False


class VisualAnnotation(BaseModel):
    annotation_id: str
    document_id: str
    page_number: int
    asset_type: Literal["figure", "table"]
    label: str
    caption: str
    bounding_box: tuple[float, float, float, float]
    is_cross_page: bool = False
    referenced_by_text: list[str] = Field(default_factory=list)


class Answer(BaseModel):
    text: str
    citations: list[Citation] = Field(default_factory=list)
    terminal_status: Literal["completed", "partial", "needs_clarification", "failed"]
    run_id: str
    metrics: dict[str, float] = Field(default_factory=dict)
