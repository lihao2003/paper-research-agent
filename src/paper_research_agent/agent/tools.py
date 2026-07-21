"""Concrete, bounded research tools exposed to close-reading workflows."""

from __future__ import annotations

from paper_research_agent.errors import DocumentNotFoundError


class ResearchTools:
    def __init__(self, repository, retriever, memory_service=None) -> None:
        self.repository = repository
        self.retriever = retriever
        self.memory_service = memory_service

    def search_papers(self, query: str) -> list[str]:
        return self.retriever.lexical_index.search_papers(query, self.retriever.config.paper_top_k)

    def retrieve_evidence(self, query: str, document_ids: list[str]):
        return self.retriever.to_evidence(
            self.retriever.retrieve(query, target_document_ids=document_ids)
        )

    def get_section(self, document_id: str, section_path: str):
        sections = self.repository.get_sections(document_id)
        matched = [item for item in sections if section_path.lower() in item.section_path.lower()]
        if not matched:
            raise DocumentNotFoundError(
                f"Section '{section_path}' not found in document {document_id}"
            )
        return matched[0]

    def inspect_media(self, query: str, document_ids: list[str]):
        return self.retriever.get_media_assets(query, document_ids)

    def retrieve_memory(self, query: str, user_id: str, project_id: str):
        if not self.memory_service:
            return []
        return self.memory_service.retrieve(query, user_id, project_id)

    @staticmethod
    def finish(summary: str) -> str:
        return summary

