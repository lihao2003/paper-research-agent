"""Concrete LangChain tools exposed to bounded research workflows."""

from __future__ import annotations

import json
from collections.abc import Callable, Sequence

from langchain_core.tools import BaseTool, StructuredTool

from paper_research_agent.domain.models import Evidence
from paper_research_agent.errors import DocumentNotFoundError


class ResearchTools:
    """Domain services plus scoped LangChain tool definitions.

    The ordinary methods remain usable by deterministic graph nodes.  ``for_documents``
    exposes a safe tool set whose document scope is fixed by the application rather
    than chosen by the model.
    """

    def __init__(self, repository, retriever, memory_service=None) -> None:
        self.repository = repository
        self.retriever = retriever
        self.memory_service = memory_service

    def search_papers(self, query: str) -> list[str]:
        return self.retriever.lexical_index.search_papers(
            query, self.retriever.config.paper_top_k
        )

    def retrieve_evidence(self, query: str, document_ids: list[str]) -> list[Evidence]:
        return self.retriever.to_evidence(
            self.retriever.retrieve(query, target_document_ids=document_ids)
        )

    def get_section(self, document_id: str, section_path: str):
        sections = self.repository.get_sections(document_id)
        matched = [
            item for item in sections if section_path.lower() in item.section_path.lower()
        ]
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

    def for_documents(
        self,
        document_ids: Sequence[str],
        *,
        runner: Callable | None = None,
    ) -> list[BaseTool]:
        """Build LangChain tools restricted to an application-approved paper set."""

        allowed = tuple(dict.fromkeys(document_ids))
        allowed_set = set(allowed)

        def run(function, *args):
            return runner(function, *args) if runner else function(*args)

        def retrieve_evidence(query: str) -> tuple[str, dict[str, object]]:
            """Retrieve citation-ready evidence from the selected papers.

            Use focused queries about methods, experiments, findings, limitations, or
            comparisons. Call this at least once before finishing evidence collection.
            """

            evidence = run(self.retrieve_evidence, query, list(allowed))
            content = self._evidence_content(evidence)
            artifact = {
                "kind": "evidence",
                "items": [item.model_dump(mode="json") for item in evidence],
            }
            return content, artifact

        def get_section(document_id: str, section_path: str) -> tuple[str, dict[str, object]]:
            """Read a named section from one of the selected papers.

            Use this when the question explicitly requires close reading of a known
            section. The document ID must be one of the selected papers.
            """

            self._ensure_allowed(document_id, allowed_set)
            section = run(self.get_section, document_id, section_path)
            content = (
                f"document_id={document_id}; section={section.section_path}; "
                f"pages={section.page_start}-{section.page_end}\n{section.text}"
            )
            return content, {"kind": "section", "item": section.model_dump(mode="json")}

        def inspect_media(query: str) -> tuple[str, dict[str, object]]:
            """Find figures or tables in the selected papers using captions and references.

            Use only when the question asks about a figure, table, diagram, or visual result.
            """

            assets = run(self.inspect_media, query, list(allowed))
            items = [item.model_dump(mode="json") for item in assets]
            content = json.dumps(items, ensure_ascii=False)
            return content or "No matching visual assets found.", {
                "kind": "media",
                "items": items,
            }

        def retrieve_memory(query: str) -> tuple[str, dict[str, object]]:
            """Retrieve relevant prior research notes for the current project.

            Memory provides context only and is never a substitute for paper evidence.
            """

            memories = run(self.retrieve_memory, query, "default", "default")
            items = [item.model_dump(mode="json") for item in memories]
            content = json.dumps(items, ensure_ascii=False)
            return content or "No relevant project memory found.", {
                "kind": "memory",
                "items": items,
            }

        definitions = (
            (retrieve_evidence, "retrieve_evidence"),
            (get_section, "get_section"),
            (inspect_media, "inspect_media"),
            (retrieve_memory, "retrieve_memory"),
        )
        return [
            StructuredTool.from_function(
                function,
                name=name,
                description=function.__doc__,
                response_format="content_and_artifact",
            )
            for function, name in definitions
        ]

    @staticmethod
    def _ensure_allowed(document_id: str, allowed: set[str]) -> None:
        if document_id not in allowed:
            raise DocumentNotFoundError(
                f"Document {document_id} is outside the selected research scope"
            )

    @staticmethod
    def _evidence_content(evidence: list[Evidence]) -> str:
        if not evidence:
            return "No citation-ready evidence was found for this query."
        blocks = []
        for item in evidence:
            text = item.parent_text or item.text
            blocks.append(
                f"[citation:{item.citation.citation_id}] document_id={item.document_id}; "
                f"page={item.page}; section={item.section_path}; chunk_id={item.chunk_id}\n{text}"
            )
        return "\n\n".join(blocks)
