"""Section-aware parent/child chunking with page-window fallback."""

from __future__ import annotations

import re
import uuid

from paper_research_agent.config import ChunkingConfig
from paper_research_agent.domain.models import ChildChunk, ParentChunk, Section


def approximate_tokens(text: str) -> int:
    latin_words = len(re.findall(r"[A-Za-z0-9_]+", text))
    cjk = len(re.findall(r"[\u4e00-\u9fff]", text))
    return max(1, latin_words + cjk)


class ParentChildChunker:
    def __init__(self, config: ChunkingConfig) -> None:
        self.config = config

    def chunk(self, sections: list[Section]) -> tuple[list[ParentChunk], list[ChildChunk]]:
        parents: list[ParentChunk] = []
        children: list[ChildChunk] = []
        for section in sections:
            parent_texts = self._bounded_paragraph_groups(section.text, self.config.parent_max_length, 0)
            for parent_index, parent_text in enumerate(parent_texts):
                parent_id = self._id(section.document_id, section.section_id, "parent", parent_index)
                parent = ParentChunk(
                    chunk_id=parent_id,
                    document_id=section.document_id,
                    section_id=section.section_id,
                    section_path=section.section_path,
                    page_start=section.page_start,
                    page_end=section.page_end,
                    token_count=approximate_tokens(parent_text),
                    text=parent_text,
                )
                parents.append(parent)
                child_texts = self._bounded_paragraph_groups(
                    parent_text, self.config.child_size, self.config.child_overlap
                )
                for child_index, child_text in enumerate(child_texts):
                    children.append(ChildChunk(
                        chunk_id=self._id(parent_id, "child", child_index),
                        document_id=section.document_id,
                        section_id=section.section_id,
                        section_path=section.section_path,
                        page_start=section.page_start,
                        page_end=section.page_end,
                        parent_id=parent_id,
                        token_count=approximate_tokens(child_text),
                        text=child_text,
                    ))
        return parents, children

    @staticmethod
    def _bounded_paragraph_groups(text: str, limit: int, overlap: int) -> list[str]:
        paragraphs = [item.strip() for item in re.split(r"\n\s*\n|(?<=[.!?。！？])\s*\n", text) if item.strip()]
        if not paragraphs:
            paragraphs = [text.strip()] if text.strip() else []
        groups: list[str] = []
        current = ""
        for paragraph in paragraphs:
            if len(paragraph) > limit:
                if current:
                    groups.append(current)
                    current = ""
                step = max(1, limit - overlap)
                groups.extend(paragraph[start : start + limit] for start in range(0, len(paragraph), step))
            elif current and len(current) + len(paragraph) + 2 > limit:
                groups.append(current)
                prefix = current[-overlap:] if overlap else ""
                current = (prefix + "\n\n" + paragraph).strip()
            else:
                current = (current + "\n\n" + paragraph).strip()
        if current:
            groups.append(current)
        return groups

    @staticmethod
    def _id(*parts: object) -> str:
        return str(uuid.uuid5(uuid.NAMESPACE_URL, ":".join(map(str, parts))))

