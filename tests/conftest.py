from __future__ import annotations

from pathlib import Path

import fitz
import pytest

from paper_research_agent.application import PaperResearchApplication
from paper_research_agent.config import PathsConfig, Settings, VectorStoreConfig
from paper_research_agent.infrastructure.vector_store import InMemoryVectorStore
from paper_research_agent.llm.fakes import FakeEmbedding, FakeLLM


def make_pdf(
    path: Path,
    title: str,
    method: str,
    *,
    with_figure: bool = False,
    duplicate_figure_label: bool = False,
) -> Path:
    document = fitz.open()
    page = document.new_page()
    page.insert_text((72, 70), title, fontsize=20)
    page.insert_text((72, 105), "1 Introduction", fontsize=15)
    page.insert_textbox(
        fitz.Rect(72, 125, 520, 260),
        f"Abstract This paper studies reliable research agents. {method}. "
        "The experiments use Dataset-X and report accuracy and latency.\n\n"
        "The method improves evidence grounding and citation quality.",
        fontsize=11,
    )
    if with_figure:
        page.draw_rect(fitz.Rect(120, 310, 470, 500), color=(0, 0, 0), fill=(0.9, 0.9, 0.95))
        page.draw_line((150, 460), (420, 350), color=(0, 0, 1), width=2)
        page.insert_text((120, 525), "Figure 1. Accuracy and latency of the proposed agent.", fontsize=10)
        page.insert_text((72, 560), "As shown in Figure 1, the proposed agent is evaluated visually.", fontsize=10)
        if duplicate_figure_label:
            page.insert_text((72, 590), "Figure 1 shows additional discussion in the body.", fontsize=10)
    page2 = document.new_page()
    page2.insert_text((72, 70), "2 Method", fontsize=15)
    page2.insert_textbox(
        fitz.Rect(72, 100, 520, 700),
        f"{method}. The model retrieves child chunks and expands their parent sections.\n\n"
        "3 Experiments\nThe baseline uses dense retrieval. Our hybrid system combines BM25 and dense ranks.",
        fontsize=11,
    )
    document.set_metadata({"title": title, "author": "Ada Researcher, Lin Scholar"})
    document.save(path)
    document.close()
    return path


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    data = tmp_path / "data"
    value = Settings(
        project_root=tmp_path,
        paths=PathsConfig(
            data_dir=data,
            papers_dir=data / "papers",
            assets_dir=data / "assets",
            indexes_dir=data / "indexes",
            chroma_dir=data / "chroma",
            database_path=data / "database" / "test.sqlite3",
        ),
        vector_store=VectorStoreConfig(backend="memory", collection="test"),
    )
    value.ensure_directories()
    return value


@pytest.fixture
def application(settings: Settings) -> PaperResearchApplication:
    app = PaperResearchApplication(
        settings,
        offline=True,
        embedding=FakeEmbedding(),
        llm=FakeLLM(),
        vector_store=InMemoryVectorStore(),
    )
    yield app
    app.close()
