from __future__ import annotations

import importlib.util
from pathlib import Path

from conftest import make_pdf

from paper_research_agent.cli import main


def test_answer_citation_ids_exist(application, tmp_path: Path) -> None:
    document = application.documents.add_document(
        make_pdf(tmp_path / "answer.pdf", "Answer Paper", "citation-grounded retrieval")
    ).document
    state = application.workflow.invoke("论文的方法是什么？", [document.document_id])
    available = {item.citation.citation_id for item in state.selected_evidence}
    used = set(application.answers.verifier.CITATION_PATTERN.findall(state.draft_answer))
    assert used
    assert used <= available
    saved = application.repository.get_run(state.run_id)
    assert saved and saved.terminal_status == state.terminal_status
    resumed = application.workflow.resume(state.thread_id)
    assert resumed.run_id == state.run_id
    assert application.repository.list_memories("default", "default")


def test_non_vision_model_reports_visual_limitation(application, tmp_path: Path) -> None:
    document = application.documents.add_document(
        make_pdf(tmp_path / "visual-answer.pdf", "Visual Answer", "visual evidence", with_figure=True)
    ).document
    state = application.workflow.invoke("Figure 1 展示了什么？", [document.document_id])
    assert "不支持图像输入" in state.draft_answer
    assert "asset_id=" in state.draft_answer
    assert "image_path" not in state.draft_answer


def test_cli_smoke_without_api_key(settings, capsys) -> None:
    config = settings.project_root / "test-config.yaml"
    config.write_text(
        "\n".join([
            "paths:",
            f"  data_dir: '{settings.paths.data_dir.as_posix()}'",
            f"  papers_dir: '{settings.paths.papers_dir.as_posix()}'",
            f"  assets_dir: '{settings.paths.assets_dir.as_posix()}'",
            f"  indexes_dir: '{settings.paths.indexes_dir.as_posix()}'",
            f"  chroma_dir: '{settings.paths.chroma_dir.as_posix()}'",
            f"  database_path: '{settings.paths.database_path.as_posix()}'",
            "vector_store:",
            "  backend: memory",
            "  collection: test",
        ]),
        encoding="utf-8",
    )
    assert main(["--config", str(config), "--offline", "health"]) == 0
    assert '"vector_store": true' in capsys.readouterr().out.lower()


def test_streamlit_entry_imports_without_starting_server() -> None:
    path = Path(__file__).resolve().parents[2] / "app.py"
    spec = importlib.util.spec_from_file_location("paper_agent_streamlit_entry", path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert callable(module.run_ui)
