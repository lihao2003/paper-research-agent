from __future__ import annotations

import importlib.util
from pathlib import Path

from conftest import make_pdf
from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel
from langchain_core.messages import AIMessage
from streamlit.testing.v1 import AppTest

from paper_research_agent.cli import main


class ToolCallingFakeModel(FakeMessagesListChatModel):
    """Deterministic chat model that accepts LangChain tool binding in tests."""

    def bind_tools(self, tools, **kwargs):
        return self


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


def test_close_reading_uses_langchain_tool_calling(application, tmp_path: Path) -> None:
    document = application.documents.add_document(
        make_pdf(tmp_path / "tool-agent.pdf", "Tool Agent", "bounded tool calling")
    ).document
    application.llm.chat_model = ToolCallingFakeModel(responses=[
        AIMessage(
            content="",
            tool_calls=[{
                "name": "retrieve_evidence",
                "args": {"query": "method experiments and limitations"},
                "id": "tool-call-1",
                "type": "tool_call",
            }],
        ),
        AIMessage(content="Evidence collection is complete."),
    ])

    state = application.workflow.invoke(
        "Close read this paper and explain its method.", [document.document_id]
    )

    calls = [item for item in state.tool_history if item.tool_name == "retrieve_evidence"]
    assert calls
    assert calls[0].arguments == {"query": "method experiments and limitations"}
    assert not calls[0].arguments.get("fallback")
    assert state.retrieved_evidence
    assert {item.document_id for item in state.retrieved_evidence} == {document.document_id}


def test_close_reading_falls_back_when_model_skips_tools(application, tmp_path: Path) -> None:
    document = application.documents.add_document(
        make_pdf(tmp_path / "tool-fallback.pdf", "Tool Fallback", "reliable retrieval")
    ).document
    application.llm.chat_model = ToolCallingFakeModel(
        responses=[AIMessage(content="I can answer without tools.")]
    )

    state = application.workflow.invoke(
        "Close read this paper and explain its method.", [document.document_id]
    )

    retrieval_calls = [
        item for item in state.tool_history if item.tool_name == "retrieve_evidence"
    ]
    assert retrieval_calls
    assert retrieval_calls[0].arguments["fallback"] is True
    assert state.retrieved_evidence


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


def test_streamlit_research_form_submit_is_enabled(tmp_path: Path, monkeypatch) -> None:
    data = tmp_path / "streamlit-data"
    config = tmp_path / "streamlit-test.yaml"
    config.write_text(
        "\n".join([
            "paths:",
            f"  data_dir: '{data.as_posix()}'",
            f"  papers_dir: '{(data / 'papers').as_posix()}'",
            f"  assets_dir: '{(data / 'assets').as_posix()}'",
            f"  indexes_dir: '{(data / 'indexes').as_posix()}'",
            f"  chroma_dir: '{(data / 'chroma').as_posix()}'",
            f"  database_path: '{(data / 'database' / 'ui.sqlite3').as_posix()}'",
            "vector_store:",
            "  backend: memory",
            "  collection: ui-test",
        ]),
        encoding="utf-8",
    )
    monkeypatch.setenv("PAPER_AGENT_OFFLINE", "true")
    monkeypatch.setenv("PAPER_AGENT_CONFIG", str(config))
    path = Path(__file__).resolve().parents[2] / "app.py"

    page = AppTest.from_file(str(path)).run()

    assert not page.exception
    submit = next(button for button in page.button if button.label == "开始研究")
    assert not submit.disabled
