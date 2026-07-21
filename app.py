"""Streamlit UI for the paper research application."""

from __future__ import annotations

import os
import tempfile
from pathlib import Path


def _env_flag(name: str) -> bool:
    return os.getenv(name, "").lower() in {"1", "true", "yes"}


def _config_for_mode(project_root: Path, offline: bool) -> Path:
    configured = os.getenv("PAPER_AGENT_CONFIG")
    if configured:
        selected = Path(configured)
        return selected if selected.is_absolute() else project_root / selected
    filename = "default.yaml" if offline else "online.yaml"
    return project_root / "config" / filename


def run_ui() -> None:
    import streamlit as st

    from paper_research_agent.application import PaperResearchApplication
    from paper_research_agent.config import load_settings

    st.set_page_config(page_title="Paper Research Agent", layout="wide")
    st.title("Paper Research Agent")

    project_root = Path(__file__).resolve().parent
    default_mode = "离线" if _env_flag("PAPER_AGENT_OFFLINE") else "在线"
    mode = st.sidebar.segmented_control(
        "运行模式",
        ["在线", "离线"],
        default=default_mode,
        required=True,
        key="runtime_mode",
        width="stretch",
    )
    offline = mode == "离线"
    config_path = _config_for_mode(project_root, offline)
    settings = load_settings(config_path)

    @st.cache_resource(
        max_entries=2,
        show_spinner="正在初始化论文研究服务…",
        on_release=lambda cached_application: cached_application.close(),
    )
    def application_for_mode(
        use_offline: bool,
        selected_config: str,
        config_version: int,
    ) -> PaperResearchApplication:
        del config_version  # It participates in the cache key when YAML changes.
        return PaperResearchApplication(
            load_settings(selected_config),
            offline=use_offline,
        )

    if st.sidebar.button("重新加载应用", icon=":material/refresh:", width="stretch"):
        application_for_mode.clear()
        st.rerun()

    st.sidebar.subheader("当前状态")
    st.sidebar.write("离线模式（FakeLLM）" if offline else "在线模式")
    st.sidebar.caption(f"配置：{config_path.name}")
    st.sidebar.caption(f"模型：{settings.llm.model}")
    st.sidebar.caption(f"接口：{settings.llm.base_url}")
    st.sidebar.caption(f"API Key：{'已配置' if settings.llm.api_key else '未配置'}")

    if not offline and not settings.llm.api_key:
        st.error(
            "在线模式缺少 LLM_API_KEY。请在启动 Streamlit 的终端设置环境变量，"
            "然后点击“重新加载应用”。"
        )
        st.stop()

    config_version = config_path.stat().st_mtime_ns if config_path.exists() else 0
    application = application_for_mode(offline, str(config_path), config_version)
    st.sidebar.caption(f"Provider：{type(application.llm).__name__}")
    st.sidebar.caption(
        f"Embedding：{settings.embedding.model}（{settings.embedding.device.upper()}）"
    )
    reranker_loaded = getattr(application.reranker, "loaded", False)
    st.sidebar.caption(
        f"Reranker：{'已加载' if reranker_loaded else '按需加载'}"
    )

    uploaded = st.file_uploader("上传 PDF", type=["pdf"])
    if uploaded and st.button("导入论文", type="primary"):
        with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as temporary:
            temporary.write(uploaded.getvalue())
            temporary_path = Path(temporary.name)
        stage_labels = {
            "parsing": "解析",
            "chunking": "分块",
            "embedding": "嵌入",
            "indexing": "写索引",
            "repairing_index": "修复索引",
            "verifying": "校验",
            "completed": "导入完成",
        }
        status = st.status("正在导入论文", expanded=True)
        progress = st.progress(0, text="准备导入……")
        reported_stages: set[str] = set()

        def update_ingestion_progress(stage: str, percent: int) -> None:
            label = stage_labels.get(stage, stage)
            progress.progress(percent, text=f"{label}（{percent}%）")
            if stage not in reported_stages:
                status.write(f"{label}……")
                reported_stages.add(stage)

        try:
            result = application.documents.add_document(
                temporary_path,
                progress_callback=update_ingestion_progress,
            )
        except Exception as exc:
            status.update(label="导入失败", state="error", expanded=True)
            st.error(f"论文导入失败：{type(exc).__name__}: {exc}")
        else:
            status.update(label="论文导入完成", state="complete", expanded=False)
            st.success(
                f"document_id={result.document.document_id}; duplicate={result.duplicate}"
            )
        finally:
            temporary_path.unlink(missing_ok=True)

    documents = application.documents.list_documents()
    st.subheader("论文库")
    for document in documents:
        left, right = st.columns([5, 1])
        left.write(
            f"{document.title} — `{document.document_id}` — {document.page_count} pages"
        )
        if right.button("删除", key=f"delete-{document.document_id}"):
            application.documents.delete_document(document.document_id)
            st.rerun()

    options = {
        f"{item.title} ({item.document_id[:8]})": item.document_id for item in documents
    }
    with st.form("research_request"):
        selected = st.multiselect("目标论文", list(options))
        question = st.text_area("问题")
        submitted = st.form_submit_button(
            "开始研究",
            type="primary",
            icon=":material/search:",
        )

    if submitted and not question.strip():
        st.warning("请输入问题后再提交。")

    if submitted and question.strip():
        with st.status("Agent 正在执行", expanded=True) as status:
            state = application.workflow.invoke(
                question, [options[item] for item in selected]
            )
            status.write(
                f"意图：{state.intent}（置信度 {state.intent_confidence:.2f}）"
            )
            status.write(
                f"步骤：{state.agent_step_count}；重试：{state.retry_count}；"
                f"状态：{state.terminal_status}"
            )
            status.update(label="执行完成", state="complete")

        st.subheader("回答")
        st.markdown(state.draft_answer)
        st.subheader("引用")
        st.json([item.citation.model_dump(mode="json") for item in state.selected_evidence])

        assets = []
        for evidence in state.selected_evidence:
            assets.extend(
                asset
                for asset in application.repository.get_assets(evidence.document_id)
                if asset.asset_id in evidence.asset_ids
            )
        if assets:
            st.subheader("命中图表")
            for asset in {item.asset_id: item for item in assets}.values():
                st.caption(
                    f"{asset.label}, page {asset.page_number}, "
                    f"section {asset.section_path}, asset_id={asset.asset_id}"
                )
                st.image(asset.image_path, caption=asset.caption)

        st.subheader("检索与耗时信息")
        st.json({
            "evidence_count": len(state.selected_evidence),
            "citation_check": state.citation_check_result,
            "errors": state.errors,
            "tools": [item.model_dump(mode="json") for item in state.tool_history],
        })


if __name__ == "__main__":
    run_ui()
