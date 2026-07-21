"""Minimal Streamlit UI; backend behavior remains in the application package."""

from __future__ import annotations

import os
import tempfile
from pathlib import Path


def run_ui() -> None:
    import streamlit as st

    from paper_research_agent.application import PaperResearchApplication

    st.set_page_config(page_title="Paper Research Agent", layout="wide")
    st.title("Paper Research Agent")
    offline = st.sidebar.checkbox(
        "离线模式（Fake 模型）",
        value=os.getenv("PAPER_AGENT_OFFLINE", "").lower() in {"1", "true", "yes"},
    )

    @st.cache_resource
    def application_for_mode(use_offline: bool) -> PaperResearchApplication:
        return PaperResearchApplication(offline=use_offline)

    application = application_for_mode(offline)
    uploaded = st.file_uploader("上传 PDF", type=["pdf"])
    if uploaded and st.button("摄入论文"):
        with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as temporary:
            temporary.write(uploaded.getvalue())
            temporary_path = Path(temporary.name)
        try:
            result = application.documents.add_document(temporary_path)
            st.success(f"document_id={result.document.document_id}; duplicate={result.duplicate}")
        finally:
            temporary_path.unlink(missing_ok=True)

    documents = application.documents.list_documents()
    st.subheader("论文库")
    for document in documents:
        left, right = st.columns([5, 1])
        left.write(f"{document.title} — `{document.document_id}` — {document.page_count} pages")
        if right.button("删除", key=f"delete-{document.document_id}"):
            application.documents.delete_document(document.document_id)
            st.rerun()

    options = {f"{item.title} ({item.document_id[:8]})": item.document_id for item in documents}
    selected = st.multiselect("目标论文", list(options))
    question = st.text_area("问题")
    if st.button("开始研究", disabled=not question.strip()):
        with st.status("Agent 正在执行", expanded=True) as status:
            state = application.workflow.invoke(question, [options[item] for item in selected])
            status.write(f"意图：{state.intent}（置信度 {state.intent_confidence:.2f}）")
            status.write(f"步骤：{state.agent_step_count}；重试：{state.retry_count}；状态：{state.terminal_status}")
            status.update(label="执行完成", state="complete")
        st.subheader("回答")
        st.markdown(state.draft_answer)
        st.subheader("引用")
        st.json([item.citation.model_dump(mode="json") for item in state.selected_evidence])
        assets = []
        for evidence in state.selected_evidence:
            assets.extend(
                asset for asset in application.repository.get_assets(evidence.document_id)
                if asset.asset_id in evidence.asset_ids
            )
        if assets:
            st.subheader("命中图表")
            for asset in {item.asset_id: item for item in assets}.values():
                st.caption(
                    f"{asset.label}, page {asset.page_number}, section {asset.section_path}, asset_id={asset.asset_id}"
                )
                st.image(asset.image_path, caption=asset.caption)
        st.subheader("检索与耗时信息")
        st.json({
            "evidence_count": len(state.selected_evidence),
            "citation_check": state.citation_check_result,
            "errors": state.errors,
        })


if __name__ == "__main__":
    run_ui()

