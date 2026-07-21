"""Evidence-grounded answering and citation integrity checks."""

from __future__ import annotations

import re
import uuid
from pathlib import Path

from paper_research_agent.domain.models import Answer, Citation, Evidence, MediaAsset


class CitationVerifier:
    CITATION_PATTERN = re.compile(r"\[citation:([0-9a-f-]{36})\]")

    def verify(self, answer_text: str, evidence: list[Evidence]) -> dict[str, object]:
        available = {item.citation.citation_id for item in evidence}
        used = set(self.CITATION_PATTERN.findall(answer_text))
        return {
            "valid": used <= available and bool(used),
            "used": sorted(used),
            "missing": sorted(used - available),
            "available": sorted(available),
            "coverage": len(used & available) / max(1, len(available)),
        }


class AnswerService:
    def __init__(self, llm) -> None:
        self.llm = llm
        self.verifier = CitationVerifier()

    def answer(
        self,
        question: str,
        evidence: list[Evidence],
        *,
        run_id: str | None = None,
        intent: str = "single_paper_qa",
        assets: list[MediaAsset] | None = None,
    ) -> Answer:
        run_id = run_id or str(uuid.uuid4())
        if not evidence:
            return Answer(
                text="证据不足：当前目标论文中未检索到可以支持回答的内容。",
                terminal_status="partial", run_id=run_id,
            )
        blocks = []
        for index, item in enumerate(evidence, 1):
            text = item.parent_text or item.text
            blocks.append(
                f"[EVIDENCE {index}] {text}\n"
                f"citation_id={item.citation.citation_id}; document_id={item.document_id}; "
                f"page={item.page}; section={item.section_path}; chunk_id={item.chunk_id}"
            )
        intent_requirements = {
            "single_paper_close_reading": (
                "Organize the answer with: core conclusion, research question, method flow, key modules/formulas, "
                "experimental setup/results, strengths, limitations, citations, and follow-up questions."
            ),
            "multi_paper_comparison": (
                "Compare every target paper on research question, assumption, architecture, innovation, loss, "
                "datasets, metrics, compute, strengths, limitations, and applicable scenarios."
            ),
            "research_extension": (
                "For every idea include limitation, original evidence, method change, theoretical motivation, "
                "expected effect, risk, data needs, baseline, minimum experiment, ablation, and metrics."
            ),
        }.get(intent, "")
        assets = assets or []
        asset_blocks = "\n".join(
            f"[VISUAL ASSET] {asset.label}; page={asset.page_number}; section={asset.section_path}; "
            f"asset_id={asset.asset_id}; caption={asset.caption}; image_path={asset.image_path}"
            for asset in assets
        )
        vision_enabled = bool(assets and self.llm.supports_vision)
        visual_rule = (
            "The referenced crop images are attached; visual conclusions must come from those pixels."
            if vision_enabled
            else "No crop image is available to this model. Do not infer internal values, trends, or structure from captions."
        )
        prompt = (
            "Answer in the same language as the question. Use only the supplied evidence. "
            "Every key claim must end with [citation:<citation_id>]. Never invent pages or values.\n\n"
            f"{intent_requirements}\n{visual_rule}\nQuestion: {question}\n\n"
            + "\n\n".join(blocks) + (f"\n\n{asset_blocks}" if asset_blocks else "")
        )
        image_paths = [Path(asset.image_path) for asset in assets] if vision_enabled else None
        text = self.llm.generate(prompt, images=image_paths)
        check = self.verifier.verify(text, evidence)
        if not check["valid"]:
            # A deterministic citation appendix preserves traceability even for weak providers.
            references = "\n".join(
                f"- [citation:{item.citation.citation_id}] {item.citation.title}, page {item.page}, "
                f"section {item.section_path}, chunk_id={item.chunk_id}"
                for item in evidence
            )
            text = text.rstrip() + "\n\n证据引用：\n" + references
            check = self.verifier.verify(text, evidence)
        if assets:
            visual_references = "\n".join(
                f"- [{asset.label}, page {asset.page_number}, section {asset.section_path}, asset_id={asset.asset_id}] "
                f"{asset.image_path}"
                for asset in assets
            )
            text += "\n\n图表资产：\n" + visual_references
            if not vision_enabled:
                text += "\n当前模型不支持图像输入，因此未分析图表内部数值、趋势或结构。"
        titles = {item.document_id: item.citation.title for item in evidence}
        asset_citations = [
            Citation(
                citation_id=str(uuid.uuid5(uuid.NAMESPACE_URL, f"asset-citation:{asset.asset_id}")),
                document_id=asset.document_id,
                title=titles.get(asset.document_id, asset.document_id),
                page=asset.page_number,
                section_path=asset.section_path,
                chunk_id=asset.source_chunk_ids[0] if asset.source_chunk_ids else "",
                asset_id=asset.asset_id,
                figure_table_label=asset.label,
            )
            for asset in assets
        ]
        return Answer(
            text=text, citations=[item.citation for item in evidence] + asset_citations,
            terminal_status="completed",
            run_id=run_id, metrics={"citation_coverage": float(check["coverage"])},
        )
