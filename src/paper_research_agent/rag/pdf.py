"""PyMuPDF parser with conservative visual-asset cropping and caption linking."""

from __future__ import annotations

import re
import uuid
from dataclasses import dataclass
from pathlib import Path

import fitz

from paper_research_agent.domain.models import MediaAsset, Section
from paper_research_agent.errors import PdfParsingError

CAPTION_PATTERN = re.compile(
    r"^(?P<label>(?:fig(?:ure)?\.?|table|图|表)\s*(?:[A-Z]\s*[-.]?\s*)?\d+"
    r"(?:\s*\([a-z]\))?(?:\s+continued|\s+续表)?)\s*[.:：.-]?\s*(?P<caption>.*)",
    re.IGNORECASE,
)
HEADING_PATTERN = re.compile(r"^(?:\d+(?:\.\d+)*\s+)?[A-Z\u4e00-\u9fff][^.!?。！？]{1,100}$")


@dataclass(frozen=True)
class ParsedPDF:
    title: str
    authors: list[str]
    abstract: str
    page_count: int
    language: str
    normalized_text: str
    sections: list[Section]
    assets: list[MediaAsset]


class PyMuPDFParser:
    def __init__(
        self, assets_root: Path, *, media_page_numbers: set[int] | None = None
    ) -> None:
        self.assets_root = assets_root
        self.media_page_numbers = media_page_numbers

    def parse(self, pdf_path: Path, document_id: str) -> ParsedPDF:
        try:
            pdf = fitz.open(pdf_path)
        except Exception as exc:
            raise PdfParsingError(f"Cannot open PDF: {exc}") from exc
        try:
            if pdf.page_count == 0:
                raise PdfParsingError("PDF contains no pages")
            page_blocks: list[list[tuple[float, float, float, float, str, float]]] = []
            page_texts: list[str] = []
            for page in pdf:
                blocks: list[tuple[float, float, float, float, str, float]] = []
                raw = page.get_text("dict")
                for block in raw.get("blocks", []):
                    if "lines" not in block:
                        continue
                    spans = [span for line in block["lines"] for span in line.get("spans", [])]
                    text = " ".join(span.get("text", "").strip() for span in spans if span.get("text", "").strip())
                    if not text:
                        continue
                    max_size = max((float(span.get("size", 0)) for span in spans), default=0)
                    x0, y0, x1, y1 = block["bbox"]
                    blocks.append((x0, y0, x1, y1, text, max_size))
                page_blocks.append(blocks)
                page_texts.append("\n".join(block[4] for block in blocks))
            full_text = "\n\n".join(page_texts).strip()
            if not full_text:
                raise PdfParsingError("PDF text layer is empty; scanned-PDF OCR is not enabled")
            metadata = pdf.metadata or {}
            title = str(metadata.get("title") or self._infer_title(page_blocks[0]))
            authors = [item.strip() for item in str(metadata.get("author") or "").split(",") if item.strip()]
            abstract = self._infer_abstract(full_text)
            language = "zh" if len(re.findall(r"[\u4e00-\u9fff]", full_text[:5000])) > 20 else "en"
            sections = self._sections(document_id, page_blocks, page_texts)
            assets = self._assets(pdf, document_id, title, page_blocks, sections)
            return ParsedPDF(
                title=title, authors=authors, abstract=abstract, page_count=pdf.page_count,
                language=language, normalized_text=" ".join(full_text.split()), sections=sections,
                assets=assets,
            )
        finally:
            pdf.close()

    @staticmethod
    def _infer_title(blocks: list[tuple[float, float, float, float, str, float]]) -> str:
        candidates = [block for block in blocks if block[1] < 300 and 4 < len(block[4]) < 300]
        return max(candidates, key=lambda block: (block[5], -block[1]))[4] if candidates else "Untitled paper"

    @staticmethod
    def _infer_abstract(text: str) -> str:
        match = re.search(r"(?:abstract|摘要)\s*[:：]?\s*(.{50,2000}?)(?=\n\s*(?:1\s+|introduction|关键词|keywords))", text, re.I | re.S)
        return " ".join(match.group(1).split()) if match else ""

    def _sections(
        self,
        document_id: str,
        page_blocks: list[list[tuple[float, float, float, float, str, float]]],
        page_texts: list[str],
    ) -> list[Section]:
        headings: list[tuple[int, str]] = []
        body_sizes = sorted(block[5] for page in page_blocks for block in page if block[5] > 0)
        median_size = body_sizes[len(body_sizes) // 2] if body_sizes else 10
        for page_number, blocks in enumerate(page_blocks, 1):
            for block in blocks:
                text = block[4].strip()
                is_numbered = bool(re.match(r"^\d+(?:\.\d+)*\s+\S+", text))
                if (is_numbered or block[5] >= median_size * 1.25) and HEADING_PATTERN.match(text):
                    headings.append((page_number, text))
        if not headings:
            return [Section(
                section_id=str(uuid.uuid5(uuid.NAMESPACE_URL, f"{document_id}:page:{number}")),
                document_id=document_id, title=f"Page {number}", section_path=f"Page {number}",
                page_start=number, page_end=number, text=text,
            ) for number, text in enumerate(page_texts, 1) if text.strip()]
        sections: list[Section] = []
        for index, (start, title) in enumerate(headings):
            end = headings[index + 1][0] if index + 1 < len(headings) else len(page_texts)
            text = "\n\n".join(page_texts[start - 1 : end])
            sections.append(Section(
                section_id=str(uuid.uuid5(uuid.NAMESPACE_URL, f"{document_id}:section:{index}:{title}")),
                document_id=document_id, title=title, section_path=title, page_start=start,
                page_end=end, text=text,
            ))
        return sections

    def _assets(
        self,
        pdf: fitz.Document,
        document_id: str,
        title: str,
        page_blocks: list[list[tuple[float, float, float, float, str, float]]],
        sections: list[Section],
    ) -> list[MediaAsset]:
        output_dir = self.assets_root / document_id
        output_dir.mkdir(parents=True, exist_ok=True)
        selected: dict[str, tuple[float, MediaAsset, fitz.Rect]] = {}

        def consider_candidate(
            page_index: int,
            caption_block: tuple[float, float, float, float, str, float],
            match: re.Match[str],
            *,
            minimum_score: float | None = None,
        ) -> None:
            page = pdf[page_index]
            label = match.group("label").strip()
            kind = "table" if re.match(r"(?:table|表)", label, re.I) else "figure"
            section = next(
                (item for item in sections if item.page_start <= page_index + 1 <= item.page_end),
                None,
            )
            crop, status = self._visual_region(page, fitz.Rect(caption_block[:4]), kind)
            score = self._caption_candidate_score(
                caption_block[4].strip(), match, status, crop, page.rect
            )
            if minimum_score is not None and score < minimum_score:
                return
            asset_id = str(uuid.uuid5(uuid.NAMESPACE_URL, f"{document_id}:{page_index + 1}:{label}"))
            image_path = output_dir / f"{asset_id}.png"
            canonical = re.sub(r"\s+(?:continued|续表)$", "", label, flags=re.I).lower()
            group_id = str(uuid.uuid5(
                uuid.NAMESPACE_URL, f"{document_id}:asset-group:{kind}:{canonical}"
            ))
            candidate = MediaAsset(
                asset_id=asset_id, document_id=document_id, asset_type=kind, label=label,
                page_number=page_index + 1, bounding_box=tuple(crop), image_path=str(image_path),
                caption=caption_block[4].strip(), caption_bbox=caption_block[:4],
                section_id=section.section_id if section else None,
                section_path=section.section_path if section else "",
                asset_group_id=group_id,
                extraction_status=status,
            )
            continued = bool(re.search(r"continued|续表", label, re.I))
            selection_key = (
                f"{kind}:{canonical}:continued:{page_index + 1}"
                if continued else f"{kind}:{canonical}"
            )
            previous = selected.get(selection_key)
            if previous is None or score > previous[0]:
                selected[selection_key] = (score, candidate, crop)

        for page_index, blocks in enumerate(page_blocks):
            if self.media_page_numbers and page_index + 1 not in self.media_page_numbers:
                continue
            captions = [(block, CAPTION_PATTERN.match(block[4].strip())) for block in blocks]
            for caption_block, match in captions:
                if not match:
                    continue
                consider_candidate(page_index, caption_block, match, minimum_score=2.0)

        # A caption can share a PDF text block with unrelated preceding text.  The normal
        # block-level pass then misses it.  Observed numbering gaps trigger a bounded,
        # line-level second pass; candidates still need caption and nearby visual evidence.
        for page_index, caption_block, match in self._sequence_gap_candidates(pdf, selected):
            consider_candidate(page_index, caption_block, match, minimum_score=3.0)

        assets = [item[1] for item in selected.values()]
        assets.sort(key=lambda asset: (asset.page_number, asset.asset_type, asset.label))
        primary_by_group: dict[str, str] = {}
        for asset in assets:
            group_id = asset.asset_group_id or asset.asset_id
            if re.search(r"continued|续表", asset.label, re.I):
                asset.continuation_of = primary_by_group.get(group_id)
                if not asset.continuation_of:
                    asset.extraction_status = "uncertain"
            else:
                primary_by_group.setdefault(group_id, asset.asset_id)
            crop = next(item[2] for item in selected.values() if item[1].asset_id == asset.asset_id)
            pdf[asset.page_number - 1].get_pixmap(
                matrix=fitz.Matrix(2, 2), clip=crop, alpha=False
            ).save(asset.image_path)
        self._link_references(assets, sections, title)
        return assets

    def _sequence_gap_candidates(
        self,
        pdf: fitz.Document,
        selected: dict[str, tuple[float, MediaAsset, fitz.Rect]],
    ) -> list[
        tuple[
            int,
            tuple[float, float, float, float, str, float],
            re.Match[str],
        ]
    ]:
        observed: dict[tuple[str, str], dict[int, MediaAsset]] = {}
        for _, asset, _ in selected.values():
            if re.search(r"continued|续表", asset.label, re.I):
                continue
            label_match = re.search(
                r"(?:fig(?:ure)?\.?|table|图|表)\s*([A-Z]?)\s*[-.]?\s*(\d+)",
                asset.label,
                re.I,
            )
            if label_match:
                key = (asset.asset_type, label_match.group(1).upper())
                observed.setdefault(key, {}).setdefault(int(label_match.group(2)), asset)

        gaps: list[tuple[str, str, int, int, int]] = []
        for (kind, prefix), numbered_assets in observed.items():
            numbers = sorted(numbered_assets)
            for left_number, right_number in zip(numbers, numbers[1:], strict=False):
                left = numbered_assets[left_number]
                right = numbered_assets[right_number]
                gap_size = right_number - left_number - 1
                if not 1 <= gap_size <= 8 or left.page_number > right.page_number:
                    continue
                for missing in range(left_number + 1, right_number):
                    gaps.append((kind, prefix, missing, left.page_number, right.page_number))

        recovered: list[
            tuple[
                int,
                tuple[float, float, float, float, str, float],
                re.Match[str],
            ]
        ] = []
        for kind, prefix, missing, page_start, page_end in gaps:
            for page_number in range(page_start, page_end + 1):
                if self.media_page_numbers and page_number not in self.media_page_numbers:
                    continue
                page = pdf[page_number - 1]
                for caption_block, match in self._line_caption_candidates(page):
                    label = match.group("label")
                    label_kind = "table" if re.match(r"(?:table|表)", label, re.I) else "figure"
                    label_match = re.search(
                        r"(?:fig(?:ure)?\.?|table|图|表)\s*([A-Z]?)\s*[-.]?\s*(\d+)",
                        label,
                        re.I,
                    )
                    if (
                        label_kind == kind
                        and label_match
                        and label_match.group(1).upper() == prefix
                        and int(label_match.group(2)) == missing
                    ):
                        recovered.append((page_number - 1, caption_block, match))
        return recovered

    @staticmethod
    def _line_caption_candidates(
        page: fitz.Page,
    ) -> list[
        tuple[tuple[float, float, float, float, str, float], re.Match[str]]
    ]:
        candidates: list[
            tuple[tuple[float, float, float, float, str, float], re.Match[str]]
        ] = []
        for block in page.get_text("dict").get("blocks", []):
            lines = block.get("lines", [])
            for index, line in enumerate(lines):
                spans = line.get("spans", [])
                line_text = " ".join(
                    span.get("text", "").strip()
                    for span in spans
                    if span.get("text", "").strip()
                )
                match = CAPTION_PATTERN.match(line_text.strip())
                if not match:
                    continue
                remaining_lines = lines[index:]
                remaining_spans = [
                    span
                    for remaining_line in remaining_lines
                    for span in remaining_line.get("spans", [])
                ]
                text = " ".join(
                    span.get("text", "").strip()
                    for span in remaining_spans
                    if span.get("text", "").strip()
                )[:1500]
                rects = [fitz.Rect(remaining_line["bbox"]) for remaining_line in remaining_lines]
                bbox = rects[0]
                for rect in rects[1:]:
                    bbox |= rect
                max_size = max(
                    (float(span.get("size", 0)) for span in remaining_spans),
                    default=0.0,
                )
                full_match = CAPTION_PATTERN.match(text)
                if full_match:
                    candidates.append(((*tuple(bbox), text, max_size), full_match))
        return candidates

    @staticmethod
    def _caption_candidate_score(
        text: str,
        match: re.Match[str],
        status: str,
        crop: fitz.Rect,
        page_rect: fitz.Rect,
    ) -> float:
        remainder = text[match.end("label") :].lstrip()
        has_separator = bool(remainder[:1] in {":", "：", ".", "。", "-", "–", "—"})
        score = 4.0 if has_separator else 0.0
        score += 3.0 if status == "success" else 0.0
        score += 1.0 if 12 <= len(text) <= 1500 else 0.0
        body_leads = re.compile(
            r"^(?:shows?|provides?|summari[sz]es?|reports?|presents?|lists?|gives?|compares?|"
            r"illustrates?|demonstrates?|can|is|are|was|were)\b",
            re.I,
        )
        if not has_separator and body_leads.match(remainder):
            score -= 6.0
        area_ratio = crop.get_area() / max(page_rect.get_area(), 1)
        if 0.01 <= area_ratio <= 0.75:
            score += 1.0
        return score

    @staticmethod
    def _visual_region(page: fitz.Page, caption: fitz.Rect, kind: str) -> tuple[fitz.Rect, str]:
        page_rect = page.rect
        if kind == "table":
            selected = PyMuPDFParser._table_visual_region(page, caption)
            if selected:
                return PyMuPDFParser._padded(selected, page_rect, 7), "success"

        raw_regions = [fitz.Rect(item["bbox"]) for item in page.get_image_info(xrefs=True)]
        raw_regions.extend(
            fitz.Rect(drawing["rect"])
            for drawing in page.get_drawings()
            if fitz.Rect(drawing["rect"]).width > 20 or fitz.Rect(drawing["rect"]).height > 20
        )
        components = PyMuPDFParser._cluster_regions(raw_regions, page_rect)
        preferred_side = "above" if kind == "figure" else "below"
        selected = PyMuPDFParser._nearest_visual_region(
            components, caption, page_rect, preferred_side=preferred_side
        )
        if selected:
            padding = 8 if kind == "figure" else 12
            crop = PyMuPDFParser._padded(selected, page_rect, padding)
            if kind == "figure" and selected.y1 <= caption.y0 + 2:
                crop.y1 = min(crop.y1, caption.y0 - 0.5)
            elif kind == "figure" and selected.y0 >= caption.y1 - 2:
                crop.y0 = max(crop.y0, caption.y1 + 0.5)
            return crop, "success"

        # Conservative wide crop; uncertainty is explicit instead of claiming tight detection.
        if kind == "figure":
            crop = fitz.Rect(max(0, caption.x0 - 20), max(0, caption.y0 - page_rect.height * 0.45),
                             min(page_rect.x1, caption.x1 + 20), caption.y0)
        else:
            crop = fitz.Rect(max(0, caption.x0 - 20), caption.y1,
                             min(page_rect.x1, caption.x1 + 20), min(page_rect.y1, caption.y1 + page_rect.height * 0.45))
        return crop, "uncertain"

    @staticmethod
    def _table_visual_region(page: fitz.Page, caption: fitz.Rect) -> fitz.Rect | None:
        """Find one complete table on either side of its caption.

        ``Page.find_tables()`` commonly returns one result per table subsection.  Selecting
        only the nearest result therefore truncates tables.  Wide horizontal rules are a
        better outer-boundary signal.  Some venues put table captions below their tables,
        so candidates above and below compete by geometric distance.
        """
        page_rect = page.rect
        previous_caption_y, next_caption_y = PyMuPDFParser._caption_neighbors(page, caption)
        horizontal_rules: list[fitz.Rect] = []
        for drawing in page.get_drawings():
            region = fitz.Rect(drawing["rect"]) & page_rect
            if (
                region.width >= max(80.0, page_rect.width * 0.16)
                and region.height <= 4.0
                and 45 < region.y0 < page_rect.height - 55
                and (
                    PyMuPDFParser._horizontal_alignment(region, caption) >= 0.2
                    or abs((region.x0 + region.x1 - caption.x0 - caption.x1) / 2)
                    <= page_rect.width * 0.2
                )
            ):
                horizontal_rules.append(region)
        horizontal_rules.sort(key=lambda item: (item.y0, -item.width))

        rule_candidates: list[tuple[float, fitz.Rect]] = []
        for side in ("above", "below"):
            if side == "above":
                side_rules = [
                    rule
                    for rule in horizontal_rules
                    if previous_caption_y < rule.y0 <= caption.y0 + 4
                ]
                seed = max(side_rules, key=lambda rule: rule.y1) if side_rules else None
                distance = max(0.0, caption.y0 - seed.y1) if seed else 0.0
            else:
                side_rules = [
                    rule
                    for rule in horizontal_rules
                    if caption.y1 - 4 <= rule.y0 < next_caption_y
                ]
                seed = min(side_rules, key=lambda rule: rule.y0) if side_rules else None
                distance = max(0.0, seed.y0 - caption.y1) if seed else 0.0
            if seed is None:
                continue
            aligned = [
                rule
                for rule in side_rules
                if PyMuPDFParser._horizontal_alignment(rule, seed) >= 0.5
                and rule.width >= seed.width * 0.5
            ]
            if len(aligned) < 2:
                continue
            region = fitz.Rect(
                min(rule.x0 for rule in aligned),
                min(rule.y0 for rule in aligned),
                max(rule.x1 for rule in aligned),
                max(rule.y1 for rule in aligned),
            )
            rule_candidates.append((distance, region))
        if rule_candidates:
            return min(rule_candidates, key=lambda item: item[0])[1]

        table_regions: list[fitz.Rect] = []
        try:
            table_regions = [fitz.Rect(table.bbox) for table in page.find_tables().tables]
        except Exception:
            table_regions = []
        ranked_regions: list[tuple[float, fitz.Rect]] = []
        for region in table_regions:
            if region.y1 <= caption.y0 + 4:
                distance = caption.y0 - region.y1
            elif region.y0 >= caption.y1 - 4:
                distance = region.y0 - caption.y1
            else:
                continue
            if PyMuPDFParser._horizontal_alignment(region, caption) >= 0.12:
                ranked_regions.append((max(0.0, distance), region))
        if not ranked_regions:
            return None
        seed = min(ranked_regions, key=lambda item: item[0])[1]
        seed_is_above = seed.y1 <= caption.y0 + 4
        aligned_tables = [
            region
            for region in table_regions
            if PyMuPDFParser._horizontal_alignment(region, seed) >= 0.45
            and (
                previous_caption_y < region.y0 <= caption.y0 + 4
                if seed_is_above
                else caption.y1 - 4 <= region.y0 < next_caption_y
            )
        ]
        if not aligned_tables:
            return seed
        return fitz.Rect(
            min(region.x0 for region in aligned_tables),
            min(region.y0 for region in aligned_tables),
            max(region.x1 for region in aligned_tables),
            max(region.y1 for region in aligned_tables),
        )

    @staticmethod
    def _caption_neighbors(page: fitz.Page, caption: fitz.Rect) -> tuple[float, float]:
        previous: list[float] = []
        following: list[float] = []
        for block in page.get_text("blocks", sort=True):
            block_rect = fitz.Rect(block[:4])
            if abs(block_rect.y0 - caption.y0) <= 2 and abs(block_rect.y1 - caption.y1) <= 2:
                continue
            if PyMuPDFParser._horizontal_alignment(block_rect, caption) < 0.2:
                continue
            text = " ".join(str(block[4]).split())
            match = CAPTION_PATTERN.match(text)
            if not match:
                continue
            remainder = text[match.end("label") :].lstrip()
            if remainder[:1] in {":", "：", ".", "。", "-", "–", "—"}:
                if block_rect.y1 <= caption.y0 + 2:
                    previous.append(block_rect.y1)
                elif block_rect.y0 >= caption.y1 - 2:
                    following.append(block_rect.y0)
        return (
            max(previous, default=45.0),
            min(following, default=page.rect.y1 - 45),
        )

    @staticmethod
    def _horizontal_alignment(left: fitz.Rect, right: fitz.Rect) -> float:
        overlap = max(0.0, min(left.x1, right.x1) - max(left.x0, right.x0))
        return overlap / max(1.0, min(left.width, right.width))

    @staticmethod
    def _cluster_regions(
        regions: list[fitz.Rect], page_rect: fitz.Rect, gap: float = 14
    ) -> list[fitz.Rect]:
        components: list[fitz.Rect] = []
        for region in regions:
            region &= page_rect
            if region.is_empty or (region.width < 8 and region.height < 8):
                continue
            merged = region
            changed = True
            while changed:
                changed = False
                remaining: list[fitz.Rect] = []
                expanded = fitz.Rect(
                    merged.x0 - gap, merged.y0 - gap, merged.x1 + gap, merged.y1 + gap
                )
                for component in components:
                    if expanded.intersects(component):
                        merged |= component
                        changed = True
                    else:
                        remaining.append(component)
                components = remaining
            components.append(merged)
        return [
            component for component in components
            if component.width >= 40 and component.height >= 18
            and component.get_area() <= page_rect.get_area() * 0.8
        ]

    @staticmethod
    def _nearest_visual_region(
        regions: list[fitz.Rect],
        caption: fitz.Rect,
        page_rect: fitz.Rect,
        *,
        preferred_side: str,
    ) -> fitz.Rect | None:
        ranked: list[tuple[float, fitz.Rect]] = []
        for region in regions:
            overlap = max(0.0, min(region.x1, caption.x1) - max(region.x0, caption.x0))
            overlap_ratio = overlap / max(1.0, min(region.width, caption.width))
            center_distance = abs((region.x0 + region.x1) / 2 - (caption.x0 + caption.x1) / 2)
            if overlap_ratio < 0.12 and center_distance > page_rect.width * 0.2:
                continue
            if region.y1 <= caption.y0 + 8:
                side = "above"
                distance = max(0.0, caption.y0 - region.y1)
            elif region.y0 >= caption.y1 - 8:
                side = "below"
                distance = max(0.0, region.y0 - caption.y1)
            else:
                side = "overlap"
                distance = 25.0
            side_penalty = 0.0 if side == preferred_side else 55.0
            if side == "overlap":
                side_penalty += 120.0
            distance_score = distance + side_penalty + center_distance * 0.15
            if distance <= page_rect.height * 0.55:
                ranked.append((distance_score, region))
        return min(ranked, key=lambda item: item[0])[1] if ranked else None

    @staticmethod
    def _padded(region: fitz.Rect, page_rect: fitz.Rect, padding: float) -> fitz.Rect:
        return fitz.Rect(
            region.x0 - padding,
            region.y0 - padding,
            region.x1 + padding,
            region.y1 + padding,
        ) & page_rect

    @staticmethod
    def _link_references(assets: list[MediaAsset], sections: list[Section], title: str) -> None:
        del title
        section_sentences = [
            re.split(r"(?<=[.!?。！？])\s*|[\r\n]+", section.text)
            for section in sections
        ]
        for asset in assets:
            label_match = re.search(
                r"(?:fig(?:ure)?\.?|table|图|表)\s*([A-Z]?)\s*[-.]?\s*(\d+)",
                asset.label,
                re.I,
            )
            if not label_match:
                continue
            appendix_prefix = label_match.group(1)
            number = label_match.group(2)
            prefix = r"(?:fig(?:ure)?\.?|图)" if asset.asset_type == "figure" else r"(?:table|表)"
            identifier = (
                rf"{re.escape(appendix_prefix)}\s*[-.]?\s*{number}"
                if appendix_prefix
                else number
            )
            reference_pattern = re.compile(
                rf"{prefix}\s*{identifier}(?!\d)", re.I
            )
            references: list[str] = []
            for sentences in section_sentences:
                # Splitting once is linear. The previous leading/trailing wildcard regex
                # could backtrack quadratically on long PDF blocks without punctuation.
                for sentence in sentences:
                    match = reference_pattern.search(sentence)
                    if not match:
                        continue
                    compact = " ".join(sentence.split())
                    if len(compact) > 600:
                        start = max(0, match.start() - 250)
                        end = min(len(sentence), match.end() + 250)
                        compact = " ".join(sentence[start:end].split())
                    if compact:
                        references.append(compact)
            asset.referenced_by_text = list(dict.fromkeys(references))
