"""Standalone visual-asset extraction and annotated-page debugging."""

from __future__ import annotations

import hashlib
import json
import uuid
from pathlib import Path

import fitz
from pydantic import BaseModel

from paper_research_agent.domain.models import MediaAsset

from .pdf import PyMuPDFParser


class MediaDebugResult(BaseModel):
    pdf_path: str
    output_directory: str
    metadata_path: str
    asset_count: int
    page_numbers: list[int]
    assets: list[MediaAsset]


class MediaExtractionDebugger:
    def extract(
        self,
        pdf_path: Path,
        output_directory: Path,
        *,
        page_numbers: set[int] | None = None,
    ) -> MediaDebugResult:
        pdf_path = pdf_path.resolve()
        if not pdf_path.is_file() or pdf_path.suffix.lower() != ".pdf":
            raise ValueError(f"Expected an existing PDF: {pdf_path}")
        output_directory.mkdir(parents=True, exist_ok=True)
        digest = hashlib.sha256(pdf_path.read_bytes()).hexdigest()
        document_id = str(uuid.uuid5(uuid.NAMESPACE_URL, f"media-debug:{digest}"))
        parser = PyMuPDFParser(
            output_directory / "crops", media_page_numbers=page_numbers
        )
        parsed = parser.parse(pdf_path, document_id)
        assets = parsed.assets
        selected_pages = sorted(
            page_numbers or {asset.page_number for asset in assets}
        )
        self._render_annotated_pages(
            pdf_path, output_directory / "annotated_pages", assets, selected_pages
        )
        metadata_path = output_directory / "media_assets.json"
        metadata_path.write_text(
            json.dumps(
                [asset.model_dump(mode="json") for asset in assets],
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
        return MediaDebugResult(
            pdf_path=str(pdf_path),
            output_directory=str(output_directory.resolve()),
            metadata_path=str(metadata_path.resolve()),
            asset_count=len(assets),
            page_numbers=selected_pages,
            assets=assets,
        )

    @staticmethod
    def _render_annotated_pages(
        pdf_path: Path,
        output_directory: Path,
        assets: list[MediaAsset],
        page_numbers: list[int],
    ) -> None:
        output_directory.mkdir(parents=True, exist_ok=True)
        source = fitz.open(pdf_path)
        try:
            for page_number in page_numbers:
                if page_number < 1 or page_number > source.page_count:
                    raise ValueError(
                        f"Page {page_number} is outside PDF range 1-{source.page_count}"
                    )
                source_page = source[page_number - 1]
                debug_document = fitz.open()
                try:
                    debug_page = debug_document.new_page(
                        width=source_page.rect.width, height=source_page.rect.height
                    )
                    debug_page.show_pdf_page(debug_page.rect, source, page_number - 1)
                    page_assets = [
                        asset for asset in assets if asset.page_number == page_number
                    ]
                    for asset in page_assets:
                        box = fitz.Rect(asset.bounding_box)
                        color = (0.85, 0.1, 0.1) if asset.extraction_status == "uncertain" else (0.1, 0.65, 0.1)
                        debug_page.draw_rect(box, color=color, width=2)
                        debug_page.insert_text(
                            (box.x0, max(10, box.y0 - 4)),
                            f"{asset.label} [{asset.extraction_status}]",
                            fontsize=8,
                            color=color,
                        )
                    pixmap = debug_page.get_pixmap(
                        matrix=fitz.Matrix(1.5, 1.5), alpha=False
                    )
                    pixmap.save(output_directory / f"page_{page_number:04d}.png")
                finally:
                    debug_document.close()
        finally:
            source.close()


def parse_page_specification(value: str | None) -> set[int] | None:
    if not value:
        return None
    pages: set[int] = set()
    for item in value.split(","):
        item = item.strip()
        if not item:
            continue
        if "-" in item:
            start_text, end_text = item.split("-", 1)
            start, end = int(start_text), int(end_text)
            if start < 1 or end < start:
                raise ValueError(f"Invalid page range: {item}")
            pages.update(range(start, end + 1))
        else:
            page = int(item)
            if page < 1:
                raise ValueError(f"Invalid page number: {page}")
            pages.add(page)
    return pages or None
