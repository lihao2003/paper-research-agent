from __future__ import annotations

from pathlib import Path

import fitz

from paper_research_agent.cli import main
from paper_research_agent.rag.media_debug import MediaExtractionDebugger


def make_mixed_visual_pdf(path: Path) -> Path:
    document = fitz.open()
    page = document.new_page()
    page.insert_text((72, 45), "Visual Extraction Regression", fontsize=16)

    figure_box = fitz.Rect(100, 80, 500, 220)
    page.draw_rect(figure_box, color=(0, 0, 0))
    page.draw_line((125, 195), (465, 105), color=(0, 0, 1), width=2)
    page.insert_text((100, 245), "Figure 1. Complete synthetic trend plot.", fontsize=10)

    page.insert_text((100, 320), "Table 1. Complete synthetic result table.", fontsize=10)
    for x in (100, 250, 375, 500):
        page.draw_line((x, 340), (x, 480), color=(0, 0, 0))
    for y in (340, 375, 410, 445, 480):
        page.draw_line((100, y), (500, y), color=(0, 0, 0))
    page.insert_text((115, 365), "Model", fontsize=9)
    page.insert_text((270, 365), "Accuracy", fontsize=9)
    page.insert_text((395, 365), "Latency", fontsize=9)

    page2 = document.new_page()
    page2.insert_text(
        (72, 100),
        "Table 1 provides additional discussion but this sentence is not a caption.",
        fontsize=11,
    )
    document.save(path)
    document.close()
    return path


def make_fragmented_visual_table_pdf(path: Path) -> Path:
    document = fitz.open()
    page = document.new_page()
    page.insert_text((100, 80), "Table 15: Complete multi-part visual case table.", fontsize=10)
    # Three image-like cells.  A nearest-image strategy would return only one cell.
    for x in (120, 260, 400):
        page.draw_rect(fitz.Rect(x, 145, x + 90, 235), color=(0.2, 0.2, 0.2))
        page.draw_line((x + 8, 225), (x + 80, 155), color=(0.2, 0.4, 0.8))
    # Sparse outer rules bound a long table whose lower rows are mostly text.
    for y in (120, 135, 250, 610):
        page.draw_line((100, y), (510, y), color=(0, 0, 0))
    page.insert_text((105, 275), "Ground Truth", fontsize=9)
    page.insert_text((220, 275), "Case 1", fontsize=9)
    page.insert_text((105, 580), "Explanation rows continue to the bottom.", fontsize=9)
    page.insert_text((100, 680), "This paragraph is outside the table and must not be cropped.", fontsize=10)
    document.save(path)
    document.close()
    return path


def make_numbering_gap_pdf(path: Path) -> Path:
    document = fitz.open()
    for number in (2, 3, 4):
        page = document.new_page()
        figure_box = fitz.Rect(120, 120, 490, 300)
        page.draw_rect(figure_box, color=(0, 0, 0))
        page.draw_line((145, 270), (465, 145), color=(0.1, 0.4, 0.8), width=2)
        if number == 3:
            # PyMuPDF keeps these lines in one block.  Block-level matching sees the
            # leading context line and misses Figure 3, while the gap recovery pass
            # can inspect the individual caption line.
            page.insert_textbox(
                fitz.Rect(120, 325, 500, 375),
                "Layout marker\nFigure 3: Recovered from a numbering gap.",
                fontsize=10,
            )
        else:
            page.insert_text(
                (120, 345),
                f"Figure {number}: Normally detected figure.",
                fontsize=10,
            )
    document.save(path)
    document.close()
    return path


def make_appendix_labels_and_bottom_caption_pdf(path: Path) -> Path:
    document = fitz.open()
    table_page = document.new_page()
    for y in (90, 110, 165, 220):
        table_page.draw_line((120, y), (490, y), color=(0, 0, 0))
    table_page.insert_text((130, 145), "Appendix table content", fontsize=10)
    table_page.insert_text(
        (120, 245), "Table B7: Caption below the complete appendix table.", fontsize=10
    )
    table_page.insert_text(
        (120, 320), "The statistics are listed in Table B7.", fontsize=10
    )

    figure_page = document.new_page()
    figure_box = fitz.Rect(120, 90, 490, 220)
    figure_page.draw_rect(figure_box, color=(0, 0, 0))
    figure_page.draw_line((135, 205), (470, 110), color=(0.2, 0.5, 0.8))
    figure_page.insert_text(
        (120, 245), "Figure C1: Appendix figure with an alphanumeric label.", fontsize=10
    )
    figure_page.insert_text(
        (120, 320), "The result is visualized in Figure C1.", fontsize=10
    )
    document.save(path)
    document.close()
    return path


def contains_box(
    outer: tuple[float, float, float, float], inner: fitz.Rect, tolerance: float = 2
) -> bool:
    return (
        outer[0] <= inner.x0 + tolerance
        and outer[1] <= inner.y0 + tolerance
        and outer[2] >= inner.x1 - tolerance
        and outer[3] >= inner.y1 - tolerance
    )


def test_media_crops_are_complete_distinct_and_not_body_text(tmp_path: Path) -> None:
    pdf = make_mixed_visual_pdf(tmp_path / "mixed-visual.pdf")
    result = MediaExtractionDebugger().extract(pdf, tmp_path / "debug")

    assert result.asset_count == 2
    by_label = {asset.label: asset for asset in result.assets}
    assert set(by_label) == {"Figure 1", "Table 1"}
    assert by_label["Table 1"].page_number == 1
    assert contains_box(by_label["Figure 1"].bounding_box, fitz.Rect(100, 80, 500, 220))
    assert contains_box(by_label["Table 1"].bounding_box, fitz.Rect(100, 340, 500, 480))
    assert by_label["Figure 1"].bounding_box != by_label["Table 1"].bounding_box
    assert Path(by_label["Figure 1"].image_path).exists()
    assert Path(by_label["Table 1"].image_path).exists()
    assert (tmp_path / "debug" / "annotated_pages" / "page_0001.png").exists()
    assert (tmp_path / "debug" / "media_assets.json").exists()


def test_extract_media_cli_can_debug_selected_pages_without_application(
    tmp_path: Path, capsys
) -> None:
    pdf = make_mixed_visual_pdf(tmp_path / "selected-pages.pdf")
    output = tmp_path / "cli-debug"
    exit_code = main([
        "extract-media",
        str(pdf),
        "--output",
        str(output),
        "--pages",
        "1",
    ])
    assert exit_code == 0
    assert '"asset_count": 2' in capsys.readouterr().out
    assert (output / "annotated_pages" / "page_0001.png").exists()
    assert not (output / "annotated_pages" / "page_0002.png").exists()


def test_visual_case_table_merges_all_cells_and_stops_at_outer_rule(tmp_path: Path) -> None:
    pdf = make_fragmented_visual_table_pdf(tmp_path / "fragmented-table.pdf")
    result = MediaExtractionDebugger().extract(pdf, tmp_path / "fragmented-debug")

    assert result.asset_count == 1
    asset = result.assets[0]
    crop = fitz.Rect(asset.bounding_box)
    assert asset.label == "Table 15"
    assert asset.extraction_status == "success"
    assert crop.contains(fitz.Rect(120, 145, 490, 235))
    assert crop.contains(fitz.Rect(105, 275, 500, 590))
    assert crop.y0 >= 110
    assert crop.y1 <= 620


def test_numbering_gap_recovers_caption_from_individual_text_line(tmp_path: Path) -> None:
    pdf = make_numbering_gap_pdf(tmp_path / "numbering-gap.pdf")
    result = MediaExtractionDebugger().extract(pdf, tmp_path / "numbering-gap-debug")

    by_label = {asset.label: asset for asset in result.assets}
    assert set(by_label) == {"Figure 2", "Figure 3", "Figure 4"}
    recovered = by_label["Figure 3"]
    assert recovered.page_number == 2
    assert recovered.extraction_status == "success"
    assert "Recovered from a numbering gap" in recovered.caption
    assert fitz.Rect(recovered.bounding_box).contains(fitz.Rect(120, 120, 490, 300))


def test_appendix_labels_and_table_caption_below_visual_are_supported(
    tmp_path: Path,
) -> None:
    pdf = make_appendix_labels_and_bottom_caption_pdf(tmp_path / "appendix-labels.pdf")
    result = MediaExtractionDebugger().extract(pdf, tmp_path / "appendix-debug")

    by_label = {asset.label: asset for asset in result.assets}
    assert set(by_label) == {"Table B7", "Figure C1"}
    table_crop = fitz.Rect(by_label["Table B7"].bounding_box)
    assert table_crop.contains(fitz.Rect(120, 90, 490, 220))
    assert table_crop.y1 < 245
    figure = by_label["Figure C1"]
    assert fitz.Rect(figure.bounding_box).contains(fitz.Rect(120, 90, 490, 220))
    assert fitz.Rect(figure.bounding_box).y1 < figure.caption_bbox[1]
    assert any("Table B7" in text for text in by_label["Table B7"].referenced_by_text)
    assert any("Figure C1" in text for text in figure.referenced_by_text)
