"""Build report/report.pdf from report/report.md."""

from __future__ import annotations

import re
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import Image, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

from src.config import REPORT_DIR

REPORT_MD_PATH = REPORT_DIR / "report.md"
REPORT_PDF_PATH = REPORT_DIR / "report.pdf"
IMAGE_RE = re.compile(r"!\[(?P<alt>[^\]]*)\]\((?P<path>[^)]+)\)")
LINK_RE = re.compile(r"\[([^\]]+)\]\(([^)]+)\)")


def register_font() -> str:
    """Register a font with Cyrillic support."""

    candidates = [
        Path("/System/Library/Fonts/Supplemental/Arial Unicode.ttf"),
        Path("/System/Library/Fonts/Supplemental/Arial.ttf"),
        Path("/Library/Fonts/Arial.ttf"),
        Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"),
    ]
    for font_path in candidates:
        if font_path.exists():
            pdfmetrics.registerFont(TTFont("ProjectFont", str(font_path)))
            return "ProjectFont"
    return "Helvetica"


def clean_inline(text: str) -> str:
    """Convert a small Markdown subset into ReportLab-friendly text."""

    text = text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    text = re.sub(r"\*\*([^*]+)\*\*", r"<b>\1</b>", text)
    text = re.sub(r"`([^`]+)`", r"<font name='Courier'>\1</font>", text)
    text = LINK_RE.sub(r"\1 (\2)", text)
    return text


def parse_table(lines: list[str], start_index: int) -> tuple[list[list[str]], int]:
    """Parse consecutive Markdown table lines."""

    table_lines = []
    index = start_index
    while index < len(lines) and lines[index].strip().startswith("|"):
        table_lines.append(lines[index].strip())
        index += 1

    rows = []
    for line in table_lines:
        cells = [cell.strip() for cell in line.strip("|").split("|")]
        if all(set(cell) <= {"-", ":"} for cell in cells):
            continue
        rows.append(cells)
    return rows, index


def build_story(markdown_text: str) -> list[object]:
    """Build ReportLab flowables from Markdown text."""

    font_name = register_font()
    styles = getSampleStyleSheet()
    styles.add(
        ParagraphStyle(
            name="BodyProject",
            parent=styles["BodyText"],
            fontName=font_name,
            fontSize=9.5,
            leading=13,
            spaceAfter=6,
        )
    )
    styles.add(
        ParagraphStyle(
            name="HeadingProject",
            parent=styles["Heading1"],
            fontName=font_name,
            fontSize=16,
            leading=20,
            spaceBefore=10,
            spaceAfter=8,
        )
    )
    styles.add(
        ParagraphStyle(
            name="SubHeadingProject",
            parent=styles["Heading2"],
            fontName=font_name,
            fontSize=13,
            leading=16,
            spaceBefore=8,
            spaceAfter=6,
        )
    )

    story: list[object] = []
    lines = markdown_text.splitlines()
    index = 0
    while index < len(lines):
        raw_line = lines[index]
        line = raw_line.strip()

        if not line:
            story.append(Spacer(1, 0.12 * cm))
            index += 1
            continue

        image_match = IMAGE_RE.match(line)
        if image_match:
            image_path = REPORT_DIR / image_match.group("path")
            if image_path.exists():
                story.append(
                    Image(
                        str(image_path),
                        width=15 * cm,
                        height=8 * cm,
                        kind="proportional",
                    )
                )
                story.append(
                    Paragraph(clean_inline(image_match.group("alt")), styles["BodyProject"])
                )
            index += 1
            continue

        if line.startswith("|"):
            rows, index = parse_table(lines, index)
            table_data = [
                [Paragraph(clean_inline(cell), styles["BodyProject"]) for cell in row]
                for row in rows
            ]
            table = Table(table_data, repeatRows=1)
            table.setStyle(
                TableStyle(
                    [
                        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#EAEAEA")),
                        ("GRID", (0, 0), (-1, -1), 0.25, colors.grey),
                        ("VALIGN", (0, 0), (-1, -1), "TOP"),
                    ]
                )
            )
            story.append(table)
            story.append(Spacer(1, 0.2 * cm))
            continue

        if line.startswith("# "):
            story.append(Paragraph(clean_inline(line[2:]), styles["HeadingProject"]))
        elif line.startswith("## "):
            story.append(Paragraph(clean_inline(line[3:]), styles["SubHeadingProject"]))
        elif line.startswith("- "):
            story.append(Paragraph("• " + clean_inline(line[2:]), styles["BodyProject"]))
        elif line.startswith("```"):
            code_lines = []
            index += 1
            while index < len(lines) and not lines[index].strip().startswith("```"):
                code_lines.append(lines[index])
                index += 1
            story.append(Paragraph(clean_inline("<br/>".join(code_lines)), styles["BodyProject"]))
        else:
            story.append(Paragraph(clean_inline(line), styles["BodyProject"]))
        index += 1

    return story


def build_pdf() -> Path:
    """Render the Markdown report into PDF."""

    markdown_text = REPORT_MD_PATH.read_text(encoding="utf-8")
    document = SimpleDocTemplate(
        str(REPORT_PDF_PATH),
        pagesize=A4,
        rightMargin=1.5 * cm,
        leftMargin=1.5 * cm,
        topMargin=1.4 * cm,
        bottomMargin=1.4 * cm,
    )
    document.build(build_story(markdown_text))
    return REPORT_PDF_PATH


def main() -> None:
    """CLI entry point."""

    output_path = build_pdf()
    print(f"Saved {output_path}")


if __name__ == "__main__":
    main()
