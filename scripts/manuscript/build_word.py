# /// script
# requires-python = ">=3.10"
# dependencies = ["python-docx==1.2.0"]
# ///
"""Convert the source manuscript to Word without changing any source assets.

Run: uv run --no-project scripts/manuscript/build_word.py --source draft.md --output draft.docx
Requires Pandoc, Poppler (pdftoppm), and installed Roche fonts.
Alternatively run with any Python environment containing python-docx 1.2.0.
Pass --csl path/to/journal.csl to replace Pandoc's default author\u2013date style.
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import tempfile
from copy import deepcopy
from pathlib import Path

from docx import Document
from docx.enum.style import WD_STYLE_TYPE
from docx.enum.table import WD_CELL_VERTICAL_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Mm, Pt, RGBColor
from docx.text.run import Run

MANUSCRIPT_DIR = Path(__file__).resolve().parents[2] / "docs/manuscript"
BODY_FONT = "Roche Sans Light"
HEADING_FONT = "Roche Sans"
FIGURE_PATTERN = re.compile(
    r"^> \*\*Figure (\d+) — final artwork:\*\* "
    r"\[Publication PDF\]\(([^)]+)\).*$",
    re.MULTILINE,
)


def command(args: list[str], **kwargs) -> str:
    result = subprocess.run(args, check=True, capture_output=True, text=True, **kwargs)
    if result.stderr.strip():
        print(result.stderr.strip())
    return result.stdout


def set_font(style, family: str, size: float, bold: bool = False) -> None:
    style.font.name = family
    style.font.size = Pt(size)
    style.font.bold = bold
    style.font.color.rgb = RGBColor(0, 0, 0)
    fonts = style.element.get_or_add_rPr().get_or_add_rFonts()
    for key in ("ascii", "hAnsi", "eastAsia", "cs"):
        fonts.set(qn(f"w:{key}"), family)
    for key in ("asciiTheme", "hAnsiTheme", "eastAsiaTheme", "cstheme"):
        fonts.attrib.pop(qn(f"w:{key}"), None)


def configure_styles(document) -> None:
    """One style configuration drives both the reference template and final file."""
    for name in (
        "Body Text",
        "First Paragraph",
        "Bibliography",
        "Author",
        "Affiliation",
        "Abstract",
        "Keywords",
        "Figure",
        "Table Text",
    ):
        if name not in document.styles:
            document.styles.add_style(name, WD_STYLE_TYPE.PARAGRAPH)
        document.styles[name].base_style = document.styles["Normal"]
    for name in ("Normal", "Body Text", "First Paragraph", "Abstract"):
        style = document.styles[name]
        set_font(style, BODY_FONT, 11)
        paragraph = style.paragraph_format
        paragraph.alignment = WD_ALIGN_PARAGRAPH.LEFT
        paragraph.line_spacing = 1.2
        paragraph.space_before = Pt(0)
        paragraph.space_after = Pt(6)
        paragraph.first_line_indent = Mm(0)
        paragraph.widow_control = True
    set_font(document.styles["Title"], HEADING_FONT, 18)
    document.styles["Title"].paragraph_format.keep_with_next = True
    for border in document.styles["Title"].element.xpath(".//w:pBdr"):
        border.getparent().remove(border)
    for level, size in ((1, 14), (2, 12), (3, 11)):
        style = document.styles[f"Heading {level}"]
        set_font(style, HEADING_FONT, size)
        style.paragraph_format.space_before = Pt(14 if level == 1 else 10)
        style.paragraph_format.space_after = Pt(6)
        style.paragraph_format.line_spacing = 1.1
        style.paragraph_format.keep_with_next = True
        style.paragraph_format.keep_together = True
    for name in ("Author", "Affiliation", "Keywords"):
        set_font(document.styles[name], BODY_FONT, 10)
    caption = document.styles["Caption"]
    set_font(caption, BODY_FONT, 9.5)
    caption.font.italic = False
    caption.paragraph_format.line_spacing = Pt(11)
    caption.paragraph_format.space_before = Pt(5)
    caption.paragraph_format.space_after = Pt(10)
    caption.paragraph_format.keep_together = True
    caption.paragraph_format.keep_with_next = False
    caption.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.LEFT
    # Figure descriptions default to Light; their opening sentence is Regular.
    if "Figure Caption" not in document.styles:
        document.styles.add_style("Figure Caption", WD_STYLE_TYPE.PARAGRAPH)
    figure_caption = document.styles["Figure Caption"]
    figure_caption.base_style = caption
    set_font(figure_caption, BODY_FONT, 9.5)
    figure_caption.font.italic = False
    bibliography = document.styles["Bibliography"]
    set_font(bibliography, BODY_FONT, 9.5)
    bibliography.paragraph_format.line_spacing = 1.05
    bibliography.paragraph_format.space_after = Pt(4)
    bibliography.paragraph_format.left_indent = Mm(6)
    bibliography.paragraph_format.first_line_indent = Mm(-6)
    bibliography.paragraph_format.keep_together = True
    figure = document.styles["Figure"]
    figure.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.CENTER
    figure.paragraph_format.line_spacing = 1
    figure.paragraph_format.space_before = Pt(6)
    figure.paragraph_format.space_after = Pt(0)
    figure.paragraph_format.keep_with_next = True
    table_text = document.styles["Table Text"]
    set_font(table_text, BODY_FONT, 9.5)
    table_text.paragraph_format.line_spacing = 1.05
    table_text.paragraph_format.space_after = Pt(2)
    table_text.paragraph_format.space_before = Pt(2)
    for name in ("Hyperlink", "FollowedHyperlink", "Verbatim Char"):
        if name in document.styles:
            set_font(document.styles[name], BODY_FONT, 11)
            document.styles[name].font.underline = False
            if name != "Verbatim Char":
                document.styles[name].font.size = None
    for section in document.sections:
        section.page_width, section.page_height = Mm(210), Mm(297)
        section.top_margin = section.bottom_margin = Mm(25)
        section.left_margin = section.right_margin = Mm(25)
        section.footer_distance = Mm(12)


def make_template(path: Path) -> None:
    document = Document()
    configure_styles(document)
    footer = document.sections[0].footer.paragraphs[0]
    footer.alignment = WD_ALIGN_PARAGRAPH.CENTER
    set_font(document.styles["Footer"], BODY_FONT, 9)
    field = OxmlElement("w:fldSimple")
    field.set(qn("w:instr"), "PAGE")
    footer._p.append(field)
    document.save(path)


def style_front_matter(source: str) -> str:
    """Style the plain-text front matter in generated input, not the source."""
    front, separator, body = source.partition("# 1. Introduction")
    if not separator or not front.strip():
        return source
    blocks = front.strip().split("\n\n")
    styled = []
    abstract = False
    for index, block in enumerate(blocks):
        if block.strip() == "Abstract":
            styled.append("# Abstract")
            abstract = True
            continue
        if index == 0:
            style = "Title"
        elif index == 1:
            style = "Author"
        elif block.startswith("Keywords:"):
            style = "Keywords"
        elif abstract:
            style = "Abstract"
        else:
            style = "Affiliation"
        # Affiliation markers are literal text, not Markdown emphasis or lists.
        for line in block.splitlines():
            line = line.replace("*", r"\*")
            styled.append(f'::: {{custom-style="{style}"}}\n{line}\n:::')
    return "\n\n".join(styled) + "\n\n" + separator + body


def format_figure_caption(paragraph) -> None:
    """Use Regular through the opening sentence, then Light, never bold."""
    elements = list(paragraph._p.xpath(".//w:r"))
    text = "".join(Run(element, paragraph).text for element in elements)
    # The period after the figure/table number is not a sentence boundary.
    # Supplementary captions share the same typography as main figures.
    opening = re.match(r"^(?:Figure|Table) S?\d+\.\s+.*?[.!?](?=\s|$)", text)
    if not opening:
        raise ValueError(f"Cannot identify caption opening sentence: {text[:100]}")
    boundary = opening.end()
    offset = 0
    for element in elements:
        run = Run(element, paragraph)
        value = run.text
        end = offset + len(value)
        if offset < boundary < end:
            remainder = deepcopy(element)
            element.addnext(remainder)
            tail = Run(remainder, paragraph)
            run.text = value[: boundary - offset]
            tail.text = value[boundary - offset :]
            parts = [(run, HEADING_FONT), (tail, BODY_FONT)]
        else:
            parts = [(run, HEADING_FONT if offset < boundary else BODY_FONT)]
        for part, font in parts:
            set_font(part, font, 9.5)
            part.font.complex_script_bold = False
            part.font.italic = False
            part.font.complex_script_italic = False
        offset = end


def format_document(path: Path, figure_count: int) -> None:
    document = Document(path)
    configure_styles(document)
    has_title = any(p.style.name == "Title" for p in document.paragraphs)
    image_count = 0
    for paragraph in document.paragraphs:
        if paragraph._p.xpath(".//w:drawing"):
            paragraph.style = "Figure"
            image_count += 1
        elif re.match(r"^(Figure \d+\.|Table M\d+\.)", paragraph.text):
            is_figure = paragraph.text.startswith("Figure")
            paragraph.style = "Figure Caption" if is_figure else "Caption"
            paragraph.paragraph_format.keep_with_next = paragraph.text.startswith("Table")
            if is_figure:
                format_figure_caption(paragraph)
        elif paragraph.style.name in ("Body Text", "First Paragraph"):
            paragraph.style = "Normal"
        if paragraph.text == "References":
            paragraph.style = "Heading 1"
        if has_title and paragraph.text == "1. Introduction":
            paragraph.paragraph_format.page_break_before = True
        # Long source-code identifiers remain intact but may wrap in Word.
        for run in paragraph.runs:
            if run.style.name == "Verbatim Char":
                run.font.size = Pt(10)
    if image_count != figure_count or len(document.inline_shapes) != figure_count:
        raise ValueError("Figure count changed during conversion")
    for table in document.tables:
        table.autofit = False
        widths = (31, 101, 28)
        if len(table.columns) != len(widths):
            raise ValueError("Define appropriate widths for the new table")
        for column, width in zip(table.columns, widths, strict=True):
            column.width = Mm(width)
        borders = OxmlElement("w:tblBorders")
        for edge in ("top", "left", "bottom", "right", "insideH", "insideV"):
            border = OxmlElement(f"w:{edge}")
            for key, value in (("val", "single"), ("sz", "4"), ("color", "D9D9D9")):
                border.set(qn(f"w:{key}"), value)
            borders.append(border)
        table._tbl.tblPr.append(borders)
        for index, row in enumerate(table.rows):
            properties = row._tr.get_or_add_trPr()
            properties.append(OxmlElement("w:cantSplit"))
            if index == 0:
                properties.append(OxmlElement("w:tblHeader"))
            for col, (cell, width) in enumerate(zip(row.cells, widths, strict=True)):
                cell.width = Mm(width)
                cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
                margins = OxmlElement("w:tcMar")
                for edge in ("top", "bottom", "left", "right"):
                    margin = OxmlElement(f"w:{edge}")
                    margin.set(qn("w:w"), "80")
                    margin.set(qn("w:type"), "dxa")
                    margins.append(margin)
                cell._tc.get_or_add_tcPr().append(margins)
                for paragraph in cell.paragraphs:
                    paragraph.style = "Table Text"
                    paragraph.paragraph_format.keep_with_next = index < len(table.rows) - 1
                    paragraph.alignment = (
                        WD_ALIGN_PARAGRAPH.CENTER if col == 2 else WD_ALIGN_PARAGRAPH.LEFT
                    )
                    if index == 0:
                        for run in paragraph.runs:
                            run.font.name = HEADING_FONT
                if index == 0:
                    shading = OxmlElement("w:shd")
                    shading.set(qn("w:fill"), "F2F2F2")
                    cell._tc.get_or_add_tcPr().append(shading)
    document.settings.element.append(OxmlElement("w:doNotAutoCompressPictures"))
    document.core_properties.author = ""
    document.core_properties.last_modified_by = ""
    document.save(path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source",
        type=Path,
        required=True,
        help="Markdown source (historical manuscript or separate draft)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="New DOCX path; existing files are never overwritten",
    )
    parser.add_argument("--csl", type=Path, help="Optional journal citation style")
    args = parser.parse_args()
    output = args.output.resolve()
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    for executable in ("pandoc", "pdftoppm"):
        if shutil.which(executable) is None:
            raise SystemExit(f"Required executable not found: {executable}")
    if shutil.which("fc-match"):
        for family in (BODY_FONT, HEADING_FONT):
            match = command(["fc-match", "--format", "%{family}", family])
            if family not in match.split(","):
                raise SystemExit(f"Required font is not installed: {family} (matched {match})")
    else:
        print("WARNING: fontconfig is unavailable; verify both Roche fonts are installed.")
    source_path = args.source.resolve()
    source = source_path.read_text()
    bibliography = MANUSCRIPT_DIR / "references.bib"
    references = json.loads(
        command(["pandoc", str(bibliography), "-f", "biblatex", "-t", "csljson"])
    )
    keys = {reference["id"] for reference in references}
    cited = set(re.findall(r"@([A-Za-z][A-Za-z0-9_:.-]*)", source))
    if cited - keys:
        raise SystemExit(f"Unresolved citations: {sorted(cited - keys)}")
    figures = list(FIGURE_PATTERN.finditer(source))
    if not figures:
        raise SystemExit("No final-artwork figure placeholders found")
    with tempfile.TemporaryDirectory(prefix="manuscript-word-") as directory:
        temporary = Path(directory)
        template = temporary / "reference.docx"
        make_template(template)

        def insert_figure(match: re.Match) -> str:
            number, relative = match.groups()
            pdf = source_path.parent / relative
            prefix = temporary / f"figure_{number}"
            command(["pdftoppm", "-singlefile", "-r", "600", "-png", str(pdf), str(prefix)])
            # The six-panel calibration figure is taller; allow its long caption
            # to remain with the figure on an A4 page without changing aspect ratio.
            width = 140 if number == "3" else 160
            return f"![Figure {number}]({prefix}.png){{width={width}mm}}"

        # Place complete figure/caption pairs after their first prose mention.
        # Only the generated input is rearranged; prose order and source stay intact.
        blocks = source.split("\n\n")
        for figure in figures:
            number = figure.group(1)
            if number in ("3", "4"):
                # Keep these figures after their subsection discussion so that
                # prose fills the preceding page rather than leaving a large gap.
                continue
            position = next(i for i, block in enumerate(blocks) if block == figure.group(0))
            if not blocks[position + 1].startswith(f"**Figure {number}."):
                raise ValueError(f"Figure {number} has no immediately following caption")
            pair = blocks[position : position + 2]
            del blocks[position : position + 2]
            mention = next(
                i
                for i, block in enumerate(blocks)
                if re.search(rf"Figure {number}(?!\d)", block)
                and not block.startswith(("#", "<!--", "**Figure"))
            )
            if number == "6":
                # Include the opening quantitative comparison before this wide
                # figure, keeping its first citation close without a half-empty page.
                mention += 1
            blocks[mention + 1 : mention + 1] = pair
        converted = FIGURE_PATTERN.sub(insert_figure, "\n\n".join(blocks))
        converted = style_front_matter(converted)
        # Roche Sans lacks the superscript-minus glyph. Use native superscript
        # formatting for the same exponent instead of substituting a font.
        converted = converted.replace("⁻⁷", "^\u22127^")
        arguments = [
            "pandoc",
            "-f",
            "markdown-implicit_figures",
            "--citeproc",
            "--bibliography",
            str(bibliography),
            "--reference-doc",
            str(template),
            "--resource-path",
            str(MANUSCRIPT_DIR),
            "--metadata",
            "reference-section-title=References",
            "-o",
            str(output),
        ]
        if args.csl:
            arguments.extend(["--csl", str(args.csl.resolve())])
        command(arguments, input=converted)
        format_document(output, len(figures))
    print(f"Created {output}: {len(figures)} figures, {len(cited)} cited references.")
    if "[REF]" in source:
        print(f"WARNING: {source.count('[REF]')} unresolved [REF] placeholders retained.")
    if source.lstrip().startswith("# 1. Introduction"):
        print("NOTE: source contains no title, authors, abstract, or keywords; none were invented.")


if __name__ == "__main__":
    main()
