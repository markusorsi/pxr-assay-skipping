"""Export supplementary.md using the manuscript's Roche Word style functions.

Run with Python containing python-docx; requires Pandoc, pdftoppm, Roche fonts.
Figures and source Markdown are never modified by this export.
"""

import argparse
import importlib.util
import json
import re
import tempfile
from pathlib import Path

from docx import Document
from docx.enum.table import WD_CELL_VERTICAL_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Mm, Pt
from docx.text.run import Run

HERE = Path(__file__).resolve().parents[2] / "docs/manuscript/si"
spec = importlib.util.spec_from_file_location(
    "main_word_styles", Path(__file__).with_name("build_word.py")
)
styles = importlib.util.module_from_spec(spec)
spec.loader.exec_module(styles)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="New DOCX path; never overwrite a review document",
    )
    args = parser.parse_args()
    out = args.output.resolve()
    if out.exists():
        raise FileExistsError(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    for font in [styles.BODY_FONT, styles.HEADING_FONT]:
        assert font in styles.command(["fc-match", "--format", "%{family}", font]).split(","), (
            f"Missing font {font}"
        )
    source = (HERE / "supplementary.md").read_text()
    bib = HERE.parent / "references.bib"
    refs = json.loads(styles.command(["pandoc", str(bib), "-f", "biblatex", "-t", "csljson"]))
    cited = set(re.findall(r"@([A-Za-z][A-Za-z0-9_:.-]*)", source))
    assert not cited - {r["id"] for r in refs}, "Unresolved citation keys"
    figures = re.findall(r"!\[Figure S(\d+)\]\(([^)]+)\)", source)
    assert [int(x[0]) for x in figures] == list(range(1, 15))
    assert [int(n) for n in re.findall(r"^Table S(\d+)\.", source, re.M)] == list(range(1, 9))
    with tempfile.TemporaryDirectory(prefix="ddi-si-word-") as temporary:
        tmp = Path(temporary)
        template = tmp / "reference.docx"
        styles.make_template(template)

        def insert(m):
            n, path = m.groups()
            pdf = HERE / path
            prefix = tmp / f"figure_s{n}"
            styles.command(["pdftoppm", "-singlefile", "-r", "450", "-png", str(pdf), str(prefix)])
            return f"![Figure S{n}]({prefix}.png){{width=160mm}}"

        converted = re.sub(r"!\[Figure S(\d+)\]\(([^)]+)\)", insert, source)
        styles.command(
            [
                "pandoc",
                "-f",
                "markdown-implicit_figures",
                "--citeproc",
                "--bibliography",
                str(bib),
                "--reference-doc",
                str(template),
                "--resource-path",
                str(HERE),
                "-o",
                str(out),
            ],
            input=converted,
        )
    doc = Document(out)
    styles.configure_styles(doc)
    styles.set_font(doc.styles["Table Text"], styles.BODY_FONT, 8.5)
    doc.styles["Table Text"].paragraph_format.line_spacing = 1.0
    doc.styles["Table Text"].paragraph_format.space_after = Pt(1.5)
    doc.styles["Table Text"].paragraph_format.space_before = Pt(1.5)
    for p in doc.paragraphs:
        if p._p.xpath(".//w:drawing"):
            p.style = "Figure"
        elif re.match(r"^Figure S\d+\.", p.text):
            p.style = "Figure Caption"
            styles.format_figure_caption(p)
        elif re.match(r"^Table S\d+\.", p.text):
            p.style = "Caption"
            p.paragraph_format.keep_with_next = True
            styles.format_figure_caption(p)
        elif p.text.startswith("S7F."):
            text = p.text
            boundary = text.index(". ", len("S7F. ")) + 1
            p.clear()
            p.style = "Caption"
            p.paragraph_format.keep_with_next = True
            styles.set_font(p.add_run(text[:boundary]), styles.HEADING_FONT, 9.5)
            styles.set_font(p.add_run(text[boundary:]), styles.BODY_FONT, 9.5)
        elif p.style.name in ["First Paragraph", "Body Text"]:
            p.style = "Normal"
        # Keep the first table with the title block; later items start fresh pages.
        if p.style.name == "Figure" or re.match(r"^(?:Table S[2-8]|S7F)\.", p.text):
            p.paragraph_format.page_break_before = True
    for table in doc.tables:
        count = len(table.columns)
        first = 39 if count >= 6 else 48
        headers = [c.text for c in table.rows[0].cells]
        second = 25 if headers[1] in ["Method", "Rule", "Algorithm", "Calibration"] else None
        widths = (
            ([first, second] + [(160 - first - second) / (count - 2)] * (count - 2))
            if second
            else [first] + [(160 - first) / (count - 1)] * (count - 1)
        )
        if headers[0] == "Similarity":
            widths = [23, 18, 15, 26, 26, 26, 26]
        table.autofit = False
        for col, w in zip(table.columns, widths, strict=True):
            col.width = Mm(w)
        borders = OxmlElement("w:tblBorders")
        for edge in ["top", "left", "bottom", "right", "insideH", "insideV"]:
            b = OxmlElement("w:" + edge)
            for k, v in [("val", "single"), ("sz", "4"), ("color", "D9D9D9")]:
                b.set(qn("w:" + k), v)
            borders.append(b)
        table._tbl.tblPr.append(borders)
        for i, row in enumerate(table.rows):
            pr = row._tr.get_or_add_trPr()
            pr.append(OxmlElement("w:cantSplit"))
            if i == 0:
                pr.append(OxmlElement("w:tblHeader"))
            for j, (cell, w) in enumerate(zip(row.cells, widths, strict=True)):
                cell.width = Mm(w)
                cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
                margins = OxmlElement("w:tcMar")
                for edge in ["top", "bottom", "left", "right"]:
                    el = OxmlElement("w:" + edge)
                    el.set(qn("w:w"), "55")
                    el.set(qn("w:type"), "dxa")
                    margins.append(el)
                cell._tc.get_or_add_tcPr().append(margins)
                for p in cell.paragraphs:
                    p.style = "Table Text"
                    p.paragraph_format.keep_with_next = i == 0
                    p.alignment = (
                        WD_ALIGN_PARAGRAPH.LEFT
                        if j == 0 or (j == 1 and second)
                        else WD_ALIGN_PARAGRAPH.CENTER
                    )
                    for r in p.runs:
                        styles.set_font(r, styles.HEADING_FONT if i == 0 else styles.BODY_FONT, 8.5)
                if i == 0:
                    shade = OxmlElement("w:shd")
                    shade.set(qn("w:fill"), "F2F2F2")
                    cell._tc.get_or_add_tcPr().append(shade)
    assert len(doc.inline_shapes) == 14
    captions = [p for p in doc.paragraphs if p.style.name == "Figure Caption"]
    assert len(captions) == 14
    for p in doc.paragraphs:
        if not re.match(r"^(?:Figure|Table) S\d+\.", p.text):
            continue
        boundary = re.match(r"^(?:Figure|Table) S\d+\.\s+.*?[.!?](?=\s|$)", p.text).end()
        offset = 0
        for element in p._p.xpath(".//w:r"):
            run = Run(element, p)
            expected = styles.HEADING_FONT if offset < boundary else styles.BODY_FONT
            assert run.font.name == expected and not run.bold
            offset += len(run.text)
    doc.core_properties.author = ""
    doc.core_properties.last_modified_by = ""
    doc.save(out)
    print(
        f"Created {out}: 14 figures, {len(doc.tables)} table panels, {len(cited)} references; "
        "caption openings Roche Sans Regular, remainder Light."
    )


if __name__ == "__main__":
    main()
