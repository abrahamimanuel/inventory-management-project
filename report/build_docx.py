"""Build report/group5_report.docx from report/group5_report.tex, so the Word and PDF versions share one source.

Steps
1. Rewrite group5_report.tex into a pandoc-friendly LaTeX file: "Chapter N:" headings, numbered
   citations [n] and Table/Figure numbers resolved, custom column types simplified.
2. pandoc -> .docx (the cost function becomes a native, editable Word equation).
3. python-docx post-processing to the brief's format: A4, 0.8 in margins, Times New Roman
   11 pt, 1.15 line spacing, booktabs-style table rules, cover page, page breaks.

Usage (from the repo root or report/):  python report/build_docx.py
Needs pandoc on PATH (https://pandoc.org) and python-docx.
"""
from __future__ import annotations

import re
import shutil
import subprocess
from pathlib import Path

from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor

HERE = Path(__file__).resolve().parent
SRC, TMP, OUT = HERE / "group5_report.tex", HERE / "_docx_build.tex", HERE / "group5_report.docx"
FONT = "Times New Roman"
HIGHLIGHT = "E8F1FC"  # same pale blue as the PDF's highlighted rows


# ------------------------------------------------------------------ 1. LaTeX rewrite
def preprocess(tex: str) -> tuple[str, list[str]]:
    body = tex[tex.index("\\begin{document}"):]
    macros = "\n".join(l for l in tex.splitlines() if l.startswith("\\newcommand{\\s"))

    # numbered citations in bibliography order
    keys = re.findall(r"\\bibitem\{([^}]+)\}", body)
    num = {k: i + 1 for i, k in enumerate(keys)}
    body = re.sub(r"~?\\cite\{([^}]+)\}",
                  lambda m: " [" + ", ".join(str(num[k.strip()]) for k in m.group(1).split(",")) + "]", body)

    # bibliography -> one "[n] ..." paragraph per entry (pandoc runs thebibliography together)
    def bib(m):
        items = re.split(r"\\bibitem\{[^}]+\}", m.group(1))[1:]
        return "\\section*{References}\n\n" + "\n\n".join(
            f"[{i}] " + " ".join(it.split()) for i, it in enumerate(items, 1)) + "\n\n"
    body = re.sub(r"\\renewcommand\{\\refname\}\{[^}]*\}", "", body)
    body = re.sub(r"\\begin\{thebibliography\}\{\d+\}(?:\\small)?(.*?)\\end\{thebibliography\}", bib, body,
                  flags=re.S)
    body = re.sub(r"\\setlength\{\\itemsep\}\{[^}]*\}", "", body)

    # table / figure numbers in order of appearance
    labels, nt, nf = {}, 0, 0
    for env, inner in re.findall(r"\\begin\{(table|figure)\}(.*?)\\end\{\1\}", body, flags=re.S):
        for lab in re.findall(r"\\label\{([^}]+)\}", inner):
            if env == "table":
                nt += 1
                labels[lab] = str(nt)
            else:
                nf += 1
                labels[lab] = str(nf)
    # rows to highlight later (first cell text), then drop \rowcolor
    highlight = [re.sub(r"\\[a-zA-Z]+\{?|[{}$]", "", m).strip()
                 for m in re.findall(r"\\rowcolor\{best\}\s*\n([^&]+)&", body)]
    body = re.sub(r"\\rowcolor\{best\}\s*", "", body)

    # "Chapter N:" and "N.M" headings (titlesec numbering is not seen by pandoc)
    ch, sub = 0, 0

    def head(m):
        nonlocal ch, sub
        if m.group(1) == "section":
            ch, sub = ch + 1, 0
            if m.group(3):
                labels[m.group(3)] = str(ch)
            return f"\\section*{{Chapter {ch}: {m.group(2)}}}"
        sub += 1
        if m.group(3):  # \subsection{...}\label{sec:x} -> Section N.M
            labels[m.group(3)] = f"{ch}.{sub}"
        return f"\\subsection*{{{ch}.{sub} {m.group(2)}}}"
    body = re.sub(r"\\(section|subsection)\{(.+?)\}(?:\\label\{([^}]+)\})?(?=\s*\n)", head, body)
    body = re.sub(r"\\ref\{([^}]+)\}", lambda m: labels[m.group(1)], body)
    body = re.sub(r"\\label\{[^}]+\}", "", body)

    # simplify column specs, tabularx -> tabular, spacing commands
    body = re.sub(r">\{\\raggedright\\arraybackslash\}", "", body)
    body = re.sub(r"\\begin\{tabularx\}\{[^}]*\}", r"\\begin{tabular}", body).replace("\\end{tabularx}", "\\end{tabular}")
    body = re.sub(r"L\{([^}]+)\}", r"p{\1}", body)
    body = body.replace("textwidth}Y", "textwidth}p{0.3\\textwidth}")
    body = body.replace("textwidth}X", "textwidth}p{0.5\\textwidth}")
    body = re.sub(r"(\\begin\{tabular\}\{)>\{\\bfseries\}", r"\1", body)
    # Word wraps long display equations badly: move the cost parameters into the sentence after it
    body = re.sub(r"\],\s*\n\\quad (h=.*?)\.\s*\n\\end\{equation\}",
                  lambda m: "]\n\\end{equation}\nwhere $" + m.group(1) + "$.", body, flags=re.S)
    body = re.sub(r"\\end\{tabular\}\\\\\[\d+pt\]", r"\\end{tabular}", body)
    body = re.sub(r"\\(setlength|renewcommand)\{[^}]*\}\{[^}]*\}", "", body)
    body = re.sub(r"\\(vspace\*?|hspace)\{[^}]*\}", "", body)
    body = re.sub(r"\\(small|footnotesize|large|Large|LARGE|centering|clearpage|vfill|quad)\b\s*", " ", body)
    body = body.replace("\\newline", " ")
    return "\\documentclass{article}\n" + macros + "\n" + body, highlight


# ------------------------------------------------------------------ 3. Word formatting
def set_cell_border(cell, **edges):
    tcPr = cell._tc.get_or_add_tcPr()
    borders = tcPr.find(qn("w:tcBorders"))
    if borders is None:
        borders = OxmlElement("w:tcBorders")
        tcPr.append(borders)
    for edge, sz in edges.items():
        el = borders.find(qn(f"w:{edge}"))
        if el is None:
            el = OxmlElement(f"w:{edge}")
            borders.append(el)
        el.set(qn("w:val"), "single" if sz else "nil")
        el.set(qn("w:sz"), str(sz))
        el.set(qn("w:color"), "000000")


def shade(cell, hex_color):
    tcPr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), hex_color)
    tcPr.append(shd)


def style_fonts(doc):
    for name in ["Normal", "Body Text", "First Paragraph", "Compact", "Table Caption", "Image Caption",
                 "Caption", "Bibliography", "Title", "Subtitle", "Author", "Heading 1", "Heading 2",
                 "Heading 3", "Block Text", "Figure"]:
        try:
            st = doc.styles[name]
        except KeyError:
            continue
        st.font.name = FONT
        rpr = st.element.get_or_add_rPr()
        rfonts = rpr.find(qn("w:rFonts"))
        if rfonts is None:
            rfonts = OxmlElement("w:rFonts")
            rpr.append(rfonts)
        for attr in ("w:ascii", "w:hAnsi", "w:cs", "w:eastAsia"):
            rfonts.set(qn(attr), FONT)
        for attr in ("w:asciiTheme", "w:hAnsiTheme", "w:cstheme", "w:eastAsiaTheme"):
            rfonts.attrib.pop(qn(attr), None)
        st.font.color.rgb = RGBColor(0, 0, 0)
        pf = st.paragraph_format
        if name.startswith("Heading"):
            st.font.bold = True
            st.font.italic = False
            st.font.size = Pt(13 if name == "Heading 1" else 11)
            pf.space_before, pf.space_after = Pt(10 if name == "Heading 1" else 6), Pt(3)
            pf.keep_with_next = True
        elif "Caption" in name:
            st.font.size, st.font.italic = Pt(9), False
            pf.space_before, pf.space_after = Pt(4), Pt(4)
        else:
            st.font.size = Pt(11)
            pf.line_spacing = 1.15
            pf.space_before, pf.space_after = Pt(0), Pt(4)


def is_figure(table) -> bool:
    """pandoc 3 wraps every figure (image + caption) in a one-cell layout table."""
    return bool(table._tbl.findall(".//" + qn("w:drawing")))


def no_borders(table):
    for row in table.rows:
        for cell in row.cells:
            set_cell_border(cell, top=0, bottom=0, left=0, right=0, insideH=0, insideV=0)


def math_size(table, half_points=18):
    """Equations inside table cells otherwise stay at the 11 pt body size."""
    for r in table._tbl.iter(qn("m:r")):
        rpr = r.find(qn("w:rPr"))
        if rpr is None:
            rpr = OxmlElement("w:rPr")
            mrpr = r.find(qn("m:rPr"))
            (mrpr.addnext(rpr) if mrpr is not None else r.insert(0, rpr))
        for tag in ("w:sz", "w:szCs"):
            el = OxmlElement(tag)
            el.set(qn("w:val"), str(half_points))
            rpr.append(el)


def cover_table(table):
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    no_borders(table)
    for r_i, row in enumerate(table.rows):
        for c_i, cell in enumerate(row.cells):
            for p in cell.paragraphs:
                p.alignment = WD_ALIGN_PARAGRAPH.LEFT
                p.paragraph_format.space_before = Pt(4)
                p.paragraph_format.space_after = Pt(4)
                for run in p.runs:
                    run.font.size = Pt(11)
                    run.font.bold = c_i == 0
    for cell in table.rows[0].cells:
        set_cell_border(cell, top=12)
    for cell in table.rows[-1].cells:
        set_cell_border(cell, bottom=12)


def label_captions(doc):
    """Drop a caption pandoc repeated for a two-part table, then add 'Table N:' / 'Figure N:'."""
    body = doc.element.body
    prev_text, counts = None, {"TableCaption": 0, "ImageCaption": 0}
    for p in list(body.iter(qn("w:p"))):
        ps = p.find(qn("w:pPr") + "/" + qn("w:pStyle"))
        sid = ps.get(qn("w:val")) if ps is not None else ""
        if sid not in counts:
            continue
        text = "".join(t.text or "" for t in p.iter(qn("w:t")))
        if sid == "TableCaption" and text == prev_text:
            p.getparent().remove(p)
            continue
        prev_text = text if sid == "TableCaption" else None
        counts[sid] += 1
        run = OxmlElement("w:r")
        rpr = OxmlElement("w:rPr")
        rpr.append(OxmlElement("w:b"))
        run.append(rpr)
        t = OxmlElement("w:t")
        t.set(qn("xml:space"), "preserve")
        t.text = f"{'Table' if sid == 'TableCaption' else 'Figure'} {counts[sid]}: "
        run.append(t)
        first_run = p.find(qn("w:r"))
        (first_run.addprevious(run) if first_run is not None else p.append(run))


def booktabs(table, highlight):
    if is_figure(table):
        no_borders(table)
        table.alignment = WD_TABLE_ALIGNMENT.CENTER
        return
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    math_size(table)
    rows = table.rows
    for r_i, row in enumerate(rows):
        first = row.cells[0].text.strip()
        hl = any(first.startswith(h) for h in highlight if h)
        for cell in row.cells:
            set_cell_border(cell, top=0, bottom=0, left=0, right=0, insideH=0, insideV=0)
            if hl:
                shade(cell, HIGHLIGHT)
            for p in cell.paragraphs:
                p.paragraph_format.space_before = Pt(1)
                p.paragraph_format.space_after = Pt(1)
                p.paragraph_format.line_spacing = 1.0
                for run in p.runs:
                    run.font.size = Pt(9)
                    run.font.name = FONT
                    if r_i == 0:
                        run.font.bold = True
    # keep each table on one page (Word moves it whole instead of splitting it)
    for row in list(rows)[:-1]:
        for cell in row.cells:
            for p in cell.paragraphs:
                p.paragraph_format.keep_with_next = True
    prev = table._tbl.getprevious()
    if prev is not None and prev.tag == qn("w:p"):
        ppr = prev.get_or_add_pPr()
        if ppr.find(qn("w:keepNext")) is None:
            ppr.append(OxmlElement("w:keepNext"))
    for cell in rows[0].cells:
        set_cell_border(cell, top=12, bottom=6)
    for cell in rows[-1].cells:
        set_cell_border(cell, bottom=12)


def page_break_before(paragraph):
    paragraph.paragraph_format.page_break_before = True


def main():
    # 2. pandoc: LaTeX -> .docx
    pandoc = shutil.which("pandoc") or str(Path.home() / "AppData/Local/Programs/pandoc/pandoc.exe")
    tex, highlight = preprocess(SRC.read_text(encoding="utf-8"))
    TMP.write_text(tex, encoding="utf-8")
    subprocess.run([pandoc, TMP.name, "-f", "latex", "-t", "docx", "-o", OUT.name,
                    "--resource-path", f".{';' if Path('C:/').exists() else ':'}../figures"],
                   cwd=HERE, check=True)
    TMP.unlink()

    doc = Document(OUT)
    sec = doc.sections[0]
    sec.page_width, sec.page_height = Inches(8.27), Inches(11.69)
    for side in ("left_margin", "right_margin", "top_margin", "bottom_margin"):
        setattr(sec, side, Inches(0.8))
    style_fonts(doc)
    cover_table(doc.tables[0])
    for t in doc.tables[1:]:
        booktabs(t, highlight)
    label_captions(doc)

    paras = doc.paragraphs
    for p in paras:
        txt = p.text.strip()
        if txt.startswith("Chapter 1:") or txt in ("References", "Bibliography") \
                or txt.startswith("Appendix: Group Task"):
            page_break_before(p)
        if txt == "Bibliography":
            for r in p.runs:
                r.text = "References"
    # cover page: everything before Chapter 1
    cover = []
    for p in paras:
        if p.text.strip().startswith("Chapter 1:"):
            break
        if p.text.strip():
            cover.append(p)
    # references: hanging indent, 10 pt
    in_refs = False
    for p in paras:
        txt = p.text.strip()
        if txt == "References":
            in_refs = True
            continue
        if txt.startswith("Appendix:"):
            break
        if in_refs and re.match(r"\[\d+\]", txt):
            pf = p.paragraph_format
            pf.left_indent, pf.first_line_indent = Inches(0.35), Inches(-0.35)
            pf.space_after, pf.line_spacing = Pt(2), 1.0
            for r in p.runs:
                r.font.size = Pt(10)
    # 6 pt of space between a table and the text after it
    for t in doc.tables[1:]:
        nxt = t._tbl.getnext()
        if nxt is not None and nxt.tag == qn("w:p"):
            ppr = nxt.get_or_add_pPr()
            sp = ppr.find(qn("w:spacing"))
            if sp is None:
                sp = OxmlElement("w:spacing")
                ppr.append(sp)
            sp.set(qn("w:before"), "120")

    sizes = [12, 18, 12]  # track line, title, report line; the last paragraph is the note
    for i, p in enumerate(cover):
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        pf = p.paragraph_format
        if i < len(sizes):
            pf.space_before = Pt([72, 12, 12][i])
            pf.space_after = Pt([6, 12, 30][i])
            for r in p.runs:
                r.font.size = Pt(sizes[i])
                r.font.bold = i == 1
        elif i == len(cover) - 1:
            pf.space_before = Pt(36)
            for r in p.runs:
                r.font.size = Pt(9)
    doc.save(OUT)
    print(f"wrote {OUT.relative_to(HERE.parent)}")


if __name__ == "__main__":
    main()
