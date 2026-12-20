"""
Gives the Word report a clean, consistent layout (called automatically by src/make_report.py).

  * A4 page, narrow margins, header on every page except the first, footer with "Page X of Y"
  * Calibri, navy headings, grey italic captions, blue hyperlinks
  * tables: navy header row with white text, light zebra rows, thin borders, header repeated on
    every page; rows given in `highlight` are shaded light blue and bold; in the verification table
    the results are coloured (clear = green, partial = yellow, not visible = grey)
  * figures centred and at most 14 cm wide
  * the appendix (the last "Appendix" heading) on landscape pages

Needs python-docx:  pip install python-docx
Run on its own:     python tools/polish_docx.py report/Final_Report.docx
"""
import copy
import sys

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

FONT = "Calibri"
NAVY, TEXT, GREY, LINE, LINK = "1B4965", "1E293B", "64748B", "CBD5E1", "0B57D0"
ZEBRA, HILITE = "F4F7FA", "E0F2FE"
RESULT_FILL = {"clear": "DCFCE7", "partial": "FEF3C7", "not visible": "F1F5F9"}
HEADER_TEXT = "BSM419 — Geographic Information Systems  |  Final Project Report"
FOOTER_TEXT = "Karabük University  •  East Anatolian Fault Zone Landslide DSS    |    Page "


def _el(tag, **attrs):
    e = OxmlElement(tag)
    for k, v in attrs.items():
        e.set(qn(k), v)
    return e


def _replace(parent, tag, new):
    old = parent.find(qn(tag))
    if old is not None:
        parent.remove(old)
    parent.append(new)


def style_font(style, size=None, bold=None, italic=None, color=None):
    rpr = style.element.get_or_add_rPr()
    rfonts = rpr.find(qn("w:rFonts"))
    if rfonts is None:
        rfonts = _el("w:rFonts")
        rpr.insert(0, rfonts)
    rfonts.attrib.clear()                       # drop theme fonts, which would win over the name
    for a in ("w:ascii", "w:hAnsi", "w:cs", "w:eastAsia"):
        rfonts.set(qn(a), FONT)
    if size:
        style.font.size = Pt(size)
    if bold is not None:
        style.font.bold = bold
    if italic is not None:
        style.font.italic = italic
    if color:
        style.font.color.rgb = RGBColor.from_string(color)
        c = rpr.find(qn("w:color"))
        for a in ("w:themeColor", "w:themeShade", "w:themeTint"):
            if c is not None and c.get(qn(a)) is not None:
                del c.attrib[qn(a)]


def spacing(style, before, after, line=None, keep_next=False):
    pf = style.paragraph_format
    pf.space_before, pf.space_after = Pt(before), Pt(after)
    if line:
        pf.line_spacing = line
    if keep_next:
        pf.keep_with_next = True


def set_styles(doc):
    st = {s.name: s for s in doc.styles}
    style_font(st["Normal"], 9.5, color=TEXT)
    for name in ("Body Text", "First Paragraph"):
        if name in st:
            spacing(st[name], 0, 6, 1.16)
    if "Compact" in st:
        spacing(st["Compact"], 1, 2, 1.16)
    for name, size, before, after in (("Heading 1", 23, 2, 6), ("Heading 2", 13.5, 12, 5),
                                      ("Heading 3", 11, 9, 4)):
        if name in st:
            style_font(st[name], size, bold=True, color=NAVY)
            spacing(st[name], before, after, keep_next=True)
    for name in ("Caption", "Image Caption", "Table Caption"):
        if name in st:
            style_font(st[name], 9, italic=True, color=GREY)
            spacing(st[name], 2, 10)
            st[name].paragraph_format.alignment = WD_ALIGN_PARAGRAPH.CENTER
    if "Verbatim Char" in st:                          # file names such as `tools/map_layout.py`
        st["Verbatim Char"].font.size = Pt(8.5)
    if "Hyperlink" in st:
        style_font(st["Hyperlink"], color=LINK)


def page_setup(doc):
    s = doc.sections[0]
    s.page_width, s.page_height = Cm(21.0), Cm(29.7)
    s.left_margin = s.right_margin = Cm(1.7)
    s.top_margin, s.bottom_margin = Cm(1.9), Cm(1.8)
    s.header_distance = s.footer_distance = Cm(0.9)
    s.different_first_page_header_footer = True

    hp = s.header.paragraphs[0]
    hp.text = ""
    hp.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    r = hp.add_run(HEADER_TEXT)
    r.font.size, r.font.color.rgb = Pt(8), RGBColor.from_string(GREY)
    hp._p.get_or_add_pPr().append(_border("w:bottom"))

    for footer in (s.footer, s.first_page_footer):
        fp = footer.paragraphs[0]
        fp.text = ""
        fp.alignment = WD_ALIGN_PARAGRAPH.CENTER
        fp._p.get_or_add_pPr().append(_border("w:top"))
        _run(fp, FOOTER_TEXT)
        _field(fp, "PAGE")
        _run(fp, " of ")
        _field(fp, "NUMPAGES")


def _border(side):
    b = _el("w:pBdr")
    b.append(_el(side, **{"w:val": "single", "w:sz": "4", "w:space": "4", "w:color": LINE}))
    return b


def _run(par, text):
    r = par.add_run(text)
    r.font.size, r.font.color.rgb = Pt(8), RGBColor.from_string(GREY)
    return r


def _field(par, instr):
    for part in ("begin", instr, "end"):
        r = _run(par, "")
        if part in ("begin", "end"):
            r._r.append(_el("w:fldChar", **{"w:fldCharType": part}))
        else:
            t = _el("w:instrText", **{"xml:space": "preserve"})
            t.text = f" {instr} "
            r._r.append(t)


def _shade(cell, fill):
    tcpr = cell._tc.get_or_add_tcPr()
    _replace(tcpr, "w:shd", _el("w:shd", **{"w:val": "clear", "w:color": "auto", "w:fill": fill}))


def style_tables(doc, highlight):
    hl = {h.strip().lower() for h in highlight}
    for t in doc.tables:
        tblpr = t._tbl.tblPr
        borders = _el("w:tblBorders")
        for side, sz, color in (("w:top", "8", NAVY), ("w:bottom", "8", NAVY), ("w:insideH", "4", LINE)):
            borders.append(_el(side, **{"w:val": "single", "w:sz": sz, "w:space": "0", "w:color": color}))
        for side in ("w:left", "w:right", "w:insideV"):
            borders.append(_el(side, **{"w:val": "none"}))
        _replace(tblpr, "w:tblBorders", borders)
        _replace(tblpr, "w:tblW", _el("w:tblW", **{"w:w": "5000", "w:type": "pct"}))
        _replace(tblpr, "w:jc", _el("w:jc", **{"w:val": "center"}))
        mar = _el("w:tblCellMar")
        for side, w in (("w:top", "50"), ("w:bottom", "50"), ("w:left", "90"), ("w:right", "90")):
            mar.append(_el(side, **{"w:w": w, "w:type": "dxa"}))
        _replace(tblpr, "w:tblCellMar", mar)

        for i, row in enumerate(t.rows):
            trpr = row._tr.get_or_add_trPr()
            trpr.append(_el("w:cantSplit"))
            first = row.cells[0].text.strip().lower()
            is_hl = i > 0 and first in hl
            if i == 0:
                trpr.append(_el("w:tblHeader"))
            for cell in row.cells:
                txt = cell.text.strip().lower()
                if i == 0:
                    fill = NAVY
                elif txt in RESULT_FILL:
                    fill = RESULT_FILL[txt]
                elif is_hl:
                    fill = HILITE
                else:
                    fill = ZEBRA if i % 2 == 0 else "FFFFFF"
                _shade(cell, fill)
                for p in cell.paragraphs:
                    p.paragraph_format.space_before = p.paragraph_format.space_after = Pt(1)
                    p.paragraph_format.line_spacing = 1.0
                    for r in p.runs:
                        r.font.size = Pt(8.5)
                        if i == 0:
                            r.font.bold = True
                            r.font.color.rgb = RGBColor.from_string("FFFFFF")
                        else:
                            r.font.color.rgb = RGBColor.from_string(TEXT)
                            if is_hl:
                                r.font.bold = True


def style_figures(doc, max_w=Cm(14), max_h=Cm(19)):
    for shape in doc.inline_shapes:
        w, h = shape.width, shape.height
        k = min(1.0, max_w / w, max_h / h)
        if k < 1.0:
            shape.width, shape.height = int(w * k), int(h * k)
    for p in doc.paragraphs:
        if p._p.findall(".//" + qn("w:drawing")):
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.keep_with_next = True


def landscape_appendix(doc):
    heads = [p for p in doc.paragraphs if p.style.name.startswith("Heading") and p.text.startswith("Appendix")]
    if not heads:
        return
    body = doc.element.body
    prev = heads[0]._p.getprevious()
    if prev is None or prev.tag != qn("w:p"):           # the section break needs a paragraph to sit in
        heads[0]._p.addprevious(_el("w:p"))
        prev = heads[0]._p.getprevious()
    final = body.find(qn("w:sectPr"))
    portrait = copy.deepcopy(final)                     # section that ends just before the appendix
    prev.get_or_add_pPr().append(portrait)
    pgsz = final.find(qn("w:pgSz"))
    w, h = pgsz.get(qn("w:w")), pgsz.get(qn("w:h"))
    pgsz.set(qn("w:w"), h)
    pgsz.set(qn("w:h"), w)
    pgsz.set(qn("w:orient"), "landscape")
    mar = final.find(qn("w:pgMar"))
    for side in ("w:left", "w:right", "w:top", "w:bottom"):
        mar.set(qn(side), "850")             # 1.5 cm
    tp = final.find(qn("w:titlePg"))
    if tp is not None:
        final.remove(tp)


def polish(path, highlight=()):
    doc = Document(str(path))
    set_styles(doc)
    page_setup(doc)
    style_tables(doc, highlight)
    style_figures(doc)
    landscape_appendix(doc)
    doc.save(str(path))


if __name__ == "__main__":
    polish(sys.argv[1] if len(sys.argv) > 1 else "report/Final_Report.docx")
    print("Polished", sys.argv[1] if len(sys.argv) > 1 else "report/Final_Report.docx")
