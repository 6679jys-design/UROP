"""보고서 .tex -> .docx. 사용: python tex2docx.py <tex> <out.docx>
pandoc 이 모르는 매크로를 풀고, 그림/표 번호를 직접 넣은 뒤 pandoc 으로 바꾸고 python-docx 로 글꼴을 맞춘다."""
import os
import re
import sys

import pypandoc
from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml.ns import qn
from docx.shared import Pt, Mm, RGBColor

tex_path, out = sys.argv[1], sys.argv[2]
src = open(tex_path, encoding="utf-8").read()
pre, body = src.split("\\begin{document}", 1)
body = body.split("\\end{document}")[0]

# 번호: 그림/표 등장 순서대로 (첫 정보 표는 caption 없음)
labels = {}
fig_n = tab_n = 0
for m in re.finditer(r"\\begin\{(figure|table)\}.*?\\end\{\1\}", body, re.S):
    env, blk = m.group(1), m.group(0)
    lab = re.search(r"\\label\{([^}]*)\}", blk)
    if env == "figure":
        fig_n += 1; n = fig_n; name = "그림"
    else:
        tab_n += 1; n = tab_n; name = "표"
    if lab:
        labels[lab.group(1)] = str(n)
sec_n = 0
for m in re.finditer(r"\\section\{[^}]*\}(\\label\{([^}]*)\})?", body):
    sec_n += 1
    if m.group(2):
        labels[m.group(2)] = str(sec_n)


def caption_number(m):
    env, blk = m.group(1), m.group(0)
    caption_number.k[env] += 1
    name = "그림" if env == "figure" else "표"
    return blk.replace("\\caption{", "\\caption{%s %d. " % (name, caption_number.k[env]), 1)


caption_number.k = {"figure": 0, "table": 0}
body = re.sub(r"\\begin\{(figure|table)\}.*?\\end\{\1\}", caption_number, body, flags=re.S)
body = re.sub(r"~?\\ref\{([^}]*)\}", lambda m: labels.get(m.group(1), "?"), body)
body = re.sub(r"\\label\{[^}]*\}", "", body)


def unwrap(s, cmd):
    """\\cmd{...} -> ... (중첩 괄호 처리)"""
    out, i, key = [], 0, "\\" + cmd + "{"
    while True:
        j = s.find(key, i)
        if j < 0:
            out.append(s[i:]); break
        out.append(s[i:j])
        k, depth = j + len(key), 1
        while depth:
            depth += {"{": 1, "}": -1}.get(s[k], 0); k += 1
        inner = s[j + len(key):k - 1]
        out.append(cmd_map[cmd](inner))
        i = k
    return "".join(out)


cmd_map = {"imgframe": lambda x: x, "subhead": lambda x: "\n\n\\textbf{%s} " % x}
for c in cmd_map:
    body = unwrap(body, c)
# 표제부: center 블록 -> 제목/소속
body = body.replace("\\begin{center}", "").replace("\\end{center}", "")
body = re.sub(r"\{\\LARGE\\bfseries ([^}]*)\}\\\\\[12pt\]", r"\\title{\1}\n\n", body)
body = re.sub(r"\{\\normalsize ([^}]*)\}(\\\\\[2pt\])?", r"\\begin{flushright}\1\\end{flushright}", body)
body = re.sub(r"\\vspace\{[^}]*\}|\\noindent|\\medskip|\\small|\\centering", "", body)
body = body.replace(">{\\bfseries}p{", "p{")   # 정보표 첫 열 굵게는 뒤에서
# pandoc 은 >{...} 열 지정이 있으면 셀 앞 숫자를 먹는다 (12/06 -> /06)
body = body.replace(">{\\raggedright\\arraybackslash}", "").replace("@{}", "")
doc_tex = "\\documentclass{article}\n\\usepackage{amsmath}\n\\begin{document}\n" + body + "\n\\end{document}\n"
os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
tmp_tex = os.path.join(os.path.dirname(os.path.abspath(__file__)), "report_pre.tex")
open(tmp_tex, "w", encoding="utf-8").write(doc_tex)
pypandoc.convert_file(tmp_tex, "docx", format="latex", outputfile=out,
                      extra_args=["--number-sections", "--resource-path=" + os.path.dirname(os.path.abspath(tex_path))])

# 서식 정리
d = Document(out)
for s in d.sections:
    s.page_width, s.page_height = Mm(210), Mm(297)
    s.left_margin = s.right_margin = Mm(24)
    s.top_margin = s.bottom_margin = Mm(26)
SERIF, SANS = "Noto Serif KR", "Noto Sans KR"


def set_font(style, size=None, bold=None, color=None, font=SERIF):
    FONT = font
    style.font.name = FONT
    rpr = style.element.get_or_add_rPr()
    rf = rpr.find(qn("w:rFonts"))
    if rf is None:
        rf = rpr.makeelement(qn("w:rFonts"), {}); rpr.append(rf)
    for a in ("w:ascii", "w:hAnsi", "w:eastAsia", "w:cs"):
        rf.set(qn(a), FONT)
    for a in ("w:asciiTheme", "w:hAnsiTheme", "w:eastAsiaTheme", "w:cstheme"):
        if rf.get(qn(a)) is not None:
            del rf.attrib[qn(a)]
    if size:
        style.font.size = Pt(size)
    if bold is not None:
        style.font.bold = bold
    if color is not None:
        style.font.color.rgb = color


names = [s.name for s in d.styles]
for n, sz, b in (("Normal", 10, None), ("Body Text", 10, None), ("First Paragraph", 10, None), ("Compact", 9.5, None),
                 ("Title", 17, True), ("Heading 1", 13, True), ("Heading 2", 11, True), ("Caption", 9, None),
                 ("Image Caption", 9, None), ("Table Caption", 9, None)):
    if n in names:
        head = n.startswith(("Heading", "Title"))
        set_font(d.styles[n], sz, b, RGBColor(0x1F, 0x3A, 0x5F) if head else None,
                 SANS if head or "Caption" in n or n == "Compact" else SERIF)
for n in ("Body Text", "First Paragraph"):
    if n in names:
        pf = d.styles[n].paragraph_format
        pf.line_spacing, pf.space_after, pf.space_before = 1.2, Pt(3), Pt(3)
        pf.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
for n in ("Image Caption", "Table Caption", "Caption"):
    if n in names:
        d.styles[n].font.italic = False
        d.styles[n].paragraph_format.alignment = WD_ALIGN_PARAGRAPH.CENTER
if "Title" in names:
    d.styles["Title"].paragraph_format.alignment = WD_ALIGN_PARAGRAPH.CENTER
# 그림 가운데, 폭 제한
for p in d.paragraphs:
    if p._p.xpath(".//w:drawing"):
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
maxw = Mm(210 - 48)
for shp in d.inline_shapes:
    if shp.width > maxw:
        r = maxw / shp.width
        shp.width, shp.height = int(shp.width * r), int(shp.height * r)
# 표: 논문식(위아래 굵은 선, 머리행 아래 선, 세로선 없음), 머리행 옅은 음영
from docx.oxml import OxmlElement
from docx.enum.table import WD_TABLE_ALIGNMENT


def borders(el, tag, spec):
    pr = el.find(qn(tag))
    b = pr.find(qn("w:tblBorders" if tag == "w:tblPr" else "w:tcBorders"))
    if b is None:
        b = OxmlElement("w:tblBorders" if tag == "w:tblPr" else "w:tcBorders"); pr.append(b)
    for side, (sz, color) in spec.items():
        e = b.find(qn("w:" + side))
        if e is None:
            e = OxmlElement("w:" + side); b.append(e)
        e.set(qn("w:val"), "single" if sz else "nil"); e.set(qn("w:sz"), str(sz)); e.set(qn("w:color"), color)


def shade(cell, fill):
    pr = cell._tc.get_or_add_tcPr()
    sh = OxmlElement("w:shd"); sh.set(qn("w:val"), "clear"); sh.set(qn("w:color"), "auto"); sh.set(qn("w:fill"), fill)
    pr.append(sh)


def margins(t, top=50, side=90):
    pr = t._tbl.tblPr
    m = OxmlElement("w:tblCellMar")
    for k, v in (("top", top), ("bottom", top), ("left", side), ("right", side)):
        e = OxmlElement("w:" + k); e.set(qn("w:w"), str(v)); e.set(qn("w:type"), "dxa"); m.append(e)
    pr.append(m)


DARK, LIGHT = "1F3A5F", "9AA5B1"
for ti, t in enumerate(d.tables):
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    margins(t)
    borders(t._tbl, "w:tblPr", {"top": (12, DARK), "bottom": (12, DARK), "left": (0, "auto"), "right": (0, "auto"),
                                "insideV": (0, "auto"), "insideH": (2, "D5DAE0")})
    for ri, row in enumerate(t.rows):
        for ci, cell in enumerate(row.cells):
            info_head = ti == 0 and ci == 0
            if ti > 0 and ri == 0:
                shade(cell, "E8EEF5")
                cell._tc.get_or_add_tcPr()
                borders(cell._tc, "w:tcPr", {"bottom": (6, DARK)})
            elif info_head:
                shade(cell, "F2F5F9")
            for p in cell.paragraphs:
                p.paragraph_format.space_before = p.paragraph_format.space_after = Pt(1)
                for r in p.runs:
                    r.font.size = Pt(9)
                    if info_head or (ti > 0 and ri == 0):
                        r.font.bold = True
                        r.font.color.rgb = RGBColor(0x1F, 0x3A, 0x5F)
# 캡션: '그림 N.' / '표 N.' 굵게
for p in d.paragraphs:
    if p.style.name in ("Image Caption", "Table Caption", "Caption") and p.runs:
        r0 = p.runs[0]
        m = re.match(r"((?:그림|표) \d+\.)(.*)", r0.text, re.S)
        if m:
            r0.text = m.group(2)
            lab = OxmlElement("w:r"); r0._r.addprevious(lab)
            from docx.text.run import Run
            rl = Run(lab, p); rl.text = m.group(1); rl.bold = True
# 절 제목 아래 얇은 선
for p in d.paragraphs:
    if p.style.name == "Heading 1":
        pPr = p._p.get_or_add_pPr()
        bd = OxmlElement("w:pBdr"); e = OxmlElement("w:bottom")
        for k, v in (("val", "single"), ("sz", "4"), ("space", "2"), ("color", LIGHT)):
            e.set(qn("w:" + k), v)
        bd.append(e); pPr.append(bd)
d.save(out)
print(out, "figs", fig_n, "tables", tab_n)
