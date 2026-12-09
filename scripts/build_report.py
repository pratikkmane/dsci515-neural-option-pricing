"""Build docs/report/report.docx and report.pdf from docs/report/report.md (needs pandoc, python-docx and LibreOffice).
Usage: python scripts/build_report.py"""
import os, subprocess
import docx
from docx.shared import Pt, Cm
from docx.oxml.ns import qn
from docx.oxml import OxmlElement

D = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "docs", "report")
subprocess.run(["pandoc", "report.md", "-o", "report.docx", "--resource-path=."], cwd=D, check=True)
d = docx.Document(os.path.join(D, "report.docx"))
for s in d.sections:
    s.left_margin = s.right_margin = Cm(2.2)
    s.top_margin = s.bottom_margin = Cm(2.0)
for name in ("Normal", "Body Text", "First Paragraph", "Compact"):
    try:
        d.styles[name].font.name, d.styles[name].font.size = "Calibri", Pt(10.5)
    except KeyError:
        pass
for t in d.tables:
    b = OxmlElement("w:tblBorders")
    for e in ("top", "left", "bottom", "right", "insideH", "insideV"):
        x = OxmlElement(f"w:{e}")
        x.set(qn("w:val"), "single"); x.set(qn("w:sz"), "4"); x.set(qn("w:color"), "888888")
        b.append(x)
    t._tbl.tblPr.append(b)
    for r in t.rows:
        for c in r.cells:
            for p in c.paragraphs:
                for run in p.runs:
                    run.font.size = Pt(9)
d.save(os.path.join(D, "report.docx"))
subprocess.run(["soffice", "--headless", "--convert-to", "pdf", "report.docx"], cwd=D, check=True, capture_output=True)
print("built", os.path.join(D, "report.pdf"))
