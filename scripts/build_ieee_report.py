"""Build the two Overleaf-ready IEEEtran versions of the report.

Output (each folder is self-contained: main.tex + figures/; upload the zip to Overleaf):
  docs/report/overleaf/content_only/            the report content, no appendix tables
  docs/report/overleaf/with_appendix_tables/    the same plus Appendix A with the full result tables
Source: docs/report/ieee/template_main.tex (IEEEtran conference template). The appendix tables come from
docs/report/acl/tables/*.tex, which scripts/make_acl_tables.py generates from the saved results.
Run: python scripts/make_acl_tables.py && python scripts/build_ieee_report.py
"""
import shutil
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "docs" / "report" / "ieee" / "template_main.tex"
TABLES = ROOT / "docs" / "report" / "acl" / "tables"
FIGS = ROOT / "docs" / "report" / "figures"
OUT = ROOT / "docs" / "report" / "overleaf"
MARK = "%%APPENDIX_TABLES%%"


def table_block(name, caption, label):
    body = (TABLES / name).read_text().rstrip()
    return (
        "\\begin{table*}[!t]\n\\caption{%s}\n\\label{%s}\n\\centering\\scriptsize\n%s\n\\end{table*}\n" % (caption, label, body)
    )


appendix = "\n".join([
    "\\appendices",
    "\\section{Full Result Tables}",
    "The tables below are generated from the saved run files by \\texttt{scripts/make\\_acl\\_tables.py}. Intervals are 95\\% bootstrap intervals over seeds (and over test surfaces for rates).",
    "",
    table_block("gridnet.tex", "Base grid network (30$\\times$3 ELU), all sizes and noise levels. Violating, interior and boundary are shares of test surfaces (\\%).", "tab:gridnet"),
    table_block("pointwise.tex", "Pointwise networks, 10,000 surfaces, five seeds. RMSE in $10^{-3}$; violating surfaces on the base and dense grids; unusable cells have no implied volatility.", "tab:pointfull"),
    table_block("repairs_noise0.tex", "All repair outcomes, label noise 0\\%, three seeds. Violating cells on the dense grid (\\%); IV RMSE in volatility points; price RMSE in $10^{-3}$; density error scaled.", "tab:rep0"),
    table_block("repairs_noise2.tex", "All repair outcomes, label noise 2\\%, three seeds. Columns as in Table~\\ref{tab:rep0}.", "tab:rep2"),
    table_block("h1.tex", "H1: AUC of the pointwise implied-volatility error and of the relative curvature error for ranking violating convexity stencils; difference = curvature minus pointwise, with 95\\% bootstrap interval. Settings with no violating stencil are omitted.", "tab:h1"),
])

template = SRC.read_text()
assert MARK in template
versions = {"content_only": "", "with_appendix_tables": appendix}
for name, extra in versions.items():
    d = OUT / name
    (d / "figures").mkdir(parents=True, exist_ok=True)
    for f in ("accuracy_vs_violation.png", "noise_grid_net_elu_w30d3.png", "frontier.png"):
        shutil.copy(FIGS / f, d / "figures" / f)
    (d / "main.tex").write_text(template.replace(MARK, extra))
    zpath = OUT / f"{name}.zip"
    with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as z:
        for p in sorted(d.rglob("*")):
            if p.is_file() and p.suffix in {".tex", ".png"}:
                z.write(p, p.relative_to(d))
    print("wrote", zpath)
