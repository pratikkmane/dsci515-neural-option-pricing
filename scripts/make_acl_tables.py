"""Build the LaTeX appendix tables of the ACL-format report from the generated markdown tables.

Reads docs/experiments_results.md and docs/repairs_results.md (never edited by hand) and writes docs/report/acl/tables/*.tex.
Run: python scripts/make_acl_tables.py
"""
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "report" / "acl" / "tables"
OUT.mkdir(parents=True, exist_ok=True)


def section(text, title_start):
    parts = re.split(r"^## ", text, flags=re.M)
    for p in parts:
        if p.startswith(title_start):
            return p
    raise KeyError(title_start)


def table(block):
    rows = [l for l in block.splitlines() if l.startswith("|")]
    cells = [[c.strip() for c in r.strip().strip("|").split("|")] for r in rows]
    header, body = cells[0], [r for r in cells[2:]]
    return header, body


def esc(s):
    s = s.replace("\\", "").replace("%", r"\%").replace("_", r"\_").replace("&", r"\&").replace("#", r"\#")
    s = re.sub(r"\[([^\]]*)\]", r"(\1)", s)
    if "$" in s:
        return s
    s = s.replace("<", r"$<$").replace("--", "-")
    s = re.sub(r"(?<![\w.])-(?=\d)", "$-$", s)
    return s


def write(name, header, rows, colspec, caption_note=None, resize=True):
    lines = [r"\begin{tabular}{%s}" % colspec, r"\toprule", " & ".join(r"\textbf{%s}" % esc(h) for h in header) + r" \\", r"\midrule"]
    for r in rows:
        lines.append(" & ".join(esc(c) for c in r) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (OUT / name).write_text("\n".join(lines) + "\n")


rep = (ROOT / "docs" / "repairs_results.md").read_text()
exp = (ROOT / "docs" / "experiments_results.md").read_text()

# repairs: both noise levels, selected columns
for tag, title in (("0", "Label noise 0 percent"), ("2", "Label noise 2 percent")):
    h, b = table(section(rep, title))
    idx = [h.index(c) for c in ("method", "weight", "violating cells, dense (%)", "IV RMSE (vol pts)", "price RMSE (1e-3)", "density error (scaled)")]
    rows = [[r[i] for i in idx] for r in b]
    rows = [[r[0].replace("arbitrage penalty", "penalty"), r[1], r[2], r[3], r[4], r[5]] for r in rows]
    write(f"repairs_noise{tag}.tex", ["Method", "w", "Violating cells (\\%)", "IV RMSE (vol pts)", "Price RMSE ($10^{-3}$)", "Density err."], rows, "llllll")

# pointwise networks
h, b = table(section(exp, "Pointwise networks"))
idx = [h.index(c) for c in ("model", "noise", "price RMSE (x1e-3)", "vol RMSE (x1e-3)", "violating: base grid", "violating: dense grid", "unusable cells")]
rows = [[r[i] for i in idx] for r in b]
rows = [[r[0].replace("pointwise ", ""), r[1], r[2], r[3], r[4], r[5], r[6]] for r in rows]
write("pointwise.tex", ["Model", "Noise", "Price RMSE", "Vol RMSE", "Viol. base", "Viol. dense", "Unusable"], rows, "llllllr")

# base grid network, all sizes and noise levels
h, b = table(section(exp, "grid_net elu w30d3: size and noise"))
idx = [h.index(c) for c in ("n", "noise", "seeds", "RMSE (vol, x1e-3)", "violating: all", "interior", "boundary")]
rows = [[r[i] for i in idx] for r in b]
write("gridnet.tex", ["$n$", "Noise", "Seeds", "RMSE ($10^{-3}$)", "Violating", "Interior", "Boundary"], rows, "lllllll")

# H1 AUC table (selected: all rows with a defined AUC)
h, b = table(section(exp, "H1: do curvature errors"))
idx = [h.index(c) for c in ("model", "n", "noise", "AUC pointwise vol error", "AUC relative curvature error", "primary difference")]
rows = [[r[i] for i in idx] for r in b]
rows = [[r[0].replace("grid_net ", "grid ").replace("pointwise ", "pw "), r[1], r[2], r[3], r[4], r[5]] for r in rows]
write("h1.tex", ["Model", "$n$", "Noise", "AUC pointwise", "AUC curvature", "Difference"], rows, "llllll")
print("wrote", sorted(p.name for p in OUT.iterdir()))
