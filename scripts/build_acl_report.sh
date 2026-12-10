#!/usr/bin/env bash
# Build the ACL-format report (needs a TeX Live install with the acl.sty requirements; see docs/report/acl/README.md).
# Output: docs/report/Accurate_but_Inconsistent_Report_ACL.pdf (no author block, like the course example)
#         docs/report/Accurate_but_Inconsistent_Report_ACL_with_names.pdf (team names under the title)
set -euo pipefail
cd "$(dirname "$0")/.."
python3 scripts/make_acl_tables.py
cd docs/report/acl
build() {  # $1 = jobname
  pdflatex -interaction=nonstopmode -jobname="$1" main.tex >/dev/null
  bibtex "$1" >/dev/null
  pdflatex -interaction=nonstopmode -jobname="$1" main.tex >/dev/null
  pdflatex -interaction=nonstopmode -jobname="$1" main.tex >/dev/null
}
rm -f authors.flag
build report_acl
touch authors.flag
build report_acl_names
rm -f authors.flag
cp report_acl.pdf ../Accurate_but_Inconsistent_Report_ACL.pdf
cp report_acl_names.pdf ../Accurate_but_Inconsistent_Report_ACL_with_names.pdf
echo "built both PDFs"
