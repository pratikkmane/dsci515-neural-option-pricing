# Corrections for the team's draft report (Monte.md, the ChatGPT-based version)

Checked against the generated tables in `docs/experiments_results.md` and `docs/repairs_results.md` and the audit in `docs/report/number_audit.txt`. The merged report in `docs/report/report.md` already contains all of these.

## Numbers that disagree with the saved results
1. Section 6.3 (H2): the paired contrasts are `+0.95 points (0.23, 1.95)` and `+0.93 points (0.22, 2.01)`. The generated table gives **+0.93 [+0.19, +1.89]** (noise 2 percent minus 0, 2,000 surfaces) and **+0.92 [+0.19, +1.90]** (2,000 minus 50,000 at 2 percent noise). The old figures also sat in `docs/experiments.md`; fixed there.
2. Section 6.3: "approximately 0.2% at 10,000" is fine (0.16 percent); keep it as 0.2 percent.
3. Capacity (width 128 and 256, 2 percent noise, 10,000 surfaces): the generated table says 6.1 percent [2.6, 11.5] and 9.4 percent [3.6, 17.3], interior 2.8 and 4.6 percent, base 1.4 percent [0.7, 2.3]. Earlier prose said 6.0, 9.1, 1.5; fixed in `docs/experiments.md` and `CLAUDE.md`.

## Wording and formatting
4. Section 2 (Related work), lines 24 to 30: the paragraph is garbled (a bullet list in plain language is mixed into the formal prose). Replace with the merged report's Section 2.
5. Section 5.4: formulas use `\( ... \)`; these do not render in Word or LibreOffice. Use Unicode or a real equation editor.
6. Section 6.3 and the Section 6.6 table: `\(0.23, 1.95\)` escapes should be plain brackets.
7. Figures: the draft refers to figures that are placeholders. The merged report includes three real ones: `accuracy_vs_violation.png`, `noise_grid_net_elu_w30d3.png`, `frontier.png`.
8. Section 9: the demo is now deployed (Hugging Face Space, Solar-Prince/Neural-Option-Pricing); remove "deployment unconfirmed" wording. It sleeps when idle, so say the first visit takes about a minute.
9. Appendix A (submission checklist) is a to-do list, not report content; remove it before submitting.
10. The reference list heading says "verify metadata before submission": the seven references were checked for existence, authors and venue; full texts were not all read, and the report says so.

## Claims to keep honest
- Do not write that the authors' notebook fails; it was written for 2019-era Keras and we ported it.
- H3 is not supported in this set-up (3 seeds, penalty uses random points, derivative loss only grid points). Say "in the set-up we tested".
- No correction for multiple comparisons.
