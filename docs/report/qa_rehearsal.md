# Q&A rehearsal for the final presentation

Every number below comes from `docs/report/number_audit.txt` (regenerate with `python scripts/verify_report_numbers.py`). Answers are written to be said aloud in about 20 to 30 seconds. Where the honest answer is "we did not test that", say so.

**1. What is your research question?**
When and why does a neural option pricer that is accurate on average still break the no-arbitrage rules? (Say it once, in this wording.)

**2. Why not just report RMSE?**
Because it hides shape. Among 23 settings with almost the same RMSE (1.5e-3 to 2.2e-3), the share of surfaces that break a rule runs from 0.2 to 9.4 percent. Average error does not say whether the pricer keeps the rules.

**3. Why does the price-output network fail so badly?**
Squared error on prices scores levels, and the rules are about derivatives. At 10,000 surfaces the price-output networks have a price RMSE of only 0.3e-3 to 1.3e-3, yet 92 to 99 percent of their surfaces violate the rules. The vol-output networks with the same inputs violate on 0.04 to 0.13 percent. A tiny level error can still bend a curve the wrong way.

**4. Is the failure just extrapolation?**
Mostly no, but it depends. For the base network with clean labels there is no violating surface inside the training range in any run. Inside-range violations appear with noisy labels and little data: 0.91 percent of surfaces at 2,000 surfaces and 2 percent noise, none at 50,000 or 250,000. So H2 holds for the base network only in that corner. Ridge, boosting and the Gaussian process violate inside the range at every setting, which points to bias, not variance.

**5. Does more data fix it?**
For the base network yes: with 2 percent label noise, violating surfaces fall from 4.6 percent (2k) to 1.4 (10k), 0.24 (50k) and 0.14 (250k). For ridge they do not: about 1.9 percent remain at 250k, and the remaining squared bias dwarfs the variance.

**6. Your repair hypothesis (H3) failed. Is that a bug?**
It is a negative result in the set-up we tested, not a claimed refutation. No derivative-loss weight reached under 1 percent violating cells (about 6 percent against 9 for the control, 5,000 surfaces, 3 seeds) although the density error fell from 0.30 to 0.07. The arbitrage penalty did: 0.58 percent at weight 10 with clean labels, with a lower implied-vol RMSE than the control (3.36e-3 against 5.27e-3) and a slightly higher price RMSE (2.62e-3 against 2.27e-3). Caveat: the penalty uses random points and the derivative loss only the grid points, so the comparison is not perfectly like for like. We did not run the derivative loss with labels at random points.

**7. Why would derivative supervision fail to remove violations when it improves the density?**
Our reading, not something we proved: it lowers the average density error but supervision at 88 grid points does not constrain the curve between them, while the penalty is enforced at random points everywhere. A follow-up test is stated in the report.

**8. How do you know the detector is not producing false alarms?**
It was calibrated on exact Heston surfaces first: tolerance 1e-12, largest exact margin 2.3e-14, zero false positives in 31.7 million checks. Sensitivity depends on the grid, so we compare models on the same fixed grid and report base and dense grids separately.

**9. Did you reproduce the paper?**
Yes in a PyTorch port, as the original notebook is written for 2019-era Keras and a Windows path. Mean relative error 0.18 percent, worst case 18 percent. Our final validation RMSE (0.0279) is consistent with the authors' log (0.0298), one seed, with slightly different definitions. We have not compared with the paper's own reported Heston errors because we could not reach arXiv from our environment.

**10. How many seeds, and are the intervals trustworthy?**
10 seeds for 2k to 50k, 5 for 250k, 3 for the Gaussian process and for the repairs. Intervals are 95 percent bootstrap intervals over seeds. Nothing is corrected for multiple comparisons, and we say so. With 3 seeds the repair intervals are wide.

**11. H1: curvature error predicts violations better than pointwise error. Is that surprising?**
Not with clean labels: it is true almost by construction, because a violation is a curvature event (AUC about 0.997 for both). It becomes informative with 2 percent noise, where pointwise error drops to AUC 0.70 to 0.92 and curvature stays at 0.997 or above.

**12. Does it matter in practice?**
Negative density means a model can imply negative probability, which breaks hedging and risk reports built on the derivatives. We did not test trading or hedging losses, so we do not claim a monetary effect.

**13. Is the exact pricer trustworthy?**
It matches a 30-digit reference to about 3e-13 and the shipped data to about 1e-12 at four maturities. At maturities 0.1, 0.3, 0.9 and 1.5 the shipped vols are slightly lower than exact (cause unknown); we say so. Our scalar reference pricer disagrees with it away from the money at long maturities; the vectorised one is the one that matches the data.

**14. How did you use AI?**
Claude Code was used for coding help, running and organising experiments, checking numbers against the saved results, and drafting and proofreading text. The research design, the choice of questions and the interpretation were ours, and every number in the report is traceable to a results file. (Confirm this wording with the team before Thursday.)

**15. What would you do next?**
Derivative loss with labels at random points; more seeds and sizes for the repairs; the full factor grid; real market data (everything here is synthetic Heston).

## Things not to claim
- That the authors' notebook "does not work" (we ported it; say it was written for older Keras).
- That the penalty is "the" fix in general (one set-up, three seeds).
- Any monetary or hedging effect.
- That nothing similar exists in the literature (we only checked the papers we found).
