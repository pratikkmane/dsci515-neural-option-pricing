# Interview prep: Accurate but Inconsistent (one page)

How to present this project in a quant interview. Every number below is from `docs/report/report.md`; quote nothing else.

**30-second pitch.** Neural networks price options in milliseconds and are judged by average error. We asked whether low error means a *valid* surface: call prices falling and convex in strike, rising in maturity. With exact Heston prices as ground truth and a detector with zero false alarms in 31.7 million checks, we ran 482 controlled runs. Price-output networks with a price RMSE of only 0.27 to 1.34 ×10⁻³ violated the rules on 92.7% to 99.1% of surfaces; implied-volatility outputs violated on at most 0.13%. Squared error controls how big an error is, not how fast it changes, and the rules depend on the change. A direct arbitrage penalty brought violations under 1% of cells; training on exact derivatives did not. Live demo: https://huggingface.co/spaces/Solar-Prince/Neural-Option-Pricing

**Key results to remember**
- Same average error, very different validity: violating surfaces range from 0.2% to 9.4%.
- Label noise (2%, 2,000 surfaces) raised the base network's violating share from 0.3% to 4.6%; the effect disappears at 250,000 surfaces.
- Wider networks on noisy labels violate more: width 30 gives 1.4%, width 128 gives 6.1%, width 256 gives 9.4% (five seeds).
- Repairs: the penalty reaches the 1% target from weight 10; at weight 1000 violations nearly vanish but price RMSE doubles. The derivative loss only moved the violating share from 8.6% to 6.0%, so **H3 was not supported**.

**Concepts you must be able to derive at a whiteboard**
| Topic | Be ready to |
|---|---|
| Breeden-Litzenberger | Show ∂²C/∂K² is the risk-neutral density (here S₀ = 1, r = 0, no dividends) |
| Static no-arbitrage (Carr and Madan, 2005) | Build the trade for each break: call spread (monotone), butterfly (convex), calendar spread (maturity) |
| Lipschitz bound | 0 ≤ C(K₁) − C(K₂) ≤ K₂ − K₁, so −1 ≤ ∂C/∂K ≤ 0; slope = −P(S_T > K) |
| Heston (1993) | The two SDEs, each parameter, the Feller condition, pricing by characteristic function |
| Why the wings and short maturities | True density is near zero there, so tiny curvature errors flip its sign |
| Why implied vol is a better target | Squared price error is dominated by near-the-money prices and ignores tiny wing prices (our likely reason, not tested directly) |
| Deep calibration (Horvath, Muguruza and Tomas, 2021) | What the base-paper grid network does and why it is fast |

**Likely questions, short answers**
- *How would you guarantee no arbitrage?* Shape-constrained architectures (convex and monotone by construction), an arbitrage-free parametrisation such as SSVI, or learning a positive density directly. We only tested a penalty.
- *Why did derivative training fail?* A small *average* derivative error does not guarantee the right sign everywhere, and the labels sat at 88 grid points while the penalty acted at random points, so the comparison is confounded.
- *Does it hold on real data?* Untested: synthetic Heston only, no bid-ask spreads or misspecification.
- *What does a violation cost?* Unsafe calibration and risk; local volatility (Dupire) divides by the density. A 92% violating share does not mean 92% of cells violate or that large profits are available.
- *How sure are you?* 10, 5 or 3 seeds depending on the experiment, bootstrap intervals, no multiplicity correction, so comparisons are descriptive.

**Be honest about**
- **Your role.** State what you personally did (for example design, reproduction, deployment). The report's AI disclosure says Claude implemented most of the code under the team's direction: never claim you hand-wrote it, but know every key line.
- **The demo.** It shows single-seed networks; it illustrates the findings, the evidence is the 482 runs.

**Strongest next steps to mention**
1. A shape-constrained network compared with the penalty.
2. The decisive H3 rerun: exact derivatives at the same random points as the penalty, more seeds.
3. Real index option quotes, and adding the lower slope bound −1 to the detector.
