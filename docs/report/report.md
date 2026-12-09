---
title: "Accurate but Inconsistent: When Neural Option Pricers Break No-Arbitrage Rules"
author: "Pratik Mane, Roshan Naidu, Divya Kapoor"
date: "DSCI-515 Statistical Learning, final project report, December 2026"
---

## Abstract

Neural networks can price options far faster than the numerical methods they replace, and they are usually judged by their average error. A valid option price surface must also obey static no-arbitrage rules: the call price must fall with the strike, be convex in the strike (the second derivative is a probability density) and rise with maturity. We ask: **when and why does a neural option pricer that is accurate on average violate static no-arbitrage conditions?** Exact Heston surfaces give us ground truth, and a detector calibrated on exact surfaces (zero false alarms in 31.7 million checks) flags the violations. Across 482 controlled runs that vary model family, training size, label noise, capacity and output representation, we find that (1) at almost the same average error, the share of violating surfaces ranges from 0.2% to 9.4%; (2) networks that output the raw call price violate on 92% to 99% of surfaces despite tiny price errors, while implied-volatility outputs violate on at most 0.13%; (3) label noise raises the base network's violating share from 0.3% to 4.6% with 2,000 training surfaces, and the effect disappears with 250,000; (4) wider networks trained on noisy labels violate more. In 48 repair runs, a direct arbitrage penalty brings violations under 1% of cells, while training on exact strike derivatives at the grid points does not, so our third hypothesis is not supported. The results hold for synthetic Heston data, specific training budgets and, in places, only three to five seeds.

**Keywords:** Heston model; neural option pricing; static arbitrage; implied volatility; shape constraints; derivative learning; Lipschitz continuity

## 1. Introduction

A call option gives the right to buy an asset at a fixed strike price on a later date. Banks reprice options thousands of times a day when they fit models to the market, run risk checks and quote prices. The accurate pricing models are slow, so neural networks that copy them (Horvath, Muguruza and Tomas, 2021) are attractive: a forward pass takes milliseconds. These networks are normally judged by their average error.

Average error does not say whether the predicted prices make sense. A valid price surface cannot offer a riskless profit (static arbitrage), and a surrogate that does is unsafe to use for calibration or risk. Small price errors can bend a curve the wrong way, because the rules concern slopes and curvature, and a second derivative amplifies small errors.

**Research question.** *When and why does a neural option pricer that is accurate on average violate static no-arbitrage conditions?*

We use the exact Heston (1993) model as ground truth, so every violation can be measured without human labels. We reproduce the network of Horvath et al. and then change one factor at a time (training size, label noise, architecture, output representation, loss). We state three hypotheses: H1, accuracy hides shape; H2, violations come from variance and not only from extrapolation; H3, the loss decides, so training on derivatives restores consistency at a smaller accuracy cost than a direct arbitrage penalty. The study is explanatory: we are after when and why models fail, not the lowest error.

**Contributions.** (i) A violation detector calibrated on exact surfaces; (ii) a multi-seed study of accuracy against consistency across size, noise, capacity and representation; (iii) a local-error analysis of the role of curvature; (iv) a comparison of derivative supervision with an arbitrage penalty, motivated by a strike Lipschitz bound; (v) an interactive demonstration. Claims are qualified where they rest on few seeds, unequal training budgets or grid-specific detection.

## 2. Related work

Heston (1993) introduced a stochastic-volatility model with a characteristic-function pricing formula. Horvath, Muguruza and Tomas (2021) approximate such models with deep networks; we reproduce their Heston network and use their released data as a starting point. Carr and Madan (2005) give the static no-arbitrage conditions on call surfaces that we test. Ackerer, Tagasovska and Vatter (2020) study neural implied-volatility surfaces that respect no-arbitrage structure; Huge and Savine (2020) propose training on derivatives (differential machine learning); Itkin (2019) discusses pitfalls of neural calibration; Ruf and Wang (2020) review neural methods for pricing and hedging. These motivate our comparison of price-level losses, derivative information and direct financial constraints. We have verified the existence, authors and venue of these papers but have not studied every full text in detail, and our claim that no controlled study of this exact question exists rests only on the papers we found.

## 3. Hypotheses

* **H1 (accuracy hides shape).** Local strike-curvature error ranks violating convexity stencils better than pointwise implied-volatility error. Supported if the area under the ROC curve (AUC) of the curvature error exceeds that of the pointwise error, with the bootstrap interval of the difference above zero.
* **H2 (variance, not only extrapolation).** Violations occur inside the training parameter range and grow as training size falls or label noise rises. Refuted if violations appear only near the parameter bounds.
* **H3 (the loss decides).** Training on derivatives reaches a target violation rate (under 1% of cells) at a smaller accuracy cost than an arbitrage penalty.

We evaluate each separately. A convexity violation requires a butterfly price error larger than the true butterfly price, so a large curvature error is close to necessary for a violation. H1's curvature result is therefore partly built in, and we treat only the comparison with pointwise error as informative.

## 4. Background

### 4.1 Heston reference prices

The five varied parameters are the initial variance ξ₀, correlation ρ, volatility of variance σ, long-run variance θ and mean-reversion speed κ, within the ranges of the base code (ξ₀ 0.0001 to 0.04, ρ −0.95 to −0.1, σ 0.01 to 1, θ 0.01 to 0.2, κ 1 to 10). The spot is 1 and interest and dividend rates are zero. Prices come from the Lewis/Gatheral Fourier integral with a numerically stable characteristic function, adaptive integration ranges and implied-volatility inversion. The base grid has 11 strikes (0.5 to 1.5) and 8 maturities (0.1 to 2.0), 88 cells; a dense grid has 101 strikes and 20 maturities.

Our solver agrees with a 30-digit cross-check to about 3×10⁻¹³ and with the released data to about 10⁻¹² at four maturities. At the other four maturities (0.1, 0.3, 0.9, 1.5) the released implied volatilities are slightly lower than exact ones (root mean square 5.9×10⁻⁴ at maturity 0.1); we did not find the cause, so we generate our own exact labels. A separate scalar implementation in the repository (`src/heston_reference.py`) disagrees with the vectorised solver away from the money at maturities of 0.6 and above; the vectorised one matches the released data and is the pricer of record.

### 4.2 No-arbitrage conditions and the detector

For a call price C(K,T) the conditions are ∂C/∂K ≤ 0, ∂²C/∂K² ≥ 0 and ∂C/∂T ≥ 0. On a grid these become non-negative prices of call spreads, butterflies and calendar spreads. A check is flagged when its violation margin exceeds 10⁻¹² in normalised price units. We set this tolerance on exact surfaces: the largest margin there was 2.3×10⁻¹⁴, and there were no false positives in 31.7 million checks on fresh exact surfaces. Sensitivity depends on the grid (a finer strike step is more sensitive), so base-grid and dense-grid rates are never compared as if they measured the same thing. Cells whose out-of-the-money price is below 10⁻¹¹ (about 1.9% of base-grid cells) have no implied volatility; they are masked, never filled.

### 4.3 A Lipschitz bound in strike

Fix the maturity and the parameters, so C(K,T) = E[(S_T − K)⁺]. For K₁ < K₂ the difference of the two payoffs lies between 0 and K₂ − K₁ in every state, so 0 ≤ C(K₁,T) − C(K₂,T) ≤ K₂ − K₁. The price is 1-Lipschitz in strike, and where differentiable −1 ≤ ∂C/∂K ≤ 0; the slope equals −P(S_T > K) and the curvature is the risk-neutral density. The surface can therefore not change faster than the strike does, and convexity limits how the slope changes. This motivates supervising the network's slope and bend with exact Heston derivatives (Huge and Savine, 2020). It also frames how a small error can break the rules: if the slope of the error has Lipschitz constant at most L, then convexity cannot fail wherever the true density exceeds L, and the density is almost zero at short maturities and far strikes. We use this as an interpretation. We did not measure Lipschitz constants of the trained networks, and neither our detector nor our penalty checks the lower slope bound −1.

## 5. Experimental design

### 5.1 Reproduction and data

We ported the Horvath et al. Heston network (5 inputs, three hidden layers of 30 ELU units, 88 outputs, RMSE loss, Adam, batch 32, 200 epochs) to PyTorch and trained it on the released 12,000-surface set (10,200 train, 1,800 test, split with random state 42). The original notebook targets 2019-era Keras and Windows paths, so we ported it rather than ran it.

The controlled study uses newly generated exact data from scrambled Sobol sequences. Within a seed, training sets are nested; across seeds, both the training set and the initialisation change. The test set has 20,000 fresh exact surfaces. A test surface is *interior* if every parameter lies in the central 80% of its range (6,559 surfaces, about one third) and *boundary* otherwise; boundary is not necessarily extrapolation.

### 5.2 Models and manipulated factors

| Dimension | Values |
|---|---|
| Models | grid network (base paper); pointwise networks (inputs: parameters, strike, maturity; output: call price or implied volatility); polynomial ridge (degree by cross-validation); gradient boosting and Gaussian process on principal components |
| Training size | 2,000; 10,000; 50,000; 250,000 surfaces |
| Label noise | 0, 0.1, 0.5, 2% multiplicative, on training labels only |
| Capacity | grid network depth 2, 4, 6; width 30, 64, 128, 256; activation ELU, softplus, ReLU |
| Seeds | 10 for sizes 2,000 to 50,000; 5 for 250,000, architecture and pointwise; 3 for the Gaussian process |
| Runs | 482 primary runs and 48 repair runs |

Noise is applied to the quantity a model predicts (implied volatility or call price), so the same percentage is not an identical disturbance across representations. The Gaussian process is capped at 3,000 fitting points. Above 10,000 surfaces the grid-network batch size grows so that the number of optimiser steps stays about constant, which confounds size with batch size. Pointwise price and volatility networks use different training budgets chosen on a validation set.

### 5.3 Outcomes and statistics

Accuracy is the implied-volatility RMSE on resolved cells and the price RMSE; the consistency outcomes are the share of surfaces with any violation, per-condition cell rates, violation severity, the share of unusable predictions, and interior and boundary rates. H1 uses the AUC of local error measures for ranking violating convexity stencils. H2 uses paired differences across size and noise and a bias-variance decomposition (corrected for the finite number of training sets). Intervals are 95% percentile bootstrap intervals over seeds (and over test surfaces where applicable). No multiplicity correction was applied, so comparisons are descriptive.

### 5.4 Repairs

Both repairs act on the pointwise price network (softplus, width 64, three layers, 60 epochs, cosine learning-rate decay) trained on 5,000 surfaces, with clean or 2% noisy labels and three seeds. The *derivative loss* adds, to the price RMSE, a weighted term w · s₀ · [RMSE((D_K − g)/s₁) + RMSE((D_KK − h)/s₂(T))], where D_K, D_KK are the network's strike derivatives by automatic differentiation, g, h the exact Heston slope and density at the 88 grid points of each surface (with the same multiplicative noise as the prices), and s₀, s₁, s₂(T) root-mean-square scales. A slope-only variant drops the second term. The *arbitrage penalty* adds a weighted one-sided hinge on a positive strike slope, a negative strike curvature and a negative maturity slope, at random continuous strikes and maturities. Weights were chosen from a validation pilot (derivative loss 0.1 and 1; penalty 1, 10, 100, 1000). The protocol, including the verdict rule, was written before the main runs. The headline measure is the largest of the three per-condition violating-cell rates on the dense grid for 500 test surfaces; the target is below 1%.

## 6. Results

### 6.1 Reproduction

On 1,800 test surfaces the reproduced network reaches an implied-volatility RMSE of 0.00093 (about 0.09 volatility points) and a mean relative error of 0.18%, with a worst cell at 18.1% (maturity 0.1, strike 1.5). Its final validation RMSE in standardised units is 0.0279, against 0.0298 in the authors' training log; with epoch-to-epoch variation of about 0.002 and slightly different definitions, we call this consistent rather than identical. We have not compared our figures with the numbers printed in the paper itself.

### 6.2 Accuracy does not determine consistency

Among 23 non-pointwise settings with an RMSE between 1.5 and 2.2 ×10⁻³, the share of violating surfaces spans 0.2% to 9.4% (Figure 1). Accuracy alone does not say whether a surface is valid.

![Accuracy against consistency, one point per setting (non-pointwise models plus all baselines).](figures/accuracy_vs_violation.png){width=75%}

### 6.3 Output representation

At 10,000 surfaces, pointwise networks that output the call price have a price RMSE of only 0.27 to 1.34 ×10⁻³ yet violate the rules on 92.7% to 99.1% of surfaces, and 6.2% to 12.0% of their cells give prices that cannot be converted to an implied volatility (their implied-volatility RMSE is 22 to 44 ×10⁻³). Networks with an implied-volatility output violate on only 0.04% to 0.13% of base-grid surfaces (0.24% to 0.28% on the dense grid), with volatility RMSE 0.5 to 1.4 ×10⁻³. A likely reason, which we did not test directly, is that the squared price error is dominated by prices near the money and nearly ignores the tiny wing prices, where the shape is decided. The comparison is not capacity-matched (volatility networks are 128 wide and 4 deep, price networks 64 and 3, each with its own budget) and uses five seeds.

### 6.4 Label noise interacts with training size

| Training surfaces | Violating surfaces, 0% noise | Violating surfaces, 2% noise | RMSE at 2% noise (10⁻³) |
|---|---|---|---|
| 2,000 | 0.3% (0.2, 0.4) | 4.6% (2.8, 6.8) | 2.14 (2.09, 2.20) |
| 10,000 | 0.1% (0.1, 0.2) | 1.4% (0.7, 2.3) | 1.52 (1.47, 1.58) |
| 50,000 | 0.1% (0.1, 0.1) | 0.2% (0.2, 0.3) | 1.12 (1.08, 1.18) |
| 250,000 | 0.1% (0.1, 0.1) | 0.1% (0.1, 0.2) | 0.88 (0.83, 0.95) |

*Table 1. Base grid network (5-30-30-30-88 ELU), 10 seeds (5 at 250,000), 95% bootstrap intervals in brackets; a violating surface has at least one base-grid violation.*

At 2,000 surfaces the RMSE rises by 30% (from 1.65 to 2.14 ×10⁻³) with 2% noise, while the violating share rises about 15-fold. At 250,000 surfaces noise changes nothing visible (Figure 2). Ridge regression is affected more (3.0% to 23.2% at 2,000 surfaces) and gradient boosting less (2.1% to 7.3%); the Gaussian process with noisy labels violates on 27.5% of surfaces at 2,000 (3 seeds).

![Base grid network: interior violating share (left) and RMSE (right) against label noise, by training size.](figures/noise_grid_net_elu_w30d3.png){width=95%}

### 6.5 Capacity and baselines

At 10,000 surfaces with 2% noise, wider networks violate more than the base width of 30 (1.4%): 6.1% (2.6, 11.5) at width 128 and 9.4% (3.6, 17.3) at width 256, with five seeds and RMSEs of 1.61 and 1.71 ×10⁻³, no better than the base (1.52). With clean labels every variant stays at or below 0.2%. Depth (2, 4, 6) and activation show no clear effect at five seeds. The classical baselines keep about 1% to 3% violating surfaces at any size with clean labels (ridge 3.0% at 2,000 and 1.9% at 250,000), and for ridge the corrected squared bias at 250,000 (3.8×10⁻⁶) dwarfs the variance across training sets (7.7×10⁻⁹): its remaining violations are bias, not estimation variance. For the grid network, bias and variance are of similar size and both shrink with data.

### 6.6 H2: variance, not only extrapolation

For the base grid network no interior test surface violates in any run with 0 to 0.5% noise, so with clean labels the violations are near the bounds and the "refuted" criterion applies. With 2% noise interior violations appear: 0.91% at 2,000 surfaces and 0.16% at 10,000, and none at 50,000 or 250,000. The paired noise contrast at 2,000 surfaces is +0.93 percentage points (95% interval +0.19, +1.89), and 2,000 against 50,000 surfaces at 2% noise gives +0.92 (+0.19, +1.90). H2 is therefore supported only for noisy, data-limited training. The other model families show interior violations at every setting (ridge 0.7% at 2,000 surfaces with clean labels). The variance term and the interior violation rate move together (Spearman correlation +1.00 for boosting, +0.66 for ridge, +0.58 for the grid network), but both depend on size and noise, so this is weak evidence for a variance mechanism.

### 6.7 H1: curvature error and pointwise error

With noisy labels, the relative curvature error ranks violating stencils better than the pointwise implied-volatility error in every non-pointwise setting (AUC 0.998 against 0.703 for boosting at 2,000 surfaces; 0.999 against 0.843 for the grid network; 0.997 against 0.856 for ridge; 0.997 against 0.809 for the Gaussian process, all with 2% noise; the interval of the difference is above zero in each). With clean labels the pointwise error already ranks almost as well (AUC about 0.996 to 0.998) and the difference is at most 0.003. One configuration goes the other way: for softplus pointwise price networks the difference is −0.007 (−0.010, −0.003). The curvature result is partly built in (Section 3), so H1 is supported where noise matters but is not an independent mechanism.

### 6.8 H3: derivative loss against arbitrage penalty

| Method (weight), noise | Violating cells, dense grid | IV RMSE (vol points) | Price RMSE (10⁻³) |
|---|---|---|---|
| Squared error, 0% | 8.57% (5.74, 11.54) | 5.27 | 2.27 |
| Derivative loss (1), 0% | 6.03% (5.66, 6.64) | 4.23 | 1.54 |
| Slope only (1), 0% | 4.69% (4.38, 5.00) | 4.24 | 1.40 |
| Arbitrage penalty (10), 0% | 0.58% (0.45, 0.67) | 3.36 | 2.62 |
| Arbitrage penalty (1000), 0% | 0.02% (0.02, 0.03) | 4.57 | 4.87 |
| Squared error, 2% | 9.20% (5.46, 11.29) | 5.63 | 2.67 |
| Derivative loss (1), 2% | 6.29% (5.03, 7.31) | 4.61 | 1.81 |
| Arbitrage penalty (10), 2% | 0.36% (0.29, 0.45) | 3.40 | 2.97 |

*Table 2. Selected repair outcomes, three seeds per cell, 95% bootstrap intervals over seeds; all 48 runs are in `docs/repairs_results.md`.*

No derivative-loss weight reaches the 1% target, whereas the penalty does at weight 10 and above, at both noise levels (Figure 3). At zero noise the penalty at weight 10 costs +0.35×10⁻³ (0.06, 0.72) in price RMSE and changes the implied-volatility RMSE by −1.92 (−2.30, −1.16) volatility points, because the price-output network is badly inaccurate in the wings and the penalty helps there. At weight 1000 violations nearly vanish but price RMSE doubles. The derivative loss cuts the scaled density error from about 0.30 to 0.07 and the price RMSE by about a third, yet the violating share only falls from 8.6% to 6.0%: a small average derivative error does not guarantee the right sign everywhere. Where violations remain, they sit mostly at maturity 0.1 and in the wings. **H3 is not supported in this design.** The comparison confounds the loss with where it acts: the derivative labels are used at the 88 grid points of each surface, the penalty at random continuous points.

![Accuracy against violation frontier. Top: implied-volatility RMSE; bottom: price RMSE; columns: 0% and 2% label noise; numbers are loss weights; dotted line: the 1% target.](figures/frontier.png){width=85%}

## 7. Discussion

The central result is that financial validity is a property of the whole predicted surface and not of a single average error. In our experiments three triggers made an accurate pricer break the rules: a training target that hides the wings (raw prices), noisy labels combined with too little data, and capacity beyond what the data support. Larger data removes the noise-induced failures but not the bias of misspecified baselines, and, in our design, the penalty repaired the price network where grid-point derivative matching did not.

In Lipschitz terms, squared error controls how large an error is, not how fast it changes, while the rules depend on the change; the density is almost zero in the wings and at short maturities, so even small fast wiggles there violate convexity. This reading is consistent with every finding but remains an interpretation: we did not measure the Lipschitz constants of the errors.

## 8. Limitations and future work

The data are synthetic Heston surfaces, so microstructure, bid-ask spreads and model misspecification are absent. The released labels differ from exact ones at four maturities for an unknown reason, and a scalar cross-check pricer disagrees with ours away from the money. Violation detection depends on the grid and on floating-point precision, and unusable implied volatilities affect some comparisons. Seed counts are uneven (10, 5 or 3, and three for the repairs), nothing is corrected for multiple comparisons, and training budgets differ across model families. A rate of 92% to 99% violating surfaces does not mean that 92% to 99% of cells violate or that large profits are available. The repair experiment confounds the objective with where it is applied. A decisive follow-up supervises exact derivatives at the same random locations as the penalty, uses more seeds and sizes, adds the lower slope bound −1 to the detector and the penalty, measures Lipschitz constants directly, and tests other volatility models and real quotes.

## 9. Demonstration and reproducibility

A Gradio demonstration compares the exact Heston surface with the base-paper network, ridge, a price network and a price network with the arbitrage penalty; it shows the implied density, maps of violating points, and a search for a setting that breaks a chosen network. It is hosted at https://huggingface.co/spaces/Solar-Prince/Neural-Option-Pricing and may take about a minute to wake up. It uses one trained seed per model and illustrates the findings; it is not a statistical test.

Code, per-run results and generated tables are in https://github.com/pratikkmane/dsci515-neural-option-pricing. Run summaries are in `results/runs/` and `results/repairs/runs/`, tables in `docs/experiments_results.md` and `docs/repairs_results.md`, protocols in `docs/experiments.md` and `docs/repairs.md`, and every number quoted here is recomputed from them by `scripts/verify_report_numbers.py`. Experiments are run with `scripts/run_experiments.py` and analysed with `scripts/analyse_experiments.py` and `scripts/analyse_repairs.py`; fast tests are in `tests/`.

## 10. Conclusion

A low average error is not enough to make a neural option-pricing surface free of static arbitrage. The gap between accuracy and consistency depends on the training target (price or implied volatility), on noise and data size, and on capacity. In a limited three-seed comparison, an arbitrage penalty reaches the target violation rate and matching strike derivatives at grid points does not, contrary to our third hypothesis. We recommend reporting violation rates, with the grid on which they were measured, next to accuracy whenever a surrogate must respect structure.

## AI use disclosure

We used AI tools as follows. **Claude (Anthropic)**, including Claude Code, was used to implement most of the code (pricer, detector, models, experiment runner, analysis scripts and demo), to review our slides and report, and to proofread, working under the team's direction; the team decided the research question, hypotheses and design, and the results reported here are regenerated from committed scripts and run files, with a number-by-number audit (`scripts/verify_report_numbers.py`). **ChatGPT (OpenAI)** produced a first draft of parts of this report, which we revised and checked against the repository. AI tools were also used to brainstorm project ideas, to find and understand the research papers behind the project (we checked their existence and metadata), to simplify the slides for a general audience and to proofread for grammar.

## References

Ackerer, D., Tagasovska, N. and Vatter, T. (2020). Deep smoothing of the implied volatility surface. *Advances in Neural Information Processing Systems* 33. arXiv:1906.05065.

Carr, P. and Madan, D. B. (2005). A note on sufficient conditions for no arbitrage. *Finance Research Letters* 2(3), 125-130.

Heston, S. L. (1993). A closed-form solution for options with stochastic volatility with applications to bond and currency options. *The Review of Financial Studies* 6(2), 327-343.

Horvath, B., Muguruza, A. and Tomas, M. (2021). Deep learning volatility. *Quantitative Finance* 21(1), 11-27. arXiv:1901.09647.

Huge, B. and Savine, A. (2020). Differential machine learning. arXiv:2005.02347 (preprint).

Itkin, A. (2019). Deep learning calibration of option pricing models: some pitfalls and solutions. arXiv:1906.03507 (preprint).

Ruf, J. and Wang, W. (2020). Neural networks for option pricing and hedging: a literature review. *Journal of Computational Finance*. DOI 10.21314/JCF.2020.390.
