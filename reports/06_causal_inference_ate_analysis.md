# 06. Formal Causal Inference: Backdoor DAG, Cross-Fitted AIPW / DoubleML ATE & Refutations

> **Simulation Disclosure:** All causal estimates, propensity diagnostics, and refutation tests are computed directly from the stylized synthetic supply-chain dataset via [`src/analytics/causal_ate_estimation.py`](../src/analytics/causal_ate_estimation.py) using 5-fold cross-fitted XGBoost nuisance models (`e(X) = P(T=1|X)` and `mu_t(X) = E[Y|T=t, X]`).

## 1. Identification Strategy (Backdoor Criterion & Positivity)

To separate operational causation from selection confounding (for example, transshipped vehicles disproportionately originating at congested secondary hubs or specific model/year cohorts, and Push vehicles skewing toward higher-price cohorts), we specify an explicit backdoor adjustment set `X` blocking all open confounding paths `X -> T` and `X -> Y`:

- **Observed Confounders (`X`):** Actual hub fixed effects (`Hub_01..Hub_10`), powertrain (`ICE/HEV/PHEV/BEV`), market region (`Region_A..D`), arrival year and quarter, wholesale COGS (`po_price`), vessel ETA delay, ocean transit duration, and dealer volume tier.
- **Estimators Compared:** Unadjusted Naive difference vs. parametric HC3 OLS vs. 5-fold cross-fitted Hajek IPW vs. **Doubly Robust AIPW** (consistent if either propensity `e(X)` or outcome `mu_t(X)` is well-specified) vs. **DoubleML Robinson Partialling-Out** (Neyman-orthogonal score `E[(Y - m(X)) - theta * (T - e(X)) | T - e(X)] = 0`).
- **Common Support (Positivity):** `100.0%` of transshipment records (`N = 103,284`) and `99.8%` of matched Push/Pull records (`N = 83,397`) satisfy strict propensity overlap `e(X) in [0.02, 0.98]`.

## 2. Treatment 1: Inter-Hub Transshipment -> Compound Dwell (Structural Recovery Test)

The synthetic data-generating process embeds a known structural transshipment penalty of **`+12.0` days**, confounded by hub congestion, powertrain, and year-level selection.

| Estimator | Estimated ATE (Days) | Std. Error | 95% Confidence Interval | z-Statistic |
| :--- | ---: | ---: | :---: | ---: |
| Naive Unadjusted Difference (Confounded) | +15.80 d | 0.52 d | [+14.79, +16.81] | +30.7 |
| OLS Backdoor Adjustment (HC3) | +11.54 d | 0.51 d | [+10.55, +12.53] | +22.8 |
| 5-Fold Cross-Fitted IPW (Hajek Trimmed) | +12.24 d | 0.50 d | [+11.26, +13.22] | +24.5 |
| **5-Fold Cross-Fitted AIPW (Doubly Robust)** | +11.92 d | 0.48 d | [+10.98, +12.86] | +24.9 |
| **5-Fold Cross-Fitted DoubleML (Robinson)** | +11.59 d | 0.51 d | [+10.60, +12.58] | +22.9 |

- **Confounding Bias Removed:** Naive comparison overstates the transshipment penalty by **`+3.88` days** (`+15.80 d` naive vs. `+11.92 d` AIPW). Both cross-fitted AIPW (`+11.92 d`, `SE = 0.48 d`) and DoubleML (`+11.59 d`, `SE = 0.51 d`) recover the true `+12.0 d` structural mechanism within their 95% confidence intervals.
- **Covariate Balance (Love Plot):** Cross-fitted IPW reduces worst-case confounder imbalance `max |SMD|` from **`0.1783`** to **`0.0238`** (well below the `0.10` balance threshold; mean `|SMD|` drops `0.0712 -> 0.0101`).

## 3. Treatment 2: Push vs. Pull Fulfillment -> Compound Dwell & Net Economic Margin

| Estimator | Push -> Dwell ATE | Dwell SE | Push -> Net Margin ATE (18% Carry) | Margin SE | Net Margin 95% CI |
| :--- | ---: | ---: | ---: | ---: | :---: |
| Naive Unadjusted Difference (Confounded) | +60.15 d | 0.37 d | EUR -54.70 | EUR 16.52 | [EUR -87.07, EUR -22.32] |
| OLS Backdoor Adjustment (HC3) | +58.28 d | 0.37 d | EUR -392.72 | EUR 7.24 | [EUR -406.91, EUR -378.54] |
| 5-Fold Cross-Fitted IPW (Hajek Trimmed) | +58.37 d | 0.39 d | EUR -361.94 | EUR 17.44 | [EUR -396.12, EUR -327.76] |
| **5-Fold Cross-Fitted AIPW (Doubly Robust)** | +58.05 d | 0.37 d | EUR -390.46 | EUR 7.10 | [EUR -404.37, EUR -376.55] |
| **5-Fold Cross-Fitted DoubleML (Robinson)** | +58.27 d | 0.38 d | EUR -386.82 | EUR 7.23 | [EUR -400.98, EUR -372.66] |

- **Simpson-Style Mix Confounding Unmasked:** Because Push inventory skews toward higher-value cohorts with larger baseline wholesale margins, an unadjusted naive comparison shows only `EUR -54.70 / unit` of net margin erosion. Once backdoor confounders are controlled, cross-fitted AIPW reveals the true causal erosion is **`EUR -390.46 / unit`** (`SE = EUR 7.10`; DoubleML `EUR -386.82 / unit`) — removing **`EUR 335.76 / unit`** of selection bias (a >7x understatement by the naive metric).
- **Covariate Balance:** Cross-fitted IPW reduces `max |SMD|` across Push/Pull confounders from **`0.4002`** to **`0.0638`** (mean `|SMD|` `0.0853 -> 0.0123`).

## 4. Heterogeneous Treatment Effects (CATE) by Powertrain

Using AIPW Doubly Robust pseudo-outcomes, causal impacts vary sharply across powertrain tiers because BEV units carry higher wholesale COGS and exhibit stronger Push-induced dwell sensitivity:

| Powertrain | Matched N | Transshipment -> Dwell CATE | Push -> Dwell CATE | Push -> Net Margin CATE | Net Margin 95% CI |
| :--- | ---: | ---: | ---: | ---: | :---: |
| **ICE** | 34,570 | +12.96 d (+/- 1.53) | +60.38 d (+/- 1.22) | EUR -352.07 | [EUR -368.90, EUR -335.25] |
| **HEV** | 13,977 | +10.74 d (+/- 2.04) | +53.40 d (+/- 1.45) | EUR -340.90 | [EUR -371.57, EUR -310.23] |
| **PHEV** | 22,189 | +9.96 d (+/- 1.37) | +51.45 d (+/- 1.33) | EUR -363.75 | [EUR -394.62, EUR -332.87] |
| **BEV** | 12,497 | +14.31 d (+/- 3.25) | +68.50 d (+/- 1.90) | EUR -599.50 | [EUR -646.63, EUR -552.36] |

## 5. Formal Refutation & Unobserved-Confounding Sensitivity Checks

| Validation / Refutation Test | Result | Pass Criterion | Status |
| :--- | :--- | :--- | :---: |
| **Placebo Treatment (50 Permutations, Transshipment)** | Mean `+0.0504 d` (SD `0.4124 d`, `p = 0.0000`) | Mean near `0.0 d` (`|mean| < 0.25 d`) | PASS |
| **Random Common Cause Augmentation (`U ~ N(0,1)`)** | Original `+11.591 d` -> Augmented `+11.683 d` (shift `0.092 d`) | Shift `< 0.50 d` | PASS |
| **80% Subsample Stability (5 Random Draws)** | Mean `+11.672 d`, SD `0.309 d` (range `[+11.17, +11.89]`) | SD `< 0.50 d` | PASS |
| **Cinelli-Hazlett Robustness Value (`RV_q=1`, Transshipment -> Dwell)** | **`6.85%`** (`partial R2 = 0.00501`) | Unobserved confounder must explain >=6.85% of both residual T & Y to nullify ATE | ROBUST |
| **Cinelli-Hazlett Robustness Value (`RV_q=1`, Push -> Net Margin)** | **`17.11%`** (`partial R2 = 0.03411`) | Unobserved confounder must explain >=17.11% of both residual T & Y to nullify ATE | ROBUST |
| **Cinelli-Hazlett Robustness Value (`RV_q=1`, Push -> Dwell)** | **`41.71%`** (`partial R2 = 0.22981`) | Unobserved confounder must explain >=41.71% of both residual T & Y to nullify ATE | ROBUST |

![Causal Inference Diagnostics](charts/fig10_causal_ate_and_diagnostics.png)
