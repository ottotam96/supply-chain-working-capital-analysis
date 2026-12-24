# 01. Statistical Diagnostics, Lead-Time Bottlenecks & Econometric Models

> **Simulation Disclosure:** All figures in this report are computed directly from the stylized synthetic automotive supply-chain dataset (`N = 120,000` vehicle records, seed `42`, neutral calendar epoch `Year 1 - Year 6`).

## 1. ETL Forensics & Data Hygiene Audit

Before econometric modeling, the shared preparation pipeline (`src/analytics/prep.py`) isolates and corrects stylized ERP data-quality anomalies:

- **Total Vehicle Tracking Records:** `120,000` (`119,403` unique vehicles; `597` exact duplicate rows detected)
- **Sentinel Date Masking (`1900-01-01`):** `33,676` records flagged and excluded from delivery duration calculations
- **Mid-Year Bulk Backfill Masking (`2006-06-15`):** `6,049` batch-closed delivery records masked to prevent artificial lead-time inflation
- **Sales Order Deduplication:** `301,094` raw lines deduplicated to `207,651` unique orders (`93,443` multi-line entries collapsed)

## 2. Supply Chain Cycle Decomposition

| Operational Stage | Clean N | Mean (Days) | Median (Days) | P90 (Days) | Skewness |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Ocean Transit (ATD -> ATA) | 116,405 | 35.54 | 36.0 | 49.0 | -0.20 |
| Port Handover (ATA -> Gate-In) | 113,360 | 3.37 | 3.0 | 7.0 | 1.23 |
| Customs Clearance (Calendar Days) | 113,360 | 1.08 | 0.0 | 4.0 | 3.92 |
| Compound Dwell (Gate-In -> Gate-Out) | 105,552 | 38.89 | 14.0 | 114.0 | 2.96 |
| Last-Mile Haulage (Gate-Out -> Delivery) | 80,249 | 5.07 | 3.0 | 13.0 | 1.80 |
| Billing Lag (Gate-Out -> Sales Invoice) | 105,550 | 4.12 | 3.0 | 9.0 | 3.74 |

![Lead Time Decomposition and Cadence](charts/fig01_leadtime_and_cadence.png)

## 3. Structural Bottlenecks & Controlled HC3 Econometric Results

- **Weekly Batching Waves:** Chi-square goodness-of-fit confirms extreme non-uniformity across weekdays for Gate-In (`chi2 = 35,415.7`, peak `Monday`) and Gate-Out (`chi2 = 39,478.9`, peak `Friday`).
- **Hub Transshipment Penalty:** Controlling for hub, powertrain, region, vessel delay, batch size, price, and arrival period in HC3-robust OLS (`N = 105,552`, `R2 = 0.0693`), inter-hub transshipment adds **`+11.47` days** (`t = 23.0`, `p < 0.001`) to compound dwell and elevates >90-day aging odds (`OR = 1.21`).
- **Multi-Year Maritime Corridor Disruption (Years 2-6):**

| Arrival Year | Units | Mean Ocean Transit | Mean Compound Dwell | Median Last-Mile | Transshipment Rate | Mean Gross Margin |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Year 2 | 11,624 | 27.4 d | 29.6 d | 3.0 d | 15.1% | 22.6% |
| Year 3 | 20,527 | 27.5 d | 37.5 d | 3.0 d | 14.7% | 24.7% |
| Year 4 | 27,164 | 39.0 d | 48.2 d | 3.0 d | 19.5% | 26.7% |
| Year 5 | 25,968 | 41.0 d | 40.2 d | 3.0 d | 15.0% | 28.5% |
| Year 6 | 28,854 | 37.1 d | 31.7 d | 3.0 d | 15.2% | 30.2% |

![Hub Bottlenecks and Controlled OLS Drivers](charts/fig02_bottlenecks_and_ols.png)
