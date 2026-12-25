# Automotive Supply Chain Analytics, Working Capital (CCC) & Causal ML Portfolio

> **Synthetic Data & Methodology Notice:** All datasets, entity identifiers (`Hub_01..Hub_10`, `Region_A..Region_D`, `Dealer_001..Dealer_080`, `Vessel_001..Vessel_120`, `Model_01..Model_20`), parameters, and financial baselines in this repository are **100% synthetic**, generated programmatically by [`synthetic_generator/generate_synthetic_data.py`](synthetic_generator/generate_synthetic_data.py) on a neutral six-year relative epoch (`Year 1 - Year 6`). While every record and baseline is synthetic—with no proprietary company data, internal ERP schemas, or confidential operational metrics used or derivable—the generator is structurally modeled on real-world automotive import and dealer distribution dynamics (including maritime rerouting shocks, Push-vs-Pull regime shifts, weekday yard batching, inter-hub transshipment penalties, SKU safety-stock imbalances, and realistic ERP data-hygiene quirks).

## Executive Summary

This end-to-end data science and operations-finance portfolio models a six-year, multi-hub automotive import and dealer distribution network (`N = 120,000` vehicle tracking records linked to `207,651` unique sales orders), using a synthetic data-generating process closely modeled after real-world operational patterns and failure modes. Every chart, Markdown report, Excel financial model, interactive HTML simulator, and ML holdout metric is generated programmatically from a single unified command (`python run_pipeline.py`) with zero manual copy-paste and automated zero-drift verification.

### Headline Simulated Findings (Auto-Synced to [`reports/metrics_master.json`](reports/metrics_master.json))

| Analytical Pillar | Key Metric (Stylized Synthetic Run, Seed `42`) | Deliverable |
| :--- | :--- | :--- |
| **Cycle Bottlenecks & Econometrics** | Mean Ocean Transit `35.5 d`, Compound Dwell `38.9 d`, Billing Lag `4.12 d`; HC3 OLS transshipment penalty `+11.47 d` (`R2 = 0.069`) | [`01_statistical_and_bottleneck_analysis.md`](reports/01_statistical_and_bottleneck_analysis.md) |
| **Push vs. Pull & Working Capital** | Pull dwell `12.1 d` vs. Push `72.3 d`; controlled Push aging risk `OR = 36.60`; Base CCC `+13.00 d`; 18% carry cost `EUR 36.04M` (`5.12%` of GM) | [`02_push_pull_and_working_capital_analysis.md`](reports/02_push_pull_and_working_capital_analysis.md) |
| **Formal Causal Inference (AIPW / DoubleML)** | Backdoor-adjusted Transshipment ATE **`+11.92 d`** (DoubleML `+11.59 d`, recovering `+12.0 d` DGP truth vs. `+15.80 d` naive); Push -> Net Margin AIPW ATE **`EUR -390.46/u`** (BEV CATE `EUR -599.50/u`, vs. `EUR -54.70/u` naive); Placebo `+0.050 d`, Cinelli-Hazlett `RV = 6.85%` | [`06_causal_inference_ate_analysis.md`](reports/06_causal_inference_ate_analysis.md) |
| **SKU Safety Stock & Risk Pooling** | `5,367` Open SOH units vs. `974` ABC-XYZ policy SS; `4,389` excess units (`EUR 79.99M`) coexisting with `246` deficit units; color postponement saves `26.2%` (`-243` u) | [`03_sku_safety_stock_and_inventory_audit.md`](reports/03_sku_safety_stock_and_inventory_audit.md) |
| **Zero-Leakage Temporal ML (Year 6 Holdout)** | Model 1 Pull ROC-AUC **`0.7809`** (vs. Logistic `0.7793`); Model 2 Wait MAE **`6.20 d`**; Model 3 Dwell log-RMSE **`0.9239`** (vs. Ridge `0.9431`), >90d Breach ROC-AUC **`0.7613`** | [`04_predictive_ml_holdout_results.md`](reports/04_predictive_ml_holdout_results.md) |
| **Transformation ROI & Simulators** | Base Case CCC `+13.0 d -> -21.6 d`, Flow WC freed **`EUR 48.17M`**, Recurring P&L savings **`EUR 6.07M/yr`**, 3-Yr NPV **`EUR 10.33M`** (`9.9` mo payback) | [`05_executive_roadmap_and_roi.md`](reports/05_executive_roadmap_and_roi.md), [`Excel Model`](reports/Working_Capital_CCC_Holding_Cost_Model.xlsx), [`HTML Simulator`](reports/Supply_Chain_Financial_Simulator.html) |

## Visual Highlights

| Logistics Cycle & Weekly Cadence | Push vs. Pull Frontier & Regime Shift |
| :---: | :---: |
| ![Lead Time and Cadence](reports/charts/fig01_leadtime_and_cadence.png) | ![Push vs Pull Frontier](reports/charts/fig03_push_pull_frontier.png) |

| Working Capital & Carrying Cost | Blind Year 6 Holdout ML Validation |
| :---: | :---: |
| ![Working Capital CCC](reports/charts/fig04_working_capital_ccc.png) | ![Models 2 and 3 Validation](reports/charts/fig08_ml_wait_dwell_validation.png) |

| Causal Inference (AIPW / DoubleML & Balance) | Transformation Roadmap & NPV Sensitivity |
| :---: | :---: |
| ![Causal Inference Diagnostics](reports/charts/fig10_causal_ate_and_diagnostics.png) | ![Executive Roadmap](reports/charts/fig06_executive_roadmap.png) |

## Repository Architecture

```text
supply-chain-working-capital-ml/
├── run_pipeline.py                          # Unified end-to-end orchestrator (data -> analytics -> ML -> deliverables)
├── synthetic_generator/
│   ├── config_default.json                  # Stylized synthetic simulation parameters
│   └── generate_synthetic_data.py           # Vectorized relational CSV generator with allowlist compliance guard
├── src/
│   ├── analytics/
│   │   ├── prep.py                          # Shared ETL cleaner (mixed dates, sentinel/backfill masking, bounded KPIs)
│   │   ├── lead_time_bottlenecks.py         # Distributions, Gini, Chi-Square, ANOVA/KW, HC3 OLS & Logit models
│   │   ├── push_pull_analysis.py            # Binary & 4-Tier CODP economics + controlled HC3 causal regressions
│   │   ├── safety_stock_analysis.py         # ABC-XYZ policy, 1,500-draw empirical bootstrap & color risk-pooling
│   │   ├── working_capital_ccc.py           # Pipeline WC snapshot, DIO/DSO/DPO CCC matrix & net margin attribution
│   │   ├── causal_ate_estimation.py         # Backdoor DAG, 5-fold cross-fitted AIPW / DoubleML ATE, CATE & refutations
│   │   └── executive_impact_model.py        # Deterministic scenario NPV/Payback/ROI & field pilot power sizing
│   ├── ml_pipeline/
│   │   ├── data_prep.py                     # Strict ATD/ATA-ordered O(log N) causal rolling feature engineering
│   │   ├── train_model1_pull.py             # Model 1: Pull demand classifier at ATD (Logistic + Tuned XGBoost + SHAP)
│   │   ├── train_model2_wait.py             # Model 2: Customer wait regressor at ATA (Ridge + Tuned XGBoost + SHAP)
│   │   ├── train_model3_dwell.py            # Model 3: Compound dwell + Platt-calibrated >90d breach risk + SHAP
│   │   └── evaluate_holdout.py              # One-shot blind Year 6 holdout scorecard & diagnostic visuals
│   └── deliverables/
│       ├── build_wc_excel_model.py          # Dynamic 5-sheet Excel financial workbook with live formulas & 9 charts
│       ├── generate_charts.py               # 6 multi-panel publication-grade analytics & roadmap figures
│       └── generate_reports_and_dashboard.py# Zero-drift generator for Markdown reports, HTML simulator & README
├── reports/
│   ├── metrics_master.json                  # Single canonical source of truth for all reported numbers
│   ├── Working_Capital_CCC_Holding_Cost_Model.xlsx
│   ├── Supply_Chain_Financial_Simulator.html
│   ├── 01_statistical_and_bottleneck_analysis.md ... 06_causal_inference_ate_analysis.md
│   ├── data/sku_safety_stock_table.csv
│   └── charts/                              # 10 code-generated PNG figures (fig01..fig10)
├── tests/
│   └── test_nda_and_repro.py                # Automated NDA allowlist, zero-drift parity & smoke-pipeline pytest suite
└── .github/workflows/ci.yml                 # Continuous integration compliance & regression workflow
```

## Quickstart & Full Reproduction

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# 1. Reproduce the entire 120k synthetic dataset, analytics, 3-model ML pipeline, Excel, HTML & reports:
python run_pipeline.py

# 2. Run automated NDA compliance, zero-drift parity & pipeline regression tests:
pytest -v
```

## License

MIT License — see [`LICENSE`](LICENSE).
