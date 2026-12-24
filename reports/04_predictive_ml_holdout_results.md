# 04. Zero-Leakage Temporal ML Pipeline & Blind Year 6 Holdout Evaluation

> **Simulation Disclosure:** All training (`Year 1 - Year 5`, `N = 66,876`) and blind out-of-time validation (`Year 6`, `N = 13,373`) datasets are built exclusively from the stylized synthetic supply-chain dataset using strict ATD/ATA-ordered causal rolling windows.

## 1. Anti-Leakage Engineering Protocol

1. **Strict Causal Rolling Windows:** Every rolling SKU, vessel, and dealer feature uses binary search strictly prior to each vehicle's trigger timestamp (`< ATD` for Models 1 & 3; `< ATA` for Model 2), preventing any future-label bleed.
2. **Expanding Walk-Forward CV (Folds 1-3):** Hyperparameters and probability thresholds are tuned exclusively on chronological folds (`Fold 1 = Year 3`, `Fold 2 = Year 4`, `Fold 3 = Year 5`), with `Year 4` regime-shift rows downweighted to `0.4`.
3. **One-Shot Blind Year 6 Evaluation:** `val_y6.parquet` target columns are never loaded during training or threshold tuning and are inspected exactly once inside `evaluate_holdout.py`.

## 2. Year 6 Blind Holdout Scorecard

| Model & Decision Point | Primary Metric | Linear / Ridge Baseline | Tuned XGBoost | Secondary Metrics (XGBoost) |
| :--- | :--- | ---: | ---: | :--- |
| **Model 1: Pull Demand Classifier (at ATD)** | ROC-AUC | 0.7793 | **0.7809** | PR-AUC `0.8580`, Acc `0.729`, Prec `0.724`, Rec `0.939` (@ CV thr `0.28`) |
| **Model 2: Pull Customer Wait Regressor (at ATA)** | Days MAE (All Matched Pull) | 6.05 d | **6.20 d** | MedAE `4.63 d`, Within +/-14d `96.1%`, M1-TP MAE `6.27 d` |
| **Model 3: Compound Dwell Regressor (at ATD)** | Log-RMSE (`log1p` days) | 0.9431 | **0.9239** | Days MAE `23.50 d`, MedAE `7.86 d` |
| **Model 3: >90-Day Aging SLA Breach (Platt Prob)** | Breach ROC-AUC | 0.7673 | **0.7613** | Breach PR-AUC `0.3042`, Brier `0.0883` |

![Model 1 Pull Demand Validation](charts/fig07_ml_pull_validation.png)

![Models 2 and 3 Holdout Validation](charts/fig08_ml_wait_dwell_validation.png)

![SHAP Global and Local Interpretability](charts/fig09_ml_shap_insights.png)
