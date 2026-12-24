"""Phase 4: One-Shot Blind Year 6 Holdout Evaluation & Diagnostic Visuals.

Evaluates Models 1, 2, and 3 ONCE against `val_y6.parquet` and produces:
- `work/ml_pipeline/artifacts/holdout_y6_scorecard.json`
- `reports/charts/fig07_ml_pull_validation.png`
- `reports/charts/fig08_ml_wait_dwell_validation.png`
- `reports/charts/fig09_ml_shap_insights.png`
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    median_absolute_error,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
    root_mean_squared_error,
)

try:
    from src.analytics.prep import ROOT_DIR
    from src.ml_pipeline.data_prep import get_ml_artifacts_dir
except ImportError:
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "analytics"))
    from prep import ROOT_DIR
    from data_prep import get_ml_artifacts_dir

plt.rcParams.update({
    "figure.facecolor": "white",
    "axes.facecolor": "#fafafa",
    "axes.edgecolor": "#cccccc",
    "axes.grid": True,
    "grid.alpha": 0.35,
    "font.size": 9.5,
    "axes.titlesize": 10.8,
    "axes.titleweight": "bold",
})


def get_charts_dir() -> Path:
    env = os.environ.get("SCM_REPORTS_DIR")
    base = Path(env) if env else (ROOT_DIR / "reports")
    d = base / "charts"
    d.mkdir(parents=True, exist_ok=True)
    return d


def m1_cls_metrics(y_true, y_prob, thr: float) -> dict:
    y_pred = (y_prob >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "n": int(len(y_true)),
        "pull_base_rate": float(y_true.mean()),
        "threshold": float(thr),
        "n_pred_pull": int(y_pred.sum()),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "pull_precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "pull_recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "pull_f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, y_prob)),
        "pr_auc": float(average_precision_score(y_true, y_prob)),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
    }


def m2_reg_metrics(y_log_true, y_days_true, y_log_pred) -> dict:
    y_days_pred = np.clip(np.expm1(y_log_pred), 0.0, None)
    abs_err = np.abs(y_days_true - y_days_pred)
    return {
        "n": int(len(y_log_true)),
        "log_rmse": float(root_mean_squared_error(y_log_true, y_log_pred)),
        "days_mae": float(mean_absolute_error(y_days_true, y_days_pred)),
        "days_medae": float(median_absolute_error(y_days_true, y_days_pred)),
        "within_7d_pct": float(np.mean(abs_err <= 7.0) * 100.0),
        "within_14d_pct": float(np.mean(abs_err <= 14.0) * 100.0),
    }


def m3_metrics(y_log_true, y_days_true, y_log_pred, y_days_pred, duan_days_pred=None, breach_prob=None) -> dict:
    b_true = (y_days_true > 90.0).astype(int)
    abs_err = np.abs(y_days_true - y_days_pred)
    out = {
        "n": int(len(y_log_true)),
        "breach_base_rate": float(b_true.mean()),
        "log_rmse": float(root_mean_squared_error(y_log_true, y_log_pred)),
        "days_mae": float(mean_absolute_error(y_days_true, y_days_pred)),
        "days_medae": float(median_absolute_error(y_days_true, y_days_pred)),
        "within_10d_pct": float(np.mean(abs_err <= 10.0) * 100.0),
        "breach_roc_auc_from_pred_days": float(roc_auc_score(b_true, y_days_pred)),
    }

    def cls_blk(b_pred):
        tn, fp, fn, tp = confusion_matrix(b_true, b_pred, labels=[0, 1]).ravel()
        return {"precision": float(precision_score(b_true, b_pred, zero_division=0)), "recall": float(recall_score(b_true, b_pred, zero_division=0)), "f1": float(f1_score(b_true, b_pred, zero_division=0)), "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)}

    out["flag_expm1_gt_90"] = cls_blk((y_days_pred > 90.0).astype(int))
    if duan_days_pred is not None:
        out["duan_days_mae"] = float(mean_absolute_error(y_days_true, duan_days_pred))
    if breach_prob is not None:
        out["breach_prob_roc_auc"] = float(roc_auc_score(b_true, breach_prob))
        out["breach_prob_pr_auc"] = float(average_precision_score(b_true, breach_prob))
        out["breach_prob_brier"] = float(brier_score_loss(b_true, breach_prob))
        out["flag_prob_ge_0.50"] = cls_blk((breach_prob >= 0.50).astype(int))
        out["flag_prob_ge_0.25"] = cls_blk((breach_prob >= 0.25).astype(int))
    return out


def main() -> dict:
    t0 = time.perf_counter()
    art_dir = get_ml_artifacts_dir()
    charts_dir = get_charts_dir()

    val26 = pd.read_parquet(art_dir / "val_y6.parquet")
    m1_v26 = pd.read_parquet(art_dir / "m1_predictions.parquet").query("split == 'val_y6'").reset_index(drop=True)
    m2_v26 = pd.read_parquet(art_dir / "m2_predictions.parquet").query("split == 'val_y6'").reset_index(drop=True)
    m3_v26 = pd.read_parquet(art_dir / "m3_predictions.parquet").query("split == 'val_y6'").reset_index(drop=True)

    with open(art_dir / "model1" / "cv_metrics.json", "r", encoding="utf-8") as f:
        m1_cv = json.load(f)
    with open(art_dir / "model1" / "m1_shap_summary.json", "r", encoding="utf-8") as f:
        m1_shap = json.load(f)
    with open(art_dir / "model2" / "m2_shap_summary.json", "r", encoding="utf-8") as f:
        m2_shap = json.load(f)
    with open(art_dir / "model3" / "m3_shap_summary.json", "r", encoding="utf-8") as f:
        m3_shap = json.load(f)

    # Model 1
    y1 = val26["pull_label"].to_numpy(dtype=np.int64)
    p1_log = m1_v26["m1_logit_prob"].to_numpy()
    p1_xgb = m1_v26["m1_xgb_prob"].to_numpy()
    chosen_thr = float(m1_cv["threshold_tuning"]["chosen_threshold"])
    chosen_key = f"xgb_chosen_thr_{chosen_thr:.2f}"
    m1_res = {
        "logistic_thr_0.50": m1_cls_metrics(y1, p1_log, 0.50),
        chosen_key: m1_cls_metrics(y1, p1_xgb, chosen_thr),
        "xgb_default_thr_0.50": m1_cls_metrics(y1, p1_xgb, 0.50),
        "xgb_tail_thr_0.75": m1_cls_metrics(y1, p1_xgb, 0.75),
    }

    # Model 2
    m2_valid = val26["customer_wait_days"].notna().to_numpy()
    m2_tp = m2_valid & (m1_v26["m1_pred_label"].to_numpy() == 1)
    y2_log, y2_days = val26["log_customer_wait"].to_numpy(dtype=np.float64), val26["customer_wait_days"].to_numpy(dtype=np.float64)
    p2_lin, p2_xgb = m2_v26["m2_lin_pred_log"].to_numpy(), m2_v26["m2_xgb_pred_log"].to_numpy()
    m2_res = {
        "m1_tp_pull_chosen": {
            "ridge": m2_reg_metrics(y2_log[m2_tp], y2_days[m2_tp], p2_lin[m2_tp]),
            "xgb": m2_reg_metrics(y2_log[m2_tp], y2_days[m2_tp], p2_xgb[m2_tp]),
        },
        "all_valid_matched_pull": {
            "ridge": m2_reg_metrics(y2_log[m2_valid], y2_days[m2_valid], p2_lin[m2_valid]),
            "xgb": m2_reg_metrics(y2_log[m2_valid], y2_days[m2_valid], p2_xgb[m2_valid]),
        },
    }

    # Model 3
    y3_log, y3_days = val26["log_wh_dwell"].to_numpy(dtype=np.float64), val26["wh_dwell_days"].to_numpy(dtype=np.float64)
    p3_lin_log, p3_lin_days = m3_v26["m3_lin_pred_log"].to_numpy(), m3_v26["m3_lin_pred_days"].to_numpy()
    p3_xgb_log, p3_xgb_days = m3_v26["m3_xgb_pred_log"].to_numpy(), m3_v26["m3_xgb_pred_days"].to_numpy()
    p3_duan, p3_bprob = m3_v26["m3_xgb_duan_days"].to_numpy(), m3_v26["breach_prob_90d"].to_numpy()

    m3_res = {
        "ridge_baseline": m3_metrics(y3_log, y3_days, p3_lin_log, p3_lin_days),
        "xgb": m3_metrics(y3_log, y3_days, p3_xgb_log, p3_xgb_days, duan_days_pred=p3_duan, breach_prob=p3_bprob),
    }

    val26_by_id = val26.set_index("orig_row_id")
    top10_enriched = []
    for item in m3_shap["val_y6_top10_highest_breach_risk_waterfalls"]:
        act = val26_by_id.loc[item["orig_row_id"]]
        top10_enriched.append({**item, "actual_wh_dwell_days": float(act["wh_dwell_days"]), "actual_breach_90d": int(act["breach_90d"])})

    scorecard = {
        "val_y6_n": int(len(val26)),
        "model1": {"metrics": m1_res},
        "model2": m2_res,
        "model3": m3_res,
        "top10_breach_risk_y6": top10_enriched,
    }
    with open(art_dir / "holdout_y6_scorecard.json", "w", encoding="utf-8") as f:
        json.dump(scorecard, f, indent=2)

    # ── Chart 07: Model 1 Validation ─────────────────────────────────────────
    fig, axes = plt.subplots(2, 2, figsize=(14, 10.2), dpi=160)
    fig.suptitle("Model 1 (Pull Demand Classifier at ATD) — Walk-Forward CV & Blind Year 6 Holdout", fontsize=13.2, fontweight="bold", y=0.98)

    ax = axes[0, 0]
    stages = ["Fold 1\n(Year 3)", "Fold 2\n(Year 4 Shock)", "Fold 3\n(Year 5)", "Holdout\n(Year 6)"]
    l_aucs = [m1_cv["logistic_baseline_cv"]["per_fold"][f"fold_{k}"]["roc_auc"] for k in [1, 2, 3]] + [m1_res["logistic_thr_0.50"]["roc_auc"]]
    x_aucs = [m1_cv["selected_xgboost"]["cv"]["per_fold"][f"fold_{k}"]["roc_auc"] for k in [1, 2, 3]] + [m1_res[chosen_key]["roc_auc"]]
    x = np.arange(4)
    ax.plot(x, l_aucs, marker="o", lw=2.2, color="#64748b", label="Logistic Baseline")
    ax.plot(x, x_aucs, marker="s", lw=2.5, color="#2563eb", label="Tuned XGBoost")
    for xi, (la, xa) in enumerate(zip(l_aucs, x_aucs)):
        ax.annotate(f"{la:.3f}", (xi, la), textcoords="offset points", xytext=(0, -14 if la <= xa else 9), ha="center", fontsize=8.4, color="#475569")
        ax.annotate(f"{xa:.3f}", (xi, xa), textcoords="offset points", xytext=(0, 8 if la <= xa else -14), ha="center", fontsize=8.4, fontweight="bold", color="#1d4ed8")
    ax.axhline(0.5, ls="--", color="#94a3b8", lw=1)
    ax.set_xticks(x)
    ax.set_xticklabels(stages)
    ax.set_ylim(0.42, min(1.0, max(max(l_aucs), max(x_aucs)) + 0.12))
    ax.set_ylabel("ROC-AUC")
    ax.set_title("A. Walk-Forward CV to Year 6 Holdout Trajectory")
    ax.legend(loc="lower right", fontsize=8.8)

    ax = axes[0, 1]
    fpr_l, tpr_l, _ = roc_curve(y1, p1_log)
    fpr_x, tpr_x, _ = roc_curve(y1, p1_xgb)
    ax.plot(fpr_l, tpr_l, color="#64748b", lw=2, label=f"Logistic (AUC = {m1_res['logistic_thr_0.50']['roc_auc']:.3f})")
    ax.plot(fpr_x, tpr_x, color="#2563eb", lw=2.5, label=f"XGBoost (AUC = {m1_res[chosen_key]['roc_auc']:.3f})")
    ax.plot([0, 1], [0, 1], ls="--", color="#cbd5e1", lw=1.2)
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title(f"B. Year 6 Blind Holdout ROC Curve (N = {len(y1):,})")
    ax.legend(loc="lower right", fontsize=8.8)

    ax = axes[1, 0]
    p_l, r_l, _ = precision_recall_curve(y1, p1_log)
    p_x, r_x, _ = precision_recall_curve(y1, p1_xgb)
    ax.plot(r_l, p_l, color="#64748b", lw=1.8, label=f"Logistic (PR-AUC = {m1_res['logistic_thr_0.50']['pr_auc']:.3f})")
    ax.plot(r_x, p_x, color="#2563eb", lw=2.4, label=f"XGBoost (PR-AUC = {m1_res[chosen_key]['pr_auc']:.3f})")
    ax.axhline(y1.mean(), color="#94a3b8", ls=":", lw=1.2, label=f"Base Rate = {y1.mean():.3f}")
    ax.set_xlabel("Pull Recall")
    ax.set_ylabel("Pull Precision")
    ax.set_xlim(0, 1.02)
    ax.set_ylim(0, 1.02)
    ax.set_title("C. Year 6 Precision-Recall Curve")
    ax.legend(loc="lower left", fontsize=8.5)

    ax = axes[1, 1]
    mc = m1_res[chosen_key]
    cm = np.array([[mc["tn"], mc["fp"]], [mc["fn"], mc["tp"]]])
    ax.imshow(cm, cmap="Blues", aspect="auto")
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["Pred Push (0)", "Pred Pull (1)"])
    ax.set_yticks([0, 1])
    ax.set_yticklabels(["Actual Push (0)", "Actual Pull (1)"])
    lbls = [["TN", "FP"], ["FN", "TP"]]
    for i in range(2):
        for j in range(2):
            clr = "white" if cm[i, j] > cm.max() * 0.55 else "#0f172a"
            ax.text(j, i, f"{lbls[i][j]}\n{cm[i,j]:,}\n({cm[i,j]/cm.sum()*100:.1f}%)", ha="center", va="center", color=clr, fontsize=10, fontweight="bold")
    ax.set_title(f"D. Confusion Matrix @ CV thr={chosen_thr:.2f}\n(Acc={mc['accuracy']:.3f}, Prec={mc['pull_precision']:.3f}, Rec={mc['pull_recall']:.3f})")
    ax.grid(False)
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(charts_dir / "fig07_ml_pull_validation.png", dpi=160)
    plt.close(fig)

    # ── Chart 08: Models 2 & 3 Validation ────────────────────────────────────
    fig, axes = plt.subplots(2, 2, figsize=(14, 10.2), dpi=160)
    fig.suptitle("Models 2 & 3 — Blind Year 6 Holdout Regression & >90-Day Aging Breach Risk", fontsize=13.2, fontweight="bold", y=0.98)

    ax = axes[0, 0]
    act2 = y2_days[m2_valid]
    pred2_xgb = np.clip(np.expm1(p2_xgb[m2_valid]), 0.0, None)
    pred2_lin = np.clip(np.expm1(p2_lin[m2_valid]), 0.0, None)
    m2x = m2_res["all_valid_matched_pull"]["xgb"]
    m2r = m2_res["all_valid_matched_pull"]["ridge"]
    lim2 = float(np.percentile(act2, 98)) * 1.15 if len(act2) else 100.0
    ax.scatter(act2, pred2_xgb, s=14, alpha=0.45, color="#2563eb", edgecolors="none", label=f"XGBoost (MAE={m2x['days_mae']:.1f}d)")
    ax.plot([0, lim2], [0, lim2], color="#0f172a", lw=1.4, label="Perfect (y=x)")
    ax.fill_between([0, lim2], [0, max(0, lim2 - 14)], [14, lim2 + 14], color="#93c5fd", alpha=0.22, label=f"+/-14d ({m2x['within_14d_pct']:.1f}%)")
    ax.set_xlim(0, lim2)
    ax.set_ylim(0, lim2)
    ax.set_xlabel("Actual Customer Wait (Days)")
    ax.set_ylabel("Predicted Customer Wait (Days)")
    ax.set_title(f"A. Model 2 Wait (Year 6): Ridge MAE={m2r['days_mae']:.1f}d vs XGB={m2x['days_mae']:.1f}d")
    ax.legend(loc="upper left", fontsize=8.5)

    ax = axes[0, 1]
    bins2 = np.linspace(-40, 40, 33)
    ax.hist(np.clip(pred2_lin - act2, -40, 40), bins=bins2, density=True, alpha=0.45, color="#64748b", label=f"Ridge (MedAE={m2r['days_medae']:.1f}d)")
    ax.hist(np.clip(pred2_xgb - act2, -40, 40), bins=bins2, density=True, alpha=0.55, color="#2563eb", label=f"XGBoost (MedAE={m2x['days_medae']:.1f}d)")
    ax.axvline(0, color="#0f172a", ls="--", lw=1.2)
    ax.set_xlabel("Prediction Error: Predicted - Actual (Days)")
    ax.set_ylabel("Density")
    ax.set_title("B. Model 2 Residual Error Distribution (Year 6 Matched Pull)")
    ax.legend(loc="upper right", fontsize=8.5)

    ax = axes[1, 0]
    rng = np.random.default_rng(42)
    sidx = rng.choice(len(y3_log), size=min(4000, len(y3_log)), replace=False)
    ax.scatter(y3_log[sidx], p3_xgb_log[sidx], s=8, alpha=0.20, color="#0d9488", edgecolors="none", label="Year 6 Sample")
    q_bins = np.quantile(p3_xgb_log, np.linspace(0, 1, 11))
    bin_ids = np.digitize(p3_xgb_log, q_bins[1:-1])
    bx, by = [y3_log[bin_ids == b].mean() for b in range(10) if (bin_ids == b).any()], [p3_xgb_log[bin_ids == b].mean() for b in range(10) if (bin_ids == b).any()]
    ax.plot(bx, by, "o-", color="#b91c1c", lw=2.2, ms=6, label="Decile Mean Calibration")
    ax.plot([0, 6.2], [0, 6.2], color="#0f172a", ls="--", lw=1.2, label="y = x")
    ax.axvline(np.log1p(90), color="#dc2626", ls=":", lw=1.5, label="90-Day Breach Line")
    ax.set_xlabel("Actual log(1 + Compound Dwell Days)")
    ax.set_ylabel("Predicted log(1 + Compound Dwell Days)")
    ax.set_title(f"C. Model 3 Dwell (Year 6): Ridge logRMSE={m3_res['ridge_baseline']['log_rmse']:.3f} vs XGB={m3_res['xgb']['log_rmse']:.3f}")
    ax.legend(loc="upper left", fontsize=8.4)

    ax = axes[1, 1]
    b3_true = (y3_days > 90.0).astype(int)
    fpr3_l, tpr3_l, _ = roc_curve(b3_true, p3_lin_days)
    fpr3_x, tpr3_x, _ = roc_curve(b3_true, p3_bprob)
    ax.plot(fpr3_l, tpr3_l, color="#64748b", lw=2, label=f"Ridge (AUC = {m3_res['ridge_baseline']['breach_roc_auc_from_pred_days']:.3f})")
    ax.plot(fpr3_x, tpr3_x, color="#0d9488", lw=2.5, label=f"XGBoost + M1 (AUC = {m3_res['xgb']['breach_prob_roc_auc']:.3f})")
    ax.plot([0, 1], [0, 1], ls="--", color="#cbd5e1", lw=1.2)
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate (>90d Breach Recall)")
    ax.set_title(f"D. Model 3 >90-Day Breach ROC (Year 6 Base Rate = {b3_true.mean()*100:.1f}%)")
    ax.legend(loc="lower right", fontsize=8.6)

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(charts_dir / "fig08_ml_wait_dwell_validation.png", dpi=160)
    plt.close(fig)

    # ── Chart 09: SHAP Global & Local Waterfalls ─────────────────────────────
    fig, axes = plt.subplots(2, 2, figsize=(15, 10.8), dpi=160)
    fig.suptitle("SHAP Interpretability — Global Feature Attribution (Models 1-3) & Top-10 High-Risk Year 6 Units", fontsize=13.2, fontweight="bold", y=0.98)

    def plot_top_shap(ax, items, title, color):
        top = items[:10][::-1]
        names, vals = [d["feature"] for d in top], [d["mean_abs_shap"] for d in top]
        yp = np.arange(len(names))
        ax.barh(yp, vals, color=color, alpha=0.88)
        ax.set_yticks(yp)
        ax.set_yticklabels(names, fontsize=8.8)
        ax.set_xlabel("Mean |SHAP|")
        ax.set_title(title)
        vmax = max(vals) if vals else 1.0
        ax.set_xlim(0, vmax * 1.20)
        for yi, v in enumerate(vals):
            ax.text(v + vmax * 0.015, yi, f"{v:.3f}", va="center", fontsize=8.3)

    plot_top_shap(axes[0, 0], m1_shap["top_features"], "A. Model 1 (Pull Demand) — Top 10 Global SHAP", "#2563eb")
    plot_top_shap(axes[0, 1], m2_shap["top_features"], "B. Model 2 (Customer Wait) — Top 10 Global SHAP", "#7c3aed")
    plot_top_shap(axes[1, 0], m3_shap["val_y6_top_features_mean_abs_shap"], "C. Model 3 (Dwell, Year 6) — Top 10 Global SHAP", "#0d9488")

    ax = axes[1, 1]
    t10 = top10_enriched[::-1]
    yp = np.arange(len(t10))
    pred_d, act_d = [x["m3_xgb_pred_days"] for x in t10], [x["actual_wh_dwell_days"] for x in t10]
    h = 0.36
    ax.barh(yp + h / 2, pred_d, height=h, color="#ea580c", alpha=0.9, label="Predicted Dwell (d)")
    ax.barh(yp - h / 2, act_d, height=h, color="#0f766e", alpha=0.85, label="Actual Year 6 Dwell (d)")
    ax.axvline(90, color="#dc2626", ls="--", lw=1.4, label="90-Day Breach Line")
    lbls = [
        f"#{x['rank']} {x['model_family']} | P={x['breach_prob_90d']:.2f}\n[{', '.join(d['feature'] for d in x['top_shap_contributors'][:2])}]"
        for x in t10
    ]
    ax.set_yticks(yp)
    ax.set_yticklabels(lbls, fontsize=7.5)
    ax.set_xlabel("Compound Dwell (Days)")
    max_x = max(max(pred_d), max(act_d), 100.0)
    ax.set_xlim(0, max_x * 1.20)
    ax.set_title("D. Top-10 Highest Breach-Risk Year 6 Units (Pred vs. Actual)")
    ax.legend(loc="lower right", fontsize=8)

    plt.tight_layout(rect=[0, 0, 1, 0.95], w_pad=3.2)
    fig.savefig(charts_dir / "fig09_ml_shap_insights.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    print(
        f"[OK] Year 6 Blind Holdout Evaluated in {time.perf_counter()-t0:.2f}s | "
        f"M1 AUC={m1_res[chosen_key]['roc_auc']:.4f} | "
        f"M2 MAE={m2_res['all_valid_matched_pull']['xgb']['days_mae']:.2f}d | "
        f"M3 Breach AUC={m3_res['xgb']['breach_prob_roc_auc']:.4f}"
    )
    return scorecard


if __name__ == "__main__":
    main()
