"""Formal Causal Inference: Cross-Fitted AIPW, DoubleML, CATE & Refutation Suite.

Estimates Average Treatment Effects (ATE) and Conditional Average Treatment
Effects (CATE) under explicit backdoor adjustment sets for two core automotive
supply-chain interventions:
  1. Inter-Hub Transshipment (`wh_transferred` -> Compound Dwell days)
  2. Push vs. Pull Fulfillment (`is_push` -> Compound Dwell days & Net Economic
     Margin EUR/unit after 18% carrying cost)

Methods implemented (all using 5-fold cross-fitting with XGBoost nuisance models):
  - Naive unadjusted difference in means (confounding baseline)
  - HC3-robust OLS regression adjustment
  - Stabilized Horvitz-Thompson / Hajek IPW with overlap trimming & SMD balance audit
  - Cross-fitted AIPW (Doubly Robust) with Neyman-orthogonal influence-function SEs
  - Cross-fitted DoubleML (Chernozhukov et al. partialling-out score)
  - Subgroup CATE estimation via DR-score averaging across powertrains & hub tiers
  - Formal refutation & sensitivity checks:
      * Placebo treatment permutation test
      * Random common cause invariance check
      * 80% data subset stability check
      * Cinelli-Hazlett omitted-variable Robustness Value (RV_q=1)

Writes:
  - `work/causal_ate_results.json`
  - `reports/charts/fig10_causal_ate_and_diagnostics.png`
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import time
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import KFold, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
import statsmodels.api as sm
import xgboost as xgb

warnings.filterwarnings("ignore")

try:
    from src.analytics.prep import ROOT_DIR, get_work_dir, load_and_prepare, load_sales_orders
except ImportError:
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from prep import ROOT_DIR, get_work_dir, load_and_prepare, load_sales_orders


NAVY = "#1E3A5F"
TEAL = "#0D9488"
BLUE = "#2563EB"
AMBER = "#D97706"
RED = "#DC2626"
SLATE = "#64748B"
GREEN = "#059669"

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 9.3,
        "axes.titlesize": 10.8,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.3,
        "axes.edgecolor": "#CBD5E1",
        "axes.linewidth": 0.8,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "grid.color": "#E2E8F0",
        "grid.linestyle": "--",
        "grid.linewidth": 0.7,
    }
)


def get_charts_dir() -> Path:
    env = os.environ.get("SCM_REPORTS_DIR")
    base = Path(env) if env else (ROOT_DIR / "reports")
    d = base / "charts"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _build_design_matrix(df: pd.DataFrame, num_cols: list[str], cat_cols: list[str]) -> tuple[np.ndarray, list[str]]:
    pre = ColumnTransformer(
        transformers=[
            ("num", SimpleImputer(strategy="median"), num_cols),
            ("cat", OneHotEncoder(drop="first", handle_unknown="ignore", sparse_output=False), cat_cols),
        ],
        remainder="drop",
    )
    X = pre.fit_transform(df[num_cols + cat_cols])
    feat_names = list(num_cols) + list(pre.named_transformers_["cat"].get_feature_names_out(cat_cols))
    return np.asarray(X, dtype=np.float64), feat_names


def _compute_smd_balance(
    X: np.ndarray,
    T: np.ndarray,
    weights: np.ndarray,
    feat_names: list[str],
) -> list[dict]:
    """Compute Standardized Mean Differences (SMD) before and after IPW."""
    t1 = T == 1
    t0 = T == 0
    rows = []
    for j, name in enumerate(feat_names):
        xj = X[:, j]
        m1, m0 = np.mean(xj[t1]), np.mean(xj[t0])
        v1, v0 = np.var(xj[t1], ddof=1), np.var(xj[t0], ddof=1)
        denom = np.sqrt(0.5 * (v1 + v0))
        smd_raw = float((m1 - m0) / denom) if denom > 1e-12 else 0.0

        w1, w0 = weights[t1], weights[t0]
        wm1 = float(np.sum(w1 * xj[t1]) / np.sum(w1))
        wm0 = float(np.sum(w0 * xj[t0]) / np.sum(w0))
        smd_ipw = float((wm1 - wm0) / denom) if denom > 1e-12 else 0.0
        rows.append(
            {
                "feature": name,
                "abs_smd_raw": round(abs(smd_raw), 4),
                "abs_smd_ipw": round(abs(smd_ipw), 4),
                "smd_raw": round(smd_raw, 4),
                "smd_ipw": round(smd_ipw, 4),
            }
        )
    rows.sort(key=lambda r: -r["abs_smd_raw"])
    return rows


def _cinelli_hazlett_rv(t_stat: float, dof: int, q: float = 1.0) -> dict:
    """Closed-form Cinelli & Hazlett Robustness Value (RV_q) from OLS t-stat."""
    t2 = float(t_stat ** 2)
    r2_yd_x = t2 / (t2 + max(dof, 1))
    f2 = r2_yd_x / max(1.0 - r2_yd_x, 1e-12)
    fq = q * np.sqrt(f2)
    rv = 0.5 * (np.sqrt(fq ** 4 + 4.0 * fq ** 2) - fq ** 2)
    return {
        "partial_r2_t_y": round(float(r2_yd_x), 5),
        "robustness_value_q1": round(float(rv), 4),
        "robustness_value_pct": round(float(rv * 100.0), 2),
    }


def estimate_causal_suite(
    df: pd.DataFrame,
    t_col: str,
    y_col: str,
    num_cols: list[str],
    cat_cols: list[str],
    n_splits: int = 5,
    clip_ps: tuple[float, float] = (0.02, 0.98),
    seed: int = 42,
) -> dict:
    """Run Naive, OLS (HC3), IPW, Cross-Fitted AIPW, and Cross-Fitted DoubleML."""
    sub = df[[t_col, y_col] + num_cols + cat_cols].dropna().copy().reset_index(drop=True)
    T = sub[t_col].astype(int).to_numpy()
    Y = sub[y_col].astype(float).to_numpy()
    X, feat_names = _build_design_matrix(sub, num_cols, cat_cols)
    n = len(sub)

    # 1. Naive Unadjusted Difference in Means
    y1, y0 = Y[T == 1], Y[T == 0]
    naive_ate = float(np.mean(y1) - np.mean(y0))
    naive_se = float(np.sqrt(np.var(y1, ddof=1) / len(y1) + np.var(y0, ddof=1) / len(y0)))

    # 2. HC3-Robust OLS Regression Adjustment
    X_ols = sm.add_constant(np.column_stack([T, X]), has_constant="add")
    ols_mod = sm.OLS(Y, X_ols).fit(cov_type="HC3")
    ols_ate = float(ols_mod.params[1])
    ols_se = float(ols_mod.bse[1])
    ols_t = float(ols_mod.tvalues[1])
    ols_dof = int(ols_mod.df_resid)
    ch_sens = _cinelli_hazlett_rv(ols_t, ols_dof, q=1.0)

    # 3. 5-Fold Cross-Fitted Nuisance Models (XGBoost) for IPW, AIPW & DoubleML
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    e_hat = np.empty(n, dtype=np.float64)
    m_hat = np.empty(n, dtype=np.float64)
    mu1_hat = np.empty(n, dtype=np.float64)
    mu0_hat = np.empty(n, dtype=np.float64)

    clf_params = dict(
        n_estimators=160, max_depth=4, learning_rate=0.05, subsample=0.8,
        colsample_bytree=0.8, reg_lambda=5.0, tree_method="hist",
        eval_metric="logloss", random_state=seed, n_jobs=-1,
    )
    reg_params = dict(
        n_estimators=160, max_depth=4, learning_rate=0.05, subsample=0.8,
        colsample_bytree=0.8, reg_lambda=5.0, tree_method="hist",
        objective="reg:squarederror", random_state=seed, n_jobs=-1,
    )

    for tr_i, va_i in skf.split(X, T):
        X_tr, T_tr, Y_tr = X[tr_i], T[tr_i], Y[tr_i]
        X_va = X[va_i]

        # Propensity model e(X) = P(T=1|X)
        e_mod = xgb.XGBClassifier(**clf_params)
        e_mod.fit(X_tr, T_tr, verbose=False)
        e_hat[va_i] = e_mod.predict_proba(X_va)[:, 1]

        # Marginal outcome model m(X) = E[Y|X] (for Robinson DoubleML)
        m_mod = xgb.XGBRegressor(**reg_params)
        m_mod.fit(X_tr, Y_tr, verbose=False)
        m_hat[va_i] = m_mod.predict(X_va)

        # Conditional outcome models mu_1(X), mu_0(X) (for AIPW / DR-Learner)
        m1_mod = xgb.XGBRegressor(**reg_params)
        m1_mod.fit(X_tr[T_tr == 1], Y_tr[T_tr == 1], verbose=False)
        mu1_hat[va_i] = m1_mod.predict(X_va)

        m0_mod = xgb.XGBRegressor(**reg_params)
        m0_mod.fit(X_tr[T_tr == 0], Y_tr[T_tr == 0], verbose=False)
        mu0_hat[va_i] = m0_mod.predict(X_va)

    # Overlap trimming for IPW / AIPW
    e_clip = np.clip(e_hat, clip_ps[0], clip_ps[1])
    overlap_mask = (e_hat >= clip_ps[0]) & (e_hat <= clip_ps[1])
    overlap_pct = float(overlap_mask.mean() * 100.0)

    # 3A. Stabilized Hajek IPW ATE (on trimmed overlap sample)
    T_o, Y_o, e_o = T[overlap_mask], Y[overlap_mask], e_clip[overlap_mask]
    w1 = T_o / e_o
    w0 = (1.0 - T_o) / (1.0 - e_o)
    ipw_weights = np.where(T_o == 1, 1.0 / e_o, 1.0 / (1.0 - e_o))
    y1_ipw = float(np.sum(w1 * Y_o) / np.sum(w1))
    y0_ipw = float(np.sum(w0 * Y_o) / np.sum(w0))
    ipw_ate = y1_ipw - y0_ipw
    # Influence-function SE for Hajek IPW
    psi_ipw = (w1 / np.mean(w1)) * (Y_o - y1_ipw) - (w0 / np.mean(w0)) * (Y_o - y0_ipw)
    ipw_se = float(np.std(psi_ipw, ddof=1) / np.sqrt(len(Y_o)))

    # Covariate balance before vs after IPW
    balance_rows = _compute_smd_balance(X[overlap_mask], T_o, ipw_weights, feat_names)

    # 3B. Cross-Fitted AIPW (Doubly Robust) ATE with Neyman-orthogonal influence function
    mu1_o, mu0_o = mu1_hat[overlap_mask], mu0_hat[overlap_mask]
    dr_score = (mu1_o - mu0_o) + (T_o / e_o) * (Y_o - mu1_o) - ((1.0 - T_o) / (1.0 - e_o)) * (Y_o - mu0_o)
    aipw_ate = float(np.mean(dr_score))
    aipw_se = float(np.std(dr_score, ddof=1) / np.sqrt(len(dr_score)))

    # 3C. Cross-Fitted DoubleML (Robinson Partialling-Out Neyman-Orthogonal Score)
    y_res = Y - m_hat
    t_res = T - e_clip
    denom = float(np.sum(t_res ** 2))
    dml_ate = float(np.sum(t_res * y_res) / denom)
    # Neyman-orthogonal variance estimator: Var(psi) / (E[t_res^2]^2 * N)
    psi_dml = (y_res - dml_ate * t_res) * t_res
    j_hat = float(np.mean(t_res ** 2))
    dml_se = float(np.sqrt(np.mean(psi_dml ** 2) / (n * (j_hat ** 2))))

    def _pack(ate: float, se: float) -> dict:
        z = ate / se if se > 0 else 0.0
        p = float(2.0 * (1.0 - stats.norm.cdf(abs(z))))
        return {
            "ate": round(ate, 3),
            "se": round(se, 3),
            "ci_low95": round(ate - 1.96 * se, 3),
            "ci_high95": round(ate + 1.96 * se, 3),
            "z_stat": round(z, 2),
            "p_value": p,
        }

    return {
        "n_total": int(n),
        "n_treated": int(T.sum()),
        "n_control": int((1 - T).sum()),
        "treated_share_pct": round(float(T.mean() * 100.0), 2),
        "overlap_pct": round(overlap_pct, 2),
        "propensity_summary": {
            "treated_p05": round(float(np.percentile(e_hat[T == 1], 5)), 3),
            "treated_median": round(float(np.median(e_hat[T == 1])), 3),
            "treated_p95": round(float(np.percentile(e_hat[T == 1], 95)), 3),
            "control_p05": round(float(np.percentile(e_hat[T == 0], 5)), 3),
            "control_median": round(float(np.median(e_hat[T == 0])), 3),
            "control_p95": round(float(np.percentile(e_hat[T == 0], 95)), 3),
        },
        "estimators": {
            "naive_diff": _pack(naive_ate, naive_se),
            "ols_hc3": _pack(ols_ate, ols_se),
            "ipw_hajek": _pack(ipw_ate, ipw_se),
            "aipw_doubly_robust": _pack(aipw_ate, aipw_se),
            "doubleml_partialling_out": _pack(dml_ate, dml_se),
        },
        "confounding_bias_removed": round(naive_ate - aipw_ate, 3),
        "cinelli_hazlett_sensitivity": ch_sens,
        "covariate_balance": {
            "max_abs_smd_before": round(max(r["abs_smd_raw"] for r in balance_rows), 4),
            "max_abs_smd_after_ipw": round(max(r["abs_smd_ipw"] for r in balance_rows), 4),
            "mean_abs_smd_before": round(float(np.mean([r["abs_smd_raw"] for r in balance_rows])), 4),
            "mean_abs_smd_after_ipw": round(float(np.mean([r["abs_smd_ipw"] for r in balance_rows])), 4),
            "top_confounders": balance_rows[:12],
        },
        "_internal": {
            "sub": sub,
            "overlap_mask": overlap_mask,
            "dr_score": dr_score,
            "X": X,
            "T": T,
            "Y": Y,
            "e_clip": e_clip,
            "m_hat": m_hat,
        },
    }


def run_refutations_on_transshipment(res: dict, seed: int = 42) -> dict:
    """Formal DoWhy-style refutation checks on the Transshipment -> Dwell DML/AIPW estimate."""
    rng = np.random.default_rng(seed)
    intern = res["_internal"]
    X, T, Y = intern["X"], intern["T"], intern["Y"]
    m_hat, e_clip = intern["m_hat"], intern["e_clip"]
    y_res = Y - m_hat
    t_res = T - e_clip
    obs_dml = res["estimators"]["doubleml_partialling_out"]["ate"]

    # 1. Placebo Treatment Refutation (50 random permutations of orthogonalized treatment)
    placebo_ates = []
    for _ in range(50):
        t_perm = rng.permutation(t_res)
        placebo_ates.append(float(np.sum(t_perm * y_res) / np.sum(t_perm ** 2)))
    pl_mean = float(np.mean(placebo_ates))
    pl_sd = float(np.std(placebo_ates, ddof=1))
    pl_p = float(np.mean(np.abs(placebo_ates) >= abs(obs_dml)))

    # 2. Random Common Cause Refutation (add U ~ N(0,1) to X and re-run 3-fold DML)
    X_aug = np.column_stack([X, rng.standard_normal(len(Y))])
    skf = StratifiedKFold(n_splits=3, shuffle=True, random_state=seed + 7)
    e_aug, m_aug = np.empty(len(Y)), np.empty(len(Y))
    for tr_i, va_i in skf.split(X_aug, T):
        ec = xgb.XGBClassifier(n_estimators=120, max_depth=4, learning_rate=0.05, subsample=0.8, tree_method="hist", eval_metric="logloss", random_state=seed, n_jobs=-1)
        ec.fit(X_aug[tr_i], T[tr_i], verbose=False)
        e_aug[va_i] = np.clip(ec.predict_proba(X_aug[va_i])[:, 1], 0.02, 0.98)
        mr = xgb.XGBRegressor(n_estimators=120, max_depth=4, learning_rate=0.05, subsample=0.8, tree_method="hist", objective="reg:squarederror", random_state=seed, n_jobs=-1)
        mr.fit(X_aug[tr_i], Y[tr_i], verbose=False)
        m_aug[va_i] = mr.predict(X_aug[va_i])
    t_r2, y_r2 = T - e_aug, Y - m_aug
    rcc_ate = float(np.sum(t_r2 * y_r2) / np.sum(t_r2 ** 2))

    # 3. 80% Data Subset Stability (5 random 80% subsamples of orthogonal score)
    sub_ates = []
    n_sub = int(round(0.80 * len(Y)))
    for _ in range(5):
        idx = rng.choice(len(Y), size=n_sub, replace=False)
        sub_ates.append(float(np.sum(t_res[idx] * y_res[idx]) / np.sum(t_res[idx] ** 2)))

    return {
        "placebo_treatment_50_perms": {
            "mean_ate": round(pl_mean, 4),
            "sd_ate": round(pl_sd, 4),
            "max_abs_placebo_ate": round(float(np.max(np.abs(placebo_ates))), 4),
            "empirical_p_value": round(pl_p, 4),
            "passed": bool(abs(pl_mean) < 0.25 and pl_p < 0.05),
            "samples": [round(v, 4) for v in placebo_ates],
        },
        "random_common_cause": {
            "original_dml_ate": round(obs_dml, 3),
            "augmented_dml_ate": round(rcc_ate, 3),
            "abs_shift": round(abs(rcc_ate - obs_dml), 3),
            "passed": bool(abs(rcc_ate - obs_dml) < 0.50),
        },
        "subset_80pct_stability": {
            "mean_ate": round(float(np.mean(sub_ates)), 3),
            "sd_ate": round(float(np.std(sub_ates, ddof=1)), 3),
            "min_ate": round(float(np.min(sub_ates)), 3),
            "max_ate": round(float(np.max(sub_ates)), 3),
            "passed": bool(np.std(sub_ates, ddof=1) < 0.50),
        },
    }


def compute_subgroup_cate(res: dict, group_col: str) -> dict:
    """Estimate Heterogeneous Treatment Effects (CATE) via AIPW DR-score subgroup means."""
    intern = res["_internal"]
    sub = intern["sub"].loc[intern["overlap_mask"]].reset_index(drop=True)
    dr = intern["dr_score"]
    out = {}
    for grp_val, idx in sub.groupby(group_col).groups.items():
        arr = dr[np.asarray(list(idx), dtype=int)]
        if len(arr) < 50:
            continue
        cate = float(np.mean(arr))
        se = float(np.std(arr, ddof=1) / np.sqrt(len(arr)))
        out[str(grp_val)] = {
            "n": int(len(arr)),
            "cate": round(cate, 2),
            "se": round(se, 2),
            "ci_low95": round(cate - 1.96 * se, 2),
            "ci_high95": round(cate + 1.96 * se, 2),
        }
    return out


def make_fig10(payload: dict, out_dir: Path) -> None:
    fig = plt.figure(figsize=(15.2, 9.8))
    gs = fig.add_gridspec(2, 2, hspace=0.40, wspace=0.34)
    fig.suptitle(
        "Causal Inference: Backdoor DAG, Cross-Fitted AIPW / DoubleML ATE, Covariate Balance & Refutations",
        fontsize=13.2,
        fontweight="bold",
        color=NAVY,
        y=0.98,
    )

    # ── Panel A: Explicit Causal DAG ─────────────────────────────────────────
    ax1 = fig.add_subplot(gs[0, 0])
    ax1.set_xlim(0, 10.6)
    ax1.set_ylim(0, 6.2)
    ax1.axis("off")
    ax1.set_title("A. Causal DAG & Backdoor Adjustment Identification")

    def draw_node(ax, x, y, w, h, text, fc, ec, tc="white", fs=8.0):
        box = FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0.20", facecolor=fc, edgecolor=ec, lw=1.6)
        ax.add_patch(box)
        ax.text(x, y, text, ha="center", va="center", fontsize=fs, fontweight="bold", color=tc)

    draw_node(
        ax1,
        5.3,
        5.1,
        9.6,
        1.15,
        "Observed Confounders X (Backdoor Set Adjusted via XGBoost)\nHub Tier | Powertrain | Region | Year & Qtr | Price | ETA Delay",
        "#E2E8F0",
        NAVY,
        NAVY,
        fs=7.9,
    )
    draw_node(ax1, 2.0, 2.0, 3.0, 1.15, "Treatment T\nTransshipment (1/0)\nor Push vs. Pull (1/0)", BLUE, NAVY, "white", fs=8.0)
    draw_node(ax1, 8.6, 2.0, 3.0, 1.15, "Outcome Y\nCompound Dwell (d)\nor Net Margin (EUR)", TEAL, NAVY, "white", fs=8.0)

    # Confounding arrows (backdoor paths)
    ax1.annotate("", xy=(2.0, 2.78), xytext=(4.1, 4.35), arrowprops=dict(arrowstyle="->", color=AMBER, lw=2.0, ls="--"))
    ax1.annotate("", xy=(8.6, 2.78), xytext=(6.5, 4.35), arrowprops=dict(arrowstyle="->", color=AMBER, lw=2.0, ls="--"))
    ax1.text(1.75, 3.78, "Selection bias\ne(X) = P(T=1|X)", fontsize=7.6, color="#B45309", fontweight="bold", ha="center")
    ax1.text(8.85, 3.78, "Outcome risk\nmu(X) = E[Y|X]", fontsize=7.6, color="#B45309", fontweight="bold", ha="center")

    # Direct causal arrow T -> Y
    ax1.annotate("", xy=(6.82, 2.0), xytext=(3.78, 2.0), arrowprops=dict(arrowstyle="->", color=RED, lw=2.6))
    ax1.text(5.3, 2.48, "Target Causal ATE", fontsize=8.3, color=RED, fontweight="bold", ha="center")
    ax1.text(
        5.3,
        0.55,
        "5-Fold Cross-Fitted AIPW (Doubly Robust) & DoubleML (Neyman-Orthogonal)\nblock all backdoor paths X -> T and X -> Y without parametric functional-form bias",
        fontsize=7.6,
        color=SLATE,
        ha="center",
        style="italic",
    )

    # ── Panel B: Transshipment -> Dwell Estimator Comparison Forest Plot ─────
    ax2 = fig.add_subplot(gs[0, 1])
    t1_est = payload["transshipment_to_dwell"]["estimators"]
    order = [
        ("naive_diff", "Naive Unadjusted\n(Confounded)", AMBER),
        ("ols_hc3", "OLS Regression\nAdjustment (HC3)", SLATE),
        ("ipw_hajek", "Cross-Fitted IPW\n(Hajek Trimmed)", BLUE),
        ("aipw_doubly_robust", "Cross-Fitted AIPW\n(Doubly Robust)", TEAL),
        ("doubleml_partialling_out", "Cross-Fitted DoubleML\n(Robinson Score)", GREEN),
    ]
    y_pos = np.arange(len(order))[::-1]
    ates = [t1_est[k]["ate"] for k, _, _ in order]
    lo_err = [t1_est[k]["ate"] - t1_est[k]["ci_low95"] for k, _, _ in order]
    hi_err = [t1_est[k]["ci_high95"] - t1_est[k]["ate"] for k, _, _ in order]
    cols = [c for _, _, c in order]

    ax2.axvline(12.0, color=RED, ls="--", lw=1.6, label="Structural DGP Benchmark (+12.0 d)")
    for yi, a, le, he, c in zip(y_pos, ates, lo_err, hi_err, cols):
        ax2.errorbar(a, yi, xerr=[[le], [he]], fmt="o", color=c, ecolor=c, elinewidth=2.2, capsize=4, ms=7.5)
        ax2.text(a + he + 0.35, yi, f"+{a:.2f} d", va="center", fontsize=8.4, fontweight="bold", color=NAVY)
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels([lbl for _, lbl, _ in order], fontsize=8.3)
    ax2.set_xlabel("Estimated ATE on Compound Dwell (Days, 95% CI)")
    ax2.set_xlim(min(ates) - 2.5, max(ates) + 4.5)
    ax2.set_title("B. Transshipment -> Dwell: Confounding Bias Removal")
    ax2.legend(loc="lower right", fontsize=8.0)
    ax2.grid(axis="x", alpha=0.5)
    ax2.spines[["top", "right"]].set_visible(False)

    # ── Panel C: Covariate Balance Love Plot (Before vs After IPW) ───────────
    ax3 = fig.add_subplot(gs[1, 0])
    top_bal = payload["transshipment_to_dwell"]["covariate_balance"]["top_confounders"][:10][::-1]
    b_names = [
        r["feature"]
        .replace("actual_hub_grp_", "Hub: ")
        .replace("powertrain_", "PT: ")
        .replace("market_region_", "Reg: ")
        .replace("ata_year_cat_", "Year: ")
        for r in top_bal
    ]
    raw_s = [r["abs_smd_raw"] for r in top_bal]
    ipw_s = [r["abs_smd_ipw"] for r in top_bal]
    y3 = np.arange(len(b_names))
    ax3.axvline(0.10, color=RED, ls="--", lw=1.3, label="Standard Balance Threshold (|SMD| = 0.10)")
    ax3.scatter(raw_s, y3, color=AMBER, s=55, marker="o", label="Before Weighting (Raw)", zorder=4)
    ax3.scatter(ipw_s, y3, color=TEAL, s=60, marker="s", label="After Cross-Fitted IPW", zorder=5)
    for yi, r0, r1 in zip(y3, raw_s, ipw_s):
        ax3.plot([r1, r0], [yi, yi], color="#CBD5E1", lw=1.2, zorder=2)
    ax3.set_yticks(y3)
    ax3.set_yticklabels(b_names, fontsize=8.1)
    ax3.set_xlabel("Absolute Standardized Mean Difference |SMD|")
    ax3.set_xlim(-0.015, max(max(raw_s), 0.25) * 1.32)
    ax3.set_title("C. Covariate Balance Love Plot (Transshipment Confounders)")
    ax3.legend(loc="lower right", fontsize=7.5, framealpha=0.95)
    ax3.grid(axis="x", alpha=0.5)
    ax3.spines[["top", "right"]].set_visible(False)

    # ── Panel D: Heterogeneous Treatment Effects (CATE) of Push on Net Margin ─
    ax4 = fig.add_subplot(gs[1, 1])
    cate_pt = payload["push_to_net_margin"]["cate_by_powertrain"]
    pts = [p for p in ["ICE", "HEV", "PHEV", "BEV"] if p in cate_pt]
    c_vals = [cate_pt[p]["cate"] for p in pts]
    c_lo = [cate_pt[p]["cate"] - cate_pt[p]["ci_low95"] for p in pts]
    c_hi = [cate_pt[p]["ci_high95"] - cate_pt[p]["cate"] for p in pts]
    x4 = np.arange(len(pts))
    bars4 = ax4.bar(x4, c_vals, yerr=[c_lo, c_hi], color=[AMBER, GREEN, TEAL, BLUE][: len(pts)], width=0.50, alpha=0.88, capsize=4)
    ax4.axhline(0, color="#1E293B", lw=1.0)
    overall_nm = payload["push_to_net_margin"]["estimators"]["aipw_doubly_robust"]["ate"]
    ax4.axhline(overall_nm, color=RED, ls="--", lw=1.4, label=f"Overall AIPW ATE (EUR {overall_nm:+.0f}/u)")
    ax4.set_xticks(x4)
    ax4.set_xticklabels(pts, fontsize=9)
    ax4.set_ylabel("CATE on Net Economic Margin (EUR / Vehicle)")
    ax4.set_ylim(min(c_vals) * 1.32, 80)
    for b, v in zip(bars4, c_vals):
        ax4.text(b.get_x() + b.get_width() / 2, v - abs(min(c_vals)) * 0.12, f"EUR {v:+.0f}", ha="center", va="top", fontsize=8.4, fontweight="bold", color=NAVY)
    ax4.set_title("D. Push vs. Pull CATE on Net Economic Margin by Powertrain")
    ax4.legend(loc="lower left", fontsize=8.2)
    ax4.grid(axis="y", alpha=0.5)
    ax4.spines[["top", "right"]].set_visible(False)

    fig.savefig(out_dir / "fig10_causal_ate_and_diagnostics.png", dpi=190, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main() -> dict:
    t0 = time.perf_counter()
    df, _ = load_and_prepare()
    so_dedup, _ = load_sales_orders()
    work_dir = get_work_dir()
    charts_dir = get_charts_dir()

    # Shared engineered covariates
    df["po_price_k"] = df["po_price"] / 1000.0
    df["dealer_vol_k"] = df["dealer_volume"] / 1000.0
    df["ata_year_cat"] = df["ata_year"].where(df["ata_year"].isin([2002, 2003, 2004, 2005, 2006])).dropna().astype(int).astype(str)
    df["ata_qtr_cat"] = df["ata_quarter"].dropna().astype(int).astype(str)
    df["hc_18"] = df["po_price"] * (0.18 / 365.0) * df["wh_dwell"]
    df["net_margin_eur_18"] = df["gross_margin"] - df["hc_18"]
    df["hub_tier"] = np.where(df["actual_hub"].isin(["Hub_01", "Hub_02"]), "Core Hubs (Hub_01-02)", "Secondary Hubs (Hub_03+)")

    # 1. Treatment 1: Inter-Hub Transshipment -> Compound Dwell (Days)
    t1_num = ["po_price_k", "eta_delay", "sea_transit", "dealer_vol_k"]
    t1_cat = ["actual_hub_grp", "powertrain", "market_region", "ata_year_cat", "ata_qtr_cat"]
    t1_df = df[df["actual_hub_grp"].notna() & (df["actual_hub_grp"] != "Plant_Staging_00") & df["market_region"].isin(["Region_A", "Region_B", "Region_C", "Region_D"])].copy()
    t1_res = estimate_causal_suite(t1_df, "wh_transferred", "wh_dwell", t1_num, t1_cat, seed=42)
    t1_ref = run_refutations_on_transshipment(t1_res, seed=42)
    t1_cate_pt = compute_subgroup_cate(t1_res, "powertrain")

    # 2. Treatment 2: Push vs Pull -> Compound Dwell & Net Economic Margin (Matched Orders)
    m = df.merge(so_dedup[["order_id", "so_create_dt"]], on="order_id", how="inner")
    m["is_push"] = (m["so_create_dt"].dt.normalize() > m["gate_in_date_dt"].dt.normalize()).astype(int)
    m = m[m["actual_hub_grp"].notna() & (m["actual_hub_grp"] != "Plant_Staging_00") & m["market_region"].isin(["Region_A", "Region_B", "Region_C", "Region_D"])].copy()

    t2_num = ["po_price_k", "wh_transferred", "eta_delay", "dealer_vol_k"]
    t2_cat = ["actual_hub_grp", "powertrain", "market_region", "ata_year_cat", "ata_qtr_cat"]

    t2_dwell = estimate_causal_suite(m, "is_push", "wh_dwell", t2_num, t2_cat, seed=42)
    t2_dwell_cate_pt = compute_subgroup_cate(t2_dwell, "powertrain")

    t2_nm = estimate_causal_suite(m, "is_push", "net_margin_eur_18", t2_num, t2_cat, seed=42)
    t2_nm_cate_pt = compute_subgroup_cate(t2_nm, "powertrain")

    # Strip heavy internal arrays before JSON serialization
    for block in (t1_res, t2_dwell, t2_nm):
        block.pop("_internal", None)

    t1_res["dgp_structural_benchmark_days"] = 12.0
    t1_res["refutations"] = t1_ref
    t1_res["cate_by_powertrain"] = t1_cate_pt
    t2_dwell["cate_by_powertrain"] = t2_dwell_cate_pt
    t2_nm["cate_by_powertrain"] = t2_nm_cate_pt

    payload = {
        "methodology": "Backdoor adjustment via 5-fold cross-fitted XGBoost AIPW (Doubly Robust) & DoubleML (Robinson partialling-out) with formal refutation & Cinelli-Hazlett sensitivity checks.",
        "transshipment_to_dwell": t1_res,
        "push_to_dwell": t2_dwell,
        "push_to_net_margin": t2_nm,
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
    }

    out_path = work_dir / "causal_ate_results.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    make_fig10(payload, charts_dir)

    e1 = t1_res["estimators"]
    e2d = t2_dwell["estimators"]
    e2n = t2_nm["estimators"]
    print(
        f"[OK] Saved causal_ate_results.json & fig10 in {payload['elapsed_seconds']}s |\n"
        f"     Transshipment -> Dwell: Naive={e1['naive_diff']['ate']:+.2f}d | "
        f"AIPW={e1['aipw_doubly_robust']['ate']:+.2f}d (SE={e1['aipw_doubly_robust']['se']:.2f}) | "
        f"DoubleML={e1['doubleml_partialling_out']['ate']:+.2f}d (SE={e1['doubleml_partialling_out']['se']:.2f}) | "
        f"Placebo={t1_ref['placebo_treatment_50_perms']['mean_ate']:+.3f}d | RV={t1_res['cinelli_hazlett_sensitivity']['robustness_value_pct']:.2f}%\n"
        f"     Push -> Dwell:          Naive={e2d['naive_diff']['ate']:+.2f}d | AIPW={e2d['aipw_doubly_robust']['ate']:+.2f}d | DoubleML={e2d['doubleml_partialling_out']['ate']:+.2f}d\n"
        f"     Push -> Net Margin:     Naive={e2n['naive_diff']['ate']:+.2f} | AIPW={e2n['aipw_doubly_robust']['ate']:+.2f} | DoubleML={e2n['doubleml_partialling_out']['ate']:+.2f} EUR/u"
    )
    return payload


if __name__ == "__main__":
    main()
