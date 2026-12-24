"""Phase 2 & 3 — Model 3: Compound Dwell Regressor + 90-Day Aging Breach Risk at ATD.

Stages:
  --stage baseline : Walk-Forward CV Ridge Regression baseline (ATD features only).
  --stage xgb      : Tuned XGBRegressor with causal OOF `m1_xgb_prob`, fold-internal
                     Platt-calibrated `breach_prob_90d`, Winsorized Duan smearing,
                     blind Year 6 inference, and TreeSHAP (global + top-10 waterfalls).
  --stage all      : Runs both stages sequentially (default).
"""

from __future__ import annotations

import argparse
import json
import time

import joblib
import numpy as np
import pandas as pd
import shap
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (
    brier_score_loss,
    f1_score,
    mean_absolute_error,
    precision_score,
    recall_score,
    roc_auc_score,
    root_mean_squared_error,
)
from sklearn.model_selection import KFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
import xgboost as xgb

try:
    from src.ml_pipeline.data_prep import get_ml_artifacts_dir
except ImportError:
    from data_prep import get_ml_artifacts_dir

KEY_COLS = ["orig_row_id", "vehicle_id", "order_id"]

NUMERIC_ATD_FEATURES = [
    "model_year_num",
    "po_price_k",
    "sku_pull_rate_90d",
    "sku_alloc_rate_90d",
    "sku_weekly_cv_90d",
    "sku_soh_at_atd",
    "vessel_late_rate_90d",
    "vessel_avg_delay_90d",
    "bl_batch_size",
    "voyage_batch_size",
    "planned_ocean_days",
    "atd_year",
    "atd_month_sin",
    "atd_month_cos",
    "is_y4_regime",
]

CATEGORICAL_ATD_FEATURES = [
    "model_family",
    "powertrain",
    "exterior_color",
    "sku_abc_class",
    "sku_xyz_class",
    "entry_hub_planned",
    "atd_quarter",
]

HIGH_CARD_TE_FEATURE = "sku_id"
ALL_ATD_RAW_FEATURES = NUMERIC_ATD_FEATURES + CATEGORICAL_ATD_FEATURES + [HIGH_CARD_TE_FEATURE]

FORBIDDEN_COLS = {
    "vessel_ata_date_dt", "gate_in_date_dt", "gate_out_date_dt", "allocation_date_dt",
    "delivery_clean_dt", "so_create_dt", "eta_delay_days", "vessel_was_late",
    "actual_hub_arrived", "port_mismatch", "actual_ocean_days", "order_age_at_ata_days",
    "order_existed_at_ata", "market_region", "dealer_volume_12m", "pull_label",
    "wh_dwell_days", "log_wh_dwell", "breach_90d", "customer_wait_days", "log_customer_wait",
}


def compute_weighted_te_map(sku: np.ndarray, y: np.ndarray, w: np.ndarray, smoothing: float = 20.0):
    w_sum = float(w.sum())
    prior = float((y * w).sum() / w_sum) if w_sum > 0 else float(np.mean(y))
    s_sku = pd.Series(sku)
    grp_w = pd.Series(w).groupby(s_sku, sort=False).sum()
    grp_wy = pd.Series(y * w).groupby(s_sku, sort=False).sum()
    return ((grp_wy + smoothing * prior) / (grp_w + smoothing)).to_dict(), prior


def fold_internal_target_encode(tr_sku, tr_y, tr_w, va_sku=None, smoothing: float = 20.0, n_splits: int = 5):
    kf = KFold(n_splits=n_splits, shuffle=False)
    tr_te = np.empty(len(tr_sku), dtype=np.float64)
    for ti, vi in kf.split(tr_sku):
        enc, pr = compute_weighted_te_map(tr_sku[ti], tr_y[ti], tr_w[ti], smoothing=smoothing)
        tr_te[vi] = pd.Series(tr_sku[vi]).map(enc).fillna(pr).to_numpy(dtype=np.float64)
    full_enc, full_prior = compute_weighted_te_map(tr_sku, tr_y, tr_w, smoothing=smoothing)
    va_te = pd.Series(va_sku).map(full_enc).fillna(full_prior).to_numpy(dtype=np.float64) if va_sku is not None else None
    return tr_te, va_te, full_enc, full_prior


def evaluate_dwell_predictions(y_log_true, y_days_true, y_log_pred, sample_weight=None, breach_prob=None, prob_thr=0.50, duan_factor=None):
    y_days_pred = np.clip(np.expm1(y_log_pred), 0.0, None)
    b_true = (y_days_true > 90.0).astype(int)
    b_pred = (y_days_pred > 90.0).astype(int)
    within_10 = (np.abs(y_days_true - y_days_pred) <= 10.0).astype(float)
    out = {
        "n": int(len(y_log_true)),
        "breach_base_rate": float(np.mean(b_true) if sample_weight is None else np.average(b_true, weights=sample_weight)),
        "log_rmse": float(root_mean_squared_error(y_log_true, y_log_pred, sample_weight=sample_weight)),
        "days_mae": float(mean_absolute_error(y_days_true, y_days_pred, sample_weight=sample_weight)),
        "within_10d_pct": float((np.mean(within_10) if sample_weight is None else np.average(within_10, weights=sample_weight)) * 100.0),
        "breach_roc_auc": float(roc_auc_score(b_true, y_days_pred, sample_weight=sample_weight)),
        "breach_precision": float(precision_score(b_true, b_pred, sample_weight=sample_weight, zero_division=0)),
        "breach_recall": float(recall_score(b_true, b_pred, sample_weight=sample_weight, zero_division=0)),
        "breach_f1": float(f1_score(b_true, b_pred, sample_weight=sample_weight, zero_division=0)),
    }
    if duan_factor is not None:
        y_duan = np.clip(duan_factor * np.exp(y_log_pred) - 1.0, 0.0, None)
        out["duan_days_mae"] = float(mean_absolute_error(y_days_true, y_duan, sample_weight=sample_weight))
    if breach_prob is not None:
        out["breach_prob_brier"] = float(brier_score_loss(b_true, breach_prob, sample_weight=sample_weight))
        out["breach_prob_roc_auc"] = float(roc_auc_score(b_true, breach_prob, sample_weight=sample_weight))
        b_opt = (breach_prob >= prob_thr).astype(int)
        out["breach_opt_f1"] = float(f1_score(b_true, b_opt, sample_weight=sample_weight, zero_division=0))
    return out


def build_ridge_preprocessor(num_cols, cat_cols):
    return ColumnTransformer(
        transformers=[
            ("num", Pipeline([("imputer", SimpleImputer(strategy="median", add_indicator=True)), ("scaler", StandardScaler())]), num_cols),
            ("cat", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=10), cat_cols),
        ],
        remainder="drop",
    )


def prepare_xgb_frames(tr, va, feature_cols, cat_cols):
    X_tr, X_va, cat_levels = tr[feature_cols].copy(), va[feature_cols].copy(), {}
    for c in cat_cols:
        cats = sorted(tr[c].astype(str).unique().tolist())
        cat_levels[c] = cats
        X_tr[c] = pd.Categorical(tr[c].astype(str), categories=cats)
        va_s = va[c].astype(str)
        X_va[c] = pd.Categorical(va_s.where(va_s.isin(cats), other=np.nan), categories=cats)
    return X_tr, X_va, cat_levels


def apply_xgb_cat_levels(df, feature_cols, cat_levels):
    X = df[feature_cols].copy()
    for c, cats in cat_levels.items():
        s = df[c].astype(str)
        X[c] = pd.Categorical(s.where(s.isin(cats), other=np.nan), categories=cats)
    return X


def load_train_dwell(art_dir):
    df = pd.read_parquet(art_dir / "train_y1_y5.parquet")
    df = df[df["wh_dwell_days"].notna()].copy().reset_index(drop=True)
    df["atd_quarter"] = df["atd_quarter"].astype(str)
    for col in CATEGORICAL_ATD_FEATURES + [HIGH_CARD_TE_FEATURE]:
        df[col] = df[col].astype(str)
    return df


def run_baseline_stage(alpha: float = 10.0, te_smoothing: float = 20.0) -> dict:
    t0 = time.perf_counter()
    art_dir = get_ml_artifacts_dir()
    m3_dir = art_dir / "model3"
    m3_dir.mkdir(parents=True, exist_ok=True)
    assert not (set(ALL_ATD_RAW_FEATURES) & FORBIDDEN_COLS)

    df = load_train_dwell(art_dir)
    num_cols_te = NUMERIC_ATD_FEATURES + ["sku_id_te"]
    all_cols = num_cols_te + CATEGORICAL_ATD_FEATURES
    fold_metrics, oof_frames = {}, []

    for fold in [1, 2, 3]:
        tr, va = df[df["wf_val_fold"] < fold].copy(), df[df["wf_val_fold"] == fold].copy()
        tr["sku_id_te"], va["sku_id_te"], _, _ = fold_internal_target_encode(
            tr["sku_id"].to_numpy(), tr["log_wh_dwell"].to_numpy(), tr["sample_weight"].to_numpy(), va["sku_id"].to_numpy(), smoothing=te_smoothing
        )
        pre = build_ridge_preprocessor(num_cols_te, CATEGORICAL_ATD_FEATURES)
        reg = Ridge(alpha=alpha, random_state=42)
        reg.fit(pre.fit_transform(tr[all_cols]), tr["log_wh_dwell"].to_numpy(), sample_weight=tr["sample_weight"].to_numpy())
        p_log = reg.predict(pre.transform(va[all_cols]))
        fold_metrics[f"fold_{fold}"] = evaluate_dwell_predictions(va["log_wh_dwell"].to_numpy(), va["wh_dwell_days"].to_numpy(), p_log)
        oof_frames.append(pd.DataFrame({"orig_row_id": va["orig_row_id"].to_numpy(), "wf_val_fold": va["wf_val_fold"].to_numpy(), "sample_weight": va["sample_weight"].to_numpy(), "wh_dwell_days": va["wh_dwell_days"].to_numpy(), "log_wh_dwell": va["log_wh_dwell"].to_numpy(), "m3_baseline_pred_log": p_log, "m3_baseline_pred_days": np.clip(np.expm1(p_log), 0.0, None)}))

    oof_df = pd.concat(oof_frames, ignore_index=True)
    full_tr = df.copy()
    full_tr["sku_id_te"], _, sku_te_map, sku_te_prior = fold_internal_target_encode(
        full_tr["sku_id"].to_numpy(), full_tr["log_wh_dwell"].to_numpy(), full_tr["sample_weight"].to_numpy(), smoothing=te_smoothing
    )
    full_pre = build_ridge_preprocessor(num_cols_te, CATEGORICAL_ATD_FEATURES)
    full_reg = Ridge(alpha=alpha, random_state=42)
    full_reg.fit(full_pre.fit_transform(full_tr[all_cols]), full_tr["log_wh_dwell"].to_numpy(), sample_weight=full_tr["sample_weight"].to_numpy())

    joblib.dump({"preprocessor": full_pre, "regressor": full_reg, "sku_te_map": sku_te_map, "sku_te_prior": sku_te_prior, "num_cols_with_te": num_cols_te, "cat_cols": CATEGORICAL_ATD_FEATURES}, m3_dir / "baseline_ridge_artifact.joblib")
    oof_df.to_parquet(m3_dir / "baseline_oof_predictions.parquet", index=False)

    summary = {
        "folds": fold_metrics,
        "pooled_oof_weighted": evaluate_dwell_predictions(oof_df["log_wh_dwell"].to_numpy(), oof_df["wh_dwell_days"].to_numpy(), oof_df["m3_baseline_pred_log"].to_numpy(), oof_df["sample_weight"].to_numpy()),
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
    }
    with open(m3_dir / "baseline_cv_metrics.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"[OK] Model 3 Ridge baseline done in {summary['elapsed_seconds']}s | wPool logRMSE={summary['pooled_oof_weighted']['log_rmse']:.4f}")
    return summary


def run_xgb_stage(te_smoothing: float = 30.0) -> dict:
    t0 = time.perf_counter()
    art_dir = get_ml_artifacts_dir()
    m3_dir = art_dir / "model3"
    m3_dir.mkdir(parents=True, exist_ok=True)

    df = load_train_dwell(art_dir)
    m1_preds = pd.read_parquet(art_dir / "m1_predictions.parquet")
    df = df.merge(
        m1_preds[m1_preds["split"] == "train"][["orig_row_id", "m1_xgb_prob"]].rename(columns={"m1_xgb_prob": "m1_pull_probability"}),
        on="orig_row_id",
        how="left",
        validate="one_to_one",
    )

    num_cols_xgb = NUMERIC_ATD_FEATURES + ["sku_id_te", "m1_pull_probability"]
    feature_cols_xgb = num_cols_xgb + CATEGORICAL_ATD_FEATURES

    candidates = [
        {"name": "d6_lr03_n450_mcw30_l10", "params": {"max_depth": 6, "learning_rate": 0.03, "n_estimators": 450, "min_child_weight": 30, "subsample": 0.8, "colsample_bytree": 0.8, "reg_lambda": 10.0}},
        {"name": "d6_lr03_n500_mcw45_l20", "params": {"max_depth": 6, "learning_rate": 0.03, "n_estimators": 500, "min_child_weight": 45, "subsample": 0.8, "colsample_bytree": 0.75, "reg_lambda": 20.0}},
        {"name": "d7_lr02_n550_mcw40_l15", "params": {"max_depth": 7, "learning_rate": 0.02, "n_estimators": 550, "min_child_weight": 40, "subsample": 0.8, "colsample_bytree": 0.75, "reg_lambda": 15.0}},
    ]

    best_name, best_params, best_score, best_raw_oof = "", {}, float("inf"), {}
    for cand in candidates:
        oof_y, oof_p, oof_d, oof_w, fold_preds = [], [], [], [], {}
        for fold in [1, 2, 3]:
            tr, va = df[df["wf_val_fold"] < fold].copy(), df[df["wf_val_fold"] == fold].copy()
            tr["sku_id_te"], va["sku_id_te"], _, _ = fold_internal_target_encode(
                tr["sku_id"].to_numpy(), tr["log_wh_dwell"].to_numpy(), tr["sample_weight"].to_numpy(), va["sku_id"].to_numpy(), smoothing=te_smoothing
            )
            X_tr, X_va, _ = prepare_xgb_frames(tr, va, feature_cols_xgb, CATEGORICAL_ATD_FEATURES)
            mod = xgb.XGBRegressor(objective="reg:squarederror", tree_method="hist", enable_categorical=True, random_state=42, n_jobs=-1, **cand["params"])
            mod.fit(X_tr, tr["log_wh_dwell"].to_numpy(), sample_weight=tr["sample_weight"].to_numpy())
            p_log = mod.predict(X_va)
            fold_preds[fold] = p_log
            oof_y.append(va["log_wh_dwell"].to_numpy())
            oof_p.append(p_log)
            oof_d.append(va["wh_dwell_days"].to_numpy())
            oof_w.append(va["sample_weight"].to_numpy())
        pw = evaluate_dwell_predictions(np.concatenate(oof_y), np.concatenate(oof_d), np.concatenate(oof_p), np.concatenate(oof_w))
        if pw["log_rmse"] < best_score:
            best_score, best_name, best_params, best_raw_oof = pw["log_rmse"], cand["name"], cand["params"], fold_preds

    # Fold-internal Platt calibration & Winsorized Duan smearing
    oof_cal_frames = []
    for fold in [1, 2, 3]:
        tr, va = df[df["wf_val_fold"] < fold].copy(), df[df["wf_val_fold"] == fold].copy()
        tr["sku_id_te"], va["sku_id_te"], _, _ = fold_internal_target_encode(
            tr["sku_id"].to_numpy(), tr["log_wh_dwell"].to_numpy(), tr["sample_weight"].to_numpy(), va["sku_id"].to_numpy(), smoothing=te_smoothing
        )
        X_tr, _, _ = prepare_xgb_frames(tr, va, feature_cols_xgb, CATEGORICAL_ATD_FEATURES)
        kf = KFold(n_splits=5, shuffle=False)
        tr_oof_log = np.empty(len(tr), dtype=np.float64)
        for ti, vi in kf.split(X_tr):
            m_in = xgb.XGBRegressor(objective="reg:squarederror", tree_method="hist", enable_categorical=True, random_state=42, n_jobs=-1, **best_params)
            m_in.fit(X_tr.iloc[ti], tr["log_wh_dwell"].iloc[ti].to_numpy(), sample_weight=tr["sample_weight"].iloc[ti].to_numpy())
            tr_oof_log[vi] = m_in.predict(X_tr.iloc[vi])
        platt = LogisticRegression()
        platt.fit(tr_oof_log.reshape(-1, 1), (tr["wh_dwell_days"].to_numpy() > 90.0).astype(int), sample_weight=tr["sample_weight"].to_numpy())
        res = np.clip(tr["log_wh_dwell"].to_numpy() - tr_oof_log, -5.0, float(np.quantile(tr["log_wh_dwell"].to_numpy() - tr_oof_log, 0.995)))
        duan = float(np.average(np.exp(res), weights=tr["sample_weight"].to_numpy()))
        vp = best_raw_oof[fold]
        oof_cal_frames.append(pd.DataFrame({
            "orig_row_id": va["orig_row_id"].to_numpy(),
            "wf_val_fold": va["wf_val_fold"].to_numpy(),
            "sample_weight": va["sample_weight"].to_numpy(),
            "wh_dwell_days": va["wh_dwell_days"].to_numpy(),
            "log_wh_dwell": va["log_wh_dwell"].to_numpy(),
            "breach_90d": va["breach_90d"].to_numpy(),
            "m3_xgb_pred_log": vp,
            "m3_xgb_pred_days": np.clip(np.expm1(vp), 0.0, None),
            "m3_xgb_duan_days": np.clip(duan * np.exp(vp) - 1.0, 0.0, None),
            "breach_prob_90d": platt.predict_proba(vp.reshape(-1, 1))[:, 1],
        }))
    oof_df = pd.concat(oof_cal_frames, ignore_index=True)

    # Fit final model + final Platt calibrator + Duan smearing on all Years 1-5
    full_tr = df.copy()
    full_tr["sku_id_te"], _, sku_te_map, sku_te_prior = fold_internal_target_encode(
        full_tr["sku_id"].to_numpy(), full_tr["log_wh_dwell"].to_numpy(), full_tr["sample_weight"].to_numpy(), smoothing=te_smoothing
    )
    X_full, _, cat_levels = prepare_xgb_frames(full_tr, full_tr, feature_cols_xgb, CATEGORICAL_ATD_FEATURES)
    kf_final = KFold(n_splits=5, shuffle=False)
    full_oof_log = np.empty(len(full_tr), dtype=np.float64)
    for ti, vi in kf_final.split(X_full):
        m_in = xgb.XGBRegressor(objective="reg:squarederror", tree_method="hist", enable_categorical=True, random_state=42, n_jobs=-1, **best_params)
        m_in.fit(X_full.iloc[ti], full_tr["log_wh_dwell"].iloc[ti].to_numpy(), sample_weight=full_tr["sample_weight"].iloc[ti].to_numpy())
        full_oof_log[vi] = m_in.predict(X_full.iloc[vi])

    final_platt = LogisticRegression()
    final_platt.fit(full_oof_log.reshape(-1, 1), (full_tr["wh_dwell_days"].to_numpy() > 90.0).astype(int), sample_weight=full_tr["sample_weight"].to_numpy())
    final_res = full_tr["log_wh_dwell"].to_numpy() - full_oof_log
    final_duan = float(np.average(np.exp(np.clip(final_res, -5.0, float(np.quantile(final_res, 0.995)))), weights=full_tr["sample_weight"].to_numpy()))

    final_xgb = xgb.XGBRegressor(objective="reg:squarederror", tree_method="hist", enable_categorical=True, random_state=42, n_jobs=-1, **best_params)
    final_xgb.fit(X_full, full_tr["log_wh_dwell"].to_numpy(), sample_weight=full_tr["sample_weight"].to_numpy())

    # Blind Year 6 inference (NEVER reads Year 6 targets)
    val26 = pd.read_parquet(art_dir / "val_y6.parquet", columns=KEY_COLS + ["wf_val_fold"] + ALL_ATD_RAW_FEATURES)
    val26["atd_quarter"] = val26["atd_quarter"].astype(str)
    for col in CATEGORICAL_ATD_FEATURES + [HIGH_CARD_TE_FEATURE]:
        val26[col] = val26[col].astype(str)
    val26 = val26.merge(
        m1_preds[m1_preds["split"] == "val_y6"][["orig_row_id", "m1_xgb_prob"]].rename(columns={"m1_xgb_prob": "m1_pull_probability"}),
        on="orig_row_id",
        how="left",
        validate="one_to_one",
    )
    val26["sku_id_te"] = pd.Series(val26["sku_id"]).map(sku_te_map).fillna(sku_te_prior).to_numpy(dtype=np.float64)
    X_val26 = apply_xgb_cat_levels(val26, feature_cols_xgb, cat_levels)

    val26_pred_log = final_xgb.predict(X_val26)
    val26_pred_days = np.clip(np.expm1(val26_pred_log), 0.0, None)
    val26_duan_days = np.clip(final_duan * np.exp(val26_pred_log) - 1.0, 0.0, None)
    val26_breach_prob = final_platt.predict_proba(val26_pred_log.reshape(-1, 1))[:, 1]

    ridge_art = joblib.load(m3_dir / "baseline_ridge_artifact.joblib")
    val26_r = val26.copy()
    val26_r["sku_id_te"] = pd.Series(val26_r["sku_id"]).map(ridge_art["sku_te_map"]).fillna(ridge_art["sku_te_prior"]).to_numpy(dtype=np.float64)
    val26_lin_log = ridge_art["regressor"].predict(ridge_art["preprocessor"].transform(val26_r[ridge_art["num_cols_with_te"] + ridge_art["cat_cols"]]))
    val26_lin_days = np.clip(np.expm1(val26_lin_log), 0.0, None)

    # Exact TreeSHAP on blind Year 6 features
    contribs_y6 = final_xgb.get_booster().predict(xgb.DMatrix(X_val26, enable_categorical=True), pred_contribs=True)
    shap_y6 = contribs_y6[:, :-1]
    shap_base_y6 = float(contribs_y6[0, -1])
    mean_abs_y6 = np.abs(shap_y6).mean(axis=0)
    shap_summary_y6 = sorted([{"feature": f, "mean_abs_shap": float(v)} for f, v in zip(feature_cols_xgb, mean_abs_y6)], key=lambda x: -x["mean_abs_shap"])

    top10_waterfalls = []
    for rank, ridx in enumerate(np.argsort(-val26_pred_log)[:10], start=1):
        row_s = shap_y6[ridx]
        order = np.argsort(-np.abs(row_s))[:6]
        top10_waterfalls.append({
            "rank": rank,
            "orig_row_id": int(val26["orig_row_id"].iloc[ridx]),
            "sku_id": str(val26["sku_id"].iloc[ridx]),
            "model_family": str(val26["model_family"].iloc[ridx]),
            "powertrain": str(val26["powertrain"].iloc[ridx]),
            "m1_pull_probability": float(val26["m1_pull_probability"].iloc[ridx]),
            "m3_xgb_pred_days": float(val26_pred_days[ridx]),
            "breach_prob_90d": float(val26_breach_prob[ridx]),
            "top_shap_contributors": [{"feature": feature_cols_xgb[j], "shap_value": float(row_s[j])} for j in order],
        })

    # Save m3_predictions.parquet
    train_keys = pd.read_parquet(art_dir / "train_y1_y5.parquet", columns=KEY_COLS + ["wf_val_fold"])
    train_out = train_keys.merge(m1_preds[m1_preds["split"] == "train"][["orig_row_id", "m1_xgb_prob"]], on="orig_row_id", how="left")
    train_out["split"] = "train"
    lin_oof = pd.read_parquet(m3_dir / "baseline_oof_predictions.parquet", columns=["orig_row_id", "m3_baseline_pred_log", "m3_baseline_pred_days"]).rename(columns={"m3_baseline_pred_log": "m3_lin_pred_log", "m3_baseline_pred_days": "m3_lin_pred_days"})
    train_out = train_out.merge(lin_oof, on="orig_row_id", how="left")
    train_out = train_out.merge(oof_df[["orig_row_id", "m3_xgb_pred_log", "m3_xgb_pred_days", "m3_xgb_duan_days", "breach_prob_90d"]], on="orig_row_id", how="left")

    val_out = pd.DataFrame({
        "orig_row_id": val26["orig_row_id"].to_numpy(),
        "vehicle_id": val26["vehicle_id"].to_numpy(),
        "order_id": val26["order_id"].to_numpy(),
        "wf_val_fold": val26["wf_val_fold"].to_numpy(),
        "m1_xgb_prob": val26["m1_pull_probability"].to_numpy(),
        "split": "val_y6",
        "m3_lin_pred_log": val26_lin_log,
        "m3_lin_pred_days": val26_lin_days,
        "m3_xgb_pred_log": val26_pred_log,
        "m3_xgb_pred_days": val26_pred_days,
        "m3_xgb_duan_days": val26_duan_days,
        "breach_prob_90d": val26_breach_prob,
    })
    pd.concat([train_out, val_out], ignore_index=True).to_parquet(art_dir / "m3_predictions.parquet", index=False)

    joblib.dump({"model": final_xgb, "platt": final_platt, "duan": final_duan, "sku_te_map": sku_te_map, "sku_te_prior": sku_te_prior, "cat_levels": cat_levels}, m3_dir / "m3_xgb_final.joblib")
    with open(m3_dir / "m3_shap_summary.json", "w", encoding="utf-8") as f:
        json.dump({"val_y6_shap_base_value": shap_base_y6, "val_y6_top_features_mean_abs_shap": shap_summary_y6, "val_y6_top10_highest_breach_risk_waterfalls": top10_waterfalls}, f, indent=2)

    pooled_w = evaluate_dwell_predictions(oof_df["log_wh_dwell"].to_numpy(), oof_df["wh_dwell_days"].to_numpy(), oof_df["m3_xgb_pred_log"].to_numpy(), oof_df["sample_weight"].to_numpy(), oof_df["breach_prob_90d"].to_numpy())
    summary = {"best_candidate": best_name, "best_params": best_params, "final_duan_factor": final_duan, "pooled_oof_weighted": pooled_w, "elapsed_seconds": round(time.perf_counter() - t0, 2)}
    with open(m3_dir / "xgb_cv_metrics.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"[OK] Model 3 XGBoost done in {summary['elapsed_seconds']}s | wPool logRMSE={pooled_w['log_rmse']:.4f} | Breach AUC={pooled_w['breach_prob_roc_auc']:.4f}")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=["baseline", "xgb", "all"], default="all")
    args = parser.parse_args()
    if args.stage in ("baseline", "all"):
        run_baseline_stage()
    if args.stage in ("xgb", "all"):
        run_xgb_stage()


if __name__ == "__main__":
    main()
