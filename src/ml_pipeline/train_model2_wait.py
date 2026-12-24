"""Phase 2 & 3 — Model 2: Pull Customer Wait Time Predictor at Vessel Arrival (ATA).

Trains Walk-Forward CV (Folds 1-3) for Ridge Regression baseline and Tuned
XGBoost Regressor predicting `log1p(customer_wait_days)` for Pull vehicles
strictly using features available at ATA (plus Model 1 OOF Pull probability),
generates blind Year 6 predictions, and computes TreeSHAP attribution.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import joblib
import numpy as np
import pandas as pd
import shap
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, root_mean_squared_error
from sklearn.model_selection import KFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
import xgboost as xgb

try:
    from src.ml_pipeline.data_prep import get_ml_artifacts_dir
except ImportError:
    from data_prep import get_ml_artifacts_dir

KEY_COLS = ["orig_row_id", "vehicle_id", "order_id"]

CAT_COLS = [
    "model_family",
    "powertrain",
    "exterior_color",
    "sku_abc_class",
    "sku_xyz_class",
    "entry_hub_planned",
    "atd_quarter",
    "actual_hub_arrived",
    "market_region",
]

NUM_RAW_COLS = [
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
    "eta_delay_days",
    "vessel_was_late",
    "port_mismatch",
    "actual_ocean_days",
    "order_age_at_ata_days",
    "order_existed_at_ata",
    "dealer_volume_12m",
    "m1_xgb_prob",
]

RAW_DATA_COLS_NEEDED = CAT_COLS + ["sku_id"] + [c for c in NUM_RAW_COLS if c != "m1_xgb_prob"]
ALL_M2_FEATURES = CAT_COLS + ["sku_id"] + NUM_RAW_COLS
NUMERIC_WITH_TE = NUM_RAW_COLS + ["sku_id_te"]
FEATURE_ORDER_XGB = NUMERIC_WITH_TE + CAT_COLS

FORBIDDEN_LEAKAGE_COLS = {
    "gate_in_date_dt", "gate_out_date_dt", "allocation_date_dt", "delivery_clean_dt", "so_create_dt",
    "pull_label", "wh_dwell_days", "log_wh_dwell", "breach_90d", "customer_wait_days", "log_customer_wait",
}

XGB_CANDIDATES = [
    {"name": "d4_lr05_n350_mcw20_l10_sm20", "smoothing": 20.0, "params": {"max_depth": 4, "learning_rate": 0.05, "n_estimators": 350, "min_child_weight": 20, "subsample": 0.8, "colsample_bytree": 0.8, "reg_lambda": 10.0}},
    {"name": "d5_lr03_n450_mcw20_l10_sm20", "smoothing": 20.0, "params": {"max_depth": 5, "learning_rate": 0.03, "n_estimators": 450, "min_child_weight": 20, "subsample": 0.8, "colsample_bytree": 0.8, "reg_lambda": 10.0}},
    {"name": "d6_lr03_n450_mcw25_l15_sm25", "smoothing": 25.0, "params": {"max_depth": 6, "learning_rate": 0.03, "n_estimators": 450, "min_child_weight": 25, "subsample": 0.8, "colsample_bytree": 0.8, "reg_lambda": 15.0}},
]


class WeightedOOFRegressionTargetEncoder:
    def __init__(self, smoothing: float = 20.0, n_splits: int = 5):
        self.smoothing, self.n_splits = smoothing, n_splits
        self.prior_, self.mapping_ = 0.0, {}

    @staticmethod
    def _fit_mapping(keys: pd.Series, y: np.ndarray, w: np.ndarray, smoothing: float):
        w_sum = float(w.sum())
        prior = float((w * y).sum() / w_sum) if w_sum > 0 else float(np.mean(y))
        tmp = pd.DataFrame({"k": keys.astype(str).to_numpy(), "w": w, "wy": w * y})
        grp = tmp.groupby("k", sort=False).sum()
        return prior, ((grp["wy"] + smoothing * prior) / (grp["w"] + smoothing)).to_dict()

    def fit_transform(self, keys: pd.Series, y: np.ndarray, w: np.ndarray) -> np.ndarray:
        self.prior_, self.mapping_ = self._fit_mapping(keys, y, w, self.smoothing)
        out = np.full(len(keys), self.prior_, dtype=np.float64)
        n_eff = min(self.n_splits, len(keys))
        if n_eff < 2:
            return out
        kf = KFold(n_splits=n_eff, shuffle=False)
        ks = keys.astype(str).reset_index(drop=True)
        for tr_i, va_i in kf.split(ks):
            p_k, m_k = self._fit_mapping(ks.iloc[tr_i], y[tr_i], w[tr_i], self.smoothing)
            out[va_i] = ks.iloc[va_i].map(m_k).fillna(p_k).to_numpy(dtype=np.float64)
        return out

    def transform(self, keys: pd.Series) -> np.ndarray:
        return keys.astype(str).map(self.mapping_).fillna(self.prior_).to_numpy(dtype=np.float64)


def prepare_frame(df: pd.DataFrame, sku_te: np.ndarray) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    for col in NUM_RAW_COLS:
        out[col] = pd.to_numeric(df[col], errors="coerce").astype(np.float64)
    out["sku_id_te"] = sku_te.astype(np.float64)
    for col in CAT_COLS:
        out[col] = df[col].astype(str)
    return out[FEATURE_ORDER_XGB]


def encode_xgb_categories(X_tr: pd.DataFrame, X_ev: pd.DataFrame | None = None):
    cat_categories: dict[str, pd.Index] = {}
    X_tr = X_tr.copy()
    X_ev_out = X_ev.copy() if X_ev is not None else None
    for col in CAT_COLS:
        cats = pd.Index(sorted(X_tr[col].unique())).union(pd.Index(["__UNK__"]))
        cat_categories[col] = cats
        X_tr[col] = pd.Categorical(X_tr[col], categories=cats)
        if X_ev_out is not None:
            X_ev_out[col] = pd.Categorical(np.where(X_ev_out[col].isin(cats), X_ev_out[col], "__UNK__"), categories=cats)
    return X_tr, X_ev_out, cat_categories


def apply_xgb_categories(X: pd.DataFrame, cat_categories: dict[str, pd.Index]) -> pd.DataFrame:
    X_out = X.copy()
    for col, cats in cat_categories.items():
        X_out[col] = pd.Categorical(np.where(X_out[col].isin(cats), X_out[col], "__UNK__"), categories=cats)
    return X_out


def build_ridge_preprocessor() -> ColumnTransformer:
    return ColumnTransformer(
        transformers=[
            ("num", Pipeline([("imputer", SimpleImputer(strategy="median", add_indicator=True)), ("scaler", StandardScaler())]), NUMERIC_WITH_TE),
            ("cat", Pipeline([("imputer", SimpleImputer(strategy="most_frequent")), ("ohe", OneHotEncoder(handle_unknown="ignore", min_frequency=10, sparse_output=False))]), CAT_COLS),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )


def compute_wait_metrics(y_log_true, y_days_true, y_log_pred, sample_weight=None) -> dict:
    y_days_pred = np.clip(np.expm1(y_log_pred), 0.0, None)
    abs_err = np.abs(y_days_true - y_days_pred)
    w7, w14 = (abs_err <= 7.0).astype(float), (abs_err <= 14.0).astype(float)
    return {
        "n": int(len(y_log_true)),
        "log_rmse": float(root_mean_squared_error(y_log_true, y_log_pred, sample_weight=sample_weight)),
        "days_mae": float(mean_absolute_error(y_days_true, y_days_pred, sample_weight=sample_weight)),
        "within_7d_pct": float((np.mean(w7) if sample_weight is None else np.average(w7, weights=sample_weight)) * 100.0),
        "within_14d_pct": float((np.mean(w14) if sample_weight is None else np.average(w14, weights=sample_weight)) * 100.0),
    }


def fit_ridge(train_df, eval_df=None, alpha=10.0, smoothing=20.0):
    y_tr, w_tr = train_df["log_customer_wait"].to_numpy(dtype=np.float64), train_df["sample_weight"].to_numpy(dtype=np.float64)
    te = WeightedOOFRegressionTargetEncoder(smoothing=smoothing, n_splits=5)
    pipe = Pipeline([("prep", build_ridge_preprocessor()), ("reg", Ridge(alpha=alpha, random_state=42))])
    pipe.fit(prepare_frame(train_df, te.fit_transform(train_df["sku_id"], y_tr, w_tr)), y_tr, reg__sample_weight=w_tr)
    pred_ev = pipe.predict(prepare_frame(eval_df, te.transform(eval_df["sku_id"]))) if eval_df is not None else None
    return pred_ev, pipe, te


def fit_xgb(train_df, eval_df, params, smoothing=20.0):
    y_tr, w_tr = train_df["log_customer_wait"].to_numpy(dtype=np.float64), train_df["sample_weight"].to_numpy(dtype=np.float64)
    te = WeightedOOFRegressionTargetEncoder(smoothing=smoothing, n_splits=5)
    X_tr_raw = prepare_frame(train_df, te.fit_transform(train_df["sku_id"], y_tr, w_tr))
    X_ev_raw = prepare_frame(eval_df, te.transform(eval_df["sku_id"])) if eval_df is not None else None
    X_tr, X_ev, cat_cats = encode_xgb_categories(X_tr_raw, X_ev_raw)
    model = xgb.XGBRegressor(objective="reg:squarederror", eval_metric="rmse", tree_method="hist", enable_categorical=True, n_jobs=-1, random_state=42, **params)
    model.fit(X_tr, y_tr, sample_weight=w_tr, verbose=False)
    pred_ev = model.predict(X_ev) if X_ev is not None else None
    return pred_ev, model, te, cat_cats


def evaluate_cv(df: pd.DataFrame, model_type: str, alpha: float = 10.0, params: dict | None = None, smoothing: float = 20.0):
    per_fold_all, per_fold_tp = {}, {}
    oof_mask = df["wf_val_fold"].isin([1, 2, 3]).to_numpy()
    oof_pred = np.full(len(df), np.nan, dtype=np.float64)
    for k in [1, 2, 3]:
        tr_df, va_df = df[df["wf_val_fold"] < k], df[df["wf_val_fold"] == k]
        pred = fit_ridge(tr_df, va_df, alpha=alpha, smoothing=smoothing)[0] if model_type == "ridge" else fit_xgb(tr_df, va_df, params or {}, smoothing=smoothing)[0]
        oof_pred[df["wf_val_fold"].to_numpy() == k] = pred
        yl, yd = va_df["log_customer_wait"].to_numpy(dtype=np.float64), va_df["customer_wait_days"].to_numpy(dtype=np.float64)
        per_fold_all[f"fold_{k}"] = compute_wait_metrics(yl, yd, pred)
        tp = (va_df["m1_pred_label"] == 1).to_numpy()
        per_fold_tp[f"fold_{k}"] = compute_wait_metrics(yl[tp], yd[tp], pred[tp]) if tp.any() else {"n": 0, "log_rmse": None, "days_mae": None}
    yl_o, yd_o, w_o, p_o = df.loc[oof_mask, "log_customer_wait"].to_numpy(dtype=np.float64), df.loc[oof_mask, "customer_wait_days"].to_numpy(dtype=np.float64), df.loc[oof_mask, "sample_weight"].to_numpy(dtype=np.float64), oof_pred[oof_mask]
    return {
        "all_pull": {"per_fold": per_fold_all, "pooled_unweighted": compute_wait_metrics(yl_o, yd_o, p_o), "pooled_weighted": compute_wait_metrics(yl_o, yd_o, p_o, w_o)},
        "m1_tp_pull": {"per_fold": per_fold_tp},
    }, oof_pred, oof_mask


def compute_shap_summary(df, final_xgb, final_te, cat_cats, n_sample: int = 4000):
    rng = np.random.default_rng(42)
    idx = rng.choice(df.index.to_numpy(), size=min(n_sample, len(df)), replace=False)
    samp_df = df.loc[idx].copy()
    X_samp = apply_xgb_categories(prepare_frame(samp_df, final_te.transform(samp_df["sku_id"])), cat_cats)
    shap_vals = np.asarray(shap.TreeExplainer(final_xgb).shap_values(X_samp), dtype=np.float64)
    mean_abs = np.mean(np.abs(shap_vals), axis=0)
    mean_signed = np.mean(shap_vals, axis=0)
    top_features = [{"feature": FEATURE_ORDER_XGB[j], "mean_abs_shap": float(mean_abs[j]), "mean_shap": float(mean_signed[j])} for j in np.argsort(-mean_abs)]
    return {"n_sample": int(len(samp_df)), "top_features": top_features}


def main() -> dict:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=["cv", "full"], default="full")
    args = parser.parse_args()

    t0 = time.perf_counter()
    assert not (set(ALL_M2_FEATURES) & FORBIDDEN_LEAKAGE_COLS)
    art_dir = get_ml_artifacts_dir()
    m2_dir = art_dir / "model2"
    m2_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_parquet(art_dir / "train_y1_y5.parquet")
    m1 = pd.read_parquet(art_dir / "m1_predictions.parquet")
    m1_tr = m1[m1["split"] == "train"][["orig_row_id", "m1_logit_prob", "m1_xgb_prob", "m1_pred_label"]]
    df = df.merge(m1_tr, on="orig_row_id", how="left", validate="one_to_one")
    pull_df = df[(df["pull_label"] == 1) & (df["customer_wait_days"].notna())].copy().reset_index(drop=True)

    best_alpha, best_ridge_score, best_ridge_res, best_ridge_oof = 10.0, float("inf"), None, None
    for alpha in [1.0, 10.0, 50.0]:
        res, oof_log, _ = evaluate_cv(pull_df, "ridge", alpha=alpha)
        score = 0.5 * res["all_pull"]["pooled_weighted"]["log_rmse"] + 0.5 * res["all_pull"]["per_fold"]["fold_3"]["log_rmse"]
        if score < best_ridge_score:
            best_alpha, best_ridge_score, best_ridge_res, best_ridge_oof = alpha, score, res, oof_log

    best_cand, best_xgb_score, best_xgb_res, best_xgb_oof = None, float("inf"), None, None
    for cand in XGB_CANDIDATES:
        res, oof_log, _ = evaluate_cv(pull_df, "xgb", params=cand["params"], smoothing=cand["smoothing"])
        score = 0.5 * res["all_pull"]["pooled_weighted"]["log_rmse"] + 0.5 * res["all_pull"]["per_fold"]["fold_3"]["log_rmse"]
        if score < best_xgb_score:
            best_cand, best_xgb_score, best_xgb_res, best_xgb_oof = cand, score, res, oof_log

    if args.stage == "cv":
        return {"selected": best_cand["name"], "score": best_xgb_score}

    oof_mask = pull_df["wf_val_fold"].isin([1, 2, 3]).to_numpy()
    train_preds = pull_df[KEY_COLS + ["wf_val_fold", "m1_logit_prob", "m1_xgb_prob", "m1_pred_label"]].copy()
    train_preds["split"] = "train"
    train_preds["m2_oof_source"] = np.where(oof_mask, "wf_fold_" + pull_df["wf_val_fold"].astype(str), "wf_fold_0_excluded")
    train_preds["m2_lin_pred_log"] = best_ridge_oof
    train_preds["m2_lin_pred_days"] = np.where(np.isnan(best_ridge_oof), np.nan, np.clip(np.expm1(best_ridge_oof), 0.0, None))
    train_preds["m2_xgb_pred_log"] = best_xgb_oof
    train_preds["m2_xgb_pred_days"] = np.where(np.isnan(best_xgb_oof), np.nan, np.clip(np.expm1(best_xgb_oof), 0.0, None))

    _, final_ridge_pipe, final_ridge_te = fit_ridge(pull_df, None, alpha=best_alpha)
    _, final_xgb_model, final_xgb_te, final_cat_cats = fit_xgb(pull_df, None, best_cand["params"], smoothing=best_cand["smoothing"])

    val26 = pd.read_parquet(art_dir / "val_y6.parquet", columns=KEY_COLS + ["wf_val_fold"] + RAW_DATA_COLS_NEEDED)
    m1_v26 = m1[m1["split"] == "val_y6"][["orig_row_id", "m1_logit_prob", "m1_xgb_prob", "m1_pred_label"]]
    val26 = val26.merge(m1_v26, on="orig_row_id", how="left", validate="one_to_one")

    p26_lin = final_ridge_pipe.predict(prepare_frame(val26, final_ridge_te.transform(val26["sku_id"])))
    p26_xgb = final_xgb_model.predict(apply_xgb_categories(prepare_frame(val26, final_xgb_te.transform(val26["sku_id"])), final_cat_cats))

    val26_preds = val26[KEY_COLS + ["wf_val_fold", "m1_logit_prob", "m1_xgb_prob", "m1_pred_label"]].copy()
    val26_preds["split"] = "val_y6"
    val26_preds["m2_oof_source"] = "final_fit_y6"
    val26_preds["m2_lin_pred_log"] = p26_lin
    val26_preds["m2_lin_pred_days"] = np.clip(np.expm1(p26_lin), 0.0, None)
    val26_preds["m2_xgb_pred_log"] = p26_xgb
    val26_preds["m2_xgb_pred_days"] = np.clip(np.expm1(p26_xgb), 0.0, None)

    pd.concat([train_preds, val26_preds], ignore_index=True).to_parquet(art_dir / "m2_predictions.parquet", index=False)

    shap_summary = compute_shap_summary(pull_df, final_xgb_model, final_xgb_te, final_cat_cats)
    with open(m2_dir / "m2_shap_summary.json", "w", encoding="utf-8") as f:
        json.dump(shap_summary, f, indent=2)

    joblib.dump({"pipeline": final_ridge_pipe, "target_encoder": final_ridge_te, "alpha": best_alpha}, m2_dir / "m2_ridge_final.joblib")
    joblib.dump({"model": final_xgb_model, "target_encoder": final_xgb_te, "cat_categories": final_cat_cats}, m2_dir / "m2_xgb_final.joblib")

    cv_report = {
        "cohort": {"train_pull_valid_n": int(len(pull_df)), "val_y6_blind_rows_predicted": int(len(val26_preds))},
        "ridge_baseline_cv": {"alpha": best_alpha, **best_ridge_res},
        "selected_xgboost": {"name": best_cand["name"], "params": best_cand["params"], **best_xgb_res},
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
    }
    with open(m2_dir / "cv_metrics.json", "w", encoding="utf-8") as f:
        json.dump(cv_report, f, indent=2)

    print(
        f"[OK] Model 2 trained in {cv_report['elapsed_seconds']}s | "
        f"Pooled Weighted MAE: XGB={best_xgb_res['all_pull']['pooled_weighted']['days_mae']:.2f}d "
        f"vs Ridge={best_ridge_res['all_pull']['pooled_weighted']['days_mae']:.2f}d"
    )
    return cv_report


if __name__ == "__main__":
    main()
