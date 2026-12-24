"""Phase 2 & 3 — Model 1: Pull Demand Classifier at Vessel Departure (ATD).

Walk-Forward CV (Folds 1-3) for Logistic Regression baseline and Tuned XGBoost
Classifier with fold-internal smoothed OOF target encoding for `sku_id`,
precision-recall threshold selection, chronological sub-fold OOF predictions
for Years 1-2, blind Year 6 holdout predictions, and TreeSHAP attribution.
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
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold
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
]

ALL_ATD_COLS = CAT_COLS + ["sku_id"] + NUM_RAW_COLS
NUMERIC_WITH_TE = NUM_RAW_COLS + ["sku_id_te"]
FEATURE_ORDER_XGB = NUMERIC_WITH_TE + CAT_COLS

XGB_CANDIDATES = [
    {"name": "d5_lr05_n350_mcw25_l10_sm20", "smoothing": 20.0, "params": {"max_depth": 5, "learning_rate": 0.05, "n_estimators": 350, "min_child_weight": 25, "subsample": 0.8, "colsample_bytree": 0.8, "reg_lambda": 10.0, "scale_pos_weight": 1.0}},
    {"name": "d6_lr03_n450_mcw15_l10_sm30", "smoothing": 30.0, "params": {"max_depth": 6, "learning_rate": 0.03, "n_estimators": 450, "min_child_weight": 15, "subsample": 0.8, "colsample_bytree": 0.9, "reg_lambda": 10.0, "scale_pos_weight": 1.0}},
    {"name": "d7_lr03_n450_mcw20_l10_sm20", "smoothing": 20.0, "params": {"max_depth": 7, "learning_rate": 0.03, "n_estimators": 450, "min_child_weight": 20, "subsample": 0.8, "colsample_bytree": 0.85, "reg_lambda": 10.0, "scale_pos_weight": 1.0}},
]


class WeightedOOFTargetEncoder:
    def __init__(self, smoothing: float = 20.0, n_splits: int = 5, random_state: int = 42):
        self.smoothing = smoothing
        self.n_splits = n_splits
        self.random_state = random_state
        self.prior_: float = 0.5
        self.mapping_: dict[str, float] = {}

    @staticmethod
    def _fit_mapping(keys: pd.Series, y: np.ndarray, w: np.ndarray, smoothing: float) -> tuple[float, dict[str, float]]:
        w_sum = float(w.sum())
        prior = float((w * y).sum() / w_sum) if w_sum > 0 else float(y.mean())
        tmp = pd.DataFrame({"k": keys.astype(str).to_numpy(), "w": w, "wy": w * y})
        grp = tmp.groupby("k", sort=False).sum()
        te = (grp["wy"] + smoothing * prior) / (grp["w"] + smoothing)
        return prior, te.to_dict()

    def fit_transform(self, keys: pd.Series, y: np.ndarray, w: np.ndarray) -> np.ndarray:
        self.prior_, self.mapping_ = self._fit_mapping(keys, y, w, self.smoothing)
        out = np.full(len(keys), self.prior_, dtype=np.float64)
        n_eff = min(self.n_splits, int((y == 1).sum()), int((y == 0).sum()))
        if n_eff < 2:
            return out
        skf = StratifiedKFold(n_splits=n_eff, shuffle=True, random_state=self.random_state)
        keys_str = keys.astype(str).reset_index(drop=True)
        for tr_i, va_i in skf.split(np.zeros(len(y)), y):
            p_k, m_k = self._fit_mapping(keys_str.iloc[tr_i], y[tr_i], w[tr_i], self.smoothing)
            out[va_i] = keys_str.iloc[va_i].map(m_k).fillna(p_k).to_numpy(dtype=np.float64)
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


def build_logit_preprocessor() -> ColumnTransformer:
    return ColumnTransformer(
        transformers=[
            ("num", Pipeline([("imputer", SimpleImputer(strategy="median", add_indicator=True)), ("scaler", StandardScaler())]), NUMERIC_WITH_TE),
            ("cat", Pipeline([("imputer", SimpleImputer(strategy="most_frequent")), ("ohe", OneHotEncoder(handle_unknown="ignore", min_frequency=10, sparse_output=False))]), CAT_COLS),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )


def compute_metrics(y_true: np.ndarray, y_prob: np.ndarray, threshold: float = 0.50, sample_weight: np.ndarray | None = None) -> dict:
    y_pred = (y_prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    res = {
        "n": int(len(y_true)),
        "pull_base_rate": float(y_true.mean()),
        "threshold": float(threshold),
        "n_pred_pull": int(y_pred.sum()),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "pull_precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "pull_recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "pull_f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, y_prob)),
        "pr_auc": float(average_precision_score(y_true, y_prob)),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
    }
    if sample_weight is not None:
        res["weighted_accuracy"] = float(accuracy_score(y_true, y_pred, sample_weight=sample_weight))
        res["weighted_pull_precision"] = float(precision_score(y_true, y_pred, sample_weight=sample_weight, zero_division=0))
        res["weighted_pull_recall"] = float(recall_score(y_true, y_pred, sample_weight=sample_weight, zero_division=0))
        res["weighted_pull_f1"] = float(f1_score(y_true, y_pred, sample_weight=sample_weight, zero_division=0))
        res["weighted_roc_auc"] = float(roc_auc_score(y_true, y_prob, sample_weight=sample_weight))
    return res


def fit_logit(train_df: pd.DataFrame, eval_df: pd.DataFrame | None = None, smoothing: float = 20.0):
    y_tr = train_df["pull_label"].to_numpy(dtype=np.int64)
    w_tr = train_df["sample_weight"].to_numpy(dtype=np.float64)
    te = WeightedOOFTargetEncoder(smoothing=smoothing, n_splits=5, random_state=42)
    X_tr = prepare_frame(train_df, te.fit_transform(train_df["sku_id"], y_tr, w_tr))
    pipe = Pipeline([("prep", build_logit_preprocessor()), ("clf", LogisticRegression(class_weight="balanced", max_iter=1000, random_state=42))])
    pipe.fit(X_tr, y_tr, clf__sample_weight=w_tr)
    probs_ev = pipe.predict_proba(prepare_frame(eval_df, te.transform(eval_df["sku_id"])))[:, 1] if eval_df is not None else None
    return probs_ev, pipe, te


def fit_xgb(train_df: pd.DataFrame, eval_df: pd.DataFrame | None, params: dict, smoothing: float = 20.0):
    y_tr = train_df["pull_label"].to_numpy(dtype=np.int64)
    w_tr = train_df["sample_weight"].to_numpy(dtype=np.float64)
    te = WeightedOOFTargetEncoder(smoothing=smoothing, n_splits=5, random_state=42)
    X_tr_raw = prepare_frame(train_df, te.fit_transform(train_df["sku_id"], y_tr, w_tr))
    X_ev_raw = prepare_frame(eval_df, te.transform(eval_df["sku_id"])) if eval_df is not None else None
    X_tr, X_ev, cat_cats = encode_xgb_categories(X_tr_raw, X_ev_raw)
    model = xgb.XGBClassifier(objective="binary:logistic", eval_metric="aucpr", tree_method="hist", enable_categorical=True, n_jobs=-1, random_state=42, **params)
    model.fit(X_tr, y_tr, sample_weight=w_tr, verbose=False)
    probs_ev = model.predict_proba(X_ev)[:, 1] if X_ev is not None else None
    return probs_ev, model, te, cat_cats


def evaluate_cv(df: pd.DataFrame, model_type: str, params: dict | None = None, smoothing: float = 20.0):
    fold_metrics = {}
    oof_mask = df["wf_val_fold"].isin([1, 2, 3]).to_numpy()
    oof_probs = np.full(len(df), np.nan, dtype=np.float64)
    for k in [1, 2, 3]:
        tr_df, va_df = df[df["wf_val_fold"] < k], df[df["wf_val_fold"] == k]
        probs = fit_logit(tr_df, va_df, smoothing=smoothing)[0] if model_type == "logit" else fit_xgb(tr_df, va_df, params or {}, smoothing=smoothing)[0]
        oof_probs[df["wf_val_fold"].to_numpy() == k] = probs
        fold_metrics[f"fold_{k}"] = compute_metrics(va_df["pull_label"].to_numpy(dtype=np.int64), probs, 0.50, va_df["sample_weight"].to_numpy(dtype=np.float64))
    pooled = compute_metrics(df.loc[oof_mask, "pull_label"].to_numpy(dtype=np.int64), oof_probs[oof_mask], 0.50, df.loc[oof_mask, "sample_weight"].to_numpy(dtype=np.float64))
    return {"per_fold": fold_metrics, "pooled_oof": pooled}, oof_probs, oof_mask


def sweep_thresholds(df: pd.DataFrame, oof_probs: np.ndarray, oof_mask: np.ndarray) -> dict:
    y_pool = df.loc[oof_mask, "pull_label"].to_numpy(dtype=np.int64)
    w_pool = df.loc[oof_mask, "sample_weight"].to_numpy(dtype=np.float64)
    p_pool = oof_probs[oof_mask]
    f3_mask = (df["wf_val_fold"] == 3).to_numpy()
    y_f3, p_f3 = df.loc[f3_mask, "pull_label"].to_numpy(dtype=np.int64), oof_probs[f3_mask]

    f3_max_f1 = (0.0, 0.50)
    for thr in np.round(np.linspace(0.25, 0.85, 121), 4):
        yp = (p_f3 >= thr).astype(int)
        if yp.sum() >= 100:
            f1_v = float(f1_score(y_f3, yp, zero_division=0))
            if f1_v > f3_max_f1[0]:
                f3_max_f1 = (f1_v, float(thr))

    chosen_thr = f3_max_f1[1]
    return {
        "chosen_threshold": float(chosen_thr),
        "selection_rule": "fold3_max_f1",
        "fold3_at_chosen": compute_metrics(y_f3, p_f3, threshold=chosen_thr),
        "pooled_oof_at_chosen": compute_metrics(y_pool, p_pool, threshold=chosen_thr, sample_weight=w_pool),
    }


def make_fold0_time_blocks(f0_df: pd.DataFrame, n_blocks: int = 5) -> np.ndarray:
    atd_days = f0_df["vessel_atd_date_dt"].dt.normalize().to_numpy()
    uniq_days, counts = np.unique(atd_days, return_counts=True)
    cum = np.cumsum(counts)
    total = int(cum[-1])
    targets = [total * i / n_blocks for i in range(1, n_blocks)]
    day_to_block: dict = {}
    b = 0
    for d, c in zip(uniq_days, cum):
        while b < len(targets) and c > targets[b] and b < n_blocks - 1:
            b += 1
        day_to_block[d] = b
    return np.array([day_to_block[d] for d in atd_days], dtype=np.int64)


def generate_fold0_causal_oof(df: pd.DataFrame, best_params: dict, best_smoothing: float):
    f0_df = df[df["wf_val_fold"] == 0]
    blocks = make_fold0_time_blocks(f0_df, n_blocks=5)
    logit_f0 = np.full(len(f0_df), np.nan, dtype=np.float64)
    xgb_f0 = np.full(len(f0_df), np.nan, dtype=np.float64)
    sources = np.full(len(f0_df), "subfold_0_prior", dtype=object)
    for b in range(1, 5):
        tr_sub, va_sub = f0_df.iloc[blocks < b], f0_df.iloc[blocks == b]
        if len(va_sub) == 0 or tr_sub["pull_label"].nunique() < 2:
            continue
        logit_f0[blocks == b] = fit_logit(tr_sub, va_sub, smoothing=best_smoothing)[0]
        xgb_f0[blocks == b] = fit_xgb(tr_sub, va_sub, best_params, smoothing=best_smoothing)[0]
        sources[blocks == b] = f"subfold_{b}"
    return logit_f0, xgb_f0, sources


def compute_shap_summary(df: pd.DataFrame, final_xgb, final_te, cat_cats, n_sample: int = 4000):
    rng = np.random.default_rng(42)
    sample_idx = [rng.choice(grp.index.to_numpy(), size=min(max(1, int(round(n_sample * len(grp) / len(df)))), len(grp)), replace=False) for _, grp in df.groupby("wf_val_fold", sort=True)]
    samp_df = df.loc[np.concatenate(sample_idx)[:n_sample]].copy()
    X_samp = apply_xgb_categories(prepare_frame(samp_df, final_te.transform(samp_df["sku_id"])), cat_cats)
    explainer = shap.TreeExplainer(final_xgb)
    shap_vals = np.asarray(explainer.shap_values(X_samp), dtype=np.float64)
    contribs = final_xgb.get_booster().predict(xgb.DMatrix(X_samp, enable_categorical=True), pred_contribs=True)
    mean_abs = np.mean(np.abs(shap_vals), axis=0)
    mean_signed = np.mean(shap_vals, axis=0)
    top_features = [{"feature": FEATURE_ORDER_XGB[j], "mean_abs_shap": float(mean_abs[j]), "mean_shap": float(mean_signed[j])} for j in np.argsort(-mean_abs)]
    return {"n_sample": int(len(samp_df)), "base_value": float(np.mean(contribs[:, -1])), "top_features": top_features}


def main() -> dict:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=["cv", "full"], default="full")
    args = parser.parse_args()

    t0 = time.perf_counter()
    art_dir = get_ml_artifacts_dir()
    m1_dir = art_dir / "model1"
    m1_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_parquet(art_dir / "train_y1_y5.parquet")
    assert df["vessel_atd_date_dt"].is_monotonic_increasing
    oof_mask = df["wf_val_fold"].isin([1, 2, 3]).to_numpy()

    logit_res, logit_oof, _ = evaluate_cv(df, "logit", smoothing=20.0)
    tuning_results, best_entry, best_score, best_xgb_res, best_xgb_oof = [], None, -1.0, None, None
    for cand in XGB_CANDIDATES:
        res, oof_p, _ = evaluate_cv(df, "xgb", params=cand["params"], smoothing=cand["smoothing"])
        score = 0.6 * res["per_fold"]["fold_3"]["roc_auc"] + 0.4 * res["pooled_oof"]["weighted_roc_auc"]
        tuning_results.append({"name": cand["name"], "smoothing": cand["smoothing"], "params": cand["params"], "cv": res, "selection_score": float(score)})
        if score > best_score:
            best_score, best_entry, best_xgb_res, best_xgb_oof = score, cand, res, oof_p

    thr_info = sweep_thresholds(df, best_xgb_oof, oof_mask)
    chosen_thr = thr_info["chosen_threshold"]
    if args.stage == "cv":
        return {"selected": best_entry["name"], "chosen_threshold": chosen_thr}

    logit_f0, xgb_f0, src_f0 = generate_fold0_causal_oof(df, best_entry["params"], best_entry["smoothing"])
    f0_mask = (df["wf_val_fold"] == 0).to_numpy()
    full_logit_oof, full_xgb_oof = logit_oof.copy(), best_xgb_oof.copy()
    full_logit_oof[f0_mask], full_xgb_oof[f0_mask] = logit_f0, xgb_f0
    oof_sources = np.array([f"wf_fold_{int(k)}" for k in df["wf_val_fold"]], dtype=object)
    oof_sources[f0_mask] = src_f0

    train_preds = df[KEY_COLS + ["wf_val_fold"]].copy()
    train_preds["split"] = "train"
    train_preds["m1_oof_source"] = oof_sources
    train_preds["m1_logit_prob"] = full_logit_oof
    train_preds["m1_xgb_prob"] = full_xgb_oof
    train_preds["m1_pred_label"] = np.where(np.isnan(full_xgb_oof), 0, (full_xgb_oof >= chosen_thr).astype(int)).astype(np.int64)

    _, final_logit_pipe, final_logit_te = fit_logit(df, None, smoothing=best_entry["smoothing"])
    _, final_xgb_model, final_xgb_te, final_cat_cats = fit_xgb(df, None, best_entry["params"], smoothing=best_entry["smoothing"])

    val26 = pd.read_parquet(art_dir / "val_y6.parquet", columns=KEY_COLS + ["wf_val_fold"] + ALL_ATD_COLS)
    p26_logit = final_logit_pipe.predict_proba(prepare_frame(val26, final_logit_te.transform(val26["sku_id"])))[:, 1]
    p26_xgb = final_xgb_model.predict_proba(apply_xgb_categories(prepare_frame(val26, final_xgb_te.transform(val26["sku_id"])), final_cat_cats))[:, 1]

    val26_preds = val26[KEY_COLS + ["wf_val_fold"]].copy()
    val26_preds["split"] = "val_y6"
    val26_preds["m1_oof_source"] = "final_fit_y6"
    val26_preds["m1_logit_prob"] = p26_logit
    val26_preds["m1_xgb_prob"] = p26_xgb
    val26_preds["m1_pred_label"] = (p26_xgb >= chosen_thr).astype(np.int64)

    pd.concat([train_preds, val26_preds], ignore_index=True).to_parquet(art_dir / "m1_predictions.parquet", index=False)

    shap_summary = compute_shap_summary(df, final_xgb_model, final_xgb_te, final_cat_cats)
    with open(m1_dir / "m1_shap_summary.json", "w", encoding="utf-8") as f:
        json.dump(shap_summary, f, indent=2)

    joblib.dump({"pipeline": final_logit_pipe, "target_encoder": final_logit_te, "threshold": chosen_thr}, m1_dir / "m1_logit_final.joblib")
    joblib.dump({"model": final_xgb_model, "target_encoder": final_xgb_te, "cat_categories": final_cat_cats, "threshold": chosen_thr}, m1_dir / "m1_xgb_final.joblib")

    cv_report = {
        "features": {"atd_only_features": ALL_ATD_COLS},
        "logistic_baseline_cv": logit_res,
        "xgboost_tuning_cv": tuning_results,
        "selected_xgboost": {"name": best_entry["name"], "smoothing": best_entry["smoothing"], "params": best_entry["params"], "cv": best_xgb_res},
        "threshold_tuning": thr_info,
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
    }
    with open(m1_dir / "cv_metrics.json", "w", encoding="utf-8") as f:
        json.dump(cv_report, f, indent=2)

    print(
        f"[OK] Model 1 trained in {cv_report['elapsed_seconds']}s | "
        f"Fold3 XGB AUC={best_xgb_res['per_fold']['fold_3']['roc_auc']:.4f} vs Logit={logit_res['per_fold']['fold_3']['roc_auc']:.4f} | "
        f"Chosen thr={chosen_thr:.3f}"
    )
    return cv_report


if __name__ == "__main__":
    main()
