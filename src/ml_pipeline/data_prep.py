"""Phase 1: Strict Causal Feature Engineering for the Temporal ML Pipeline.

Reads the clean snake_case synthetic CSVs (`vehicle_tracking_synthetic.csv` and
`sales_orders_synthetic.csv`), filters to completed journeys (excluding
`1900-01-01` sentinels and `2006-06-15` bulk backfills), computes strictly
causal O(log N) rolling features prior to ATD/ATA, and splits into:
- `work/ml_pipeline/artifacts/train_y1_y5.parquet` (Years 1-5)
- `work/ml_pipeline/artifacts/val_y6.parquet` (Blind Year 6 holdout)
- `work/ml_pipeline/artifacts/data_prep_metadata.json`
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import time

import joblib
import numpy as np
import pandas as pd
import pyarrow
import shap
import sklearn
import xgboost

try:
    from src.analytics.prep import (
        BACKFILL_DATES,
        DATE_COLS,
        SENTINEL_DATES,
        get_data_dir,
        get_work_dir,
        parse_mixed_date,
    )
except ImportError:
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "analytics"))
    from prep import (
        BACKFILL_DATES,
        DATE_COLS,
        SENTINEL_DATES,
        get_data_dir,
        get_work_dir,
        parse_mixed_date,
    )

EPOCH = np.datetime64("1970-01-01", "D")


def get_ml_artifacts_dir() -> Path:
    d = get_work_dir() / "ml_pipeline" / "artifacts"
    d.mkdir(parents=True, exist_ok=True)
    return d


def to_day_int(dt_series: pd.Series) -> np.ndarray:
    arr = dt_series.dt.normalize().to_numpy(dtype="datetime64[D]")
    return (arr - EPOCH).astype(np.int64)


def _build_group_events(
    df_events: pd.DataFrame,
    group_col: str | None,
    time_col: str,
    val_cols: list[str],
) -> dict:
    valid = df_events[df_events[time_col].notna()].copy()
    valid["_t_day"] = to_day_int(valid[time_col])
    sort_cols = ([group_col] if group_col else []) + ["_t_day"]
    valid = valid.sort_values(sort_cols, kind="mergesort")

    if group_col is None:
        t_days = valid["_t_day"].to_numpy(dtype=np.int64)
        csums = {c: np.concatenate([[0.0], np.cumsum(valid[c].to_numpy(dtype=np.float64))]) for c in val_cols}
        return {"_ALL_": (t_days, csums)}

    index: dict = {}
    for key, grp in valid.groupby(group_col, sort=False):
        t_days = grp["_t_day"].to_numpy(dtype=np.int64)
        csums = {c: np.concatenate([[0.0], np.cumsum(grp[c].to_numpy(dtype=np.float64))]) for c in val_cols}
        index[key] = (t_days, csums)
    return index


def _query_window_sums(
    index: dict,
    keys: np.ndarray | None,
    q_days: np.ndarray,
    window_days: int | None,
    val_cols: list[str],
    inclusive_end: bool = False,
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    n = len(q_days)
    counts = np.zeros(n, dtype=np.int64)
    sums = {c: np.zeros(n, dtype=np.float64) for c in val_cols}
    side = "right" if inclusive_end else "left"

    if keys is None:
        t_days, csums = index["_ALL_"]
        hi = np.searchsorted(t_days, q_days, side=side)
        lo = np.zeros(n, dtype=np.int64) if window_days is None else np.searchsorted(t_days, q_days - window_days, side="left")
        counts[:] = hi - lo
        for c in val_cols:
            sums[c][:] = csums[c][hi] - csums[c][lo]
        return counts, sums

    key_series = pd.Series(keys)
    for k, idx in key_series.groupby(key_series, dropna=True).groups.items():
        if k not in index:
            continue
        idx_arr = np.asarray(idx, dtype=np.int64)
        t_days, csums = index[k]
        qd = q_days[idx_arr]
        hi = np.searchsorted(t_days, qd, side=side)
        lo = np.zeros(len(qd), dtype=np.int64) if window_days is None else np.searchsorted(t_days, qd - window_days, side="left")
        counts[idx_arr] = hi - lo
        for c in val_cols:
            sums[c][idx_arr] = csums[c][hi] - csums[c][lo]
    return counts, sums


def compute_weekly_alloc_stats(
    df_all: pd.DataFrame, q_skus: np.ndarray, q_atd_days: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    alloc_valid = df_all[df_all["allocation_date_dt"].notna()].copy()
    alloc_valid["_alloc_day"] = to_day_int(alloc_valid["allocation_date_dt"])
    alloc_valid = alloc_valid.sort_values(["sku_id", "_alloc_day"], kind="mergesort")
    sku_alloc_days = {k: g["_alloc_day"].to_numpy(dtype=np.int64) for k, g in alloc_valid.groupby("sku_id", sort=False)}

    q_df = pd.DataFrame({"sku": q_skus, "atd": q_atd_days})
    uniq = q_df.drop_duplicates().reset_index(drop=True)
    u_skus = uniq["sku"].to_numpy()
    u_atds = uniq["atd"].to_numpy(dtype=np.int64)

    u_rate = np.zeros(len(uniq), dtype=np.float64)
    u_cv = np.full(len(uniq), np.nan, dtype=np.float64)
    scale_vec = np.ones(13, dtype=np.float64)
    scale_vec[12] = 7.0 / 6.0

    for i in range(len(uniq)):
        arr = sku_alloc_days.get(u_skus[i])
        if arr is None:
            continue
        atd = u_atds[i]
        hi = np.searchsorted(arr, atd, side="left")
        lo = np.searchsorted(arr, atd - 90, side="left")
        total = hi - lo
        if total == 0:
            continue
        u_rate[i] = total / (90.0 / 7.0)
        bins = (atd - 1 - arr[lo:hi]) // 7
        counts = np.bincount(bins, minlength=13)[:13].astype(np.float64) * scale_vec
        mean_w = counts.mean()
        if mean_w > 0:
            u_cv[i] = counts.std(ddof=0) / mean_w

    uniq["_rate"], uniq["_cv"] = u_rate, u_cv
    merged = q_df.merge(uniq, on=["sku", "atd"], how="left", sort=False)
    return merged["_rate"].to_numpy(dtype=np.float64), merged["_cv"].to_numpy(dtype=np.float64)


def compute_abc_classes(df_all: pd.DataFrame, q_skus: np.ndarray, q_atd_days: np.ndarray) -> np.ndarray:
    alloc_valid = df_all[df_all["allocation_date_dt"].notna()][["sku_id", "allocation_date_dt"]].copy()
    alloc_valid["_alloc_day"] = to_day_int(alloc_valid["allocation_date_dt"])
    alloc_valid = alloc_valid.sort_values("_alloc_day", kind="mergesort")

    all_skus = pd.Index(df_all["sku_id"].unique())
    sku_to_id = {s: idx for idx, s in enumerate(all_skus)}
    n_skus = len(all_skus)

    ev_days = alloc_valid["_alloc_day"].to_numpy(dtype=np.int64)
    ev_sku_ids = alloc_valid["sku_id"].map(sku_to_id).to_numpy(dtype=np.int64)

    uniq_atds = np.unique(q_atd_days)
    abc_by_atd: dict[int, np.ndarray] = {}
    for atd in uniq_atds:
        hi = np.searchsorted(ev_days, atd, side="left")
        lo = np.searchsorted(ev_days, atd - 365, side="left")
        classes = np.full(n_skus, "C", dtype=object)
        if hi > lo:
            counts = np.bincount(ev_sku_ids[lo:hi], minlength=n_skus)
            nz = np.flatnonzero(counts > 0)
            if len(nz) > 0:
                order = nz[np.argsort(-counts[nz], kind="mergesort")]
                sorted_c = counts[order].astype(np.float64)
                cum_prev = np.concatenate([[0.0], np.cumsum(sorted_c)[:-1]]) / sorted_c.sum()
                classes[order] = np.where(cum_prev < 0.80, "A", np.where(cum_prev < 0.95, "B", "C"))
        abc_by_atd[int(atd)] = classes

    q_sku_ids = np.array([sku_to_id[s] for s in q_skus], dtype=np.int64)
    out = np.empty(len(q_atd_days), dtype=object)
    for atd in uniq_atds:
        mask = q_atd_days == atd
        out[mask] = abc_by_atd[int(atd)][q_sku_ids[mask]]
    return out


def compute_soh_at_atd(df_all: pd.DataFrame, q_skus: np.ndarray, q_atd_days: np.ndarray) -> np.ndarray:
    gi_rows = df_all[df_all["gate_in_date_dt"].notna()].copy()
    gi_rows["_gi_day"] = to_day_int(gi_rows["gate_in_date_dt"])
    go_rows = gi_rows[gi_rows["gate_out_date_dt"].notna()].copy()
    go_rows["_go_day"] = to_day_int(go_rows["gate_out_date_dt"])

    gi_by_sku = {k: np.sort(g["_gi_day"].to_numpy(dtype=np.int64)) for k, g in gi_rows.groupby("sku_id", sort=False)}
    go_by_sku = {k: np.sort(g["_go_day"].to_numpy(dtype=np.int64)) for k, g in go_rows.groupby("sku_id", sort=False)}

    soh = np.zeros(len(q_atd_days), dtype=np.int64)
    q_sku_s = pd.Series(q_skus)
    for sku, idx in q_sku_s.groupby(q_sku_s).groups.items():
        idx_arr = np.asarray(idx, dtype=np.int64)
        qd = q_atd_days[idx_arr]
        gi_arr = gi_by_sku.get(sku)
        if gi_arr is None:
            continue
        n_in = np.searchsorted(gi_arr, qd, side="right")
        go_arr = go_by_sku.get(sku)
        n_out = np.searchsorted(go_arr, qd, side="right") if go_arr is not None else 0
        soh[idx_arr] = np.maximum(0, n_in - n_out)
    return soh


def main() -> dict:
    t0 = time.perf_counter()
    data_dir = get_data_dir()
    out_dir = get_ml_artifacts_dir()

    print("1. Loading stylized synthetic vehicle_tracking & sales_orders CSVs...")
    raw = pd.read_csv(data_dir / "vehicle_tracking_synthetic.csv", low_memory=False, dtype=str)
    n_raw_vt = len(raw)
    df = raw.copy()
    df["orig_row_id"] = np.arange(n_raw_vt, dtype=np.int64)

    for col in ["wholesale_cogs_eur", "dealer_price_eur"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    for col in DATE_COLS:
        df[col + "_dt"] = parse_mixed_date(df[col])

    raw_deliv = df["delivery_date"].astype("string").str.strip()
    is_zero_date = raw_deliv.isin(SENTINEL_DATES)
    df["deliv_is_backfill_y6"] = raw_deliv.isin(BACKFILL_DATES)
    df["delivery_clean_dt"] = df["delivery_date_dt"].mask(df["deliv_is_backfill_y6"])

    so = pd.read_csv(data_dir / "sales_orders_synthetic.csv", low_memory=False, dtype=str)
    n_raw_so = len(so)
    so_dedup = so.drop_duplicates(subset=["order_id"]).copy()
    so_dedup["so_create_dt"] = parse_mixed_date(so_dedup["order_created_at"])

    df = df.merge(
        so_dedup[["order_id", "so_create_dt"]].rename(columns={"order_id": "_matched_order_id"}),
        left_on="order_id",
        right_on="_matched_order_id",
        how="left",
    )
    df["has_so_match"] = df["_matched_order_id"].notna().astype(int)

    df["model_family"] = df["model_code"].astype("string").str.strip().fillna("Other").astype(str)
    df["powertrain"] = df["powertrain"].astype("string").str.strip().fillna("Unknown").astype(str)
    df["exterior_color"] = df["exterior_color"].astype("string").str.strip().fillna("Unknown").astype(str)
    df["model_year_num"] = pd.to_numeric(
        df["model_year_label"].astype("string").str.extract(r"(\d+)", expand=False), errors="coerce"
    )
    df["po_price_k"] = df["wholesale_cogs_eur"] / 1000.0
    df["sku_id"] = df["sku_code"].astype("string").str.strip().fillna("Unknown").astype(str)
    df["vessel_clean"] = df["vessel_id"].astype("string").str.strip()
    df["voyage_clean"] = df["voyage_code"].astype("string").str.strip()
    df["bl_clean"] = df["bill_of_lading"].astype("string").str.strip()
    df["dealer_clean"] = df["dealer_id"].astype("string").str.strip()

    gi_day = df["gate_in_date_dt"].dt.normalize()
    so_day = df["so_create_dt"].dt.normalize()
    alloc_day = df["allocation_date_dt"].dt.normalize()
    gi_year = df["gate_in_date_dt"].dt.year

    df["_causal_hist_pull"] = np.where(
        df["has_so_match"] == 1,
        (so_day <= gi_day).astype(float),
        np.where((gi_year >= 2006) & df["allocation_date_dt"].notna(), (alloc_day <= gi_day).astype(float), 0.0),
    )

    eta_delay_pool = (df["vessel_ata_date_dt"] - df["planned_eta_date_dt"]).dt.total_seconds() / 86400.0
    eta_delay_pool = eta_delay_pool.where((eta_delay_pool >= -60) & (eta_delay_pool <= 120))
    df["_pool_eta_delay"] = eta_delay_pool
    df["_pool_vessel_late"] = np.where(eta_delay_pool.notna(), (eta_delay_pool > 0).astype(float), np.nan)

    atd_pool = df[df["vessel_atd_date_dt"].notna()].copy()
    bl_counts = atd_pool[atd_pool["bl_clean"].notna()].groupby(["bl_clean", "vessel_atd_date_dt"])["orig_row_id"].transform("count")
    df["bl_batch_size"] = 1.0
    df.loc[bl_counts.index, "bl_batch_size"] = bl_counts.astype(float)

    vv_counts = (
        atd_pool[atd_pool["vessel_clean"].notna() & atd_pool["voyage_clean"].notna()]
        .groupby(["vessel_clean", "voyage_clean", "vessel_atd_date_dt"])["orig_row_id"]
        .transform("count")
    )
    df["voyage_batch_size"] = 1.0
    df.loc[vv_counts.index, "voyage_batch_size"] = vv_counts.astype(float)

    print("2. Applying strict completed-journey filter...")
    m_step1 = ~is_zero_date & ~df["deliv_is_backfill_y6"]
    m_step2 = m_step1 & df["gate_out_date_dt"].notna()
    m_step3 = m_step2 & df["vessel_atd_date_dt"].notna() & df["vessel_ata_date_dt"].notna() & df["gate_in_date_dt"].notna()
    m_step4 = m_step3 & df["delivery_clean_dt"].notna() & df["pipeline_status"].isin(["Customer Received", "Delivered"])

    work = df.loc[m_step4].copy()
    work["ata_year"] = work["vessel_ata_date_dt"].dt.year.astype(int)
    work = work[work["ata_year"].isin([2001, 2002, 2003, 2004, 2005, 2006])].copy()
    work = work.sort_values(["vessel_atd_date_dt", "orig_row_id"], kind="mergesort").reset_index(drop=True)

    train_mask = work["ata_year"] <= 2005
    eh_counts = work.loc[train_mask, "entry_hub"].value_counts()
    major_eh = set(eh_counts[eh_counts >= 300].index)
    work["entry_hub_planned"] = np.where(
        work["entry_hub"].isna() | (work["entry_hub"] == ""),
        "Missing",
        np.where(work["entry_hub"].isin(major_eh), work["entry_hub"], "Other_Hubs"),
    )
    ah_counts = work.loc[train_mask, "actual_hub"].value_counts()
    major_ah = set(ah_counts[ah_counts >= 300].index)
    work["actual_hub_arrived"] = np.where(
        work["actual_hub"].isna() | (work["actual_hub"] == ""),
        "Missing",
        np.where(work["actual_hub"].isin(major_ah), work["actual_hub"], "Other_Hubs"),
    )

    print("3. Computing strictly causal O(log N) rolling features...")
    q_atd_days = to_day_int(work["vessel_atd_date_dt"])
    q_ata_days = to_day_int(work["vessel_ata_date_dt"])
    q_skus = work["sku_id"].to_numpy()
    q_models = work["model_family"].to_numpy()
    q_vessels = work["vessel_clean"].to_numpy()
    q_dealers = work["dealer_clean"].to_numpy()

    gi_pool = df[df["gate_in_date_dt"].notna()].copy()
    gi_pool["_one"] = 1.0
    idx_sku_gi = _build_group_events(gi_pool, "sku_id", "gate_in_date_dt", ["_causal_hist_pull", "_one"])
    idx_mod_gi = _build_group_events(gi_pool, "model_family", "gate_in_date_dt", ["_causal_hist_pull", "_one"])
    idx_glb_gi = _build_group_events(gi_pool, None, "gate_in_date_dt", ["_causal_hist_pull", "_one"])

    sku_cnt, sku_sums = _query_window_sums(idx_sku_gi, q_skus, q_atd_days, 90, ["_causal_hist_pull"])
    mod_cnt, mod_sums = _query_window_sums(idx_mod_gi, q_models, q_atd_days, 90, ["_causal_hist_pull"])
    glb_cnt, glb_sums = _query_window_sums(idx_glb_gi, None, q_atd_days, None, ["_causal_hist_pull"])

    sku_rate = np.divide(sku_sums["_causal_hist_pull"], sku_cnt, out=np.zeros_like(sku_cnt, dtype=float), where=sku_cnt > 0)
    mod_rate = np.divide(mod_sums["_causal_hist_pull"], mod_cnt, out=np.zeros_like(mod_cnt, dtype=float), where=mod_cnt > 0)
    glb_rate = np.divide(glb_sums["_causal_hist_pull"], glb_cnt, out=np.full_like(glb_cnt, 0.5, dtype=float), where=glb_cnt > 0)

    work["sku_pull_n_90d"] = sku_cnt
    work["sku_pull_rate_90d"] = np.where(sku_cnt >= 5, sku_rate, np.where(mod_cnt >= 5, mod_rate, glb_rate))

    alloc_rate, weekly_cv = compute_weekly_alloc_stats(df, q_skus, q_atd_days)
    work["sku_alloc_rate_90d"] = alloc_rate
    work["sku_weekly_cv_90d"] = weekly_cv
    work["sku_xyz_class"] = np.where(np.isnan(weekly_cv), "Z", np.where(weekly_cv < 0.5, "X", np.where(weekly_cv < 1.0, "Y", "Z")))
    work["sku_soh_at_atd"] = compute_soh_at_atd(df, q_skus, q_atd_days)
    work["sku_abc_class"] = compute_abc_classes(df, q_skus, q_atd_days)

    v_pool = df[df["vessel_ata_date_dt"].notna() & df["_pool_eta_delay"].notna()].copy()
    idx_ves_ata = _build_group_events(v_pool, "vessel_clean", "vessel_ata_date_dt", ["_pool_vessel_late", "_pool_eta_delay"])
    idx_flt_ata = _build_group_events(v_pool, None, "vessel_ata_date_dt", ["_pool_vessel_late", "_pool_eta_delay"])

    v_cnt, v_sums = _query_window_sums(idx_ves_ata, q_vessels, q_atd_days, 90, ["_pool_vessel_late", "_pool_eta_delay"])
    f90_cnt, f90_sums = _query_window_sums(idx_flt_ata, None, q_atd_days, 90, ["_pool_vessel_late", "_pool_eta_delay"])
    fexp_cnt, fexp_sums = _query_window_sums(idx_flt_ata, None, q_atd_days, None, ["_pool_vessel_late", "_pool_eta_delay"])

    f_late = np.where(
        f90_cnt > 0,
        np.divide(f90_sums["_pool_vessel_late"], f90_cnt, out=np.zeros_like(f90_cnt, dtype=float), where=f90_cnt > 0),
        np.divide(fexp_sums["_pool_vessel_late"], fexp_cnt, out=np.zeros_like(fexp_cnt, dtype=float), where=fexp_cnt > 0),
    )
    f_delay = np.where(
        f90_cnt > 0,
        np.divide(f90_sums["_pool_eta_delay"], f90_cnt, out=np.zeros_like(f90_cnt, dtype=float), where=f90_cnt > 0),
        np.divide(fexp_sums["_pool_eta_delay"], fexp_cnt, out=np.zeros_like(fexp_cnt, dtype=float), where=fexp_cnt > 0),
    )
    work["vessel_late_rate_90d"] = np.where(
        v_cnt > 0, np.divide(v_sums["_pool_vessel_late"], v_cnt, out=np.zeros_like(v_cnt, dtype=float), where=v_cnt > 0), f_late
    )
    work["vessel_avg_delay_90d"] = np.where(
        v_cnt > 0, np.divide(v_sums["_pool_eta_delay"], v_cnt, out=np.zeros_like(v_cnt, dtype=float), where=v_cnt > 0), f_delay
    )

    go_pool = df[df["gate_out_date_dt"].notna() & df["dealer_clean"].notna()].copy()
    go_pool["_one"] = 1.0
    idx_dlr_go = _build_group_events(go_pool, "dealer_clean", "gate_out_date_dt", ["_one"])
    d_cnt, _ = _query_window_sums(idx_dlr_go, q_dealers, q_ata_days, 365, ["_one"])
    work["dealer_volume_12m"] = d_cnt.astype(float)

    print("4. Finalizing ATD, ATA, targets, sample weights & walk-forward folds...")
    work["planned_ocean_days"] = (work["planned_eta_date_dt"] - work["vessel_atd_date_dt"]).dt.total_seconds() / 86400.0
    work["atd_year"] = work["vessel_atd_date_dt"].dt.year.astype(int)
    work["atd_quarter"] = work["vessel_atd_date_dt"].dt.quarter.astype(int)
    atd_month = work["vessel_atd_date_dt"].dt.month.astype(float)
    work["atd_month_sin"] = np.sin(2.0 * np.pi * atd_month / 12.0)
    work["atd_month_cos"] = np.cos(2.0 * np.pi * atd_month / 12.0)
    work["is_y4_regime"] = (work["ata_year"] == 2004).astype(int)

    eta_delay_raw = (work["vessel_ata_date_dt"] - work["planned_eta_date_dt"]).dt.total_seconds() / 86400.0
    work["eta_delay_days"] = eta_delay_raw.where((eta_delay_raw >= -60) & (eta_delay_raw <= 120))
    work["vessel_was_late"] = (work["eta_delay_days"] > 0).astype(int)
    work["port_mismatch"] = (work["entry_hub"].fillna("") != work["actual_hub"].fillna("")).astype(int)
    work["actual_ocean_days"] = (work["vessel_ata_date_dt"] - work["vessel_atd_date_dt"]).dt.total_seconds() / 86400.0

    w_so_day = work["so_create_dt"].dt.normalize()
    w_ata_day = work["vessel_ata_date_dt"].dt.normalize()
    w_gi_day = work["gate_in_date_dt"].dt.normalize()
    w_alloc_day = work["allocation_date_dt"].dt.normalize()
    w_crd_day = work["delivery_clean_dt"].dt.normalize()

    order_existed_ata = (work["has_so_match"] == 1) & (w_so_day <= w_ata_day)
    work["order_existed_at_ata"] = order_existed_ata.astype(int)
    work["order_age_at_ata_days"] = np.where(order_existed_ata, (w_ata_day - w_so_day).dt.days.astype(float), 0.0)
    work["market_region"] = work["market_region"].replace("", "Other").fillna("Other").astype(str)

    pull_so_only = (work["has_so_match"] == 1) & (w_so_day <= w_gi_day)
    pull_alloc_only = work["allocation_date_dt"].notna() & (w_alloc_day <= w_gi_day)
    work["pull_label_so_only"] = pull_so_only.astype(int)
    work["pull_label_alloc_only"] = pull_alloc_only.astype(int)
    work["pull_label"] = np.where(work["ata_year"] <= 2005, pull_so_only.astype(int), (pull_so_only | pull_alloc_only).astype(int))

    eff_order_day = w_so_day.where(work["has_so_match"] == 1, w_alloc_day)
    diff_ata = (eff_order_day - w_ata_day).dt.days
    diff_gi = (eff_order_day - w_gi_day).dt.days
    work["codp_tier"] = np.select(
        [work["pull_label"] == 0, diff_ata <= 0, (diff_ata > 0) & (diff_gi <= 0)],
        [
            np.where(diff_gi <= 30, "3. Fresh Stock Push (1-30d post-GateIn)", "4. Aged Stock Push (>30d post-GateIn)"),
            "1. Sea/Upstream Pull (Order <= ATA)",
            "2. Port Pull (ATA < Order <= GateIn)",
        ],
        default="Unknown",
    )

    wh_dwell_raw = (work["gate_out_date_dt"] - work["gate_in_date_dt"]).dt.total_seconds() / 86400.0
    work["wh_dwell_days"] = wh_dwell_raw.where((wh_dwell_raw >= 0) & (wh_dwell_raw <= 730))
    work["log_wh_dwell"] = np.log1p(work["wh_dwell_days"])
    work["breach_90d"] = np.where(work["wh_dwell_days"].notna(), (work["wh_dwell_days"] > 90.0).astype(float), np.nan)

    cw_raw = (w_crd_day - w_so_day).dt.days.astype(float)
    cw_valid = (work["has_so_match"] == 1) & (work["pull_label"] == 1) & (cw_raw >= 0) & (cw_raw <= 540)
    work["customer_wait_days"] = np.where(cw_valid, cw_raw, np.nan)
    work["log_customer_wait"] = np.log1p(work["customer_wait_days"])

    work["sample_weight"] = np.where(work["ata_year"] == 2004, 0.4, 1.0)
    work["wf_val_fold"] = np.select(
        [work["ata_year"] == 2003, work["ata_year"] == 2004, work["ata_year"] == 2005, work["ata_year"] <= 2002],
        [1, 2, 3, 0],
        default=-1,
    )

    keep_cols = [
        "orig_row_id", "vehicle_id", "order_id", "has_so_match",
        "vessel_atd_date_dt", "planned_eta_date_dt", "vessel_ata_date_dt",
        "gate_in_date_dt", "gate_out_date_dt", "allocation_date_dt",
        "delivery_clean_dt", "so_create_dt", "ata_year", "wf_val_fold", "sample_weight",
        "model_family", "powertrain", "exterior_color", "model_year_num", "po_price_k", "sku_id",
        "sku_pull_rate_90d", "sku_alloc_rate_90d", "sku_weekly_cv_90d", "sku_soh_at_atd", "sku_abc_class", "sku_xyz_class",
        "vessel_late_rate_90d", "vessel_avg_delay_90d", "bl_batch_size", "voyage_batch_size", "planned_ocean_days", "entry_hub_planned",
        "atd_year", "atd_quarter", "atd_month_sin", "atd_month_cos", "is_y4_regime",
        "eta_delay_days", "vessel_was_late", "actual_hub_arrived", "port_mismatch", "actual_ocean_days",
        "order_age_at_ata_days", "order_existed_at_ata", "market_region", "dealer_volume_12m",
        "pull_label", "pull_label_so_only", "pull_label_alloc_only", "codp_tier",
        "wh_dwell_days", "log_wh_dwell", "breach_90d", "customer_wait_days", "log_customer_wait", "sku_pull_n_90d",
    ]
    out_df = work[keep_cols].copy()
    for c in out_df.select_dtypes(include=["object", "string"]).columns:
        out_df[c] = out_df[c].astype(str)

    train_df = out_df[out_df["ata_year"] <= 2005].reset_index(drop=True)
    val_df = out_df[out_df["ata_year"] == 2006].reset_index(drop=True)

    assert train_df["vessel_atd_date_dt"].is_monotonic_increasing
    assert val_df["vessel_atd_date_dt"].is_monotonic_increasing
    assert (train_df["sku_pull_rate_90d"].between(0, 1)).all()
    assert (val_df["sku_pull_rate_90d"].between(0, 1)).all()

    train_df.to_parquet(out_dir / "train_y1_y5.parquet", index=False)
    val_df.to_parquet(out_dir / "val_y6.parquet", index=False)

    fold_summary = {
        f"fold_{f}_val_{yr}": {"train_n": int((train_df["ata_year"] < yr).sum()), "val_n": int((train_df["ata_year"] == yr).sum())}
        for f, yr in [(1, 2003), (2, 2004), (3, 2005)]
    }
    meta = {
        "package_versions": {
            "python": os.sys.version.split()[0],
            "pandas": pd.__version__,
            "numpy": np.__version__,
            "scikit_learn": sklearn.__version__,
            "xgboost": xgboost.__version__,
            "shap": shap.__version__,
            "joblib": joblib.__version__,
            "pyarrow": pyarrow.__version__,
        },
        "filter_funnel": {
            "0_raw_vt": int(n_raw_vt),
            "1_after_excl_sentinel_and_backfill": int(m_step1.sum()),
            "2_after_excl_null_gate_out": int(m_step2.sum()),
            "3_after_excl_missing_maritime_or_gatein": int(m_step3.sum()),
            "4_final_y1_y6_completed": int(len(work)),
        },
        "split_counts": {
            "train_y1_y5": {
                "total": int(len(train_df)),
                "by_ata_year": {int(k): int(v) for k, v in train_df["ata_year"].value_counts().sort_index().items()},
            },
            "val_y6_holdout": {
                "total": int(len(val_df)),
                "matched_so_late_y5_orders": int((val_df["has_so_match"] == 1).sum()),
                "non_null_wh_dwell": int(val_df["wh_dwell_days"].notna().sum()),
                "non_null_customer_wait_matched_pull": int(val_df["customer_wait_days"].notna().sum()),
            },
        },
        "walk_forward_cv_folds": fold_summary,
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
    }
    with open(out_dir / "data_prep_metadata.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    print(f"[OK] Saved train_y1_y5 ({len(train_df):,}) & val_y6 ({len(val_df):,}) in {meta['elapsed_seconds']}s")
    return meta


if __name__ == "__main__":
    main()
