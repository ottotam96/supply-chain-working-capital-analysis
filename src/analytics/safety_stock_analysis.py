"""SKU-Level Safety Stock, ABC-XYZ Segmentation & Color Risk-Pooling Analysis.

Evaluates trailing 12-month active demand, SKU-level and powertrain fallback
replenishment lead times, parametric vs. empirical bootstrap (1,500 draws)
95% safety stocks, DDLT variance decomposition, differentiated ABC-XYZ service
levels, live SOH overstock/stockout/dormant auditing, and multi-color model
risk-pooling (postponement) savings.

Writes `work/sku_safety_stock_table.csv` and `work/safety_stock_summary.json`.
"""

from __future__ import annotations

import json
import warnings

import numpy as np
import pandas as pd
from scipy import stats

warnings.filterwarnings("ignore")

try:
    from src.analytics.prep import get_work_dir, load_and_prepare
except ImportError:
    from prep import get_work_dir, load_and_prepare


def main() -> dict:
    df, _ = load_and_prepare()
    work_dir = get_work_dir()

    for col in ["sku_code", "model_code", "exterior_color", "interior_color"]:
        df[col] = df[col].astype(str).str.strip()

    df["sku_id"] = df["sku_code"] + " | " + df["interior_color"]
    df["sku_label"] = df["sku_code"]
    df["trim_id"] = df["model_code"]

    df["lt_ocean_port"] = (
        (df["gate_in_date_dt"] - df["vessel_atd_date_dt"]).dt.total_seconds() / 86400.0
    ).where(lambda s: (s >= 5) & (s <= 180))
    df["lt_factory_compound"] = (
        (df["gate_in_date_dt"] - df["production_date_dt"]).dt.total_seconds() / 86400.0
    ).where(lambda s: (s >= 10) & (s <= 365))

    snap_end = df["allocation_date_dt"].dropna().max().normalize()
    win_start = snap_end - pd.Timedelta(days=364)  # 365 days inclusive
    win_90_start = snap_end - pd.Timedelta(days=89)

    alloc = df[(df["allocation_date_dt"] >= win_start) & (df["allocation_date_dt"] <= snap_end)].copy()
    alloc_90 = df[(df["allocation_date_dt"] >= win_90_start) & (df["allocation_date_dt"] <= snap_end)].groupby("sku_id").size()

    all_days = pd.date_range(win_start, snap_end, freq="D")
    n_win_days = len(all_days)

    first_seen = df.groupby("sku_id")["allocation_date_dt"].min()
    daily = alloc.groupby(["sku_id", "allocation_date_dt"]).size().unstack(fill_value=0).reindex(columns=all_days, fill_value=0)
    weekly = daily.T.resample("W").sum().T

    sku_meta = df.groupby("sku_id").agg(
        sku_label=("sku_label", "first"),
        trim_id=("trim_id", "first"),
        model_code=("model_code", "first"),
        powertrain=("powertrain", "first"),
        po_price_med=("po_price", "median"),
        so_price_med=("so_price", "median"),
        total_hist_units=("vehicle_id", "size"),
        lt_ocean_n=("lt_ocean_port", "count"),
        lt_ocean_mean=("lt_ocean_port", "mean"),
        lt_ocean_sd=("lt_ocean_port", "std"),
        lt_fact_n=("lt_factory_compound", "count"),
        lt_fact_mean=("lt_factory_compound", "mean"),
        lt_fact_sd=("lt_factory_compound", "std"),
    )

    cur_counts = pd.crosstab(df["sku_id"], df["pipeline_status"])
    for st in ["SOH", "Shipping", "Booked", "Gated Out"]:
        if st not in cur_counts.columns:
            cur_counts[st] = 0
    cur_counts = cur_counts[["SOH", "Shipping", "Booked", "Gated Out"]]

    pt_lt = df.groupby("powertrain").agg(
        pt_lt_ocean_mean=("lt_ocean_port", "mean"),
        pt_lt_ocean_sd=("lt_ocean_port", "std"),
        pt_lt_fact_mean=("lt_factory_compound", "mean"),
        pt_lt_fact_sd=("lt_factory_compound", "std"),
    )
    lt_arrays_pt = {pt: df.loc[df["powertrain"] == pt, "lt_ocean_port"].dropna().values for pt in df["powertrain"].unique()}
    lt_array_all = df["lt_ocean_port"].dropna().values

    target_skus = sorted(
        set(daily.index) | set(cur_counts[cur_counts[["SOH", "Shipping", "Booked"]].sum(axis=1) > 0].index)
    )

    rng = np.random.default_rng(42)
    rows = []
    for sku in target_skus:
        meta = sku_meta.loc[sku]
        pt = meta["powertrain"]
        c_pos = cur_counts.loc[sku] if sku in cur_counts.index else pd.Series(0, index=["SOH", "Shipping", "Booked", "Gated Out"])
        soh = int(c_pos["SOH"])
        shipping = int(c_pos["Shipping"])
        booked = int(c_pos["Booked"])

        if sku in daily.index:
            d_vec_full = daily.loc[sku].values
            w_vec_full = weekly.loc[sku].values
            ann_units = int(d_vec_full.sum())
            f_dt = first_seen.get(sku, win_start)
            eff_start = max(win_start, f_dt) if pd.notna(f_dt) else win_start
            eff_days = max(30, (snap_end - eff_start).days + 1)
            d_vec = d_vec_full[max(0, n_win_days - eff_days) :]
            d_mean = float(np.mean(d_vec))
            d_sd = float(np.std(d_vec, ddof=1)) if len(d_vec) > 1 else 0.0
            eff_weeks = max(4, int(np.ceil(eff_days / 7)))
            w_vec = w_vec_full[-eff_weeks:]
            w_mean = float(np.mean(w_vec))
            w_sd = float(np.std(w_vec, ddof=1)) if len(w_vec) > 1 else 0.0
            cv_w = (w_sd / w_mean) if w_mean > 0 else np.nan
            nonzero_days_pct = float((d_vec > 0).mean() * 100.0)
        else:
            ann_units = 0
            eff_days = 365
            d_vec = np.zeros(365)
            d_mean, d_sd, cv_w, nonzero_days_pct = 0.0, 0.0, np.nan, 0.0

        if meta["lt_ocean_n"] >= 15 and pd.notna(meta["lt_ocean_sd"]):
            L_mean, L_sd, lt_src = float(meta["lt_ocean_mean"]), float(meta["lt_ocean_sd"]), "SKU"
        else:
            L_mean, L_sd, lt_src = float(pt_lt.loc[pt, "pt_lt_ocean_mean"]), float(pt_lt.loc[pt, "pt_lt_ocean_sd"]), "Powertrain"

        if meta["lt_fact_n"] >= 15 and pd.notna(meta["lt_fact_sd"]):
            Lf_mean, Lf_sd = float(meta["lt_fact_mean"]), float(meta["lt_fact_sd"])
        else:
            Lf_mean, Lf_sd = float(pt_lt.loc[pt, "pt_lt_fact_mean"]), float(pt_lt.loc[pt, "pt_lt_fact_sd"])

        var_d = L_mean * (d_sd ** 2)
        var_l = (d_mean ** 2) * (L_sd ** 2)
        sigma_ddlt = np.sqrt(var_d + var_l)
        lt_var_share = (var_l / (var_d + var_l) * 100.0) if (var_d + var_l) > 0 else 0.0

        ss_95_param = 1.64485 * sigma_ddlt
        rop_95_param = d_mean * L_mean + ss_95_param
        ss_95_factory = 1.64485 * np.sqrt(Lf_mean * (d_sd ** 2) + (d_mean ** 2) * (Lf_sd ** 2))

        if ann_units > 0:
            lt_pool = df.loc[df["sku_id"] == sku, "lt_ocean_port"].dropna().values if lt_src == "SKU" else lt_arrays_pt.get(pt, lt_array_all)
            if len(lt_pool) < 5:
                lt_pool = lt_array_all
            L_draws = np.clip(np.round(rng.choice(lt_pool, size=1500, replace=True)).astype(int), 1, 180)
            ddlt_draws = np.array([rng.choice(d_vec, size=L_b, replace=True).sum() for L_b in L_draws], dtype=float)
            ss_95_emp = max(0.0, float(np.percentile(ddlt_draws, 95)) - d_mean * L_mean)
        else:
            ss_95_emp = 0.0

        po_p = float(meta["po_price_med"]) if pd.notna(meta["po_price_med"]) else float(df["po_price"].median())
        rows.append(
            {
                "sku_id": sku,
                "sku_label": meta["sku_label"],
                "trim_id": meta["trim_id"],
                "model_code": meta["model_code"],
                "powertrain": pt,
                "ann_units_12m": ann_units,
                "alloc_90d": int(alloc_90.get(sku, 0)),
                "eff_days": eff_days,
                "daily_mean": d_mean,
                "daily_sd": d_sd,
                "cv_weekly": cv_w,
                "nonzero_days_pct": nonzero_days_pct,
                "po_price": po_p,
                "ann_cogs": ann_units * po_p,
                "L_ocean_mean": L_mean,
                "L_ocean_sd": L_sd,
                "L_fact_mean": Lf_mean,
                "L_fact_sd": Lf_sd,
                "lt_var_share_pct": lt_var_share,
                "ss_95_param": ss_95_param,
                "ss_95_emp": ss_95_emp,
                "ss_95_factory": ss_95_factory,
                "rop_95_param": rop_95_param,
                "SOH": soh,
                "Shipping": shipping,
                "Booked": booked,
                "SOH_value_eur": soh * po_p,
            }
        )

    res = pd.DataFrame(rows)

    active_mask = res["ann_units_12m"] > 0
    act = res[active_mask].sort_values("ann_cogs", ascending=False).copy()
    act["cum_cogs_pct"] = act["ann_cogs"].cumsum() / act["ann_cogs"].sum() * 100.0
    act["ABC"] = np.where(act["cum_cogs_pct"] <= 80.0, "A", np.where(act["cum_cogs_pct"] <= 95.0, "B", "C"))
    if len(act) > 0:
        act.iloc[0, act.columns.get_loc("ABC")] = "A"
    res["ABC"] = "Dormant"
    res.loc[act.index, "ABC"] = act["ABC"]

    res["XYZ"] = np.where(
        res["ann_units_12m"] == 0,
        "Dormant",
        np.where(res["cv_weekly"] <= 0.50, "X", np.where(res["cv_weekly"] <= 1.00, "Y", "Z")),
    )
    res["ABC_XYZ"] = np.where(res["ABC"] == "Dormant", "Dormant", res["ABC"] + res["XYZ"])

    sl_map = {
        "AX": 0.98, "AY": 0.98, "AZ": 0.95,
        "BX": 0.95, "BY": 0.95, "BZ": 0.92,
        "CX": 0.92, "CY": 0.90, "CZ": 0.90,
        "Dormant": 0.0,
    }
    res["target_sl"] = res["ABC_XYZ"].map(sl_map)
    res["z_policy"] = res["target_sl"].map(lambda p: stats.norm.ppf(p) if p > 0 else 0.0)
    res["ss_policy"] = res["z_policy"] * np.sqrt(
        res["L_ocean_mean"] * (res["daily_sd"] ** 2) + (res["daily_mean"] ** 2) * (res["L_ocean_sd"] ** 2)
    )
    res["ss_policy_round"] = np.ceil(res["ss_policy"]).astype(int)
    res["ss_95_round"] = np.ceil(res["ss_95_param"]).astype(int)
    res["cycle_stock_est"] = np.ceil(res["daily_mean"] * 14.0).astype(int)
    res["target_max_stock"] = res["ss_policy_round"] + res["cycle_stock_est"]
    res["rop_policy"] = np.ceil(res["daily_mean"] * res["L_ocean_mean"] + res["ss_policy"]).astype(int)

    res["soh_minus_ss"] = res["SOH"] - res["ss_policy_round"]
    res["soh_days_cover"] = np.where(res["daily_mean"] > 0, res["SOH"] / res["daily_mean"], np.inf)
    res["stock_status"] = np.select(
        [
            res["ann_units_12m"] == 0,
            res["SOH"] < res["ss_policy_round"],
            res["SOH"] <= res["target_max_stock"],
            res["SOH"] > res["target_max_stock"],
        ],
        [
            "4. Dormant SOH (0 Demand 12M)",
            "1. Understocked (SOH < SS)",
            "2. Optimal Buffer (SS <= SOH <= Max)",
            "3. Overstocked (SOH > SS + 14d Cycle)",
        ],
        default="Unknown",
    )

    res["excess_units"] = np.maximum(0, res["SOH"] - np.where(res["ann_units_12m"] == 0, 0, res["target_max_stock"]))
    res["deficit_units"] = np.maximum(0, res["ss_policy_round"] - res["SOH"])
    res["excess_eur"] = res["excess_units"] * res["po_price"]
    res["deficit_eur"] = res["deficit_units"] * res["po_price"]

    csv_path = work_dir / "sku_safety_stock_table.csv"
    res.to_csv(csv_path, index=False)

    # Multi-color risk pooling (postponement) at Model level
    trim_alloc = alloc.groupby(["trim_id", "allocation_date_dt"]).size().unstack(fill_value=0).reindex(columns=all_days, fill_value=0)
    trim_first = df.groupby("trim_id")["allocation_date_dt"].min()
    trim_lt = df.groupby("trim_id").agg(L_mean=("lt_ocean_port", "mean"), L_sd=("lt_ocean_port", "std"), pt=("powertrain", "first"))

    trim_rows = []
    for tr in trim_alloc.index:
        f_dt = trim_first.get(tr, win_start)
        eff_start = max(win_start, f_dt) if pd.notna(f_dt) else win_start
        eff_days = max(30, (snap_end - eff_start).days + 1)
        d_vec = trim_alloc.loc[tr].values[max(0, n_win_days - eff_days) :]
        dm, dsd = float(np.mean(d_vec)), (float(np.std(d_vec, ddof=1)) if len(d_vec) > 1 else 0.0)
        pt = trim_lt.loc[tr, "pt"]
        Lm = float(trim_lt.loc[tr, "L_mean"]) if pd.notna(trim_lt.loc[tr, "L_mean"]) else float(pt_lt.loc[pt, "pt_lt_ocean_mean"])
        Lsd = float(trim_lt.loc[tr, "L_sd"]) if pd.notna(trim_lt.loc[tr, "L_sd"]) else float(pt_lt.loc[pt, "pt_lt_ocean_sd"])
        ss_trim_95 = 1.64485 * np.sqrt(Lm * (dsd ** 2) + (dm ** 2) * (Lsd ** 2))
        sum_sku_95 = float(res.loc[(res["trim_id"] == tr) & (res["ann_units_12m"] > 0), "ss_95_param"].sum())
        n_variants = int((res["trim_id"] == tr).sum())
        if n_variants >= 2 and sum_sku_95 > 0:
            trim_rows.append(
                {
                    "trim_id": tr,
                    "n_variants": n_variants,
                    "sum_sku_ss95": sum_sku_95,
                    "pooled_trim_ss95": ss_trim_95,
                    "savings_units": sum_sku_95 - ss_trim_95,
                    "savings_pct": (1.0 - ss_trim_95 / sum_sku_95) * 100.0,
                }
            )
    pool_df = pd.DataFrame(trim_rows)

    act_ss = res[res["ann_units_12m"] > 0]
    r_ss, _ = stats.pearsonr(act_ss["ss_95_param"], act_ss["ss_95_emp"])
    rho_ss, _ = stats.spearmanr(act_ss["ss_95_param"], act_ss["ss_95_emp"])

    health_summary = {
        str(k): {
            "skus": int(g["sku_id"].count()),
            "units_12m": int(g["ann_units_12m"].sum()),
            "ss_policy": int(g["ss_policy_round"].sum()),
            "soh": int(g["SOH"].sum()),
            "soh_eur_m": round(float(g["SOH_value_eur"].sum() / 1e6), 2),
            "excess_units": int(round(g["excess_units"].sum())),
            "excess_eur_m": round(float(g["excess_eur"].sum() / 1e6), 2),
            "deficit_units": int(round(g["deficit_units"].sum())),
            "deficit_eur_m": round(float(g["deficit_eur"].sum() / 1e6), 2),
        }
        for k, g in res.groupby("stock_status")
    }

    abc_xyz_summary = {
        str(k): {
            "skus": int(g["sku_id"].count()),
            "units_12m": int(g["ann_units_12m"].sum()),
            "cogs_m": round(float(g["ann_cogs"].sum() / 1e6), 2),
            "ss_policy": int(g["ss_policy_round"].sum()),
            "soh": int(g["SOH"].sum()),
            "excess_units": int(round(g["excess_units"].sum())),
            "deficit_units": int(round(g["deficit_units"].sum())),
        }
        for k, g in res.groupby("ABC_XYZ")
    }

    summary = {
        "window_start": str(win_start.date()),
        "window_end": str(snap_end.date()),
        "total_skus_evaluated": int(len(res)),
        "active_skus": int((res["ann_units_12m"] > 0).sum()),
        "dormant_skus_with_soh": int((res["ann_units_12m"] == 0).sum()),
        "active_12m_demand_units": int(res["ann_units_12m"].sum()),
        "active_12m_cogs_eur_m": round(float(res["ann_cogs"].sum() / 1e6), 2),
        "open_soh_units": int(res["SOH"].sum()),
        "open_soh_value_eur_m": round(float(res["SOH_value_eur"].sum() / 1e6), 2),
        "shipping_units": int(res["Shipping"].sum()),
        "booked_units": int(res["Booked"].sum()),
        "ss_95_param_sum": int(res["ss_95_round"].sum()),
        "ss_95_emp_sum": int(np.ceil(res["ss_95_emp"]).sum()),
        "ss_policy_sum": int(res["ss_policy_round"].sum()),
        "ss_policy_value_eur_m": round(float((res["ss_policy_round"] * res["po_price"]).sum() / 1e6), 2),
        "ss_95_factory_sum": int(np.ceil(res["ss_95_factory"]).sum()),
        "excess_units_total": int(round(res["excess_units"].sum())),
        "excess_eur_m": round(float(res["excess_eur"].sum() / 1e6), 2),
        "active_overstock_eur_m": round(float(res.loc[res["ann_units_12m"] > 0, "excess_eur"].sum() / 1e6), 2),
        "dormant_soh_eur_m": round(float(res.loc[res["ann_units_12m"] == 0, "excess_eur"].sum() / 1e6), 2),
        "deficit_units_total": int(round(res["deficit_units"].sum())),
        "deficit_eur_m": round(float(res["deficit_eur"].sum() / 1e6), 2),
        "n_overstocked_skus": int(res["stock_status"].str.startswith("3.").sum()),
        "n_understocked_skus": int(res["stock_status"].str.startswith("1.").sum()),
        "n_optimal_skus": int(res["stock_status"].str.startswith("2.").sum()),
        "lt_variance_share_mean_pct": round(float(act_ss["lt_var_share_pct"].mean()), 2),
        "lt_variance_share_cogs_weighted_pct": round(
            float(np.average(act_ss["lt_var_share_pct"], weights=act_ss["ann_cogs"])), 2
        ),
        "param_vs_bootstrap_pearson_r": round(float(r_ss), 4),
        "param_vs_bootstrap_spearman_rho": round(float(rho_ss), 4),
        "color_pool_trims_count": int(len(pool_df)),
        "color_pool_unpooled_ss95": int(round(pool_df["sum_sku_ss95"].sum())) if len(pool_df) else 0,
        "color_pool_pooled_ss95": int(round(pool_df["pooled_trim_ss95"].sum())) if len(pool_df) else 0,
        "color_pool_savings_units": int(round(pool_df["savings_units"].sum())) if len(pool_df) else 0,
        "color_pool_savings_pct": round(
            float((1.0 - pool_df["pooled_trim_ss95"].sum() / pool_df["sum_sku_ss95"].sum()) * 100.0)
            if len(pool_df) and pool_df["sum_sku_ss95"].sum() > 0
            else 0.0,
            2,
        ),
        "health_summary": health_summary,
        "abc_xyz_summary": abc_xyz_summary,
    }

    out_path = work_dir / "safety_stock_summary.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(
        f"[OK] Saved safety_stock_summary.json & CSV | Open SOH={summary['open_soh_units']:,} | "
        f"Policy SS={summary['ss_policy_sum']:,} | Excess={summary['excess_units_total']:,} "
        f"(EUR {summary['excess_eur_m']:.2f}M) | Pooling Savings={summary['color_pool_savings_pct']:.1f}%"
    )
    return summary


if __name__ == "__main__":
    main()
