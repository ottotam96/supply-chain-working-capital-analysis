"""Working Capital, Cash Conversion Cycle (CCC) & Inventory Carrying Cost Model.

Evaluates pipeline working capital by vehicle status, physical DIO definitions
(Compound, Port+Compound, Ocean+Compound), billing & ledger posting lags,
CCC scenario matrices across supplier DPO and dealer DSO assumptions, carrying
cost sensitivity (12% / 18% Base / 24% p.a. + 8% ocean transit WACC), and
controlled HC3 OLS attribution of Net Economic Margin across Push vs. Pull,
hubs, and powertrains.

Writes structured JSON results to `work/working_capital_ccc_results.json`.
"""

from __future__ import annotations

import json
import warnings

import numpy as np
import pandas as pd
from scipy import stats
import statsmodels.formula.api as smf

warnings.filterwarnings("ignore")

try:
    from src.analytics.prep import get_work_dir, load_and_prepare, load_sales_orders
except ImportError:
    from prep import get_work_dir, load_and_prepare, load_sales_orders


def _modal_category(series: pd.Series) -> str:
    return str(series.dropna().value_counts().index[0])


def main() -> dict:
    df, _ = load_and_prepare()
    so_dedup, _ = load_sales_orders()
    work_dir = get_work_dir()

    m = df.merge(so_dedup[["order_id", "so_create_dt"]], on="order_id", how="left")

    sku_po_med = df.groupby("sku_code")["po_price"].median()
    df["po_price_imp"] = df["po_price"].fillna(df["sku_code"].map(sku_po_med)).fillna(df["po_price"].median())

    df["dio_compound"] = df["wh_dwell"]
    df["dio_port_to_gateout"] = (
        (df["gate_out_date_dt"] - df["vessel_ata_date_dt"]).dt.total_seconds() / 86400.0
    ).where(lambda s: (s >= 0) & (s <= 730))
    df["dio_ocean_plus_comp"] = (
        (df["gate_out_date_dt"] - df["vessel_atd_date_dt"]).dt.total_seconds() / 86400.0
    ).where(lambda s: (s >= 5) & (s <= 730))
    df["billing_lag"] = (
        (df["sales_invoice_date_dt"] - df["gate_out_date_dt"]).dt.total_seconds() / 86400.0
    ).where(lambda s: (s >= -15) & (s <= 180))
    df["ledger_post_lag"] = (
        (df["ledger_post_date_dt"] - df["sales_invoice_date_dt"]).dt.total_seconds() / 86400.0
    ).where(lambda s: (s >= -15) & (s <= 180))

    so_day = m["so_create_dt"].dt.normalize()
    gi_day = m["gate_in_date_dt"].dt.normalize()
    df["strategy"] = np.where(
        m["so_create_dt"].isna(),
        "Unmatched",
        np.where((so_day - gi_day).dt.days <= 0, "Pull (Pre-GateIn)", "Push (Post-GateIn)"),
    )

    # 1. Pipeline Snapshot
    snap = df.groupby("pipeline_status").agg(
        units=("vehicle_id", "size"),
        cogs_actual_m=("po_price", lambda s: s.sum() / 1e6),
        cogs_imputed_m=("po_price_imp", lambda s: s.sum() / 1e6),
        so_rev_m=("so_price", lambda s: s.sum() / 1e6),
        avg_po=("po_price_imp", "mean"),
    )
    open_statuses = ["SOH", "Shipping", "Booked", "Gated Out", "Quality"]
    open_df = df[df["pipeline_status"].isin(open_statuses)]
    yard_df = df[df["pipeline_status"].isin(["SOH", "Booked", "Quality"])]

    # 2. DIO, Billing Lags & CCC Matrix
    cycle_metrics = {}
    for col in ["dio_compound", "dio_port_to_gateout", "dio_ocean_plus_comp", "billing_lag", "ledger_post_lag"]:
        s = df[col].dropna()
        cycle_metrics[col] = {
            "n": int(len(s)),
            "mean": round(float(s.mean()), 2),
            "sd": round(float(s.std()), 2),
            "median": round(float(s.median()), 2),
            "p90": round(float(s.quantile(0.90)), 2),
        }

    dio_comp_mn = float(df["dio_compound"].mean())
    dio_ocean_mn = float(df["dio_ocean_plus_comp"].mean())
    bill_mn = float(df["billing_lag"].mean())

    ccc_matrix = []
    for dpo_v in [30, 60, 90]:
        for dso_c in [15, 30, 45]:
            dso_tot = dso_c + bill_mn
            ccc_matrix.append(
                {
                    "dpo_days": dpo_v,
                    "dso_credit_days": dso_c,
                    "dso_effective_days": round(dso_tot, 2),
                    "ccc_compound_days": round(dio_comp_mn + dso_tot - dpo_v, 2),
                    "ccc_ocean_plus_comp_days": round(dio_ocean_mn + dso_tot - dpo_v, 2),
                }
            )

    # 3. Carrying Cost & Net Margin
    for rate in [0.12, 0.18, 0.24]:
        df[f"hc_{int(rate * 100)}"] = df["po_price"] * (rate / 365.0) * df["dio_compound"]
    df["hc_ocean_wacc8"] = df["po_price"] * (0.08 / 365.0) * df["sea_transit"]
    df["hc_total_base18"] = df["hc_18"] + df["hc_ocean_wacc8"]
    df["net_margin_eur_18"] = df["gross_margin"] - df["hc_18"]
    df["net_margin_pct_18"] = (df["net_margin_eur_18"] / df["so_price"]) * 100.0
    df["hc_pct_of_margin_18"] = (df["hc_18"] / df["gross_margin"]) * 100.0

    sub_hc = df.dropna(subset=["hc_18", "gross_margin", "so_price"])
    carrying_sensitivity = {}
    for rate in [0.12, 0.18, 0.24]:
        s = sub_hc[f"hc_{int(rate * 100)}"]
        carrying_sensitivity[f"{int(rate * 100)}pct"] = {
            "total_eur_m": round(float(s.sum() / 1e6), 2),
            "per_unit_mean_eur": round(float(s.mean()), 2),
            "per_unit_median_eur": round(float(s.median()), 2),
            "per_unit_p90_eur": round(float(s.quantile(0.90)), 2),
            "share_of_gross_margin_pct": round(float((s.sum() / sub_hc["gross_margin"].sum()) * 100.0), 2),
        }

    # 4. Annual Working Capital & CCC (Years 2..6)
    yr_df = df[df["ata_year"].isin([2002, 2003, 2004, 2005, 2006])].copy()
    yr_tbl = yr_df.groupby("ata_year").agg(
        units=("vehicle_id", "size"),
        cogs_m=("po_price", lambda s: s.sum() / 1e6),
        rev_m=("so_price", lambda s: s.sum() / 1e6),
        gm_m=("gross_margin", lambda s: s.sum() / 1e6),
        dio_comp=("dio_compound", "mean"),
        dio_ocean=("dio_ocean_plus_comp", "mean"),
        bill_lag=("billing_lag", "mean"),
        hc18_m=("hc_18", lambda s: s.sum() / 1e6),
        hc18_unit=("hc_18", "mean"),
        gm_pct=("margin_pct", "mean"),
        net_gm_pct=("net_margin_pct_18", "mean"),
    )
    yr_tbl["ccc_comp_base"] = yr_tbl["dio_comp"] + (30.0 + yr_tbl["bill_lag"]) - 60.0
    yr_tbl["avg_comp_wc_m"] = (yr_tbl["cogs_m"] / 365.0) * yr_tbl["dio_comp"]
    yr_tbl["hc_pct_gm"] = (yr_tbl["hc18_m"] / yr_tbl["gm_m"]) * 100.0
    yearly_wc = {
        f"Year {int(y) - 2000}": {k: round(float(v), 2) for k, v in row.items()}
        for y, row in yr_tbl.iterrows()
    }

    # 5. Push vs Pull Economics + Controlled HC3 OLS Net Margin
    pp = df[df["strategy"].isin(["Pull (Pre-GateIn)", "Push (Post-GateIn)"])].copy()
    pp_summary = {}
    for strat, g in pp.groupby("strategy"):
        dio_mn = float(g["dio_compound"].mean())
        bl_mn = float(g["billing_lag"].mean())
        pp_summary[str(strat)] = {
            "units": int(len(g)),
            "cogs_m": round(float(g["po_price"].sum() / 1e6), 2),
            "dio_comp_mean": round(dio_mn, 2),
            "dio_comp_median": round(float(g["dio_compound"].median()), 2),
            "billing_lag_mean": round(bl_mn, 2),
            "ccc_comp_base": round(dio_mn + (30.0 + bl_mn) - 60.0, 2),
            "hc18_total_m": round(float(g["hc_18"].sum() / 1e6), 2),
            "hc18_unit_mean": round(float(g["hc_18"].mean()), 2),
            "gm_eur_mean": round(float(g["gross_margin"].mean()), 2),
            "gm_pct_mean": round(float(g["margin_pct"].mean()), 2),
            "net_gm_eur_18_mean": round(float(g["net_margin_eur_18"].mean()), 2),
            "net_gm_pct_18_mean": round(float(g["net_margin_pct_18"].mean()), 2),
        }

    pp["is_push"] = (pp["strategy"] == "Push (Post-GateIn)").astype(int)
    pp["ata_year_cat"] = pp["ata_year"].where(pp["ata_year"].isin([2002, 2003, 2004, 2005, 2006])).dropna().astype(int).astype(str)
    pp["ata_qtr_cat"] = pp["ata_quarter"].dropna().astype(int).astype(str)
    pp["po_price_k"] = pp["po_price"] / 1000.0
    sub_nm = pp[
        ["net_margin_pct_18", "net_margin_eur_18", "is_push", "actual_hub_grp", "powertrain", "market_region", "wh_transferred", "po_price_k", "ata_year_cat", "ata_qtr_cat"]
    ].replace("", np.nan).dropna().copy()
    for c in ["actual_hub_grp", "market_region"]:
        vc = sub_nm[c].value_counts()
        sub_nm = sub_nm[sub_nm[c].isin(vc[vc >= 100].index)]
    ref_hub = _modal_category(sub_nm["actual_hub_grp"])
    ref_reg = _modal_category(sub_nm["market_region"])
    ctrl = (
        f"is_push + C(actual_hub_grp, Treatment('{ref_hub}')) + C(powertrain, Treatment('ICE')) "
        f"+ C(market_region, Treatment('{ref_reg}')) + wh_transferred + po_price_k "
        f"+ C(ata_year_cat, Treatment('2003')) + C(ata_qtr_cat)"
    )
    mod_nm_pct = smf.ols(f"net_margin_pct_18 ~ {ctrl}", data=sub_nm).fit(cov_type="HC3")
    mod_nm_eur = smf.ols(f"net_margin_eur_18 ~ {ctrl}", data=sub_nm).fit(cov_type="HC3")

    # 6. Segment Holding Cost Attribution (Hub & Powertrain)
    segment_hc = {}
    for grp in ["actual_hub_grp", "powertrain"]:
        sub = df.dropna(subset=[grp, "hc_18"])
        vc = sub[grp].value_counts()
        sub = sub[sub[grp].isin(vc[vc >= 100].index)]
        grps = [g["hc_18"].values for _, g in sub.groupby(grp)]
        f_s, f_p = stats.f_oneway(*grps)
        kw_s, kw_p = stats.kruskal(*grps)
        tbl = sub.groupby(grp).agg(
            units=("hc_18", "count"),
            dio_mean=("dio_compound", "mean"),
            hc18_total_m=("hc_18", lambda s: s.sum() / 1e6),
            hc18_unit_mean=("hc_18", "mean"),
            hc18_unit_median=("hc_18", "median"),
            hc_pct_gm=("hc_pct_of_margin_18", "mean"),
        ).sort_values("hc18_unit_mean", ascending=False)
        segment_hc[grp] = {
            "f_stat": round(float(f_s), 2),
            "f_p": float(f_p),
            "kw_h": round(float(kw_s), 2),
            "kw_p": float(kw_p),
            "segments": {
                str(idx): {k: round(float(v), 2) for k, v in row.items()}
                for idx, row in tbl.iterrows()
            },
        }

    results = {
        "pipeline_snapshot": {
            "by_status": {
                str(idx): {k: round(float(v), 2) for k, v in row.items()}
                for idx, row in snap.sort_values("cogs_imputed_m", ascending=False).iterrows()
            },
            "open_pipeline_units": int(len(open_df)),
            "open_pipeline_cogs_eur_m": round(float(open_df["po_price"].sum() / 1e6), 2),
            "physical_yard_units": int(len(yard_df)),
            "physical_yard_cogs_eur_m": round(float(yard_df["po_price"].sum() / 1e6), 2),
        },
        "cycle_metrics": cycle_metrics,
        "ccc_base_case": {
            "dso_credit_days": 30.0,
            "dpo_days": 60.0,
            "compound_dio_days": round(dio_comp_mn, 2),
            "billing_lag_days": round(bill_mn, 2),
            "effective_dso_days": round(30.0 + bill_mn, 2),
            "compound_ccc_days": round(dio_comp_mn + 30.0 + bill_mn - 60.0, 2),
            "ocean_plus_comp_ccc_days": round(dio_ocean_mn + 30.0 + bill_mn - 60.0, 2),
        },
        "ccc_matrix": ccc_matrix,
        "carrying_cost_sensitivity": carrying_sensitivity,
        "ocean_wacc8_total_eur_m": round(float(df["hc_ocean_wacc8"].sum() / 1e6), 2),
        "ocean_wacc8_per_unit_eur": round(float(df["hc_ocean_wacc8"].mean()), 2),
        "yearly_wc_ccc": yearly_wc,
        "push_vs_pull_economics": pp_summary,
        "controlled_push_net_margin_ols": {
            "n": int(mod_nm_pct.nobs),
            "push_net_margin_pct_coef": round(float(mod_nm_pct.params["is_push"]), 3),
            "push_net_margin_pct_t": round(float(mod_nm_pct.tvalues["is_push"]), 2),
            "push_net_margin_pct_p": float(mod_nm_pct.pvalues["is_push"]),
            "push_net_margin_eur_coef": round(float(mod_nm_eur.params["is_push"]), 2),
            "push_net_margin_eur_t": round(float(mod_nm_eur.tvalues["is_push"]), 2),
            "push_net_margin_eur_p": float(mod_nm_eur.pvalues["is_push"]),
        },
        "segment_holding_costs": segment_hc,
    }

    out_path = work_dir / "working_capital_ccc_results.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(
        f"[OK] Saved working_capital_ccc_results.json | "
        f"Base CCC={results['ccc_base_case']['compound_ccc_days']:+.2f}d | "
        f"18% HC Total=EUR {carrying_sensitivity['18pct']['total_eur_m']:.2f}M | "
        f"Push Net Margin OLS={results['controlled_push_net_margin_ols']['push_net_margin_eur_coef']:+.2f} EUR/u"
    )
    return results


if __name__ == "__main__":
    main()
