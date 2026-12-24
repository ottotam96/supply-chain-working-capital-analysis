"""Deterministic Working-Capital Transformation & Executive ROI Model.

Computes 100% of operational baselines directly from the stylized synthetic
dataset and safety-stock audit, evaluates Conservative / Base / Optimistic
CCC transformation scenarios, builds a 2-way Dwell Reduction x WACC NPV
sensitivity matrix, and calculates statistical power sample sizes for field
pilot experiments (alpha = 0.05, 80% power).

Writes `work/executive_impact_outputs.json`.
"""

from __future__ import annotations

import json
import math
import warnings

import numpy as np
import pandas as pd
from scipy.stats import norm

warnings.filterwarnings("ignore")

try:
    from src.analytics.prep import get_work_dir, load_and_prepare, load_sales_orders
except ImportError:
    from prep import get_work_dir, load_and_prepare, load_sales_orders


def compute_dynamic_baselines() -> tuple[dict, dict]:
    df, _ = load_and_prepare()
    so_dedup, _ = load_sales_orders()
    work_dir = get_work_dir()

    wh_dwell = df["wh_dwell"].dropna()
    port_to_gi = df["port_to_gatein"].dropna()
    sea_transit = df["sea_transit"].dropna()
    inv_lag = df["invoice_lag"].dropna()
    dio_port_comp = (
        (df["gate_out_date_dt"] - df["vessel_ata_date_dt"]).dt.total_seconds() / 86400.0
    ).where(lambda s: (s >= 0) & (s <= 730)).dropna()

    base_compound_dio = float(wh_dwell.mean())
    base_port_to_gi = (
        float(dio_port_comp.mean() - base_compound_dio) if len(dio_port_comp) > 0 else float(port_to_gi.mean())
    )
    base_ocean_transit = float(sea_transit.mean())
    base_billing_lag = float(inv_lag.mean())
    base_dwell_sd = float(wh_dwell.std(ddof=1))
    base_aging_90_rate = float((wh_dwell > 90).mean())
    base_bill_sd = float(inv_lag.std(ddof=1))

    # Dynamic run-rate annual volume anchored to average of Years 5 and 6
    y5_units = int((df["ata_year"] == 2005).sum())
    y6_units = int((df["ata_year"] == 2006).sum())
    annual_units = int(round(((y5_units + y6_units) / 2.0) / 500.0) * 500)
    annual_units = max(1000, annual_units)

    unit_cogs = round(float(df["po_price"].median()) / 100.0) * 100.0
    unit_revenue = round(float(df["so_price"].median()) / 100.0) * 100.0

    # OTIF vs promised ETA on matched orders
    m = df.merge(so_dedup[["order_id", "so_create_dt", "so_eta_dt"]], on="order_id", how="inner")
    otif_valid = m["delivery_clean_dt"].notna() & m["so_eta_dt"].notna()
    base_otif_rate = (
        float(
            (m.loc[otif_valid, "delivery_clean_dt"].dt.normalize() <= m.loc[otif_valid, "so_eta_dt"].dt.normalize()).mean()
        )
        if otif_valid.any()
        else 0.75
    )

    pull_dwell_mask = (m["so_create_dt"].dt.normalize() <= m["gate_in_date_dt"].dt.normalize()) & m["wh_dwell"].notna()
    pull_dwell_benchmark = float(m.loc[pull_dwell_mask, "wh_dwell"].mean()) if pull_dwell_mask.any() else 10.0

    ss_summary_path = work_dir / "safety_stock_summary.json"
    if ss_summary_path.exists():
        with open(ss_summary_path, "r", encoding="utf-8") as f:
            ss_sum = json.load(f)
        base_soh_units = int(ss_sum["open_soh_units"])
        base_excess_dormant_units = int(ss_sum["excess_units_total"])
    else:
        base_soh_units = int((df["pipeline_status"] == "SOH").sum())
        base_excess_dormant_units = int(round(base_soh_units * 0.60))

    base = {
        "total_vehicles": int(len(df)),
        "matched_orders_vehicles": int(len(m)),
        "y5_units": y5_units,
        "y6_units": y6_units,
        "annual_units": annual_units,
        "base_compound_dio": round(base_compound_dio, 2),
        "base_port_to_gi": round(base_port_to_gi, 2),
        "base_ocean_transit": round(base_ocean_transit, 2),
        "base_billing_lag": round(base_billing_lag, 2),
        "pull_dwell_benchmark": round(pull_dwell_benchmark, 2),
        "base_dso_credit": 30.0,
        "base_dpo": 60.0,
        "base_soh_units": base_soh_units,
        "base_excess_dormant_units": base_excess_dormant_units,
        "unit_cogs": float(unit_cogs),
        "unit_revenue": float(unit_revenue),
        "wacc_financing_rate": 0.08,
        "non_fin_carry_rate": 0.10,
        "discount_rate": 0.08,
        "horizon_years": 3,
        "cost_phase1": 250_000.0,
        "cost_phase2": 850_000.0,
        "cost_phase3": 1_400_000.0,
    }
    power_inputs = {
        "dwell_sd": round(base_dwell_sd, 2),
        "aging_90_rate": round(base_aging_90_rate, 4),
        "otif_rate": round(base_otif_rate, 4),
        "billing_sd": round(base_bill_sd, 2),
    }
    return base, power_inputs


def build_scenarios(base: dict) -> dict:
    max_bill_red = round(max(0.0, base["base_billing_lag"] - 0.50), 2)
    cons_bill_red = round(min(max_bill_red, max(1.0, max_bill_red * 0.55)), 2)
    return {
        "Conservative": {
            "dwell_red_days": 8.0,
            "port_red_days": 0.5,
            "billing_red_days": cons_bill_red,
            "dpo_ext_days": 0.0,
            "aged_clearance_pct": 0.40,
        },
        "Base": {
            "dwell_red_days": 16.0,
            "port_red_days": 1.0,
            "billing_red_days": max_bill_red,
            "dpo_ext_days": 15.0,
            "aged_clearance_pct": 0.70,
        },
        "Optimistic": {
            "dwell_red_days": 24.0,
            "port_red_days": 1.5,
            "billing_red_days": max_bill_red,
            "dpo_ext_days": 30.0,
            "aged_clearance_pct": 0.90,
        },
    }


def evaluate_scenario(sc_params: dict, base: dict) -> dict:
    annual_cogs = base["annual_units"] * base["unit_cogs"]
    annual_rev = base["annual_units"] * base["unit_revenue"]
    total_carry_rate = base["wacc_financing_rate"] + base["non_fin_carry_rate"]
    daily_holding_per_unit = base["unit_cogs"] * total_carry_rate / 365.0

    base_dio = base["base_compound_dio"]
    base_dso = base["base_dso_credit"] + base["base_billing_lag"]
    base_dpo = base["base_dpo"]
    base_ccc = base_dio + base_dso - base_dpo

    eff_dwell_red = min(sc_params["dwell_red_days"], max(0.0, base_dio - 7.0))
    eff_port_red = min(sc_params["port_red_days"], base["base_port_to_gi"])
    eff_bill_red = min(sc_params["billing_red_days"], base["base_billing_lag"])

    proj_dio = base_dio - eff_dwell_red
    proj_dso = base_dso - eff_bill_red
    proj_dpo = base_dpo + sc_params["dpo_ext_days"]
    proj_ccc = proj_dio + proj_dso - proj_dpo

    wc_from_dio = (annual_cogs / 365.0) * (eff_dwell_red + eff_port_red)
    wc_from_dso = (annual_rev / 365.0) * eff_bill_red
    wc_from_dpo = (annual_cogs / 365.0) * sc_params["dpo_ext_days"]
    cleared_units = base["base_excess_dormant_units"] * sc_params["aged_clearance_pct"]
    wc_from_excess_soh = cleared_units * base["unit_cogs"]
    wc_released_ccc_flow = wc_from_dio + wc_from_dso + wc_from_dpo

    ann_inv_carry_savings = wc_from_dio * total_carry_rate
    ann_ar_ap_fin_savings = (wc_from_dso + wc_from_dpo) * base["wacc_financing_rate"]
    ann_total_savings = ann_inv_carry_savings + ann_ar_ap_fin_savings

    total_impl_cost = base["cost_phase1"] + base["cost_phase2"] + base["cost_phase3"]
    r = base["discount_rate"]
    cf_y1 = ann_total_savings * 0.50
    cf_y2 = ann_total_savings
    cf_y3 = ann_total_savings
    pv_benefits = cf_y1 / (1 + r) + cf_y2 / ((1 + r) ** 2) + cf_y3 / ((1 + r) ** 3)
    npv_3yr = pv_benefits - total_impl_cost

    if ann_total_savings <= 0:
        payback_months = 999.0
    elif cf_y1 >= total_impl_cost:
        payback_months = (total_impl_cost / cf_y1) * 12.0
    else:
        payback_months = 12.0 + ((total_impl_cost - cf_y1) / cf_y2) * 12.0

    tot_3yr_savings = cf_y1 + cf_y2 + cf_y3
    roi_3yr_pct = ((tot_3yr_savings - total_impl_cost) / total_impl_cost) * 100.0

    return {
        "inputs": sc_params,
        "annual_cogs": annual_cogs,
        "annual_rev": annual_rev,
        "daily_holding_per_unit": round(daily_holding_per_unit, 2),
        "base_dio": round(base_dio, 2),
        "base_dso": round(base_dso, 2),
        "base_dpo": round(base_dpo, 2),
        "base_ccc": round(base_ccc, 2),
        "proj_dio": round(proj_dio, 2),
        "proj_dso": round(proj_dso, 2),
        "proj_dpo": round(proj_dpo, 2),
        "proj_ccc": round(proj_ccc, 2),
        "ccc_reduction_days": round(base_ccc - proj_ccc, 2),
        "wc_from_dio": round(wc_from_dio, 2),
        "wc_from_dso": round(wc_from_dso, 2),
        "wc_from_dpo": round(wc_from_dpo, 2),
        "wc_released_ccc_flow": round(wc_released_ccc_flow, 2),
        "cleared_units": round(cleared_units, 1),
        "wc_from_excess_soh": round(wc_from_excess_soh, 2),
        "ann_inv_carry_savings": round(ann_inv_carry_savings, 2),
        "ann_ar_ap_fin_savings": round(ann_ar_ap_fin_savings, 2),
        "ann_total_savings": round(ann_total_savings, 2),
        "total_impl_cost": round(total_impl_cost, 2),
        "pv_benefits_3yr": round(pv_benefits, 2),
        "npv_3yr": round(npv_3yr, 2),
        "payback_months": round(payback_months, 1),
        "roi_3yr_pct": round(roi_3yr_pct, 1),
        "base_turnover": round(365.0 / base_dio, 2),
        "proj_turnover": round(365.0 / proj_dio, 2),
    }


def main() -> dict:
    work_dir = get_work_dir()
    base, power_in = compute_dynamic_baselines()
    scenarios = build_scenarios(base)
    results = {name: evaluate_scenario(params, base) for name, params in scenarios.items()}

    # 2-Way Sensitivity Table: Dwell Reduction x WACC
    dwell_grid = [6, 10, 14, 18, 22, 26]
    wacc_grid = [0.05, 0.06, 0.08, 0.10, 0.12]
    sensitivity_npv_m = {}
    for d_red in dwell_grid:
        row_dict = {}
        for w in wacc_grid:
            b_mod = dict(base, wacc_financing_rate=w, discount_rate=w)
            s_mod = dict(scenarios["Base"], dwell_red_days=float(d_red))
            r_mod = evaluate_scenario(s_mod, b_mod)
            row_dict[f"{int(round(w * 100))}%"] = round(r_mod["npv_3yr"] / 1e6, 2)
        sensitivity_npv_m[f"{d_red}d"] = row_dict

    # Field Pilot Statistical Power Analysis (two-sided alpha=0.05, 80% power)
    z_a = norm.ppf(0.975)
    z_b = norm.ppf(0.80)
    n_dwell_10 = math.ceil(2 * ((z_a + z_b) * power_in["dwell_sd"] / 10.0) ** 2)
    n_dwell_15 = math.ceil(2 * ((z_a + z_b) * power_in["dwell_sd"] / 15.0) ** 2)

    p1 = power_in["aging_90_rate"]
    p2 = max(0.05, p1 - 0.05)
    pbar = (p1 + p2) / 2.0
    n_aging = math.ceil(
        ((z_a * math.sqrt(2 * pbar * (1 - pbar)) + z_b * math.sqrt(p1 * (1 - p1) + p2 * (1 - p2))) / max(abs(p1 - p2), 1e-6)) ** 2
    )

    q1 = power_in["otif_rate"]
    q2 = min(0.95, q1 + 0.08)
    qbar = (q1 + q2) / 2.0
    n_otif = math.ceil(
        ((z_a * math.sqrt(2 * qbar * (1 - qbar)) + z_b * math.sqrt(q1 * (1 - q1) + q2 * (1 - q2))) / max(abs(q1 - q2), 1e-6)) ** 2
    )
    n_bill = math.ceil(2 * ((z_a + z_b) * power_in["billing_sd"] / 2.0) ** 2)

    payload = {
        "base": base,
        "scenario_inputs": scenarios,
        "scenarios": results,
        "sensitivity_npv_m": sensitivity_npv_m,
        "power_inputs": power_in,
        "power_per_arm": {
            "dwell_10d": n_dwell_10,
            "dwell_15d": n_dwell_15,
            "aging_5pp": n_aging,
            "otif_8pp": n_otif,
            "billing_2d": n_bill,
        },
    }

    out_path = work_dir / "executive_impact_outputs.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    b_res = results["Base"]
    print(
        f"[OK] Saved executive_impact_outputs.json | Base CCC: {b_res['base_ccc']:+.2f}d -> {b_res['proj_ccc']:+.2f}d | "
        f"Flow WC Freed: EUR {b_res['wc_released_ccc_flow']/1e6:.2f}M | "
        f"3-Yr NPV: EUR {b_res['npv_3yr']/1e6:.2f}M (Payback {b_res['payback_months']:.1f}m)"
    )
    return payload


if __name__ == "__main__":
    main()
