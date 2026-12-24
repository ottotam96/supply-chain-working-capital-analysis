"""Push vs. Pull Fulfillment Strategy & Customer Order Decoupling Point (CODP) Analysis.

Joins Vehicle Tracking and deduplicated Sales Orders on `order_id`, classifies
vehicles into binary Pull (Order <= Gate In) vs. Push (Order > Gate In) and
4-Tier CODP spectra, evaluates customer wait-time chains, performs parametric
and non-parametric hypothesis tests, and estimates HC3-robust OLS and Logistic
models controlling for hub, powertrain, region, transshipment, price, and time.

Writes structured JSON results to `work/push_pull_results.json`.
"""

from __future__ import annotations

import json
import warnings

import numpy as np
import pandas as pd
from scipy import stats
import statsmodels.formula.api as smf
from statsmodels.stats.oneway import anova_oneway

warnings.filterwarnings("ignore")

try:
    from src.analytics.prep import get_work_dir, load_and_prepare, load_sales_orders
except ImportError:
    from prep import get_work_dir, load_and_prepare, load_sales_orders


def _modal_category(series: pd.Series) -> str:
    return str(series.dropna().value_counts().index[0])


def main() -> dict:
    df, _ = load_and_prepare()
    so_dedup, so_meta = load_sales_orders()
    work_dir = get_work_dir()

    m = df.merge(
        so_dedup[
            [
                "order_id",
                "order_type",
                "order_status",
                "order_qty_num",
                "so_create_dt",
                "so_eta_dt",
                "so_gateout_dt",
                "so_inv_dt",
            ]
        ],
        on="order_id",
        how="inner",
    )

    so_day = m["so_create_dt"].dt.normalize()
    gi_day = m["gate_in_date_dt"].dt.normalize()
    ata_day = m["vessel_ata_date_dt"].dt.normalize()
    alloc_day = m["allocation_date_dt"].dt.normalize()
    go_day = m["gate_out_date_dt"].dt.normalize()
    crd_day = m["delivery_clean_dt"].dt.normalize()

    m["order_to_alloc"] = (alloc_day - so_day).dt.days.where(lambda s: (s >= 0) & (s <= 365))
    m["alloc_to_gateout_c"] = (go_day - alloc_day).dt.days.where(lambda s: (s >= 0) & (s <= 365))
    m["gateout_to_deliv_c"] = (crd_day - go_day).dt.days.where(lambda s: (s >= 0) & (s <= 180))
    m["order_to_deliv"] = (crd_day - so_day).dt.days.where(lambda s: (s >= 0) & (s <= 540))
    m["order_vs_gatein_days"] = (so_day - gi_day).dt.days
    m["order_vs_ata_days"] = (so_day - ata_day).dt.days
    m["so_eta_error_days"] = (crd_day - m["so_eta_dt"].dt.normalize()).dt.days

    m["strategy"] = np.where(m["order_vs_gatein_days"] <= 0, "Pull (Pre-GateIn)", "Push (Post-GateIn)")
    m["is_push"] = (m["strategy"] == "Push (Post-GateIn)").astype(int)
    m["dwell_gt_90"] = np.where(m["wh_dwell"].notna(), (m["wh_dwell"] > 90).astype(int), np.nan)
    m["deliv_gt_30"] = np.where(m["order_to_deliv"].notna(), (m["order_to_deliv"] > 30).astype(int), np.nan)

    m["codp_tier"] = np.select(
        [
            m["order_vs_ata_days"] <= 0,
            (m["order_vs_ata_days"] > 0) & (m["order_vs_gatein_days"] <= 0),
            (m["order_vs_gatein_days"] > 0) & (m["order_vs_gatein_days"] <= 30),
            m["order_vs_gatein_days"] > 30,
        ],
        [
            "1. Sea/Upstream Pull (Order <= ATA)",
            "2. Port Pull (ATA < Order <= GateIn)",
            "3. Fresh Stock Push (1-30d post-GateIn)",
            "4. Aged Stock Push (>30d post-GateIn)",
        ],
        default="Unknown",
    )

    # 1. Strategy counts & wait chain
    strat_counts = m["strategy"].value_counts().to_dict()
    strat_shares = (m["strategy"].value_counts(normalize=True) * 100.0).round(2).to_dict()

    wait_chain = {}
    for col in ["order_to_alloc", "alloc_to_gateout_c", "gateout_to_deliv_c", "order_to_deliv", "wh_dwell", "e2e_total"]:
        s = m[col].dropna()
        wait_chain[col] = {
            "n": int(len(s)),
            "mean": round(float(s.mean()), 2),
            "sd": round(float(s.std()), 2),
            "median": round(float(s.median()), 2),
            "p90": round(float(s.quantile(0.90)), 2),
        }

    # 2. Binary Push vs Pull comparisons
    binary_tests = {}
    for col in [
        "order_to_alloc",
        "alloc_to_gateout_c",
        "gateout_to_deliv_c",
        "order_to_deliv",
        "wh_dwell",
        "e2e_total",
        "margin_pct",
        "gross_margin",
        "po_price",
        "so_price",
        "reg_lag",
    ]:
        g_pull = m.loc[m["is_push"] == 0, col].dropna().values
        g_push = m.loc[m["is_push"] == 1, col].dropna().values
        t_s, t_p = stats.ttest_ind(g_push, g_pull, equal_var=False)
        _, u_p = stats.mannwhitneyu(g_push, g_pull, alternative="two-sided")
        _, lev_p = stats.levene(g_push, g_pull, center="median")
        psd = np.sqrt(((len(g_push) - 1) * np.var(g_push, ddof=1) + (len(g_pull) - 1) * np.var(g_pull, ddof=1)) / (len(g_push) + len(g_pull) - 2))
        d = float((np.mean(g_push) - np.mean(g_pull)) / psd) if psd > 0 else 0.0
        binary_tests[col] = {
            "pull_n": int(len(g_pull)),
            "pull_mean": round(float(np.mean(g_pull)), 2),
            "pull_median": round(float(np.median(g_pull)), 2),
            "pull_p90": round(float(np.quantile(g_pull, 0.90)), 2),
            "push_n": int(len(g_push)),
            "push_mean": round(float(np.mean(g_push)), 2),
            "push_median": round(float(np.median(g_push)), 2),
            "push_p90": round(float(np.quantile(g_push, 0.90)), 2),
            "delta_push_minus_pull": round(float(np.mean(g_push) - np.mean(g_pull)), 2),
            "cohens_d": round(d, 4),
            "welch_t": float(t_s),
            "welch_p": float(t_p),
            "mw_p": float(u_p),
            "levene_p": float(lev_p),
        }

    # 3. 4-Tier CODP Spectrum
    sub_tier = m[m["codp_tier"] != "Unknown"].copy()
    codp_spectrum = {}
    for col in ["order_to_alloc", "alloc_to_gateout_c", "gateout_to_deliv_c", "order_to_deliv", "wh_dwell", "margin_pct"]:
        s = sub_tier[["codp_tier", col]].dropna()
        grps = [g[col].values for _, g in s.groupby("codp_tier")]
        w_res = anova_oneway(s[col], s["codp_tier"], use_var="unequal", welch_correction=True)
        kw_s, kw_p = stats.kruskal(*grps)
        eps2 = float((kw_s - len(grps) + 1) / (len(s) - len(grps)))
        tbl = s.groupby("codp_tier")[col].agg(
            n="count", mean="mean", sd="std", median="median", p90=lambda x: x.quantile(0.90)
        )
        codp_spectrum[col] = {
            "welch_f": float(w_res.statistic),
            "welch_p": float(w_res.pvalue),
            "kw_h": float(kw_s),
            "kw_p": float(kw_p),
            "epsilon2": round(eps2, 4),
            "tiers": {
                str(t): {k: round(float(v), 2) for k, v in row.items()}
                for t, row in tbl.iterrows()
            },
        }

    # 4. Controlled HC3 OLS & Logit Regressions
    m["ata_year_cat"] = m["ata_year"].where(m["ata_year"].isin([2002, 2003, 2004, 2005, 2006])).dropna().astype(int).astype(str)
    m["ata_qtr_cat"] = m["ata_quarter"].dropna().astype(int).astype(str)
    m["po_price_k"] = m["po_price"] / 1000.0
    m["log_wh_dwell"] = np.log1p(m["wh_dwell"])
    m["log_o2d"] = np.log1p(m["order_to_deliv"])

    ref_hub = _modal_category(m["actual_hub_grp"])
    ref_reg = _modal_category(m["market_region"].replace("", np.nan))
    ctrl = (
        f"is_push + C(actual_hub_grp, Treatment('{ref_hub}')) + C(powertrain, Treatment('ICE')) "
        f"+ C(market_region, Treatment('{ref_reg}')) + wh_transferred + po_price_k "
        f"+ C(ata_year_cat, Treatment('2003')) + C(ata_qtr_cat)"
    )

    controlled_ols = {}
    for ycol in ["order_to_deliv", "log_o2d", "wh_dwell", "log_wh_dwell", "e2e_total", "margin_pct"]:
        cols_needed = [ycol, "is_push", "actual_hub_grp", "powertrain", "market_region", "wh_transferred", "po_price_k", "ata_year_cat", "ata_qtr_cat"]
        sub = m[cols_needed].replace("", np.nan).dropna().copy()
        for c in ["actual_hub_grp", "market_region"]:
            vc = sub[c].value_counts()
            sub = sub[sub[c].isin(vc[vc >= 100].index)]
        mod = smf.ols(f"{ycol} ~ {ctrl}", data=sub).fit(cov_type="HC3")
        ci = mod.conf_int().loc["is_push"]
        controlled_ols[ycol] = {
            "n": int(mod.nobs),
            "r2": round(float(mod.rsquared), 4),
            "push_coef": round(float(mod.params["is_push"]), 4),
            "se_hc3": round(float(mod.bse["is_push"]), 4),
            "ci_low": round(float(ci[0]), 4),
            "ci_high": round(float(ci[1]), 4),
            "t": round(float(mod.tvalues["is_push"]), 2),
            "p": float(mod.pvalues["is_push"]),
        }

    controlled_logit = {}
    for ycol in ["dwell_gt_90", "deliv_gt_30"]:
        cols_needed = [ycol, "is_push", "actual_hub_grp", "powertrain", "market_region", "wh_transferred", "po_price_k", "ata_year_cat", "ata_qtr_cat"]
        sub = m[cols_needed].replace("", np.nan).dropna().copy()
        for c in ["actual_hub_grp", "market_region"]:
            vc = sub[c].value_counts()
            sub = sub[sub[c].isin(vc[vc >= 100].index)]
        mod = smf.logit(f"{ycol} ~ {ctrl}", data=sub).fit(disp=False)
        ci = np.exp(mod.conf_int().loc["is_push"])
        controlled_logit[ycol] = {
            "n": int(mod.nobs),
            "pseudo_r2": round(float(mod.prsquared), 4),
            "push_or": round(float(np.exp(mod.params["is_push"])), 3),
            "or_low95": round(float(ci[0]), 3),
            "or_high95": round(float(ci[1]), 3),
            "z": round(float(mod.tvalues["is_push"]), 2),
            "p": float(mod.pvalues["is_push"]),
        }

    # 5. Multi-Year Push/Pull Regime Trajectory (Years 1..5 where SO book is complete)
    yr_regime = {}
    for y in [2001, 2002, 2003, 2004, 2005]:
        sub_y = m[m["ata_year"] == y]
        if len(sub_y) == 0:
            continue
        pull_pct = float((sub_y["is_push"] == 0).mean() * 100.0)
        push_pct = float((sub_y["is_push"] == 1).mean() * 100.0)
        yr_regime[f"Year {y - 2000}"] = {
            "n": int(len(sub_y)),
            "pull_pct": round(pull_pct, 2),
            "push_pct": round(push_pct, 2),
            "pull_dwell_mean": round(float(sub_y.loc[sub_y["is_push"] == 0, "wh_dwell"].mean()), 2),
            "push_dwell_mean": round(float(sub_y.loc[sub_y["is_push"] == 1, "wh_dwell"].mean()), 2),
            "pull_wait_mean": round(float(sub_y.loc[sub_y["is_push"] == 0, "order_to_deliv"].mean()), 2),
            "push_wait_mean": round(float(sub_y.loc[sub_y["is_push"] == 1, "order_to_deliv"].mean()), 2),
        }

    results = {
        "so_metadata": so_meta,
        "matched_vehicles": int(len(m)),
        "matched_unique_orders": int(m["order_id"].nunique()),
        "strategy_counts": {str(k): int(v) for k, v in strat_counts.items()},
        "strategy_shares_pct": {str(k): float(v) for k, v in strat_shares.items()},
        "wait_chain": wait_chain,
        "binary_push_vs_pull": binary_tests,
        "codp_4tier_spectrum": codp_spectrum,
        "controlled_ols": controlled_ols,
        "controlled_logit": controlled_logit,
        "yearly_regime": yr_regime,
    }

    out_path = work_dir / "push_pull_results.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(
        f"[OK] Saved push_pull_results.json | Matched={len(m):,} | "
        f"Pull Dwell={binary_tests['wh_dwell']['pull_mean']:.2f}d vs Push={binary_tests['wh_dwell']['push_mean']:.2f}d | "
        f"Controlled Push Dwell Coef={controlled_ols['wh_dwell']['push_coef']:+.2f}d"
    )
    return results


if __name__ == "__main__":
    main()
