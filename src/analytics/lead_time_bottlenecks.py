"""Core Supply Chain Diagnostics, Hypothesis Testing, OLS (HC3) & Logistic Models.

Consolidates descriptive KPI distributions, network Gini concentration,
Chi-Square goodness-of-fit & independence tests, parametric/non-parametric
group comparisons, two-way ANOVA interactions, correlation analysis,
HC3-robust multiple OLS regressions, logistic SLA breach regressions,
and multi-year monthly time-series trend tests.

Writes structured JSON results to `work/lead_time_bottlenecks_results.json`.
"""

from __future__ import annotations

import json
import warnings

import numpy as np
import pandas as pd
from scipy import stats
import statsmodels.formula.api as smf
from statsmodels.stats.anova import anova_lm

warnings.filterwarnings("ignore")

try:
    from src.analytics.prep import get_work_dir, gini_coefficient, load_and_prepare
except ImportError:
    from prep import get_work_dir, gini_coefficient, load_and_prepare


def _modal_category(series: pd.Series) -> str:
    vc = series.dropna().value_counts()
    return str(vc.index[0])


def run_ols_model(df: pd.DataFrame, formula: str, cols: list[str], label: str) -> dict:
    sub = df[cols].dropna().copy()
    for c in cols[1:]:
        if sub[c].dtype == object or str(sub[c].dtype) == "string" or sub[c].dtype.name == "category":
            vc = sub[c].value_counts()
            sub = sub[sub[c].isin(vc[vc >= 100].index)]
    mod = smf.ols(formula, data=sub).fit(cov_type="HC3")
    ci = mod.conf_int()
    coefs = {}
    for term in mod.params.index:
        coefs[str(term)] = {
            "coef": float(mod.params[term]),
            "se_hc3": float(mod.bse[term]),
            "t": float(mod.tvalues[term]),
            "p": float(mod.pvalues[term]),
            "ci_low": float(ci.loc[term, 0]),
            "ci_high": float(ci.loc[term, 1]),
        }
    max_vif = None
    try:
        exog = mod.model.exog[:, 1:]
        if 2 <= exog.shape[1] <= 35:
            corr_m = np.corrcoef(exog, rowvar=False)
            max_vif = float(np.max(np.diag(np.linalg.inv(corr_m))))
    except Exception:
        max_vif = None
    return {
        "label": label,
        "formula": formula,
        "n": int(mod.nobs),
        "r2": float(mod.rsquared),
        "adj_r2": float(mod.rsquared_adj),
        "f_stat": float(mod.fvalue) if np.isfinite(mod.fvalue) else None,
        "f_p": float(mod.f_pvalue) if np.isfinite(mod.f_pvalue) else None,
        "aic": float(mod.aic),
        "max_vif": max_vif,
        "coefficients": coefs,
    }


def run_logit_model(df: pd.DataFrame, formula: str, cols: list[str], label: str) -> dict:
    sub = df[cols].dropna().copy()
    for c in cols[1:]:
        if sub[c].dtype == object or str(sub[c].dtype) == "string" or sub[c].dtype.name == "category":
            vc = sub[c].value_counts()
            sub = sub[sub[c].isin(vc[vc >= 100].index)]
    mod = smf.logit(formula, data=sub).fit(disp=False, maxiter=200)
    ci = mod.conf_int()
    odds = {}
    for term in mod.params.index:
        odds[str(term)] = {
            "coef": float(mod.params[term]),
            "or": float(np.exp(mod.params[term])),
            "or_low95": float(np.exp(ci.loc[term, 0])),
            "or_high95": float(np.exp(ci.loc[term, 1])),
            "z": float(mod.tvalues[term]),
            "p": float(mod.pvalues[term]),
        }
    return {
        "label": label,
        "formula": formula,
        "n": int(mod.nobs),
        "events": int(sub[cols[0]].sum()),
        "event_rate_pct": float(sub[cols[0]].mean() * 100.0),
        "pseudo_r2": float(mod.prsquared),
        "llr_p": float(mod.llr_pvalue),
        "odds_ratios": odds,
    }


def main() -> dict:
    df, bounds = load_and_prepare()
    work_dir = get_work_dir()

    # 1. Data hygiene & KPI distributions
    hygiene = {
        "total_rows": int(len(df)),
        "unique_vehicles": int(df["vehicle_id"].nunique()),
        "exact_duplicate_rows": int(df.duplicated().sum()),
        "sentinel_1900_rows": int(df["deliv_is_sentinel_1900"].sum()),
        "backfill_y6_rows": int(df["deliv_is_backfill_y6"].sum()),
    }

    kpi_list = list(bounds.keys()) + ["po_price", "so_price", "gross_margin", "margin_pct"]
    kpi_summary = {}
    for k in kpi_list:
        s = df[k].dropna()
        q25, q50, q75, q90 = s.quantile([0.25, 0.50, 0.75, 0.90])
        sample = s.sample(min(40000, len(s)), random_state=42)
        _, norm_p = stats.normaltest(sample)
        kpi_summary[k] = {
            "n": int(len(s)),
            "mean": float(s.mean()),
            "sd": float(s.std()),
            "median": float(q50),
            "iqr": float(q75 - q25),
            "p90": float(q90),
            "skew": float(s.skew()),
            "normaltest_p": float(norm_p),
        }

    # Concentration (Gini)
    concentration = {}
    for col, label in [
        ("dealer_id", "Dealers"),
        ("entry_hub", "Entry_Hubs"),
        ("actual_hub", "Actual_Compounds"),
        ("model_code", "Model_Families"),
        ("vessel_id", "Ocean_Vessels"),
    ]:
        vc = df[col].replace("", np.nan).dropna().value_counts()
        concentration[label] = {
            "n_unique": int(len(vc)),
            "gini": round(gini_coefficient(vc.values), 4),
            "top3_share_pct": round(float(vc.head(3).sum() / vc.sum() * 100.0), 2),
            "top10_share_pct": round(float(vc.head(10).sum() / vc.sum() * 100.0), 2),
        }

    # 2. Chi-Square Goodness-of-Fit (Weekday & Quarterly cadence)
    dow_order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
    gof_tests = {}
    for col, label in [
        ("gatein_dow", "gate_in_weekday"),
        ("gateout_dow", "gate_out_weekday"),
        ("cust_recv_dow", "delivery_weekday"),
        ("ata_quarter", "arrival_quarter"),
    ]:
        vc = df[col].dropna().value_counts()
        if "dow" in col:
            vc = vc.reindex(dow_order, fill_value=0)
        chi2, p = stats.chisquare(vc.values)
        gof_tests[label] = {
            "n": int(vc.sum()),
            "chi2": float(chi2),
            "df": int(len(vc) - 1),
            "p": float(p),
            "counts": {str(k): int(v) for k, v in vc.items()},
            "top_bucket": str(vc.idxmax()),
            "top_count": int(vc.max()),
            "low_bucket": str(vc.idxmin()),
            "low_count": int(vc.min()),
        }

    # 2B. Chi-Square Independence + Cramer's V
    top10_vessels = df["vessel_id"].replace("", np.nan).value_counts().head(10).index
    df["top10_vessel"] = df["vessel_id"].where(df["vessel_id"].isin(top10_vessels))
    chi_pairs = [
        ("entry_hub_grp", "is_vessel_late", "Entry_Hub_x_Vessel_Late"),
        ("entry_hub_grp", "wh_transferred", "Entry_Hub_x_Transshipment"),
        ("entry_hub_grp", "market_region", "Entry_Hub_x_Market_Region"),
        ("powertrain", "is_registered_num", "Powertrain_x_Registered"),
        ("powertrain", "wh_transferred", "Powertrain_x_Transshipment"),
        ("market_region", "is_registered_num", "Market_Region_x_Registered"),
        ("wh_transferred", "is_registered_num", "Transshipment_x_Registered"),
        ("quality_status", "pipeline_status", "Quality_Status_x_Pipeline_Status"),
        ("ata_quarter", "is_vessel_late", "Arrival_Quarter_x_Vessel_Late"),
        ("top10_vessel", "is_vessel_late", "Top10_Vessels_x_Vessel_Late"),
    ]
    chi_independence = {}
    for c1, c2, label in chi_pairs:
        sub = df[[c1, c2]].replace("", np.nan).dropna()
        ct = pd.crosstab(sub[c1], sub[c2])
        if ct.shape[0] < 2 or ct.shape[1] < 2:
            continue
        chi2, p, dof, ex = stats.chi2_contingency(ct)
        n = int(ct.sum().sum())
        min_dim = min(ct.shape) - 1
        v = float(np.sqrt(chi2 / (n * min_dim))) if min_dim > 0 else 0.0
        std_res = (ct - ex) / np.sqrt(ex)
        idx_max = np.unravel_index(np.argmax(np.abs(std_res.values)), std_res.shape)
        chi_independence[label] = {
            "n": n,
            "chi2": float(chi2),
            "df": int(dof),
            "p": float(p),
            "cramers_v": round(v, 4),
            "top_driver": {
                "row": str(ct.index[idx_max[0]]),
                "col": str(ct.columns[idx_max[1]]),
                "row_pct": round(float(ct.iloc[idx_max[0], idx_max[1]] / ct.iloc[idx_max[0]].sum() * 100.0), 2),
                "std_resid": round(float(std_res.iloc[idx_max[0], idx_max[1]]), 2),
            },
        }

    # 3. Two-Group & Multi-Group Tests
    two_group = {}
    for grp_col, val_col, label in [
        ("wh_transferred", "wh_dwell", "Transshipment_vs_Dwell"),
        ("wh_transferred", "last_mile", "Transshipment_vs_LastMile"),
        ("wh_transferred", "e2e_port_to_cust", "Transshipment_vs_PortToCust"),
        ("is_vessel_late", "port_to_gatein", "VesselLate_vs_PortHandover"),
        ("is_vessel_late", "wh_dwell", "VesselLate_vs_Dwell"),
        ("is_cross_city", "last_mile", "CrossCity_vs_LastMile"),
        ("is_registered_num", "wh_dwell", "Registered_vs_Dwell"),
        ("is_quality_hold", "wh_dwell", "QualityHold_vs_Dwell"),
    ]:
        sub = df[[grp_col, val_col]].dropna()
        g0 = sub.loc[sub[grp_col] == 0, val_col].values
        g1 = sub.loc[sub[grp_col] == 1, val_col].values
        if len(g0) < 10 or len(g1) < 10:
            continue
        t_s, t_p = stats.ttest_ind(g1, g0, equal_var=False)
        _, u_p = stats.mannwhitneyu(g1, g0, alternative="two-sided")
        _, lev_p = stats.levene(g1, g0, center="median")
        pooled_sd = np.sqrt(((len(g1) - 1) * np.var(g1, ddof=1) + (len(g0) - 1) * np.var(g0, ddof=1)) / (len(g1) + len(g0) - 2))
        cohen_d = float((np.mean(g1) - np.mean(g0)) / pooled_sd) if pooled_sd > 0 else 0.0
        two_group[label] = {
            "n0": int(len(g0)),
            "mean0": float(np.mean(g0)),
            "median0": float(np.median(g0)),
            "n1": int(len(g1)),
            "mean1": float(np.mean(g1)),
            "median1": float(np.median(g1)),
            "diff_mean": float(np.mean(g1) - np.mean(g0)),
            "cohens_d": round(cohen_d, 4),
            "welch_t": float(t_s),
            "welch_p": float(t_p),
            "mw_p": float(u_p),
            "levene_p": float(lev_p),
        }

    multi_group = {}
    for grp_col, val_col, label in [
        ("entry_hub_grp", "sea_transit", "EntryHub_to_SeaTransit"),
        ("entry_hub_grp", "eta_delay", "EntryHub_to_EtaDelay"),
        ("entry_hub_grp", "customs_clear", "EntryHub_to_CustomsClear"),
        ("actual_hub_grp", "wh_dwell", "ActualHub_to_Dwell"),
        ("powertrain", "wh_dwell", "Powertrain_to_Dwell"),
        ("powertrain", "margin_pct", "Powertrain_to_MarginPct"),
        ("market_region", "last_mile", "MarketRegion_to_LastMile"),
        ("market_region", "margin_pct", "MarketRegion_to_MarginPct"),
        ("model_year_num", "sea_transit", "ModelYear_to_SeaTransit"),
        ("model_year_num", "wh_dwell", "ModelYear_to_Dwell"),
    ]:
        sub = df[[grp_col, val_col]].replace("", np.nan).dropna()
        vc = sub[grp_col].value_counts()
        sub = sub[sub[grp_col].isin(vc[vc >= 30].index)]
        groups = [g[val_col].values for _, g in sub.groupby(grp_col)]
        if len(groups) < 2:
            continue
        f_stat, f_p = stats.f_oneway(*groups)
        kw_stat, kw_p = stats.kruskal(*groups)
        all_vals = sub[val_col].values
        grand_mean = np.mean(all_vals)
        ss_between = sum(len(g) * (np.mean(g) - grand_mean) ** 2 for g in groups)
        ss_total = np.sum((all_vals - grand_mean) ** 2)
        eta2 = float(ss_between / ss_total) if ss_total > 0 else 0.0
        eps2 = float((kw_stat - len(groups) + 1) / (len(all_vals) - len(groups)))
        grp_stats = sub.groupby(grp_col)[val_col].agg(
            n="count", mean="mean", sd="std", median="median", p90=lambda x: x.quantile(0.90)
        )
        multi_group[label] = {
            "n": int(len(all_vals)),
            "k": int(len(groups)),
            "f_stat": float(f_stat),
            "f_p": float(f_p),
            "eta2": round(eta2, 4),
            "kw_h": float(kw_stat),
            "kw_p": float(kw_p),
            "epsilon2": round(eps2, 4),
            "breakdown": {
                str(idx): {m: round(float(val), 3) for m, val in row.items()}
                for idx, row in grp_stats.sort_values("mean", ascending=False).iterrows()
            },
        }

    # Hub customs same-day rate & >90d aging summary
    hub_customs = (
        df.dropna(subset=["customs_clear", "entry_hub_grp"])
        .groupby("entry_hub_grp")["customs_clear"]
        .agg(n="count", mean_days="mean", same_day_pct=lambda s: (s <= 0).mean() * 100.0)
        .sort_values("n", ascending=False)
    )
    hub_aging = (
        df.dropna(subset=["wh_dwell", "actual_hub_grp"])
        .groupby("actual_hub_grp")["wh_dwell"]
        .agg(n="count", mean_days="mean", median_days="median", aging90_pct=lambda s: (s > 90).mean() * 100.0)
        .sort_values("n", ascending=False)
    )

    # 4. Two-Way ANOVA Interactions
    two_way = {}
    for formula, cols, label in [
        ("wh_dwell ~ C(actual_hub_grp) * C(powertrain)", ["wh_dwell", "actual_hub_grp", "powertrain"], "Dwell_Hub_x_Powertrain"),
        ("last_mile ~ C(market_region) * C(wh_transferred)", ["last_mile", "market_region", "wh_transferred"], "LastMile_Region_x_Transship"),
        ("margin_pct ~ C(powertrain) * C(market_region)", ["margin_pct", "powertrain", "market_region"], "Margin_Powertrain_x_Region"),
    ]:
        sub = df[cols].replace("", np.nan).dropna().copy()
        for c in cols[1:]:
            vc = sub[c].value_counts()
            sub = sub[sub[c].isin(vc[vc >= 100].index)]
        mod = smf.ols(formula, data=sub).fit()
        aov = anova_lm(mod, typ=2)
        ss_tot = float(aov["sum_sq"].sum())
        two_way[label] = {
            "n": int(len(sub)),
            "r2": round(float(mod.rsquared), 4),
            "terms": {
                str(idx): {
                    "f": float(row["F"]) if pd.notna(row["F"]) else None,
                    "p": float(row["PR(>F)"]) if pd.notna(row["PR(>F)"]) else None,
                    "eta_sq": round(float(row["sum_sq"] / ss_tot), 4),
                }
                for idx, row in aov.iterrows()
                if str(idx) != "Residual"
            },
        }

    # 5. OLS (HC3) & Logistic Regression Models (dynamic modal reference categories)
    df["log_wh_dwell"] = np.log1p(df["wh_dwell"])
    df["log_last_mile"] = np.log1p(df["last_mile"])
    df["po_price_k"] = df["po_price"] / 1000.0
    df["dealer_vol_k"] = df["dealer_volume"] / 1000.0
    df["bl_batch_100"] = df["bl_batch_size"] / 100.0
    df["voyage_batch_100"] = df["voyage_batch_size"] / 100.0
    df["ata_year_cat"] = df["ata_year"].dropna().astype(int).astype(str)
    df["ata_qtr_cat"] = df["ata_quarter"].dropna().astype(int).astype(str)
    df["dwell_gt_90"] = np.where(df["wh_dwell"].notna(), (df["wh_dwell"] > 90).astype(float), np.nan)

    ref_hub = _modal_category(df["actual_hub_grp"])
    ref_port = _modal_category(df["entry_hub_grp"])
    ref_reg = _modal_category(df["market_region"].replace("", np.nan))
    ref_model = _modal_category(df["model_code"])

    ols_models = {
        "wh_dwell": run_ols_model(
            df,
            f"wh_dwell ~ C(actual_hub_grp, Treatment('{ref_hub}')) + C(powertrain, Treatment('ICE')) + wh_transferred + eta_delay + sea_transit + bl_batch_100 + po_price_k + C(market_region, Treatment('{ref_reg}')) + C(ata_year_cat) + C(ata_qtr_cat)",
            ["wh_dwell", "actual_hub_grp", "powertrain", "wh_transferred", "eta_delay", "sea_transit", "bl_batch_100", "po_price_k", "market_region", "ata_year_cat", "ata_qtr_cat"],
            "OLS: Compound Dwell Time (Days)",
        ),
        "log_wh_dwell": run_ols_model(
            df,
            f"log_wh_dwell ~ C(actual_hub_grp, Treatment('{ref_hub}')) + C(powertrain, Treatment('ICE')) + wh_transferred + eta_delay + sea_transit + bl_batch_100 + po_price_k + C(market_region, Treatment('{ref_reg}')) + C(ata_year_cat) + C(ata_qtr_cat)",
            ["log_wh_dwell", "actual_hub_grp", "powertrain", "wh_transferred", "eta_delay", "sea_transit", "bl_batch_100", "po_price_k", "market_region", "ata_year_cat", "ata_qtr_cat"],
            "OLS: Log Compound Dwell ln(1 + wh_dwell)",
        ),
        "last_mile": run_ols_model(
            df,
            f"last_mile ~ C(market_region, Treatment('{ref_reg}')) + C(actual_hub_grp, Treatment('{ref_hub}')) + wh_transferred + is_cross_city + C(powertrain, Treatment('ICE')) + dealer_vol_k + C(ata_year_cat) + C(ata_qtr_cat)",
            ["last_mile", "market_region", "actual_hub_grp", "wh_transferred", "is_cross_city", "powertrain", "dealer_vol_k", "ata_year_cat", "ata_qtr_cat"],
            "OLS: Last-Mile Haulage Time (Days)",
        ),
        "sea_transit": run_ols_model(
            df,
            f"sea_transit ~ C(entry_hub_grp, Treatment('{ref_port}')) + C(powertrain, Treatment('ICE')) + voyage_batch_100 + C(ata_year_cat) + C(ata_qtr_cat)",
            ["sea_transit", "entry_hub_grp", "powertrain", "voyage_batch_100", "ata_year_cat", "ata_qtr_cat"],
            "OLS: Ocean Transit Time (Days)",
        ),
        "margin_pct": run_ols_model(
            df,
            f"margin_pct ~ C(powertrain, Treatment('ICE')) + C(model_code, Treatment('{ref_model}')) + C(market_region, Treatment('{ref_reg}')) + po_price_k + wh_dwell + wh_transferred + eta_delay + dealer_vol_k + C(ata_year_cat)",
            ["margin_pct", "powertrain", "model_code", "market_region", "po_price_k", "wh_dwell", "wh_transferred", "eta_delay", "dealer_vol_k", "ata_year_cat"],
            "OLS: Gross Margin %",
        ),
        "e2e_port_to_cust": run_ols_model(
            df,
            f"e2e_port_to_cust ~ C(entry_hub_grp, Treatment('{ref_port}')) + wh_transferred + eta_delay + port_to_gatein + C(powertrain, Treatment('ICE')) + C(market_region, Treatment('{ref_reg}')) + bl_batch_100 + C(ata_year_cat) + C(ata_qtr_cat)",
            ["e2e_port_to_cust", "entry_hub_grp", "wh_transferred", "eta_delay", "port_to_gatein", "powertrain", "market_region", "bl_batch_100", "ata_year_cat", "ata_qtr_cat"],
            "OLS: End-to-End Port-to-Customer Lead Time (Days)",
        ),
    }

    logit_models = {
        "vessel_late": run_logit_model(
            df,
            f"is_vessel_late ~ C(entry_hub_grp, Treatment('{ref_port}')) + C(ata_year_cat) + C(ata_qtr_cat) + voyage_batch_100 + C(powertrain, Treatment('ICE'))",
            ["is_vessel_late", "entry_hub_grp", "ata_year_cat", "ata_qtr_cat", "voyage_batch_100", "powertrain"],
            "Logit: Late Vessel Arrival (ATA > ETA)",
        ),
        "transshipment": run_logit_model(
            df,
            f"wh_transferred ~ C(entry_hub_grp, Treatment('{ref_port}')) + C(market_region, Treatment('{ref_reg}')) + C(powertrain, Treatment('ICE')) + eta_delay + C(ata_year_cat)",
            ["wh_transferred", "entry_hub_grp", "market_region", "powertrain", "eta_delay", "ata_year_cat"],
            "Logit: Hub Transshipment (Entry != Actual Hub)",
        ),
        "registration": run_logit_model(
            df,
            f"is_registered_num ~ C(powertrain, Treatment('ICE')) + C(market_region, Treatment('{ref_reg}')) + wh_dwell + wh_transferred + po_price_k + C(ata_year_cat)",
            ["is_registered_num", "powertrain", "market_region", "wh_dwell", "wh_transferred", "po_price_k", "ata_year_cat"],
            "Logit: Vehicle Registration",
        ),
        "aging_90d": run_logit_model(
            df,
            f"dwell_gt_90 ~ C(actual_hub_grp, Treatment('{ref_hub}')) + C(powertrain, Treatment('ICE')) + wh_transferred + eta_delay + bl_batch_100 + po_price_k + C(ata_year_cat)",
            ["dwell_gt_90", "actual_hub_grp", "powertrain", "wh_transferred", "eta_delay", "bl_batch_100", "po_price_k", "ata_year_cat"],
            "Logit: Aging Inventory SLA Breach (>90d Dwell)",
        ),
    }

    # 6. Yearly & Monthly Trends (Years 2..6)
    yearly_df = (
        df[df["ata_year"].isin([2002, 2003, 2004, 2005, 2006])]
        .groupby("ata_year")
        .agg(
            units=("vehicle_id", "size"),
            sea_transit_mean=("sea_transit", "mean"),
            sea_transit_med=("sea_transit", "median"),
            eta_delay_med=("eta_delay", "median"),
            late_pct=("is_vessel_late", lambda s: s.mean() * 100.0),
            wh_dwell_mean=("wh_dwell", "mean"),
            wh_dwell_med=("wh_dwell", "median"),
            last_mile_med=("last_mile", "median"),
            e2e_port_med=("e2e_port_to_cust", "median"),
            margin_pct_mean=("margin_pct", "mean"),
            transfer_pct=("wh_transferred", lambda s: s.mean() * 100.0),
            reg_pct=("is_registered_num", lambda s: s.mean() * 100.0),
        )
    )
    yearly_summary = {
        f"Year {int(y) - 2000}": {k: round(float(v), 2) for k, v in row.items()}
        for y, row in yearly_df.iterrows()
    }

    ts_sub = df[(df["vessel_ata_date_dt"] >= "2002-07-01") & (df["vessel_ata_date_dt"] <= "2006-09-30")].copy()
    ts_sub["ym"] = ts_sub["vessel_ata_date_dt"].dt.to_period("M")
    monthly = (
        ts_sub.groupby("ym")
        .agg(
            units=("vehicle_id", "size"),
            sea_transit_med=("sea_transit", "median"),
            wh_dwell_med=("wh_dwell", "median"),
            margin_pct_med=("margin_pct", "median"),
            phev_share=("powertrain", lambda s: (s == "PHEV").mean() * 100.0),
            bev_share=("powertrain", lambda s: (s == "BEV").mean() * 100.0),
            transfer_rate=("wh_transferred", lambda s: s.mean() * 100.0),
        )
        .reset_index()
    )
    monthly["t_idx"] = np.arange(len(monthly))
    monthly_trends = {}
    for metric in ["units", "sea_transit_med", "wh_dwell_med", "margin_pct_med", "phev_share", "bev_share", "transfer_rate"]:
        m_df = monthly[["t_idx", metric]].dropna()
        if len(m_df) >= 6:
            slope, _, r_val, p_val, _ = stats.linregress(m_df["t_idx"], m_df[metric])
            rho, sp_p = stats.spearmanr(m_df["t_idx"], m_df[metric])
            monthly_trends[metric] = {
                "slope_per_year": round(float(slope * 12), 3),
                "pearson_r": round(float(r_val), 3),
                "p_val": float(p_val),
                "spearman_rho": round(float(rho), 3),
                "spearman_p": float(sp_p),
            }

    results = {
        "hygiene": hygiene,
        "kpi_summary": kpi_summary,
        "concentration": concentration,
        "gof_tests": gof_tests,
        "chi_independence": chi_independence,
        "two_group_tests": two_group,
        "multi_group_tests": multi_group,
        "hub_customs_speed": {
            str(idx): {m: round(float(val), 2) for m, val in row.items()}
            for idx, row in hub_customs.iterrows()
        },
        "hub_aging_summary": {
            str(idx): {m: round(float(val), 2) for m, val in row.items()}
            for idx, row in hub_aging.iterrows()
        },
        "two_way_anova": two_way,
        "ols_models": ols_models,
        "logit_models": logit_models,
        "yearly_summary": yearly_summary,
        "monthly_trends": monthly_trends,
        "reference_categories": {
            "actual_hub": ref_hub,
            "entry_hub": ref_port,
            "market_region": ref_reg,
            "model_code": ref_model,
        },
    }

    out_path = work_dir / "lead_time_bottlenecks_results.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(
        f"[OK] Saved lead_time_bottlenecks_results.json | "
        f"Mean Sea={kpi_summary['sea_transit']['mean']:.2f}d | "
        f"Mean Dwell={kpi_summary['wh_dwell']['mean']:.2f}d | "
        f"Mean BillingLag={kpi_summary['invoice_lag']['mean']:.2f}d | "
        f"OLS Dwell R2={ols_models['wh_dwell']['r2']:.3f}"
    )
    return results


if __name__ == "__main__":
    main()
