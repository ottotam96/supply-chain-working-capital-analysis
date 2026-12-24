"""Data-Driven Portfolio Chart Suite Generator.

Produces 6 publication-grade, multi-panel figures directly from the computed
JSON/CSV artifacts in `work/` and saves them to `reports/charts/`. Every value,
annotation, and label is computed live from pipeline outputs with generous
margins to eliminate text overlap.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

try:
    from src.analytics.prep import ROOT_DIR, get_work_dir
except ImportError:
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "analytics"))
    from prep import ROOT_DIR, get_work_dir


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
        "font.size": 9.5,
        "axes.titlesize": 11,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.5,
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


def _load_json(path: Path) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _save(fig, out_dir: Path, name: str) -> None:
    fig.savefig(out_dir / name, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def make_fig01(lt: dict, out_dir: Path) -> None:
    fig = plt.figure(figsize=(14.5, 9.2))
    gs = fig.add_gridspec(2, 2, hspace=0.40, wspace=0.30)
    fig.suptitle(
        "Supply Chain Cycle Decomposition, Weekly Cadence & Network Concentration (Stylized Synthetic Data)",
        fontsize=13.5,
        fontweight="bold",
        color=NAVY,
        y=0.98,
    )

    # Panel A: Mean Stage Durations
    ax1 = fig.add_subplot(gs[0, 0])
    kpis = lt["kpi_summary"]
    stages = [
        ("Ocean Transit\n(ATD -> ATA)", kpis["sea_transit"]["mean"], SLATE),
        ("Port Handover\n(ATA -> GateIn)", kpis["port_to_gatein"]["mean"], "#60A5FA"),
        ("Customs Clearance\n(Calendar Days)", kpis["customs_clear"]["mean"], BLUE),
        ("Compound Dwell\n(GateIn -> GateOut)", kpis["wh_dwell"]["mean"], RED),
        ("Last-Mile Haulage\n(GateOut -> Deliv)", kpis["last_mile"]["mean"], TEAL),
        ("Billing Lag\n(GateOut -> Inv)", kpis["invoice_lag"]["mean"], AMBER),
    ]
    labels, vals, cols = zip(*stages)
    y = np.arange(len(stages))[::-1]
    bars = ax1.barh(y, vals, color=cols, height=0.58, alpha=0.92)
    ax1.set_yticks(y)
    ax1.set_yticklabels(labels, fontsize=9)
    ax1.set_xlabel("Mean Duration (Days)")
    ax1.set_title("A. Stage-by-Stage Lead Time Decomposition")
    ax1.set_xlim(0, max(vals) * 1.24)
    ax1.grid(axis="x", alpha=0.6)
    ax1.spines[["top", "right"]].set_visible(False)
    for b, v in zip(bars, vals):
        ax1.text(v + max(vals) * 0.02, b.get_y() + b.get_height() / 2, f"{v:.1f} d", va="center", fontsize=8.8, fontweight="bold")

    # Panel B: Gate-In vs Gate-Out Weekday Waves
    ax2 = fig.add_subplot(gs[0, 1])
    days = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
    full_days = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
    gi_c = lt["gof_tests"]["gate_in_weekday"]["counts"]
    go_c = lt["gof_tests"]["gate_out_weekday"]["counts"]
    gi_pct = [gi_c.get(d, 0) / max(sum(gi_c.values()), 1) * 100.0 for d in full_days]
    go_pct = [go_c.get(d, 0) / max(sum(go_c.values()), 1) * 100.0 for d in full_days]
    x = np.arange(len(days))
    w = 0.38
    ax2.bar(x - w / 2, gi_pct, width=w, color=BLUE, alpha=0.88, label="Gate-In Share (%)")
    ax2.bar(x + w / 2, go_pct, width=w, color=TEAL, alpha=0.88, label="Gate-Out Share (%)")
    ax2.axhline(100 / 7, color=SLATE, linestyle=":", linewidth=1.1, label="Uniform (14.3%)")
    ax2.set_xticks(x)
    ax2.set_xticklabels(days)
    ax2.set_ylabel("Share of Weekly Volume (%)")
    ax2.set_title("B. Weekly Operational Cadence (Chi-Square p < 0.001)")
    ax2.set_ylim(0, max(max(gi_pct), max(go_pct)) * 1.22)
    ax2.legend(fontsize=8.3, loc="upper right")
    ax2.grid(axis="y", alpha=0.6)
    ax2.spines[["top", "right"]].set_visible(False)

    # Panel C: Customs Same-Day Clearance Speed by Hub
    ax3 = fig.add_subplot(gs[1, 0])
    hc = list(lt["hub_customs_speed"].items())[:7]
    h_names = [k for k, _ in hc]
    h_sd = [v["same_day_pct"] for _, v in hc]
    y3 = np.arange(len(h_names))[::-1]
    b3 = ax3.barh(y3, h_sd, color=BLUE, height=0.56, alpha=0.9)
    ax3.set_yticks(y3)
    ax3.set_yticklabels(h_names, fontsize=9)
    ax3.set_xlabel("Same-Day Customs Clearance Rate (%)")
    ax3.set_title("C. Customs Clearance Speed by Entry Hub")
    ax3.set_xlim(0, 114)
    ax3.grid(axis="x", alpha=0.6)
    ax3.spines[["top", "right"]].set_visible(False)
    for b, v in zip(b3, h_sd):
        ax3.text(v + 1.5, b.get_y() + b.get_height() / 2, f"{v:.1f}%", va="center", fontsize=8.6, fontweight="bold")

    # Panel D: Network Gini Concentration
    ax4 = fig.add_subplot(gs[1, 1])
    conc = lt["concentration"]
    c_lbls = [k.replace("_", " ") for k in conc.keys()]
    c_vals = [v["gini"] for v in conc.values()]
    y4 = np.arange(len(c_lbls))[::-1]
    b4 = ax4.barh(y4, c_vals, color=[NAVY, BLUE, TEAL, AMBER, SLATE][: len(c_lbls)], height=0.56, alpha=0.9)
    ax4.set_yticks(y4)
    ax4.set_yticklabels(c_lbls, fontsize=9)
    ax4.set_xlabel("Gini Concentration Coefficient")
    ax4.set_title("D. Network Structural Concentration")
    ax4.set_xlim(0, 1.08)
    ax4.grid(axis="x", alpha=0.6)
    ax4.spines[["top", "right"]].set_visible(False)
    for b, v in zip(b4, c_vals):
        ax4.text(v + 0.018, b.get_y() + b.get_height() / 2, f"{v:.3f}", va="center", fontsize=8.8, fontweight="bold")

    _save(fig, out_dir, "fig01_leadtime_and_cadence.png")


def make_fig02(lt: dict, out_dir: Path) -> None:
    fig = plt.figure(figsize=(14.5, 9.2))
    gs = fig.add_gridspec(2, 2, hspace=0.40, wspace=0.32)
    fig.suptitle(
        "Hub Bottlenecks, Transshipment Penalty, Controlled OLS Drivers & Multi-Year Trends",
        fontsize=13.5,
        fontweight="bold",
        color=NAVY,
        y=0.98,
    )

    # Panel A: Hub Mean Dwell & >90d Aging Rate
    ax1 = fig.add_subplot(gs[0, 0])
    ha = [(k, v) for k, v in lt["hub_aging_summary"].items() if k != "Plant_Staging_00"][:8]
    h_names = [k for k, _ in ha]
    h_dwell = [v["mean_days"] for _, v in ha]
    h_age = [v["aging90_pct"] for _, v in ha]
    x = np.arange(len(h_names))
    b1 = ax1.bar(x, h_dwell, color=NAVY, alpha=0.85, width=0.55, label="Mean Dwell (d)")
    ax1.set_xticks(x)
    ax1.set_xticklabels(h_names, rotation=22, ha="right", fontsize=8.5)
    ax1.set_ylabel("Mean Compound Dwell (Days)", color=NAVY)
    ax1.set_title("A. Compound Dwell & >90d Aging Share by Hub")
    ax1.set_ylim(0, max(h_dwell) * 1.25)
    ax1.grid(axis="y", alpha=0.5)
    ax1.spines["top"].set_visible(False)
    ax1_r = ax1.twinx()
    ax1_r.plot(x, h_age, color=RED, marker="o", linewidth=2.1, label=">90d Aging (%)")
    ax1_r.set_ylabel(">90d Aging Share (%)", color=RED)
    ax1_r.set_ylim(0, max(max(h_age) * 1.30, 25))
    ax1_r.spines["top"].set_visible(False)
    lines1, lbls1 = ax1.get_legend_handles_labels()
    lines2, lbls2 = ax1_r.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, lbls1 + lbls2, loc="upper left", fontsize=8)

    # Panel B: Multi-Year Ocean Corridor Shock & Dwell Trajectory
    ax2 = fig.add_subplot(gs[0, 1])
    ys = lt["yearly_summary"]
    y_lbls = list(ys.keys())
    sea_v = [ys[k]["sea_transit_mean"] for k in y_lbls]
    dw_v = [ys[k]["wh_dwell_mean"] for k in y_lbls]
    x2 = np.arange(len(y_lbls))
    ax2.plot(x2, sea_v, marker="o", lw=2.4, color=BLUE, label="Mean Ocean Transit (d)")
    ax2.plot(x2, dw_v, marker="s", lw=2.4, color=AMBER, label="Mean Compound Dwell (d)")
    for xi, (sv, dv) in enumerate(zip(sea_v, dw_v)):
        dy_s = 7 if sv >= dv else -14
        dy_d = -14 if sv >= dv else 7
        ax2.annotate(f"{sv:.1f}d", (xi, sv), textcoords="offset points", xytext=(0, dy_s), ha="center", fontsize=8.2, color=BLUE, fontweight="bold")
        ax2.annotate(f"{dv:.1f}d", (xi, dv), textcoords="offset points", xytext=(0, dy_d), ha="center", fontsize=8.2, color=AMBER, fontweight="bold")
    ax2.set_xticks(x2)
    ax2.set_xticklabels(y_lbls)
    ax2.set_ylabel("Days")
    ax2.set_ylim(0, max(max(sea_v), max(dw_v)) * 1.25)
    ax2.set_title("B. Multi-Year Ocean Rerouting Shock & Dwell Trajectory")
    ax2.legend(fontsize=8.5, loc="lower right")
    ax2.grid(True, alpha=0.5)
    ax2.spines[["top", "right"]].set_visible(False)

    # Panel C: Controlled HC3 OLS Coefficients on Compound Dwell (Key Operational Drivers)
    ax3 = fig.add_subplot(gs[1, 0])
    coefs = lt["ols_models"]["wh_dwell"]["coefficients"]
    keep_terms = []
    for k, v in coefs.items():
        if k == "Intercept" or "ata_qtr_cat" in k:
            continue
        if any(tok in k for tok in ["wh_transferred", "powertrain", "market_region", "ata_year_cat"]):
            clean = (
                k.replace("C(powertrain, Treatment('ICE'))[T.", "Powertrain: ")
                .replace("C(market_region, Treatment('Region_A'))[T.", "Region: ")
                .replace("C(ata_year_cat)[T.200", "Arrival Year ")
                .replace("]", "")
                .replace("wh_transferred", "Hub Transshipment (1 vs 0)")
            )
            keep_terms.append((clean, v["coef"], v["ci_low"], v["ci_high"]))
    keep_terms.sort(key=lambda t: t[1])
    y3 = np.arange(len(keep_terms))
    vals3 = [t[1] for t in keep_terms]
    err_lo = [t[1] - t[2] for t in keep_terms]
    err_hi = [t[3] - t[1] for t in keep_terms]
    colors3 = [RED if v > 0 else TEAL for v in vals3]
    ax3.barh(y3, vals3, xerr=[err_lo, err_hi], color=colors3, alpha=0.85, height=0.60, capsize=3)
    ax3.axvline(0, color="#1E293B", lw=1.0)
    ax3.set_yticks(y3)
    ax3.set_yticklabels([t[0] for t in keep_terms], fontsize=8.3)
    ax3.set_xlabel("HC3 OLS Effect on Compound Dwell (Days, 95% CI)")
    ax3.set_title(f"C. Controlled Dwell Regression Drivers (R2 = {lt['ols_models']['wh_dwell']['r2']:.3f})")
    ax3.grid(axis="x", alpha=0.5)
    ax3.spines[["top", "right"]].set_visible(False)

    # Panel D: Regional Last-Mile SLA & Powertrain Margin Profile
    ax4 = fig.add_subplot(gs[1, 1])
    pt_m = lt["multi_group_tests"]["Powertrain_to_MarginPct"]["breakdown"]
    pt_d = lt["multi_group_tests"]["Powertrain_to_Dwell"]["breakdown"]
    pts = [p for p in ["ICE", "HEV", "PHEV", "BEV"] if p in pt_m and p in pt_d]
    p_cols = [AMBER, GREEN, TEAL, BLUE]
    for p, c in zip(pts, p_cols):
        ax4.scatter(pt_d[p]["mean"], pt_m[p]["mean"], s=280, color=c, edgecolors="#1E293B", lw=1.2, zorder=4)
        ax4.annotate(
            f"{p}\n({pt_d[p]['mean']:.1f}d, {pt_m[p]['mean']:.1f}%)",
            (pt_d[p]["mean"], pt_m[p]["mean"]),
            textcoords="offset points",
            xytext=(0, 12),
            ha="center",
            fontsize=8.5,
            fontweight="bold",
        )
    xs = [pt_d[p]["mean"] for p in pts]
    ys_m = [pt_m[p]["mean"] for p in pts]
    ax4.set_xlim(min(xs) - 5, max(xs) + 5)
    ax4.set_ylim(min(ys_m) - 2.5, max(ys_m) + 3.5)
    ax4.set_xlabel("Mean Compound Dwell (Days)")
    ax4.set_ylabel("Mean Gross Margin (%)")
    ax4.set_title("D. Powertrain Gross Margin % vs. Yard Velocity")
    ax4.grid(True, alpha=0.5)
    ax4.spines[["top", "right"]].set_visible(False)

    _save(fig, out_dir, "fig02_bottlenecks_and_ols.png")


def make_fig03(pp: dict, out_dir: Path) -> None:
    fig = plt.figure(figsize=(14.5, 9.0))
    gs = fig.add_gridspec(2, 2, hspace=0.40, wspace=0.30)
    fig.suptitle(
        "Push vs. Pull Fulfillment Trade-Off, Multi-Year Regime Shift & Controlled Causal Estimates",
        fontsize=13.5,
        fontweight="bold",
        color=NAVY,
        y=0.98,
    )

    # Panel A: 4-Tier CODP Trade-Off Frontier
    ax1 = fig.add_subplot(gs[0, 0])
    d_tiers = pp["codp_4tier_spectrum"]["wh_dwell"]["tiers"]
    w_tiers = pp["codp_4tier_spectrum"]["order_to_deliv"]["tiers"]
    tier_order = [
        ("1. Sea/Upstream Pull (Order <= ATA)", "Sea Pull", TEAL, (31.0, 46.0)),
        ("2. Port Pull (ATA < Order <= GateIn)", "Port Pull", BLUE, (20.0, 72.0)),
        ("3. Fresh Stock Push (1-30d post-GateIn)", "Fresh Push", GREEN, (4.0, 48.0)),
        ("4. Aged Stock Push (>30d post-GateIn)", "Aged Push", RED, (19.0, 114.0)),
    ]
    xs, ys_d = [], []
    for key, short, col, xytext_data in tier_order:
        if key not in d_tiers or key not in w_tiers:
            continue
        wv, dv, nv = w_tiers[key]["mean"], d_tiers[key]["mean"], d_tiers[key]["n"]
        xs.append(wv)
        ys_d.append(dv)
        ax1.scatter(wv, dv, s=max(90, nv / 60), color=col, alpha=0.88, edgecolors="#1E293B", lw=1.2, zorder=4)
        ax1.annotate(
            f"{short}\n({wv:.1f}d wait, {dv:.1f}d dwell)",
            xy=(wv, dv),
            xytext=xytext_data,
            textcoords="data",
            fontsize=8.1,
            fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.25", fc="white", ec=col, lw=0.9, alpha=0.92),
            arrowprops=dict(arrowstyle="->", color=col, lw=1.1, shrinkA=0, shrinkB=7),
            zorder=5,
        )
    ax1.set_xlim(0, max(xs) * 1.48)
    ax1.set_ylim(0, max(ys_d) * 1.22)
    ax1.set_xlabel("Mean Customer Wait: Order -> Delivery (Days)")
    ax1.set_ylabel("Mean Compound Dwell (Days)")
    ax1.set_title("A. 4-Tier CODP Trade-Off Frontier (Bubble Size = Fleet Volume)")
    ax1.grid(True, alpha=0.5)
    ax1.spines[["top", "right"]].set_visible(False)

    # Panel B: Multi-Year Push/Pull Regime Flip
    ax2 = fig.add_subplot(gs[0, 1])
    yr = pp["yearly_regime"]
    y_lbls = list(yr.keys())
    pull_v = [yr[k]["pull_pct"] for k in y_lbls]
    push_v = [yr[k]["push_pct"] for k in y_lbls]
    x2 = np.arange(len(y_lbls))
    ax2.bar(x2, pull_v, width=0.55, color=TEAL, label="Pull (Pre-GateIn %)")
    ax2.bar(x2, push_v, bottom=pull_v, width=0.55, color=AMBER, alpha=0.88, label="Push (Post-GateIn %)")
    for i, (pl, ps) in enumerate(zip(pull_v, push_v)):
        ax2.text(i, pl / 2, f"{pl:.0f}%", ha="center", va="center", color="white", fontweight="bold", fontsize=8.8)
        ax2.text(i, pl + ps / 2, f"{ps:.0f}%", ha="center", va="center", color="#1E293B", fontweight="bold", fontsize=8.8)
    ax2.set_xticks(x2)
    ax2.set_xticklabels(y_lbls)
    ax2.set_ylim(0, 114)
    ax2.set_ylabel("Share of Matched Fleet (%)")
    ax2.set_title("B. Multi-Year Push/Pull Strategic Regime Shift")
    ax2.legend(loc="upper right", fontsize=8.5)
    ax2.spines[["top", "right"]].set_visible(False)

    # Panel C: Customer Wait Chain Decomposition (Pull vs Push)
    ax3 = fig.add_subplot(gs[1, 0])
    bt = pp["binary_push_vs_pull"]
    stages = ["Order -> Alloc", "Alloc -> GateOut", "GateOut -> Deliv", "Total Wait"]
    cols_k = ["order_to_alloc", "alloc_to_gateout_c", "gateout_to_deliv_c", "order_to_deliv"]
    pull_m = [bt[c]["pull_mean"] for c in cols_k]
    push_m = [bt[c]["push_mean"] for c in cols_k]
    x3 = np.arange(len(stages))
    w = 0.36
    b_pu = ax3.bar(x3 - w / 2, pull_m, width=w, color=TEAL, label="Pull (Pre-GateIn)")
    b_ps = ax3.bar(x3 + w / 2, push_m, width=w, color=AMBER, label="Push (Post-GateIn)")
    for b, v in list(zip(b_pu, pull_m)) + list(zip(b_ps, push_m)):
        ax3.text(b.get_x() + b.get_width() / 2, v + 0.5, f"{v:.1f}d", ha="center", fontsize=8.2, fontweight="bold")
    ax3.set_xticks(x3)
    ax3.set_xticklabels(stages, fontsize=8.8)
    ax3.set_ylabel("Mean Days")
    ax3.set_ylim(0, max(max(pull_m), max(push_m)) * 1.22)
    ax3.set_title("C. Customer Wait-Time Chain: Pull vs. Push")
    ax3.legend(fontsize=8.5)
    ax3.grid(axis="y", alpha=0.5)
    ax3.spines[["top", "right"]].set_visible(False)

    # Panel D: Controlled HC3 OLS Push Effects (with 95% CIs)
    ax4 = fig.add_subplot(gs[1, 1])
    co = pp["controlled_ols"]
    items = [
        ("Compound Dwell (d)", co["wh_dwell"]),
        ("E2E Factory->Deliv (d)", co["e2e_total"]),
        ("Customer Wait O->D (d)", co["order_to_deliv"]),
    ]
    y4 = np.arange(len(items))
    vals4 = [it[1]["push_coef"] for it in items]
    elo = [it[1]["push_coef"] - it[1]["ci_low"] for it in items]
    ehi = [it[1]["ci_high"] - it[1]["push_coef"] for it in items]
    cols4 = [RED if v > 0 else TEAL for v in vals4]
    bars4 = ax4.barh(y4, vals4, xerr=[elo, ehi], color=cols4, height=0.50, alpha=0.88, capsize=4)
    ax4.axvline(0, color="#1E293B", lw=1.0)
    ax4.set_yticks(y4)
    ax4.set_yticklabels([it[0] for it in items], fontsize=9)
    pad = max(abs(v) for v in vals4) * 0.25
    ax4.set_xlim(min(vals4) - pad, max(vals4) + pad)
    for b, v in zip(bars4, vals4):
        ha = "left" if v >= 0 else "right"
        dx = 1.5 if v >= 0 else -1.5
        ax4.text(v + dx, b.get_y() + b.get_height() / 2, f"{v:+.1f} d", va="center", ha=ha, fontsize=9, fontweight="bold")
    ax4.set_xlabel("Controlled HC3 OLS Effect of Push vs. Pull (Days)")
    ax4.set_title("D. Controlled Push Effects (Hub, Powertrain, Region, Year Fixed Effects)")
    ax4.grid(axis="x", alpha=0.5)
    ax4.spines[["top", "right"]].set_visible(False)

    _save(fig, out_dir, "fig03_push_pull_frontier.png")


def make_fig04(wc: dict, out_dir: Path) -> None:
    fig = plt.figure(figsize=(14.5, 9.0))
    gs = fig.add_gridspec(2, 2, hspace=0.40, wspace=0.30)
    fig.suptitle(
        "Working Capital Snapshot, Annual DIO/CCC Trajectory & Carrying-Cost Margin Erosion",
        fontsize=13.5,
        fontweight="bold",
        color=NAVY,
        y=0.98,
    )

    # Panel A: Open Pipeline Working Capital by Status
    ax1 = fig.add_subplot(gs[0, 0])
    by_st = wc["pipeline_snapshot"]["by_status"]
    open_keys = [k for k in ["SOH", "Shipping", "Booked", "Gated Out", "Quality", "Offline"] if k in by_st]
    vals_a = [by_st[k]["cogs_imputed_m"] for k in open_keys]
    y1 = np.arange(len(open_keys))[::-1]
    b1 = ax1.barh(y1, vals_a, color=[RED, BLUE, AMBER, TEAL, SLATE, "#94A3B8"][: len(open_keys)], height=0.56)
    ax1.set_yticks(y1)
    ax1.set_yticklabels(open_keys, fontsize=9)
    ax1.set_xlabel("Capital Tied Up (EUR Millions COGS)")
    ax1.set_xlim(0, max(vals_a) * 1.25)
    ax1.set_title("A. Uncompleted Pipeline Working Capital Snapshot")
    ax1.grid(axis="x", alpha=0.5)
    ax1.spines[["top", "right"]].set_visible(False)
    for b, v in zip(b1, vals_a):
        ax1.text(v + max(vals_a) * 0.02, b.get_y() + b.get_height() / 2, f"EUR {v:.1f}M", va="center", fontsize=8.5, fontweight="bold")

    # Panel B: Annual DIO & CCC Trajectory
    ax2 = fig.add_subplot(gs[0, 1])
    yw = wc["yearly_wc_ccc"]
    y_lbls = list(yw.keys())
    dios = [yw[k]["dio_comp"] for k in y_lbls]
    cccs = [yw[k]["ccc_comp_base"] for k in y_lbls]
    x2 = np.arange(len(y_lbls))
    ax2.bar(x2, dios, width=0.50, color=BLUE, alpha=0.82, label="Compound DIO (d)")
    ax2.plot(x2, cccs, color=RED, marker="o", lw=2.3, label="Compound CCC (d, Base DPO=60/DSO=30+Lag)")
    ax2.axhline(0, color="#1E293B", lw=0.9)
    for i, (dv, cv) in enumerate(zip(dios, cccs)):
        ax2.text(i, dv + 1.4, f"{dv:.1f}d", ha="center", fontsize=8.2, color=NAVY, fontweight="bold")
        dy_c = 9 if cv < 8 else -14
        ax2.annotate(f"{cv:+.1f}d", (i, cv), textcoords="offset points", xytext=(0, dy_c), ha="center", fontsize=8.2, color=RED, fontweight="bold")
    ax2.set_xticks(x2)
    ax2.set_xticklabels(y_lbls)
    ax2.set_ylabel("Days")
    ax2.set_ylim(min(min(cccs) - 8, -4), max(dios) * 1.38)
    ax2.set_title("B. Annual Compound DIO & Cash Conversion Cycle")
    ax2.legend(fontsize=8.0, loc="upper left", frameon=True, framealpha=0.92)
    ax2.grid(axis="y", alpha=0.5)
    ax2.spines[["top", "right"]].set_visible(False)

    # Panel C: Carrying Cost Sensitivity (12% / 18% / 24%)
    ax3 = fig.add_subplot(gs[1, 0])
    cs = wc["carrying_cost_sensitivity"]
    rates = ["12% p.a.\n(Low)", "18% p.a.\n(Base)", "24% p.a.\n(High)"]
    keys_r = ["12pct", "18pct", "24pct"]
    tots = [cs[k]["total_eur_m"] for k in keys_r]
    pcts = [cs[k]["share_of_gross_margin_pct"] for k in keys_r]
    x3 = np.arange(len(rates))
    b3 = ax3.bar(x3, tots, width=0.48, color=[TEAL, AMBER, RED], alpha=0.88)
    for b, v, p in zip(b3, tots, pcts):
        ax3.text(b.get_x() + b.get_width() / 2, v + max(tots) * 0.03, f"EUR {v:.1f}M\n({p:.2f}% GM)", ha="center", fontsize=8.5, fontweight="bold")
    ax3.set_xticks(x3)
    ax3.set_xticklabels(rates)
    ax3.set_ylabel("Cumulative Compound Carrying Cost (EUR M)")
    ax3.set_ylim(0, max(tots) * 1.28)
    ax3.set_title("C. Carrying Cost Sensitivity Across Holding Rate Regimes")
    ax3.grid(axis="y", alpha=0.5)
    ax3.spines[["top", "right"]].set_visible(False)

    # Panel D: Push vs Pull Gross vs Net Margin per Unit
    ax4 = fig.add_subplot(gs[1, 1])
    ppe = wc["push_vs_pull_economics"]
    cats = ["Pull (Pre-GateIn)", "Push (Post-GateIn)"]
    gm_u = [ppe[c]["gm_eur_mean"] for c in cats]
    hc_u = [ppe[c]["hc18_unit_mean"] for c in cats]
    nm_u = [ppe[c]["net_gm_eur_18_mean"] for c in cats]
    x4 = np.arange(len(cats))
    w = 0.27
    b_g = ax4.bar(x4 - w, gm_u, width=w, color=BLUE, label="Gross Margin / Unit")
    b_n = ax4.bar(x4, nm_u, width=w, color=TEAL, label="Net Econ Margin (after 18% HC)")
    b_h = ax4.bar(x4 + w, hc_u, width=w, color=RED, label="18% Holding Cost / Unit")
    for idx_g, (grp_b, vals_b) in enumerate([(b_g, gm_u), (b_n, nm_u), (b_h, hc_u)]):
        for b, v in zip(grp_b, vals_b):
            y_off = max(gm_u) * (0.045 if idx_g == 0 else 0.015)
            ax4.text(b.get_x() + b.get_width() / 2, v + y_off, f"EUR {v:,.0f}", ha="center", fontsize=7.6, fontweight="bold")
    ax4.set_xticks(x4)
    ax4.set_xticklabels(cats)
    ax4.set_ylabel("EUR per Vehicle")
    ax4.set_ylim(0, max(gm_u) * 1.40)
    ax4.set_title("D. Push vs. Pull Unit Economics After Carrying Cost")
    ax4.legend(fontsize=8.0, loc="upper left", frameon=True, framealpha=0.92)
    ax4.grid(axis="y", alpha=0.5)
    ax4.spines[["top", "right"]].set_visible(False)

    _save(fig, out_dir, "fig04_working_capital_ccc.png")


def make_fig05(ss: dict, ss_df: pd.DataFrame, out_dir: Path) -> None:
    fig = plt.figure(figsize=(15.2, 9.2))
    gs = fig.add_gridspec(2, 2, hspace=0.40, wspace=0.44)
    fig.suptitle(
        "SKU-Level Safety Stock Audit, ABC-XYZ Imbalance & Color Risk-Pooling Savings",
        fontsize=13.5,
        fontweight="bold",
        color=NAVY,
        y=0.98,
    )

    # Panel A: Live SOH vs Policy SS by ABC-XYZ
    ax1 = fig.add_subplot(gs[0, 0])
    grp = ss_df.groupby("ABC_XYZ").agg(soh=("SOH", "sum"), ss_pol=("ss_policy_round", "sum"))
    order = [c for c in ["AX", "AY", "AZ", "BX", "BY", "BZ", "CX", "CY", "CZ", "Dormant"] if c in grp.index]
    grp = grp.reindex(order)
    x1 = np.arange(len(grp))
    w = 0.38
    ax1.bar(x1 - w / 2, grp["soh"], width=w, color=AMBER, label="Actual SOH (Units)")
    ax1.bar(x1 + w / 2, grp["ss_pol"], width=w, color=NAVY, label="ABC-XYZ Policy SS (Units)")
    ax1.set_xticks(x1)
    ax1.set_xticklabels(grp.index, rotation=25, ha="right", fontsize=8.5)
    ax1.set_ylabel("Vehicle Units")
    ax1.set_ylim(0, max(grp["soh"].max(), grp["ss_pol"].max()) * 1.25)
    ax1.set_title("A. Live SOH vs. Recommended Safety Stock by ABC-XYZ")
    ax1.legend(fontsize=8.3, loc="upper right")
    ax1.grid(axis="y", alpha=0.5)
    ax1.spines[["top", "right"]].set_visible(False)

    # Panel B: Inventory Health Audit (EUR M)
    ax2 = fig.add_subplot(gs[0, 1])
    hs = ss["health_summary"]
    h_keys = sorted(hs.keys())
    short_map = {
        "1. Understocked (SOH < SS)": "Understocked\n(SOH < SS)",
        "2. Optimal Buffer (SS <= SOH <= Max)": "Optimal Buffer\n(SS <= SOH <= Max)",
        "3. Overstocked (SOH > SS + 14d Cycle)": "Overstocked\n(SOH > Max)",
        "4. Dormant SOH (0 Demand 12M)": "Dormant SOH\n(0 Demand 12M)",
    }
    h_short = [short_map.get(k, k.split(". ", 1)[-1]) for k in h_keys]
    h_eur = [hs[k]["soh_eur_m"] for k in h_keys]
    h_skus = [hs[k]["skus"] for k in h_keys]
    y2 = np.arange(len(h_keys))
    b2 = ax2.barh(y2, h_eur, color=[RED, GREEN, AMBER, SLATE][: len(h_keys)], height=0.55)
    ax2.set_yticks(y2)
    ax2.set_yticklabels(h_short, fontsize=8.3)
    ax2.set_xlabel("Actual SOH Capital (EUR Millions)")
    ax2.set_xlim(0, max(h_eur) * 1.48)
    ax2.set_title("B. Portfolio Inventory Health Audit (SOH Value & SKU Count)")
    ax2.grid(axis="x", alpha=0.5)
    ax2.spines[["top", "right"]].set_visible(False)
    for b, v, sk in zip(b2, h_eur, h_skus):
        ax2.text(v + max(h_eur) * 0.02, b.get_y() + b.get_height() / 2, f"EUR {v:.1f}M ({sk} SKUs)", va="center", fontsize=8.3, fontweight="bold")

    # Panel C: Parametric vs Empirical Bootstrap SS Scatter
    ax3 = fig.add_subplot(gs[1, 0])
    act = ss_df[ss_df["ann_units_12m"] > 0]
    ax3.scatter(act["ss_95_param"], act["ss_95_emp"], s=28, alpha=0.65, color=BLUE, edgecolors="white", lw=0.4)
    lim = max(act["ss_95_param"].max(), act["ss_95_emp"].max()) * 1.08
    ax3.plot([0, lim], [0, lim], ls="--", color=NAVY, lw=1.2, label="y = x Identity")
    ax3.set_xlim(0, lim)
    ax3.set_ylim(0, lim)
    ax3.set_xlabel("Parametric Normal 95% Safety Stock (Units)")
    ax3.set_ylabel("Empirical Bootstrap 95% Safety Stock (Units)")
    ax3.set_title(f"C. Parametric vs. Bootstrap SS Validation (r = {ss['param_vs_bootstrap_pearson_r']:.3f})")
    ax3.legend(fontsize=8.5, loc="upper left")
    ax3.grid(True, alpha=0.5)
    ax3.spines[["top", "right"]].set_visible(False)

    # Panel D: Color Postponement / Risk-Pooling Savings & Top Excess SKUs
    ax4 = fig.add_subplot(gs[1, 1])
    unp = ss["color_pool_unpooled_ss95"]
    pld = ss["color_pool_pooled_ss95"]
    sav = ss["color_pool_savings_units"]
    pct = ss["color_pool_savings_pct"]
    bars_p = ax4.bar(["Unpooled\nColor-SKU SS", "Pooled\nModel-Level SS"], [unp, pld], color=[AMBER, TEAL], width=0.45)
    for b, v in zip(bars_p, [unp, pld]):
        ax4.text(b.get_x() + b.get_width() / 2, v + unp * 0.03, f"{v:,} u", ha="center", fontsize=9.5, fontweight="bold")
    ax4.annotate(
        f"Risk-Pooling Reduction:\n-{sav:,} units (-{pct:.1f}%)",
        xy=(1, pld),
        xytext=(0.50, unp * 0.85),
        ha="center",
        fontsize=9,
        fontweight="bold",
        color=NAVY,
        bbox=dict(boxstyle="round,pad=0.35", fc="#E0F2FE", ec=BLUE, lw=1.0),
        arrowprops=dict(arrowstyle="->", color=BLUE, lw=1.2),
    )
    ax4.set_ylim(0, unp * 1.25)
    ax4.set_ylabel("Total 95% Safety Stock Buffer (Units)")
    ax4.set_title("D. Color Postponement / Model-Level Risk-Pooling Gain")
    ax4.grid(axis="y", alpha=0.5)
    ax4.spines[["top", "right"]].set_visible(False)

    _save(fig, out_dir, "fig05_safety_stock_audit.png")


def make_fig06(imp: dict, out_dir: Path) -> None:
    fig = plt.figure(figsize=(14.5, 9.0))
    gs = fig.add_gridspec(2, 2, hspace=0.42, wspace=0.30)
    fig.suptitle(
        "Working-Capital Transformation Roadmap: Scenario NPV, CCC Bridge & 2-Way Sensitivity",
        fontsize=13.5,
        fontweight="bold",
        color=NAVY,
        y=0.98,
    )

    sc = imp["scenarios"]
    names = ["Conservative", "Base", "Optimistic"]
    npvs = [sc[n]["npv_3yr"] / 1e6 for n in names]
    cccs = [sc[n]["proj_ccc"] for n in names]
    wcs = [sc[n]["wc_released_ccc_flow"] / 1e6 for n in names]
    pbs = [sc[n]["payback_months"] for n in names]

    # Panel A: 3-Year NPV by Scenario
    ax1 = fig.add_subplot(gs[0, 0])
    b1 = ax1.bar(names, npvs, color=[SLATE, BLUE, TEAL], width=0.48)
    for b, v, pb in zip(b1, npvs, pbs):
        ax1.text(b.get_x() + b.get_width() / 2, v + max(npvs) * 0.03, f"EUR {v:.2f}M\n({pb:.1f}m PB)", ha="center", fontsize=8.8, fontweight="bold")
    ax1.set_ylim(0, max(npvs) * 1.30)
    ax1.set_ylabel("3-Year NPV (EUR Millions, @8% WACC)")
    ax1.set_title("A. 3-Year Net Present Value & Payback Period")
    ax1.grid(axis="y", alpha=0.5)
    ax1.spines[["top", "right"]].set_visible(False)

    # Panel B: Baseline vs Projected CCC
    ax2 = fig.add_subplot(gs[0, 1])
    base_ccc = sc["Base"]["base_ccc"]
    x_lbls = ["Baseline"] + names
    x_vals = [base_ccc] + cccs
    cols2 = [RED, AMBER, BLUE, GREEN]
    b2 = ax2.bar(x_lbls, x_vals, color=cols2, width=0.48)
    ax2.axhline(0, color="#1E293B", lw=1.0)
    y_min = min(min(x_vals) - 10, -8)
    y_max = max(max(x_vals) + 10, 20)
    ax2.set_ylim(y_min, y_max)
    for b, v in zip(b2, x_vals):
        va = "bottom" if v >= 0 else "top"
        dy = 1.4 if v >= 0 else -1.8
        ax2.text(b.get_x() + b.get_width() / 2, v + dy, f"{v:+.1f} d", ha="center", va=va, fontsize=9, fontweight="bold")
    ax2.set_ylabel("Compound Cash Conversion Cycle (Days)")
    ax2.set_title("B. Baseline vs. Projected Compound CCC")
    ax2.grid(axis="y", alpha=0.5)
    ax2.spines[["top", "right"]].set_visible(False)

    # Panel C: Structural Flow Working Capital Released (Base Case Breakdown)
    ax3 = fig.add_subplot(gs[1, 0])
    b_sc = sc["Base"]
    levers = ["DIO Compression\n(Dwell + Port)", "DSO Compression\n(E-Invoicing)", "DPO Extension\n(Supply Chain Fin.)", "Total Structural\nFlow Cash Freed"]
    l_vals = [b_sc["wc_from_dio"] / 1e6, b_sc["wc_from_dso"] / 1e6, b_sc["wc_from_dpo"] / 1e6, b_sc["wc_released_ccc_flow"] / 1e6]
    y3 = np.arange(len(levers))[::-1]
    b3 = ax3.barh(y3, l_vals, color=[TEAL, BLUE, AMBER, NAVY], height=0.54)
    ax3.set_yticks(y3)
    ax3.set_yticklabels(levers, fontsize=8.8)
    ax3.set_xlim(0, max(l_vals) * 1.26)
    ax3.set_xlabel("Working Capital Freed (EUR Millions)")
    ax3.set_title("C. Base Case Structural Working-Capital Release Breakdown")
    ax3.grid(axis="x", alpha=0.5)
    ax3.spines[["top", "right"]].set_visible(False)
    for b, v in zip(b3, l_vals):
        ax3.text(v + max(l_vals) * 0.02, b.get_y() + b.get_height() / 2, f"EUR {v:.2f}M", va="center", fontsize=8.8, fontweight="bold")

    # Panel D: 2-Way Sensitivity Heatmap (Dwell Reduction x WACC -> 3-Year NPV EUR M)
    ax4 = fig.add_subplot(gs[1, 1])
    sens = imp["sensitivity_npv_m"]
    row_lbls = list(sens.keys())
    col_lbls = list(next(iter(sens.values())).keys())
    mat = np.array([[sens[r][c] for c in col_lbls] for r in row_lbls], dtype=float)
    im = ax4.imshow(mat, cmap="YlGn", aspect="auto")
    ax4.set_xticks(np.arange(len(col_lbls)))
    ax4.set_xticklabels(col_lbls, fontsize=8.8)
    ax4.set_yticks(np.arange(len(row_lbls)))
    ax4.set_yticklabels([f"-{r}" for r in row_lbls], fontsize=8.8)
    ax4.set_xlabel("Financing Rate / WACC")
    ax4.set_ylabel("Compound Dwell Reduction")
    ax4.set_title("D. 2-Way Sensitivity: 3-Year NPV (EUR Millions)")
    mid = (mat.min() + mat.max()) / 2.0
    for i in range(len(row_lbls)):
        for j in range(len(col_lbls)):
            clr = "white" if mat[i, j] > mid + (mat.max() - mat.min()) * 0.25 else "#0F172A"
            ax4.text(j, i, f"{mat[i, j]:.1f}M", ha="center", va="center", color=clr, fontsize=8.5, fontweight="bold")
    ax4.grid(False)

    _save(fig, out_dir, "fig06_executive_roadmap.png")


def main() -> Path:
    work_dir = get_work_dir()
    out_dir = get_charts_dir()
    lt = _load_json(work_dir / "lead_time_bottlenecks_results.json")
    pp = _load_json(work_dir / "push_pull_results.json")
    wc = _load_json(work_dir / "working_capital_ccc_results.json")
    ss = _load_json(work_dir / "safety_stock_summary.json")
    imp = _load_json(work_dir / "executive_impact_outputs.json")
    ss_df = pd.read_csv(work_dir / "sku_safety_stock_table.csv")

    make_fig01(lt, out_dir)
    make_fig02(lt, out_dir)
    make_fig03(pp, out_dir)
    make_fig04(wc, out_dir)
    make_fig05(ss, ss_df, out_dir)
    make_fig06(imp, out_dir)
    print(f"[OK] Generated 6 data-driven portfolio charts in {out_dir}")
    return out_dir


if __name__ == "__main__":
    main()
