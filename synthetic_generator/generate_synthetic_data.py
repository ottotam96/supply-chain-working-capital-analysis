"""Stylized Synthetic Automotive Supply Chain & Order-Book Generator.

Generates two linked relational CSV tables using clean, standard snake_case
industry schemas (`vehicle_tracking_synthetic.csv` and `sales_orders_synthetic.csv`,
joined on `order_id`), mapped onto a neutral six-year relative calendar epoch
(`Year 1`..`Year 6` -> `2001`..`2006`).

All volumes, hub shares, regional weights, pricing tiers, lead-time shocks,
and data-hygiene quirks are stylized textbook simulation parameters designed
for reproducible analytics and temporal machine learning demonstrations.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, field
import json
import os
from pathlib import Path
import time
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd


VT_COLUMNS: List[str] = [
    "vehicle_id",
    "sku_code",
    "model_code",
    "powertrain",
    "exterior_color",
    "interior_color",
    "model_year_label",
    "po_number",
    "asn_number",
    "order_id",
    "dealer_id",
    "dealer_account_code",
    "delivery_site_code",
    "dispatch_status",
    "transfer_status",
    "dispatch_created_at",
    "customs_ref",
    "customs_created_at",
    "customs_cleared_date",
    "allocation_date",
    "gate_in_date",
    "gate_in_flag",
    "gate_out_date",
    "delivery_date",
    "po_invoice_id",
    "wholesale_cogs_eur",
    "so_invoice_id",
    "sales_invoice_date",
    "ledger_post_date",
    "dealer_price_eur",
    "currency",
    "customs_bond_status",
    "pipeline_status",
    "entry_hub",
    "current_hub",
    "actual_hub",
    "quality_status",
    "bill_of_lading",
    "vessel_id",
    "voyage_code",
    "planned_eta_date",
    "vessel_atd_date",
    "vessel_ata_date",
    "production_date",
    "hub_city",
    "dealer_city",
    "market_region",
    "reserved_order_id",
    "is_registered",
    "registration_date",
]

SO_COLUMNS: List[str] = [
    "order_id",
    "order_type",
    "order_channel",
    "customer_ref",
    "order_created_at",
    "order_qty",
    "promised_eta_date",
    "order_status",
    "order_gate_out_date",
    "order_invoice_date",
]

# Stylized neutral 10-hub distribution network + plant staging compound
# (hub_id, share, customs_same_day_prob, customs_med_days, dwell_mult, transfer_prob)
HUB_CATALOG: List[Tuple[str, float, float, float, float, float]] = [
    ("Hub_01", 0.340, 0.86, 0.0, 0.85, 0.09),
    ("Hub_02", 0.280, 0.78, 0.0, 0.90, 0.11),
    ("Hub_03", 0.120, 0.72, 0.0, 1.25, 0.24),
    ("Hub_04", 0.080, 0.68, 1.0, 1.45, 0.30),
    ("Hub_05", 0.060, 0.62, 1.5, 1.55, 0.32),
    ("Hub_06", 0.040, 0.55, 2.0, 1.70, 0.36),
    ("Hub_07", 0.030, 0.50, 2.5, 1.85, 0.42),
    ("Hub_08", 0.020, 0.42, 3.5, 2.00, 0.50),
    ("Hub_09", 0.015, 0.35, 4.5, 1.65, 0.55),
    ("Hub_10", 0.015, 0.22, 6.0, 1.80, 0.65),
]
OFFLINE_HUB_ID = "Plant_Staging_00"

EXT_COLORS: List[str] = [f"Color_E{i:02d}" for i in range(1, 13)]
INT_COLORS: List[str] = ["Interior_A", "Interior_B", "Interior_C", "Interior_D"]
ALLOWED_HUBS = {h[0] for h in HUB_CATALOG} | {OFFLINE_HUB_ID}


@dataclass
class ScaleConfig:
    seed: int = 42
    n_vehicles: int = 120_000
    n_total_unique_so: int = 220_000
    so_duplicate_line_rate: float = 0.45
    dummy_base_year: int = 2001
    n_years: int = 6
    annual_volume_weights: Dict[str, float] = field(default_factory=lambda: {
        "Year 1": 0.02, "Year 2": 0.10, "Year 3": 0.18,
        "Year 4": 0.24, "Year 5": 0.23, "Year 6": 0.23,
    })


@dataclass
class NetworkConfig:
    n_dealers: int = 80
    n_vessels: int = 120
    currency: str = "EUR"
    regions: List[str] = field(default_factory=lambda: ["Region_A", "Region_B", "Region_C", "Region_D"])
    region_weights: List[float] = field(default_factory=lambda: [0.65, 0.20, 0.10, 0.05])
    region_last_mile_median_days: List[float] = field(default_factory=lambda: [2.0, 4.0, 8.0, 5.0])


@dataclass
class PushPullConfig:
    enable_year4_regime_shift: bool = True
    constant_pull_share: float = 0.45
    pull_share_by_year: Dict[str, float] = field(default_factory=lambda: {
        "Year 1": 0.62, "Year 2": 0.65, "Year 3": 0.48,
        "Year 4": 0.28, "Year 5": 0.42, "Year 6": 0.52,
    })
    upstream_pull_share_within_pull: float = 0.40
    fresh_push_share_within_push: float = 0.45
    pull_dwell_mu: float = 1.60
    pull_dwell_sigma: float = 0.55
    fresh_push_dwell_mu: float = 2.45
    fresh_push_dwell_sigma: float = 0.50
    aged_push_dwell_mu: float = 4.10
    aged_push_dwell_sigma: float = 0.65
    push_gross_margin_mix_lift_pp: float = 0.35
    otif_base_probability: float = 0.82
    otif_late_vessel_penalty_prob: float = 0.15


@dataclass
class MaritimeConfig:
    enable_corridor_rerouting: bool = True
    enable_weekday_waves: bool = True
    vessel_pareto_alpha: float = 1.10
    base_sea_transit_pre_y4_days: float = 24.0
    reroute_shift_y4_days: float = 12.0
    reroute_shift_y5_days: float = 14.0
    reroute_shift_y6_days: float = 10.0
    late_vessel_rate_target: float = 0.28
    port_handover_mean_days: float = 3.5
    port_handover_dwell_slope: float = 0.40
    transshipment_rate: float = 0.16
    transshipment_dwell_penalty_days: float = 12.0
    gate_in_weekday_weights: List[float] = field(default_factory=lambda: [0.26, 0.20, 0.18, 0.16, 0.14, 0.04, 0.02])
    gate_out_weekday_weights: List[float] = field(default_factory=lambda: [0.16, 0.18, 0.19, 0.20, 0.25, 0.01, 0.01])


@dataclass
class SKUConfig:
    enable_sku_imbalance: bool = True
    n_models: int = 20
    n_total_skus: int = 200
    n_dormant_skus: int = 20
    dormant_soh_units: int = 240
    dormant_shipping_units: int = 180
    n_understocked_skus: int = 30
    n_overstocked_skus: int = 55
    annual_margin_trend_pp: float = 3.0
    wacc_rate: float = 0.08
    non_fin_carry_rate: float = 0.10


@dataclass
class FinancialConfig:
    enable_order_batching: bool = True
    billing_lag_mu: float = 1.05
    billing_lag_sigma: float = 0.85
    ledger_post_lag_prob: float = 0.55
    reg_lag_mu: float = 3.05
    reg_lag_sigma: float = 0.95
    base_dso_credit_days: float = 30.0
    base_dpo_days: float = 60.0
    status_shares: Dict[str, float] = field(default_factory=lambda: {
        "Customer Received": 0.72,
        "Delivered": 0.15,
        "SOH": 0.045,
        "Offline": 0.030,
        "Shipping": 0.025,
        "Booked": 0.015,
        "Gated Out": 0.010,
        "Quality": 0.005,
    })


@dataclass
class ETLNoiseConfig:
    inject_etl_noise: bool = True
    mixed_date_formats: bool = True
    sentinel_1900_rate: float = 0.08
    bulk_backfill_month_day: str = "06-15"
    bulk_backfill_rate: float = 0.05
    exact_duplicate_row_rate: float = 0.005
    cutoff_so_year6_export: bool = True


@dataclass
class OutputConfig:
    output_dir: str = "data"
    vt_filename: str = "vehicle_tracking_synthetic.csv"
    so_filename: str = "sales_orders_synthetic.csv"
    summary_filename: str = "synthetic_summary.json"


@dataclass
class SimulationConfig:
    scale: ScaleConfig = field(default_factory=ScaleConfig)
    network: NetworkConfig = field(default_factory=NetworkConfig)
    push_pull: PushPullConfig = field(default_factory=PushPullConfig)
    maritime: MaritimeConfig = field(default_factory=MaritimeConfig)
    sku: SKUConfig = field(default_factory=SKUConfig)
    financial: FinancialConfig = field(default_factory=FinancialConfig)
    etl_noise: ETLNoiseConfig = field(default_factory=ETLNoiseConfig)
    output: OutputConfig = field(default_factory=OutputConfig)

    @classmethod
    def from_json(cls, path: str | Path) -> "SimulationConfig":
        with open(path, "r", encoding="utf-8") as f:
            raw = json.load(f)
        return cls(
            scale=ScaleConfig(**raw.get("scale", {})),
            network=NetworkConfig(**raw.get("network", {})),
            push_pull=PushPullConfig(**raw.get("push_pull", {})),
            maritime=MaritimeConfig(**raw.get("maritime", {})),
            sku=SKUConfig(**raw.get("sku", {})),
            financial=FinancialConfig(**raw.get("financial", {})),
            etl_noise=ETLNoiseConfig(**raw.get("etl_noise", {})),
            output=OutputConfig(**raw.get("output", {})),
        )


def _snap_to_weekdays_ns(
    base_days_ns: np.ndarray,
    weights: List[float],
    rng: np.random.Generator,
    forward_only: bool = False,
) -> np.ndarray:
    p = np.asarray(weights, dtype=float)
    p /= p.sum()
    target_wd = rng.choice(7, size=len(base_days_ns), p=p)
    days_since_epoch = (
        base_days_ns.astype("datetime64[D]") - np.datetime64("1970-01-01")
    ).astype(np.int64)
    cur_wd = (days_since_epoch + 3) % 7
    if forward_only:
        shift = (target_wd - cur_wd) % 7
    else:
        shift = ((target_wd - cur_wd + 3) % 7) - 3
    return base_days_ns + shift.astype("timedelta64[D]")


def _format_dates(dt_ns: np.ndarray, valid_mask: np.ndarray, fmt: str) -> np.ndarray:
    out = np.full(len(dt_ns), "", dtype=object)
    if np.any(valid_mask):
        s = pd.Series(pd.to_datetime(dt_ns[valid_mask]))
        out[valid_mask] = s.dt.strftime(fmt).values
    return out


def _format_prices(arr: np.ndarray, valid_mask: np.ndarray) -> np.ndarray:
    out = np.full(len(arr), "", dtype=object)
    if np.any(valid_mask):
        out[valid_mask] = [f"{v:.2f}" for v in arr[valid_mask]]
    return out


def _normalize_weights(d: Dict[str, float]) -> Tuple[List[str], np.ndarray]:
    keys = list(d.keys())
    w = np.asarray([d[k] for k in keys], dtype=float)
    w /= w.sum()
    return keys, w


def generate_synthetic_datasets(cfg: SimulationConfig) -> Tuple[pd.DataFrame, pd.DataFrame, Dict]:
    t0 = time.perf_counter()
    rng = np.random.default_rng(cfg.scale.seed)

    n_target = cfg.scale.n_vehicles
    base_y = cfg.scale.dummy_base_year
    n_yrs = cfg.scale.n_years
    y_last = base_y + n_yrs - 1  # 2006
    backfill_iso = f"{y_last}-{cfg.etl_noise.bulk_backfill_month_day}"
    so_cutoff_str = f"{base_y + n_yrs - 2}-12-31"  # End of Year 5

    dup_rate = cfg.etl_noise.exact_duplicate_row_rate if cfg.etl_noise.inject_etl_noise else 0.0
    n_core = int(round(n_target / (1.0 + dup_rate)))
    scale_ratio = n_core / 120_000.0

    # 1. Pipeline Status Partition
    st_names, st_probs = _normalize_weights(cfg.financial.status_shares)
    statuses = rng.choice(st_names, size=n_core, p=st_probs)
    is_offline = statuses == "Offline"
    is_shipping = statuses == "Shipping"
    is_soh = statuses == "SOH"
    is_quality = statuses == "Quality"
    is_booked = statuses == "Booked"
    is_gated_out = statuses == "Gated Out"
    is_delivered = statuses == "Delivered"
    is_cust_rec = statuses == "Customer Received"

    has_maritime = ~is_offline
    has_gate_in = (~is_offline) & (~is_shipping)
    has_alloc = has_gate_in & (~is_soh) & (~is_quality)
    has_gate_out = is_gated_out | is_delivered | is_cust_rec
    has_delivery = is_delivered | is_cust_rec

    # 2. Hubs & Distribution Compounds
    hub_labels = np.array([h[0] for h in HUB_CATALOG], dtype=object)
    hub_shares = np.array([h[1] for h in HUB_CATALOG], dtype=float)
    hub_shares /= hub_shares.sum()
    hub_csd_probs = np.array([h[2] for h in HUB_CATALOG], dtype=float)
    hub_cmed_d = np.array([h[3] for h in HUB_CATALOG], dtype=float)
    hub_dwell_mult = np.array([h[4] for h in HUB_CATALOG], dtype=float)
    hub_xfer_prob = np.array([h[5] for h in HUB_CATALOG], dtype=float)

    act_hub_i = rng.choice(len(HUB_CATALOG), size=n_core, p=hub_shares)
    actual_hub = hub_labels[act_hub_i].astype(object)
    actual_hub[is_offline] = OFFLINE_HUB_ID
    current_hub = actual_hub.copy()

    # 3. Relative Arrival Years & Gate-In Calendar
    yr_indices = list(range(1, n_yrs + 1))
    yr_weights = np.array(
        [cfg.scale.annual_volume_weights.get(f"Year {yi}", 1.0 / n_yrs) for yi in yr_indices],
        dtype=float,
    )
    comp_weights = yr_weights.copy()
    comp_weights[-1] = max(0.08, yr_weights[-1] - 0.08)
    comp_weights /= comp_weights.sum()
    arr_yr_idx = rng.choice(yr_indices, size=n_core, p=comp_weights)
    arr_yr_idx[~has_delivery] = n_yrs

    snap_dt = pd.Timestamp(f"{y_last}-11-15")
    max_gi_last = pd.Timestamp(f"{y_last}-10-31")
    gi_base_days = np.empty(n_core, dtype="datetime64[ns]")
    for yi in yr_indices:
        mask = arr_yr_idx == yi
        cnt = int(mask.sum())
        if cnt == 0:
            continue
        cy = base_y + yi - 1
        start_y = pd.Timestamp(f"{cy}-07-01") if yi == 1 else pd.Timestamp(f"{cy}-01-01")
        end_y = max_gi_last if yi == n_yrs else pd.Timestamp(f"{cy}-12-31")
        span = max(1, (end_y - start_y).days)
        offsets = rng.integers(0, span + 1, size=cnt).astype("timedelta64[D]")
        gi_base_days[mask] = np.datetime64(start_y, "ns") + offsets

    open_mask = ~has_delivery
    if open_mask.any():
        open_idx = np.where(open_mask)[0]
        rec_offsets = rng.integers(0, 120, size=len(open_idx))
        gi_base_days[open_idx] = np.datetime64(max_gi_last, "ns") - rec_offsets.astype("timedelta64[D]")

    if cfg.maritime.enable_weekday_waves:
        gi_base_days = _snap_to_weekdays_ns(
            gi_base_days, cfg.maritime.gate_in_weekday_weights, rng, forward_only=False
        )
        gi_base_days = np.minimum(gi_base_days, np.datetime64(max_gi_last, "ns"))

    # 4. Powertrain Transition & SKU Catalog
    pt_names = np.array(["ICE", "PHEV", "HEV", "BEV"], dtype=object)
    pt_by_year = {
        1: [0.70, 0.10, 0.10, 0.10],
        2: [0.64, 0.14, 0.11, 0.11],
        3: [0.50, 0.20, 0.15, 0.15],
        4: [0.38, 0.28, 0.18, 0.16],
        5: [0.28, 0.36, 0.19, 0.17],
        6: [0.22, 0.42, 0.18, 0.18],
    }
    pt_idx = np.empty(n_core, dtype=np.int32)
    for yi in yr_indices:
        m = arr_yr_idx == yi
        if m.any():
            pt_idx[m] = rng.choice(4, size=int(m.sum()), p=pt_by_year.get(yi, pt_by_year[6]))
    powertrain = pt_names[pt_idx]

    n_models = cfg.sku.n_models
    model_names = np.array([f"Model_{i + 1:02d}" for i in range(n_models)], dtype=object)
    model_pt = np.array(["ICE", "PHEV", "HEV", "BEV"] * (n_models // 4 + 1))[:n_models]

    n_skus = cfg.sku.n_total_skus
    n_dorm = min(cfg.sku.n_dormant_skus, max(1, n_skus // 6))
    n_active_skus = n_skus - n_dorm
    n_under = min(cfg.sku.n_understocked_skus, n_active_skus // 4)
    n_over = min(cfg.sku.n_overstocked_skus, max(5, n_active_skus - n_under - 20))

    sku_model_idx = np.arange(n_skus) % n_models
    sku_pt = model_pt[sku_model_idx]
    sku_ext = np.array(EXT_COLORS)[(np.arange(n_skus) // n_models) % len(EXT_COLORS)]
    sku_int = np.array(INT_COLORS)[(np.arange(n_skus) // (n_models * 2)) % len(INT_COLORS)]
    sku_codes = np.array(
        [
            f"{model_names[m]}_MY{'06' if i < n_under else ('04' if i >= n_active_skus else '05')}_{sku_ext[i]}"
            for i, m in enumerate(sku_model_idx)
        ],
        dtype=object,
    )
    sku_models = model_names[sku_model_idx]

    ranks = np.arange(1, n_active_skus + 1, dtype=float)
    sku_demand_w = 1.0 / (ranks ** 1.08)
    sku_ids = np.zeros(n_core, dtype=np.int32)

    for p_name in pt_names:
        cand = np.where(sku_pt[:n_active_skus] == p_name)[0]
        if len(cand) == 0:
            cand = np.arange(n_active_skus)
        w_cand = sku_demand_w[cand] / sku_demand_w[cand].sum()
        m_p = (powertrain == p_name) & (~is_soh) & (~is_shipping)
        if m_p.any():
            sku_ids[m_p] = rng.choice(cand, size=int(m_p.sum()), p=w_cand)

    soh_idx = np.where(is_soh)[0]
    ship_idx = np.where(is_shipping)[0]
    if cfg.sku.enable_sku_imbalance:
        dorm_pool = np.arange(n_active_skus, n_skus)
        n_dorm_soh = min(len(soh_idx), int(round(cfg.sku.dormant_soh_units * scale_ratio)))
        if n_dorm_soh > 0:
            sku_ids[soh_idx[-n_dorm_soh:]] = rng.choice(dorm_pool, size=n_dorm_soh)

        n_dorm_ship = min(len(ship_idx), int(round(cfg.sku.dormant_shipping_units * scale_ratio)))
        if n_dorm_ship > 0:
            sku_ids[ship_idx[:n_dorm_ship]] = rng.choice(dorm_pool, size=n_dorm_ship)
        if len(ship_idx) > n_dorm_ship:
            non_under_active = np.arange(n_under, n_active_skus)
            sku_ids[ship_idx[n_dorm_ship:]] = rng.choice(non_under_active, size=len(ship_idx) - n_dorm_ship)

        over_pool = np.arange(n_under, n_under + n_over)
        normal_pool = np.arange(n_under + n_over, n_active_skus)
        under_pool = np.arange(0, n_under)

        active_soh = soh_idx[: len(soh_idx) - n_dorm_soh]
        if len(active_soh) > 0:
            n_o = int(round(0.72 * len(active_soh)))
            n_n = int(round(0.20 * len(active_soh)))
            sku_ids[active_soh[:n_o]] = rng.choice(over_pool, size=n_o)
            sku_ids[active_soh[n_o : n_o + n_n]] = rng.choice(normal_pool, size=n_n)
            sku_ids[active_soh[n_o + n_n :]] = rng.choice(under_pool, size=len(active_soh) - n_o - n_n)
    else:
        for arr_idx in [soh_idx, ship_idx]:
            sku_ids[arr_idx] = rng.choice(n_active_skus, size=len(arr_idx))

    powertrain = sku_pt[sku_ids]
    sku_code_arr = sku_codes[sku_ids]
    model_code_arr = sku_models[sku_ids]
    ext_color = sku_ext[sku_ids]
    int_color = sku_int[sku_ids]

    # 5. Regions, Dealers, Transshipments & Vessels
    reg_names = np.array(cfg.network.regions, dtype=object)
    reg_w = np.array(cfg.network.region_weights, dtype=float)
    reg_w /= reg_w.sum()
    reg_idx = rng.choice(len(reg_names), size=n_core, p=reg_w)
    market_region = reg_names[reg_idx]

    hub_city = np.array(
        [f"Reg{r + 1}_City_{rng.integers(1, 20 if r == 0 else 8):02d}" for r in reg_idx],
        dtype=object,
    )
    dealer_city = hub_city.copy()
    cross_city = rng.random(n_core) < 0.18
    dealer_city[cross_city] = np.array(
        [f"Reg{r + 1}_City_{rng.integers(1, 20 if r == 0 else 8):02d}" for r in reg_idx[cross_city]],
        dtype=object,
    )

    n_dlr = cfg.network.n_dealers
    dealer_w = 1.0 / (np.arange(1, n_dlr + 1, dtype=float) ** 1.05)
    dealer_w /= dealer_w.sum()
    dealer_i = rng.choice(n_dlr, size=n_core, p=dealer_w)
    dealer_acct = np.array([f"ACCT_{d + 1:04d}" for d in dealer_i], dtype=object)
    dealer_ids = np.array([f"Dealer_{d + 1:03d}" for d in dealer_i], dtype=object)
    deliv_sites = np.array([f"Site_{d + 1:03d}_{(d % 3) + 1}" for d in dealer_i], dtype=object)
    dealer_vol_norm = dealer_w[dealer_i] / dealer_w.max()

    xfer_logit = -2.1 + np.where(powertrain == "HEV", 0.90, 0.0) + np.where(arr_yr_idx == 4, 0.75, 0.0)
    p_xfer = np.clip(0.55 * hub_xfer_prob[act_hub_i] + 0.45 * (1.0 / (1.0 + np.exp(-xfer_logit))), 0.0, 1.0)
    scale_x = cfg.maritime.transshipment_rate / max(p_xfer[~is_offline].mean(), 1e-6)
    is_xfer = has_maritime & (~is_offline) & (rng.random(n_core) < np.clip(p_xfer * scale_x, 0.0, 1.0))

    entry_hub_i = act_hub_i.copy()
    if is_xfer.any():
        alt = rng.choice([0, 1, 2, 3], size=int(is_xfer.sum()))
        same_alt = alt == entry_hub_i[is_xfer]
        alt[same_alt] = (alt[same_alt] + 1) % 4
        entry_hub_i[is_xfer] = alt
    entry_hub = np.full(n_core, "", dtype=object)
    entry_hub[has_maritime] = hub_labels[entry_hub_i[has_maritime]]

    n_ves = cfg.network.n_vessels
    v_w = 1.0 / (np.arange(1, n_ves + 1, dtype=float) ** cfg.maritime.vessel_pareto_alpha)
    v_w /= v_w.sum()
    ves_i = rng.choice(n_ves, size=n_core, p=v_w)
    vessel_ids = np.full(n_core, "", dtype=object)
    vessel_ids[has_maritime] = np.array([f"Vessel_{v + 1:03d}" for v in ves_i[has_maritime]], dtype=object)

    v_transit_eff = rng.normal(0.0, 7.0, size=n_ves)
    v_transit_eff[0] = 11.0
    v_transit_eff[1] = 7.5
    v_transit_eff[2] = 5.0

    year_shift = np.zeros(n_core)
    if cfg.maritime.enable_corridor_rerouting:
        year_shift[arr_yr_idx == 4] = cfg.maritime.reroute_shift_y4_days
        year_shift[arr_yr_idx == 5] = cfg.maritime.reroute_shift_y5_days
        year_shift[arr_yr_idx == 6] = cfg.maritime.reroute_shift_y6_days
    else:
        year_shift[:] = 6.0

    sea_days = np.clip(
        np.round(
            cfg.maritime.base_sea_transit_pre_y4_days
            + year_shift
            + v_transit_eff[ves_i]
            + rng.normal(0.0, 4.5, size=n_core)
        ),
        14,
        75,
    ).astype(np.int64)

    port_ho = np.clip(np.round(rng.gamma(shape=2.5, scale=1.4, size=n_core)), 0, 22).astype(np.int64)
    port_ho[rng.random(n_core) < 0.08] = 0
    port_ho = np.clip(
        np.round(port_ho * (cfg.maritime.port_handover_mean_days / max(port_ho.mean(), 0.5))),
        0,
        24,
    ).astype(np.int64)

    ata_dt = gi_base_days - port_ho.astype("timedelta64[D]")
    atd_dt = ata_dt - sea_days.astype("timedelta64[D]")
    prod_to_atd = np.clip(np.round(rng.gamma(shape=3.5, scale=8.0, size=n_core)), 5, 100).astype(np.int64)
    prod_dt = atd_dt - prod_to_atd.astype("timedelta64[D]")
    if is_offline.any():
        prod_dt[is_offline] = np.datetime64(snap_dt, "ns") - rng.integers(
            0, 120, size=int(is_offline.sum())
        ).astype("timedelta64[D]")

    quarter = pd.to_datetime(gi_base_days).quarter
    late_prob = np.full(n_core, 0.26)
    late_prob += np.where(act_hub_i == 1, -0.10, 0.05)
    late_prob += np.where(quarter == 1, 0.08, np.where(quarter == 3, -0.07, 0.0))
    late_prob = np.clip(late_prob, 0.05, 0.85)
    late_prob[ves_i == 0] = 0.88
    late_prob[ves_i == 1] = 0.62
    late_prob[ves_i == 2] = 0.50
    late_prob = np.clip(
        late_prob * (cfg.maritime.late_vessel_rate_target / max(late_prob.mean(), 0.05)), 0.01, 0.98
    )
    is_late_ves = rng.random(n_core) < late_prob
    eta_offset = np.where(
        is_late_ves,
        np.clip(np.round(rng.exponential(4.0, size=n_core)) + 1, 1, 24),
        -np.clip(np.round(rng.exponential(2.5, size=n_core)), 0, 14),
    ).astype(np.int64)
    planned_eta_dt = ata_dt - eta_offset.astype("timedelta64[D]")

    # 6. Push vs. Pull CODP Assignment & Compound Dwell
    pull_p = np.empty(n_core, dtype=float)
    if cfg.push_pull.enable_year4_regime_shift:
        for yi in yr_indices:
            pull_p[arr_yr_idx == yi] = cfg.push_pull.pull_share_by_year.get(f"Year {yi}", 0.45)
    else:
        pull_p[:] = cfg.push_pull.constant_pull_share

    # Add realistic SKU-level persistent pull affinity + non-linear hub/powertrain/quarter interactions
    sku_pull_affinity = rng.normal(0.0, 1.05, size=n_skus)
    pt_pull_shift = np.where(powertrain == "PHEV", 0.55, np.where(powertrain == "BEV", -0.45, 0.0))
    nonlin_pull = (
        np.where((powertrain == "PHEV") & (act_hub_i <= 1), 0.75, 0.0)
        + np.where((powertrain == "BEV") & (quarter.isin([1, 4])), -0.80, 0.0)
        + np.where((act_hub_i >= 4) & (arr_yr_idx >= 4), -0.65, 0.0)
        + np.where((sku_ids < 35) & (quarter.isin([2, 3])), 0.60, 0.0)
    )
    base_logit = np.log(np.clip(pull_p, 0.05, 0.95) / (1.0 - np.clip(pull_p, 0.05, 0.95)))
    row_pull_prob = 1.0 / (1.0 + np.exp(-(base_logit + sku_pull_affinity[sku_ids] + pt_pull_shift + nonlin_pull)))
    is_pull = has_alloc & (rng.random(n_core) < row_pull_prob)
    is_push = has_alloc & (~is_pull)
    is_fresh_push = is_push & (rng.random(n_core) < cfg.push_pull.fresh_push_share_within_push)
    is_aged_push = is_push & (~is_fresh_push)

    dwell_days = np.zeros(n_core, dtype=float)
    if is_pull.any():
        n_p = int(is_pull.sum())
        d_p = np.exp(
            cfg.push_pull.pull_dwell_mu + cfg.push_pull.pull_dwell_sigma * rng.standard_normal(n_p)
        )
        # Small realistic customs/financing hold tail (~1.5% of Pull units > 90d) avoids Logit separation
        tail_hold = rng.random(n_p) < 0.015
        if tail_hold.any():
            d_p[tail_hold] = rng.uniform(95.0, 145.0, size=int(tail_hold.sum()))
        dwell_days[is_pull] = np.clip(d_p, 1.0, 150.0)
    if is_fresh_push.any():
        d_fp = np.exp(
            cfg.push_pull.fresh_push_dwell_mu
            + cfg.push_pull.fresh_push_dwell_sigma * rng.standard_normal(int(is_fresh_push.sum()))
        )
        dwell_days[is_fresh_push] = np.clip(d_fp, 2.0, 45.0)
    if is_aged_push.any():
        d_ap = 30.0 + np.exp(
            cfg.push_pull.aged_push_dwell_mu
            + cfg.push_pull.aged_push_dwell_sigma * rng.standard_normal(int(is_aged_push.sum()))
        )
        y6_mask_ap = arr_yr_idx[is_aged_push] == n_yrs
        d_ap[y6_mask_ap] = np.clip(d_ap[y6_mask_ap] * 0.85, 31.0, 260.0)
        dwell_days[is_aged_push] = np.clip(d_ap, 31.0, 620.0)

    dwell_days = np.where(
        is_push,
        dwell_days * (0.72 + 0.28 * hub_dwell_mult[act_hub_i]),
        dwell_days * (0.86 + 0.14 * hub_dwell_mult[act_hub_i]),
    )
    # Non-linear congestion interaction: slow hubs + BEV/ICE + Q4/Q1 + high SKU index
    nonlin_dwell_mult = (
        1.0
        + np.where((act_hub_i >= 3) & (powertrain == "BEV"), 0.35, 0.0)
        + np.where((sku_pull_affinity[sku_ids] < -0.7) & is_push, 0.40, 0.0)
        - np.where((sku_pull_affinity[sku_ids] > 0.7) & (act_hub_i <= 1), 0.22, 0.0)
    )
    dwell_days = dwell_days * nonlin_dwell_mult
    dwell_days[is_xfer] += rng.normal(
        cfg.maritime.transshipment_dwell_penalty_days, 3.5, size=int(is_xfer.sum())
    )
    dwell_days += cfg.maritime.port_handover_dwell_slope * np.maximum(
        0.0, port_ho - cfg.maritime.port_handover_mean_days
    )
    pt_dwell_adj = np.where(powertrain == "PHEV", 0.82, np.where(powertrain == "HEV", 0.92, 1.08))
    dwell_days = np.clip(np.round(dwell_days * pt_dwell_adj * (1.04 - 0.10 * dealer_vol_norm)), 1, 680).astype(np.int64)

    go_dt = gi_base_days + dwell_days.astype("timedelta64[D]")
    if cfg.maritime.enable_weekday_waves:
        go_dt = _snap_to_weekdays_ns(go_dt, cfg.maritime.gate_out_weekday_weights, rng, forward_only=True)
        go_dt = np.maximum(go_dt, gi_base_days + np.timedelta64(1, "D"))
    dwell_days = np.clip(((go_dt - gi_base_days) / np.timedelta64(1, "D")).astype(np.int64), 0, 700)

    # 7. Order Creation, Allocation, Customs & Dispatch Timestamps
    alloc_dt = gi_base_days.copy()
    so_create_dt = gi_base_days.copy()
    if is_pull.any():
        n_p = int(is_pull.sum())
        is_up = rng.random(n_p) < cfg.push_pull.upstream_pull_share_within_pull
        lead_before_gi = np.where(
            is_up, rng.integers(16, 40, size=n_p), rng.integers(1, 16, size=n_p)
        ).astype("timedelta64[D]")
        so_create_dt[is_pull] = gi_base_days[is_pull] - lead_before_gi
        # Pre-sold Pull vehicles are allocated on or before Gate-In (so_create <= alloc <= gate_in)
        pull_pre_alloc = rng.integers(0, 6, size=n_p).astype("timedelta64[D]")
        alloc_dt[is_pull] = np.maximum(so_create_dt[is_pull], gi_base_days[is_pull] - pull_pre_alloc)

    if is_push.any():
        n_ps = int(is_push.sum())
        d_ps = dwell_days[is_push]
        rem_in_yard = np.minimum(
            np.clip(np.round(rng.gamma(shape=2.0, scale=3.0, size=n_ps)), 1, 18).astype(np.int64),
            np.maximum(1, d_ps - 1),
        )
        so_to_alloc = np.minimum(rng.integers(0, 5, size=n_ps), np.maximum(0, rem_in_yard - 1))
        so_c = np.maximum(
            np.minimum(go_dt[is_push] - np.timedelta64(2, "D"), go_dt[is_push] - rem_in_yard.astype("timedelta64[D]")),
            gi_base_days[is_push] + np.timedelta64(1, "D"),
        )
        so_create_dt[is_push] = so_c
        alloc_dt[is_push] = np.minimum(so_c + so_to_alloc.astype("timedelta64[D]"), go_dt[is_push])

    if is_booked.any():
        n_bk = int(is_booked.sum())
        alloc_dt[is_booked] = gi_base_days[is_booked] + rng.integers(1, 14, size=n_bk).astype("timedelta64[D]")
        so_create_dt[is_booked] = gi_base_days[is_booked] - rng.integers(-8, 10, size=n_bk).astype("timedelta64[D]")

    customs_create_dt = ata_dt + np.timedelta64(1, "D") + rng.integers(8, 17, size=n_core).astype("timedelta64[h]")
    p_sd = hub_csd_probs[act_hub_i].copy()
    p_sd[is_late_ves] = np.clip(p_sd[is_late_ves] - 0.08, 0.05, 0.98)
    is_sd_cust = rng.random(n_core) < p_sd
    cust_lag = np.where(
        is_sd_cust,
        0,
        np.clip(np.round(rng.gamma(shape=1.6, scale=np.maximum(1.5, hub_cmed_d[act_hub_i] * 0.8 + 1.5))), 1, 22),
    ).astype(np.int64)
    customs_clear_dt = customs_create_dt.astype("datetime64[D]").astype("datetime64[ns]") + cust_lag.astype("timedelta64[D]")
    dispatch_create_dt = alloc_dt + rng.integers(8, 18, size=n_core).astype("timedelta64[h]")

    # 8. Last-Mile Delivery, Billing Lag & Registration
    lm_meds = np.array(cfg.network.region_last_mile_median_days, dtype=float)[reg_idx]
    # Realistic non-linear haulage interaction (late vessel + cross-hub transfer + Region_C/D)
    lm_nonlin = np.where(is_xfer & (reg_idx >= 1), 1.55, 1.0) * np.where(is_late_ves & (act_hub_i >= 2), 1.35, 1.0)
    last_mile = np.clip(
        np.round(np.exp(np.log(np.maximum(lm_meds * lm_nonlin, 1.0)) + 0.55 * rng.standard_normal(n_core))), 1, 45
    ).astype(np.int64)
    deliv_dt = go_dt + last_mile.astype("timedelta64[D]")

    p_otif = np.where(
        is_late_ves,
        cfg.push_pull.otif_base_probability - cfg.push_pull.otif_late_vessel_penalty_prob,
        cfg.push_pull.otif_base_probability,
    )
    otif_slip = np.where(
        rng.random(n_core) < p_otif,
        -rng.integers(0, 7, size=n_core),
        rng.integers(1, 14, size=n_core),
    ).astype(np.int64)
    so_eta_dt = deliv_dt - otif_slip.astype("timedelta64[D]")

    bill_lag = np.clip(
        np.round(np.exp(cfg.financial.billing_lag_mu + cfg.financial.billing_lag_sigma * rng.standard_normal(n_core)) - 0.3),
        0,
        60,
    ).astype(np.int64)
    if is_pull.any():
        bill_lag[is_pull] += rng.choice([0, 1], size=int(is_pull.sum()), p=[0.45, 0.55])
    inv_dt = go_dt + bill_lag.astype("timedelta64[D]")
    ledger_dt = inv_dt + (rng.random(n_core) < cfg.financial.ledger_post_lag_prob).astype(np.int64).astype("timedelta64[D]")

    reg_lag = np.clip(
        np.round(
            np.exp(cfg.financial.reg_lag_mu + cfg.financial.reg_lag_sigma * rng.standard_normal(n_core))
            * (1.05 - 0.12 * dealer_vol_norm)
        ),
        0,
        300,
    ).astype(np.int64)
    reg_dt = deliv_dt + reg_lag.astype("timedelta64[D]")
    reg_logit = (
        1.90
        + np.where(reg_idx == 1, 0.70, 0.0)
        + np.where(powertrain == "PHEV", 0.65, 0.0)
        + np.where(is_xfer, 0.45, 0.0)
        - 0.007 * dwell_days
        - np.where(reg_idx == 2, 0.40, 0.0)
        - np.where(reg_idx == 3, 0.85, 0.0)
        - np.where((arr_yr_idx == n_yrs) & (pd.to_datetime(deliv_dt) >= pd.Timestamp(f"{y_last}-09-01")), 2.8, 0.0)
    )
    is_reg = has_delivery & (reg_dt <= np.datetime64(snap_dt, "ns")) & (rng.random(n_core) < 1.0 / (1.0 + np.exp(-reg_logit)))

    # 9. Stylized Financials (Wholesale COGS & Dealer Invoice Price)
    po_base = np.where(
        powertrain == "ICE",
        14_500.0,
        np.where(powertrain == "HEV", 16_800.0, np.where(powertrain == "PHEV", 19_200.0, 22_500.0)),
    )
    wholesale_cogs = np.round(np.clip(po_base + rng.normal(0.0, 1_200.0, size=n_core), 10_500.0, 38_000.0), 2)

    gm_base = np.where(
        powertrain == "ICE",
        0.24,
        np.where(powertrain == "HEV", 0.27, np.where(powertrain == "PHEV", 0.29, 0.31)),
    )
    gm_pct = np.clip(
        gm_base
        + (arr_yr_idx - 4) * (cfg.sku.annual_margin_trend_pp / 100.0 * 0.45)
        - np.where((reg_idx == 1) & (powertrain != "BEV"), 0.032, 0.0)
        + np.where(is_push, cfg.push_pull.push_gross_margin_mix_lift_pp / 100.0, 0.0)
        - 0.0003 * np.maximum(0, eta_offset)
        + rng.normal(0.0, 0.024, size=n_core),
        0.08,
        0.50,
    )
    dealer_price = np.round(wholesale_cogs / (1.0 - gm_pct), 2)

    # 10. Order Batching & Sales Order Table
    alloc_indices = np.where(has_alloc)[0]
    order_id_arr = np.full(n_core, "", dtype=object)

    if cfg.financial.enable_order_batching and len(alloc_indices) > 0:
        go_week = ((go_dt[alloc_indices] - np.datetime64(f"{base_y}-01-01", "ns")) / np.timedelta64(7, "D")).astype(np.int64)
        gi_month = (
            pd.to_datetime(gi_base_days[alloc_indices]).year * 12
            + pd.to_datetime(gi_base_days[alloc_indices]).month
        ).astype(np.int64)
        grp_key = (
            is_pull[alloc_indices].astype(np.int64) * 10_000_000
            + arr_yr_idx[alloc_indices] * 10_000
            + (go_week % 1_000) * 10
            + (gi_month % 10)
        )
        sort_keys = np.lexsort(
            (
                so_create_dt[alloc_indices].astype(np.int64),
                gi_base_days[alloc_indices].astype(np.int64),
                dealer_i[alloc_indices],
                grp_key,
            )
        )
        ord_pool = alloc_indices[sort_keys]
        sorted_grp = grp_key[sort_keys]

        b_shares = [0.44, 0.16, 0.14, 0.18, 0.08]
        b_ranges = [(1, 1), (2, 5), (6, 20), (21, 70), (71, 160)]
        b_means = [1.0, 3.2, 11.0, 40.0, 105.0]
        bucket_probs = np.array([s / m for s, m in zip(b_shares, b_means)], dtype=float)
        bucket_probs /= bucket_probs.sum()

        grp_bounds = np.where(np.diff(sorted_grp) != 0)[0] + 1
        grp_starts = np.concatenate([[0], grp_bounds])
        grp_ends = np.concatenate([grp_bounds, [len(ord_pool)]])
        batch_chunks = []
        for gs, ge in zip(grp_starts, grp_ends):
            glen = int(ge - gs)
            ch_b = rng.choice(5, size=glen, p=bucket_probs)
            bs_g = np.ones(glen, dtype=np.int64)
            for bi, (lo, hi) in enumerate(b_ranges):
                if lo < hi:
                    mb = ch_b == bi
                    if mb.any():
                        bs_g[mb] = rng.integers(lo, hi + 1, size=int(mb.sum()))
            cg = np.cumsum(bs_g)
            ci = int(np.searchsorted(cg, glen, side="left"))
            bs_g = bs_g[: ci + 1]
            prev_g = int(cg[ci - 1]) if ci > 0 else 0
            bs_g[-1] = glen - prev_g
            batch_chunks.append(bs_g)
        batch_sizes = np.concatenate(batch_chunks)
        starts = np.concatenate([[0], np.cumsum(batch_sizes[:-1])])
        ends = starts + batch_sizes
        n_ord = len(batch_sizes)

        gi_ord = gi_base_days[ord_pool].astype(np.int64)
        go_ord = go_dt[ord_pool].astype(np.int64)
        deliv_ord = deliv_dt[ord_pool].astype(np.int64)
        pull_ord = is_pull[ord_pool[starts]]

        max_gi = np.maximum.reduceat(gi_ord, starts)
        min_gi = np.minimum.reduceat(gi_ord, starts)
        min_go = np.minimum.reduceat(go_ord, starts)
        med_deliv = np.array([int(np.median(deliv_ord[s:e])) for s, e in zip(starts, ends)], dtype=np.int64)

        day_ns = np.timedelta64(1, "D").astype("timedelta64[ns]").astype(np.int64)
        rep_so_ns = np.where(
            pull_ord,
            min_gi - rng.integers(5, 22, size=n_ord) * day_ns,
            np.minimum(
                min_go - 3 * day_ns,
                np.maximum(max_gi + day_ns, min_go - rng.integers(3, 12, size=n_ord) * day_ns),
            ),
        )
        need_push_bump = (~pull_ord) & (rep_so_ns <= max_gi)
        rep_so_ns[need_push_bump] = max_gi[need_push_bump] + day_ns
        rep_so_c = rep_so_ns.astype("datetime64[ns]")

        rep_idx = ord_pool[starts]
        b_so_c = np.repeat(rep_so_c, batch_sizes)
        so_create_dt[ord_pool] = b_so_c
        push_fix = (~is_pull[ord_pool]) & (go_dt[ord_pool] <= b_so_c)
        if push_fix.any():
            go_dt[ord_pool[push_fix]] = b_so_c[push_fix] + np.timedelta64(5, "D")
            deliv_dt[ord_pool[push_fix]] = np.maximum(
                deliv_dt[ord_pool[push_fix]], go_dt[ord_pool[push_fix]] + np.timedelta64(2, "D")
            )
            inv_dt[ord_pool[push_fix]] = np.maximum(
                inv_dt[ord_pool[push_fix]], go_dt[ord_pool[push_fix]] + np.timedelta64(3, "D")
            )
            reg_dt[ord_pool[push_fix]] = np.maximum(
                reg_dt[ord_pool[push_fix]], deliv_dt[ord_pool[push_fix]] + np.timedelta64(14, "D")
            )
        # Preserve Pull allocation <= Gate-In and Push allocation > Gate-In after batching
        pull_in_pool = is_pull[ord_pool]
        alloc_pool = alloc_dt[ord_pool]
        alloc_pool = np.where(
            pull_in_pool,
            np.clip(alloc_pool, b_so_c, gi_base_days[ord_pool]),
            np.clip(alloc_pool, np.maximum(gi_base_days[ord_pool] + np.timedelta64(1, "D"), b_so_c), go_dt[ord_pool]),
        )
        alloc_dt[ord_pool] = alloc_pool

        rep_otif_slip = np.where(
            rng.random(n_ord)
            < np.where(
                is_late_ves[rep_idx],
                cfg.push_pull.otif_base_probability - cfg.push_pull.otif_late_vessel_penalty_prob,
                cfg.push_pull.otif_base_probability,
            ),
            rng.integers(0, 6, size=n_ord),
            -rng.integers(1, 10, size=n_ord),
        ).astype(np.int64) * day_ns
        rep_eta = (med_deliv + rep_otif_slip).astype("datetime64[ns]")

        rep_yr_code = np.clip(pd.to_datetime(rep_so_c).year.values - base_y + 1, 1, n_yrs)
        order_ids = np.array([f"SO-Y{yc}-{k + 1:06d}" for k, yc in enumerate(rep_yr_code)], dtype=object)

        order_id_arr[ord_pool] = np.repeat(order_ids, batch_sizes)
        dealer_i[ord_pool] = np.repeat(dealer_i[rep_idx], batch_sizes)
        hub_city[ord_pool] = np.repeat(hub_city[rep_idx], batch_sizes)
        market_region[ord_pool] = np.repeat(market_region[rep_idx], batch_sizes)
        so_eta_dt[ord_pool] = np.repeat(rep_eta, batch_sizes)
        stagger = np.where(np.repeat(batch_sizes, batch_sizes) > 1, rng.integers(-1, 2, size=len(ord_pool)), 0).astype(
            np.int64
        )
        deliv_dt[ord_pool] = np.maximum(
            so_eta_dt[ord_pool] + (otif_slip[ord_pool] + stagger).astype("timedelta64[D]"),
            go_dt[ord_pool] + np.timedelta64(1, "D"),
        )
        reg_dt[ord_pool] = deliv_dt[ord_pool] + reg_lag[ord_pool].astype("timedelta64[D]")

        dealer_acct = np.array([f"ACCT_{d + 1:04d}" for d in dealer_i], dtype=object)
        dealer_ids = np.array([f"Dealer_{d + 1:03d}" for d in dealer_i], dtype=object)
        deliv_sites = np.array([f"Site_{d + 1:03d}_{(d % 3) + 1}" for d in dealer_i], dtype=object)

        rep_bs = np.repeat(batch_sizes, batch_sizes)
        p_bad = np.where(rep_bs == 1, 0.10, np.where(rep_bs <= 20, 0.16, np.where(rep_bs <= 70, 0.13, 0.09)))
        quality_status = np.where(rng.random(n_core) < 0.88, "Pass", "Hold").astype(object)
        quality_status[ord_pool] = np.where(rng.random(len(ord_pool)) < p_bad, "Hold", "Pass")

        matched_so_df = pd.DataFrame(
            {
                "order_id": order_ids,
                "order_type": rng.choice(["Standard", "Fleet", "Demo", "Courtesy"], size=n_ord, p=[0.90, 0.06, 0.03, 0.01]),
                "order_channel": rng.choice(["Dealer_Stock", "Corporate", "Retail", "Backorder"], size=n_ord, p=[0.55, 0.25, 0.15, 0.05]),
                "customer_ref": np.array([f"REF_{k + 1:06d}" if (k % 4 != 0) else "" for k in range(n_ord)], dtype=object),
                "_create_dt": rep_so_c,
                "order_qty": batch_sizes.astype(str),
                "_eta_dt": rep_eta,
                "order_status": np.where(is_delivered[rep_idx] | is_cust_rec[rep_idx], rng.choice(["Dispatched", "Closed"], size=n_ord, p=[0.78, 0.22]), "Dispatched"),
                "_go_dt": go_dt[rep_idx],
                "_inv_dt": inv_dt[rep_idx],
                "_has_go": has_gate_out[rep_idx],
            }
        )
    else:
        quality_status = np.where(rng.random(n_core) < 0.88, "Pass", "Hold").astype(object)
        matched_so_df = pd.DataFrame(
            columns=["order_id", "order_type", "order_channel", "customer_ref", "_create_dt", "order_qty", "_eta_dt", "order_status", "_go_dt", "_inv_dt", "_has_go"]
        )

    # Extra unmatched CRM orders
    n_extra = max(0, cfg.scale.n_total_unique_so - len(matched_so_df))
    if n_extra > 0:
        ex_yi = rng.choice([1, 2, 3, 4, 5], size=n_extra, p=[0.06, 0.18, 0.24, 0.28, 0.24])
        ex_start = np.array([np.datetime64(f"{base_y + yi - 1}-01-01", "ns") for yi in ex_yi])
        ex_c = ex_start + rng.integers(0, 364, size=n_extra).astype("timedelta64[D]") + rng.integers(8, 19, size=n_extra).astype("timedelta64[h]")
        ex_eta = ex_c.astype("datetime64[D]").astype("datetime64[ns]") + rng.integers(7, 42, size=n_extra).astype("timedelta64[D]")
        ex_st = rng.choice(["Closed", "Dispatched", "Open_Backorder"], size=n_extra, p=[0.52, 0.43, 0.05])
        ex_has_go = ex_st != "Open_Backorder"
        ex_go = ex_eta + rng.integers(-5, 7, size=n_extra).astype("timedelta64[D]")
        ex_inv = ex_go + rng.integers(1, 6, size=n_extra).astype("timedelta64[D]")
        extra_so_df = pd.DataFrame(
            {
                "order_id": np.array([f"SO-CRM-Y{yi}-{k + 1:06d}" for k, yi in enumerate(ex_yi)], dtype=object),
                "order_type": rng.choice(["Standard", "Fleet", "Demo"], size=n_extra, p=[0.92, 0.05, 0.03]),
                "order_channel": rng.choice(["Dealer_Stock", "Corporate", "Retail"], size=n_extra, p=[0.60, 0.25, 0.15]),
                "customer_ref": np.array([f"CREF_{k + 1:06d}" if (k % 3 != 0) else "" for k in range(n_extra)], dtype=object),
                "_create_dt": ex_c,
                "order_qty": np.where(rng.random(n_extra) < 0.94, "1", rng.integers(2, 6, size=n_extra).astype(str)),
                "_eta_dt": ex_eta,
                "order_status": ex_st,
                "_go_dt": ex_go,
                "_inv_dt": ex_inv,
                "_has_go": ex_has_go,
            }
        )
        so_raw = pd.concat([matched_so_df, extra_so_df], ignore_index=True)
    else:
        so_raw = matched_so_df.copy()

    if cfg.etl_noise.inject_etl_noise and cfg.etl_noise.cutoff_so_year6_export:
        cut_ts = np.datetime64(so_cutoff_str + " 23:59:59", "ns")
        so_raw = so_raw[so_raw["_create_dt"] <= cut_ts].reset_index(drop=True)

    so_dup_rate = cfg.scale.so_duplicate_line_rate if cfg.etl_noise.inject_etl_noise else 0.0
    if so_dup_rate > 0 and len(so_raw) > 0:
        n_so_dups = int(round(len(so_raw) * so_dup_rate))
        so_raw = pd.concat([so_raw, so_raw.iloc[rng.integers(0, len(so_raw), size=n_so_dups)]], ignore_index=True)

    iso_ts = "%Y-%m-%d %H:%M:%S"
    iso_d = "%Y-%m-%d"
    dmy_slash = "%d/%m/%Y" if (cfg.etl_noise.inject_etl_noise and cfg.etl_noise.mixed_date_formats) else "%Y-%m-%d"

    so_df = pd.DataFrame(
        {
            "order_id": so_raw["order_id"].values,
            "order_type": so_raw["order_type"].values,
            "order_channel": so_raw["order_channel"].values,
            "customer_ref": so_raw["customer_ref"].values,
            "order_created_at": _format_dates(so_raw["_create_dt"].values, np.ones(len(so_raw), dtype=bool), iso_ts),
            "order_qty": so_raw["order_qty"].values,
            "promised_eta_date": _format_dates(so_raw["_eta_dt"].values, np.ones(len(so_raw), dtype=bool), iso_d),
            "order_status": so_raw["order_status"].values,
            "order_gate_out_date": _format_dates(so_raw["_go_dt"].values, so_raw["_has_go"].values, iso_d),
            "order_invoice_date": _format_dates(so_raw["_inv_dt"].values, so_raw["_has_go"].values, iso_d),
        },
        columns=SO_COLUMNS,
    )

    # 11. Assemble Clean Snake-Case Vehicle Tracking Table + Stylized ETL Quirks
    dispatch_status = np.full(n_core, "", dtype=object)
    dispatch_status[is_booked] = "Created"
    dispatch_status[is_gated_out] = "Gated_Out"
    dispatch_status[is_delivered | is_cust_rec] = "Delivered"

    transfer_status = np.full(n_core, "", dtype=object)
    if is_xfer.any():
        x_idx = np.where(is_xfer)[0]
        transfer_status[x_idx] = rng.choice(["In_Transit", "Completed"], size=len(x_idx), p=[0.30, 0.70])

    delivery_str = _format_dates(deliv_dt, is_cust_rec, dmy_slash)
    n_sentinel_injected = 0
    n_backfill_injected = 0
    if cfg.etl_noise.inject_etl_noise:
        need_1900 = ~is_cust_rec
        n_extra_1900 = max(0, int(round(n_core * cfg.etl_noise.sentinel_1900_rate)) - int(need_1900.sum()))
        if n_extra_1900 > 0:
            pool_c = np.where(is_cust_rec)[0]
            pick = rng.choice(pool_c, size=min(len(pool_c), n_extra_1900), replace=False)
            need_1900[pick] = True
        delivery_str[need_1900] = "1900-01-01"
        n_sentinel_injected = int(need_1900.sum())

        n_back = int(round(n_core * cfg.etl_noise.bulk_backfill_rate))
        pre_cut_rec = np.where(
            is_cust_rec & (deliv_dt < np.datetime64(f"{y_last}-06-01", "ns")) & (delivery_str != "1900-01-01")
        )[0]
        if len(pre_cut_rec) > 0 and n_back > 0:
            pick_b = rng.choice(pre_cut_rec, size=min(len(pre_cut_rec), n_back), replace=False)
            delivery_str[pick_b] = backfill_iso
            n_backfill_injected = len(pick_b)

    seq = np.arange(1, n_core + 1)
    vt_df = pd.DataFrame(
        {
            "vehicle_id": np.array([f"VEH-Y{yi}-{s:07d}" for yi, s in zip(arr_yr_idx, seq)], dtype=object),
            "sku_code": sku_code_arr,
            "model_code": model_code_arr,
            "powertrain": powertrain,
            "exterior_color": ext_color,
            "interior_color": int_color,
            "model_year_label": np.array([f"Year {yi}" for yi in arr_yr_idx], dtype=object),
            "po_number": np.where(has_maritime, [f"PO-Y{yi}-{(s % 600) + 1:04d}" for yi, s in zip(arr_yr_idx, seq)], ""),
            "asn_number": np.where(has_maritime, [f"ASN-Y{yi}-{(s % 9500) + 1:05d}" for yi, s in zip(arr_yr_idx, seq)], ""),
            "order_id": order_id_arr,
            "dealer_id": np.where(has_alloc, dealer_ids, ""),
            "dealer_account_code": np.where(has_alloc, dealer_acct, ""),
            "delivery_site_code": deliv_sites,
            "dispatch_status": dispatch_status,
            "transfer_status": transfer_status,
            "dispatch_created_at": _format_dates(dispatch_create_dt, has_alloc, iso_ts),
            "customs_ref": np.where(has_gate_in, [f"CUS-Y{yi}-{(s % 400) + 1:04d}" for yi, s in zip(arr_yr_idx, seq)], ""),
            "customs_created_at": _format_dates(customs_create_dt, has_gate_in, iso_ts),
            "customs_cleared_date": _format_dates(customs_clear_dt, has_gate_in, iso_d),
            "allocation_date": _format_dates(alloc_dt, has_alloc, iso_d),
            "gate_in_date": _format_dates(gi_base_days, has_gate_in, iso_d),
            "gate_in_flag": np.where(has_gate_in, "Y", "N"),
            "gate_out_date": _format_dates(go_dt, has_gate_out, iso_d),
            "delivery_date": delivery_str,
            "po_invoice_id": np.where(has_maritime, [f"PINV-Y{yi}-{(s % 900) + 1:04d}" for yi, s in zip(arr_yr_idx, seq)], ""),
            "wholesale_cogs_eur": _format_prices(wholesale_cogs, has_maritime),
            "so_invoice_id": np.where(has_gate_out, [f"SINV-Y{yi}-{s:06d}" for yi, s in zip(arr_yr_idx, seq)], ""),
            "sales_invoice_date": _format_dates(inv_dt, has_gate_out, iso_d),
            "ledger_post_date": _format_dates(ledger_dt, has_gate_out & (rng.random(n_core) < 0.96), iso_d),
            "dealer_price_eur": _format_prices(dealer_price, has_alloc),
            "currency": np.where(has_maritime, cfg.network.currency, ""),
            "customs_bond_status": np.where(has_gate_in, "Cleared", "Bonded"),
            "pipeline_status": statuses,
            "entry_hub": entry_hub,
            "current_hub": current_hub,
            "actual_hub": actual_hub,
            "quality_status": quality_status,
            "bill_of_lading": np.where(has_maritime & (~is_offline), [f"BL-{(v + 1):03d}-{(s % 5) + 1:02d}" for v, s in zip(ves_i, seq)], ""),
            "vessel_id": vessel_ids,
            "voyage_code": np.where(has_maritime, [f"VY-Y{yi}-{(s % 240) + 1:03d}" for yi, s in zip(arr_yr_idx, seq)], ""),
            "planned_eta_date": _format_dates(planned_eta_dt, has_maritime, iso_d),
            "vessel_atd_date": _format_dates(atd_dt, has_maritime, iso_d),
            "vessel_ata_date": _format_dates(ata_dt, has_maritime, iso_d),
            "production_date": _format_dates(prod_dt, np.ones(n_core, dtype=bool), iso_ts),
            "hub_city": np.where(has_alloc, hub_city, ""),
            "dealer_city": np.where(has_alloc, dealer_city, ""),
            "market_region": np.where(has_alloc, market_region, ""),
            "reserved_order_id": np.array([f"RES-{s:05d}" if (s % 500 == 0) else "" for s in seq], dtype=object),
            "is_registered": np.where(is_reg, "Y", "N"),
            "registration_date": _format_dates(reg_dt, is_reg, iso_d),
        },
        columns=VT_COLUMNS,
    )

    n_exact_dups = 0
    if dup_rate > 0:
        n_exact_dups = max(0, n_target - len(vt_df))
        if n_exact_dups > 0:
            vt_df = pd.concat([vt_df, vt_df.iloc[rng.integers(0, len(vt_df), size=n_exact_dups)]], ignore_index=True)

    vt_df = vt_df.sample(frac=1.0, random_state=cfg.scale.seed).reset_index(drop=True)

    # Allowlist compliance verification
    audit_hits = audit_synthetic_allowlist(vt_df, so_df, cfg)
    assert not audit_hits, f"Synthetic allowlist audit failed: {audit_hits}"

    elapsed = time.perf_counter() - t0
    summary = {
        "generator_version": "2.0-stylized-clean",
        "seed": cfg.scale.seed,
        "elapsed_seconds": round(elapsed, 2),
        "vt_rows": int(len(vt_df)),
        "vt_columns": int(vt_df.shape[1]),
        "so_rows": int(len(so_df)),
        "so_unique_orders": int(so_df["order_id"].nunique()),
        "n_sentinel_1900_rows": int(n_sentinel_injected),
        "n_backfill_rows": int(n_backfill_injected),
        "backfill_date": backfill_iso,
        "n_exact_duplicate_rows": int(n_exact_dups),
        "allowlist_audit_violations": len(audit_hits),
        "date_epoch": f"{base_y}-{y_last}",
        "config": asdict(cfg),
    }
    print(
        f"[OK] Generated vehicle_tracking ({len(vt_df):,} x {vt_df.shape[1]}) & "
        f"sales_orders ({len(so_df):,} x {so_df.shape[1]}) in {elapsed:.2f}s "
        f"| Allowlist violations: 0"
    )
    return vt_df, so_df, summary


def audit_synthetic_allowlist(vt_df: pd.DataFrame, so_df: pd.DataFrame, cfg: SimulationConfig) -> List[str]:
    """Verify every generated identifier strictly conforms to the neutral synthetic catalog."""
    hits: List[str] = []

    def non_empty(series: pd.Series) -> List[str]:
        return [v for v in series.dropna().astype(str).str.strip().unique() if v and v.lower() != "nan"]

    for col in ["entry_hub", "current_hub", "actual_hub"]:
        bad = set(non_empty(vt_df[col])) - ALLOWED_HUBS
        if bad:
            hits.append(f"{col}:unexpected={sorted(bad)[:3]}")

    allowed_regions = set(cfg.network.regions)
    bad_reg = set(non_empty(vt_df["market_region"])) - allowed_regions
    if bad_reg:
        hits.append(f"market_region:unexpected={sorted(bad_reg)[:3]}")

    for col, prefix in [
        ("vessel_id", "Vessel_"),
        ("dealer_id", "Dealer_"),
        ("model_code", "Model_"),
        ("vehicle_id", "VEH-Y"),
    ]:
        bad = [v for v in non_empty(vt_df[col]) if not v.startswith(prefix)]
        if bad:
            hits.append(f"{col}:non_prefixed={bad[:3]}")

    # Check calendar years stay strictly inside [1900, 2008] (zero modern calendar years)
    for col in ["gate_in_date", "gate_out_date", "delivery_date", "vessel_atd_date", "vessel_ata_date"]:
        s = vt_df[col].dropna().astype(str)
        years = s.str.extract(r"(20[1-9]\d)", expand=False).dropna().unique().tolist()
        if years:
            hits.append(f"{col}:unexpected_modern_years={years[:3]}")

    return hits


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Generate stylized synthetic automotive supply chain datasets.")
    p.add_argument(
        "--config",
        type=str,
        default=str(Path(__file__).resolve().parent / "config_default.json"),
        help="Path to JSON config file.",
    )
    p.add_argument("--output-dir", type=str, default=None, help="Override output directory.")
    p.add_argument("--n-vehicles", type=int, default=None, help="Override vehicle row count (e.g. for smoke tests).")
    p.add_argument("--seed", type=int, default=None, help="Override RNG seed.")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    cfg = SimulationConfig.from_json(args.config)
    if args.n_vehicles is not None:
        ratio = args.n_vehicles / max(cfg.scale.n_vehicles, 1)
        cfg.scale.n_vehicles = args.n_vehicles
        cfg.scale.n_total_unique_so = max(1000, int(round(cfg.scale.n_total_unique_so * ratio)))
    if args.seed is not None:
        cfg.scale.seed = args.seed

    out_dir = Path(args.output_dir) if args.output_dir else (Path(__file__).resolve().parent / cfg.output.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    vt_df, so_df, summary = generate_synthetic_datasets(cfg)

    vt_path = out_dir / cfg.output.vt_filename
    so_path = out_dir / cfg.output.so_filename
    sum_path = out_dir / cfg.output.summary_filename

    vt_df.to_csv(vt_path, index=False, encoding="utf-8")
    so_df.to_csv(so_path, index=False, encoding="utf-8")
    with open(sum_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(f"[OK] Saved -> {vt_path}")
    print(f"[OK] Saved -> {so_path}")
    print(f"[OK] Saved -> {sum_path}")


if __name__ == "__main__":
    main()
