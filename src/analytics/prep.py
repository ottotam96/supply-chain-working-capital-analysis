"""Shared ETL Cleaning, Mixed-Date Parsing & Feature Engineering Layer.

Loads the stylized synthetic vehicle tracking and sales order CSVs using a
clean snake_case schema, detects and masks sentinel dates (`1900-01-01`) and
mid-year bulk backfills (`2006-06-15`), removes exact duplicates where needed,
and computes physically bounded supply-chain cycle times and financial KPIs.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import pandas as pd


ROOT_DIR = Path(__file__).resolve().parents[2]
DEFAULT_DATA_DIR = ROOT_DIR / "synthetic_generator" / "data"
DEFAULT_WORK_DIR = ROOT_DIR / "work"

DATE_COLS = [
    "gate_in_date",
    "dispatch_created_at",
    "customs_created_at",
    "customs_cleared_date",
    "allocation_date",
    "gate_out_date",
    "delivery_date",
    "sales_invoice_date",
    "ledger_post_date",
    "planned_eta_date",
    "vessel_atd_date",
    "vessel_ata_date",
    "production_date",
    "registration_date",
]

BOUNDS: Dict[str, Tuple[float, float]] = {
    "prod_to_atd": (0, 365),
    "sea_transit": (5, 180),
    "eta_delay": (-60, 120),
    "port_to_gatein": (-5, 90),
    "customs_clear": (-5, 180),
    "wh_dwell": (0, 730),
    "alloc_to_gateout": (-30, 365),
    "last_mile": (0, 180),
    "order_to_delivery": (0, 365),
    "e2e_port_to_cust": (0, 730),
    "e2e_total": (15, 900),
    "reg_lag": (-30, 365),
    "invoice_lag": (-30, 180),
}

BACKFILL_DATES = ("2006-06-15", "15/06/2006")
SENTINEL_DATES = ("1900-01-01", "01/01/1900", "00/01/1900", "00-01-1900")


def get_data_dir() -> Path:
    env = os.environ.get("SCM_DATA_DIR")
    return Path(env) if env else DEFAULT_DATA_DIR


def get_work_dir() -> Path:
    env = os.environ.get("SCM_WORK_DIR")
    d = Path(env) if env else DEFAULT_WORK_DIR
    d.mkdir(parents=True, exist_ok=True)
    return d


def parse_mixed_date(series: pd.Series) -> pd.Series:
    """Parse mixed ISO (YYYY-MM-DD) and DMY (DD/MM/YYYY) strings, masking sentinels."""
    s = series.astype("string").str.strip()
    s = s.mask(s.isin(["", "nan", "None", *SENTINEL_DATES]))
    out = pd.Series(pd.NaT, index=s.index, dtype="datetime64[ns]")
    non_null = s.dropna()
    if non_null.empty:
        return out
    iso_mask = non_null.str.match(r"^\d{4}-\d{2}-\d{2}")
    if iso_mask.any():
        out.loc[non_null.index[iso_mask]] = pd.to_datetime(
            non_null[iso_mask], format="mixed", dayfirst=False, errors="coerce"
        )
    if (~iso_mask).any():
        out.loc[non_null.index[~iso_mask]] = pd.to_datetime(
            non_null[~iso_mask], format="mixed", dayfirst=True, errors="coerce"
        )
    bad_range = (out < "2001-01-01") | (out > "2007-06-30")
    return out.mask(bad_range)


def gini_coefficient(values: np.ndarray) -> float:
    arr = np.sort(np.asarray(values, dtype=float))
    if len(arr) == 0 or arr.sum() == 0:
        return 0.0
    n = len(arr)
    idx = np.arange(1, n + 1)
    return float(np.sum((2 * idx - n - 1) * arr) / (n * np.sum(arr)))


def load_sales_orders(data_dir: Path | None = None) -> Tuple[pd.DataFrame, Dict[str, int]]:
    d = data_dir or get_data_dir()
    so_path = d / "sales_orders_synthetic.csv"
    raw_so = pd.read_csv(so_path, low_memory=False, dtype=str)
    so_dedup = raw_so.drop_duplicates(subset=["order_id"]).copy()
    so_dedup["so_create_dt"] = parse_mixed_date(so_dedup["order_created_at"])
    so_dedup["so_eta_dt"] = parse_mixed_date(so_dedup["promised_eta_date"])
    so_dedup["so_gateout_dt"] = parse_mixed_date(so_dedup["order_gate_out_date"])
    so_dedup["so_inv_dt"] = parse_mixed_date(so_dedup["order_invoice_date"])
    so_dedup["order_qty_num"] = pd.to_numeric(so_dedup["order_qty"], errors="coerce")
    meta = {
        "raw_so_rows": int(len(raw_so)),
        "unique_orders": int(len(so_dedup)),
        "duplicate_lines_removed": int(len(raw_so) - len(so_dedup)),
    }
    return so_dedup, meta


def load_and_prepare(
    data_dir: Path | None = None,
    drop_exact_duplicates: bool = False,
) -> Tuple[pd.DataFrame, Dict[str, Tuple[float, float]]]:
    d = data_dir or get_data_dir()
    vt_path = d / "vehicle_tracking_synthetic.csv"
    raw = pd.read_csv(vt_path, low_memory=False, dtype=str)
    df = raw.drop_duplicates().copy() if drop_exact_duplicates else raw.copy()

    for col in ["wholesale_cogs_eur", "dealer_price_eur"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    for col in DATE_COLS:
        df[col + "_dt"] = parse_mixed_date(df[col])

    raw_deliv = df["delivery_date"].astype("string").str.strip()
    df["deliv_is_sentinel_1900"] = raw_deliv.isin(SENTINEL_DATES)
    df["deliv_is_backfill_y6"] = raw_deliv.isin(BACKFILL_DATES)
    df["delivery_clean_dt"] = df["delivery_date_dt"].mask(df["deliv_is_backfill_y6"])

    df["model_year_num"] = pd.to_numeric(
        df["model_year_label"].astype("string").str.extract(r"(\d+)", expand=False),
        errors="coerce",
    )

    # Operational indicators
    df["is_offline"] = df["pipeline_status"] == "Offline"
    df["is_registered_num"] = (df["is_registered"] == "Y").astype(int)
    df["is_bonded"] = (df["customs_bond_status"] == "Bonded").astype(int)
    df["is_quality_hold"] = (df["quality_status"] == "Hold").astype(int)
    df["has_transfer"] = df["transfer_status"].notna() & (df["transfer_status"].astype(str).str.strip() != "")
    df["wh_transferred"] = np.where(
        df["entry_hub"].notna() & df["actual_hub"].notna() & (~df["is_offline"]),
        (df["entry_hub"] != df["actual_hub"]).astype(float),
        np.nan,
    )
    df["is_cross_city"] = np.where(
        df["hub_city"].notna() & df["dealer_city"].notna(),
        (df["hub_city"].str.strip().str.upper() != df["dealer_city"].str.strip().str.upper()).astype(float),
        np.nan,
    )
    df["is_reserved"] = (df["reserved_order_id"].notna() & (df["reserved_order_id"].astype(str).str.strip() != "")).astype(int)

    # Hub grouping (merge very small hubs < 400 units into Other_Hubs for stable inference)
    eh_counts = df["entry_hub"].value_counts()
    major_eh = eh_counts[eh_counts >= 400].index
    df["entry_hub_grp"] = np.where(
        df["entry_hub"].isna() | (df["entry_hub"].astype(str).str.strip() == ""),
        np.nan,
        np.where(df["entry_hub"].isin(major_eh), df["entry_hub"], "Other_Hubs"),
    )
    ah_counts = df["actual_hub"].value_counts()
    major_ah = ah_counts[ah_counts >= 400].index
    df["actual_hub_grp"] = np.where(
        df["actual_hub"] == "Plant_Staging_00",
        "Plant_Staging_00",
        np.where(df["actual_hub"].isin(major_ah), df["actual_hub"], "Other_Hubs"),
    )

    def diff_days(end_col: str, start_col: str) -> pd.Series:
        return (df[end_col] - df[start_col]).dt.total_seconds() / 86400.0

    df["prod_to_atd_raw"] = diff_days("vessel_atd_date_dt", "production_date_dt")
    df["sea_transit_raw"] = diff_days("vessel_ata_date_dt", "vessel_atd_date_dt")
    df["eta_delay_raw"] = diff_days("vessel_ata_date_dt", "planned_eta_date_dt")
    df["port_to_gatein_raw"] = diff_days("gate_in_date_dt", "vessel_ata_date_dt")
    df["customs_clear_raw"] = (
        df["customs_cleared_date_dt"].dt.normalize() - df["customs_created_at_dt"].dt.normalize()
    ).dt.total_seconds() / 86400.0
    df["wh_dwell_raw"] = diff_days("gate_out_date_dt", "gate_in_date_dt")
    df["alloc_to_gateout_raw"] = diff_days("gate_out_date_dt", "allocation_date_dt")
    df["last_mile_raw"] = diff_days("delivery_clean_dt", "gate_out_date_dt")
    df["order_to_delivery_raw"] = diff_days("delivery_clean_dt", "allocation_date_dt")
    df["e2e_port_to_cust_raw"] = diff_days("delivery_clean_dt", "vessel_ata_date_dt")
    df["e2e_total_raw"] = diff_days("delivery_clean_dt", "production_date_dt")
    df["reg_lag_raw"] = diff_days("registration_date_dt", "delivery_clean_dt")
    df["invoice_lag_raw"] = diff_days("sales_invoice_date_dt", "gate_out_date_dt")

    for name, (lo, hi) in BOUNDS.items():
        r = df[name + "_raw"]
        df[name] = r.where((r >= lo) & (r <= hi))

    df["is_vessel_late"] = np.where(df["eta_delay"].notna(), (df["eta_delay"] > 0).astype(float), np.nan)
    df["is_vessel_late_3d"] = np.where(df["eta_delay"].notna(), (df["eta_delay"] > 3).astype(float), np.nan)

    # Financials
    df["po_price"] = df["wholesale_cogs_eur"]
    df["so_price"] = df["dealer_price_eur"]
    df["gross_margin"] = df["so_price"] - df["po_price"]
    df["margin_pct"] = (df["gross_margin"] / df["so_price"]) * 100.0
    df["markup_pct"] = (df["gross_margin"] / df["po_price"]) * 100.0

    # Batch & volume features
    df["bl_batch_size"] = df.groupby("bill_of_lading")["bill_of_lading"].transform("count")
    df["voyage_batch_size"] = df.groupby(["vessel_id", "voyage_code"])["voyage_code"].transform("count")
    df["dealer_volume"] = df.groupby("dealer_id")["dealer_id"].transform("count")

    # Calendar dimensions
    df["ata_year"] = df["vessel_ata_date_dt"].dt.year
    df["ata_quarter"] = df["vessel_ata_date_dt"].dt.quarter
    df["ata_ym"] = df["vessel_ata_date_dt"].dt.to_period("M").astype(str)
    df["gatein_dow"] = df["gate_in_date_dt"].dt.day_name()
    df["gateout_dow"] = df["gate_out_date_dt"].dt.day_name()
    df["cust_recv_dow"] = df["delivery_clean_dt"].dt.day_name()

    return df, BOUNDS
