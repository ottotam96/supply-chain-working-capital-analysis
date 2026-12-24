"""Dynamic 5-Sheet Working Capital, CCC & Carrying Cost Excel Model Generator.

Builds `reports/Working_Capital_CCC_Holding_Cost_Model.xlsx` directly from the
stylized synthetic CSVs and `work/sku_safety_stock_table.csv`. Every metric,
subtitle count, CCC matrix, Push-vs-Pull comparison, hub/powertrain attribution,
and native Excel chart updates live via Excel formulas linked to the editable
blue assumption cells on `Executive_Dashboard`.
"""

from __future__ import annotations

import os
from pathlib import Path
import warnings

import numpy as np
import openpyxl
from openpyxl.chart import BarChart, Reference, Series
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter
from openpyxl.worksheet.datavalidation import DataValidation
import pandas as pd

warnings.filterwarnings("ignore")

try:
    from src.analytics.prep import ROOT_DIR, get_work_dir, load_and_prepare, load_sales_orders
except ImportError:
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "analytics"))
    from prep import ROOT_DIR, get_work_dir, load_and_prepare, load_sales_orders


def get_reports_dir() -> Path:
    env = os.environ.get("SCM_REPORTS_DIR")
    d = Path(env) if env else (ROOT_DIR / "reports")
    d.mkdir(parents=True, exist_ok=True)
    return d


def agg_block(sub: pd.DataFrame, default_bill: float) -> pd.Series:
    valid_c = sub.dropna(subset=["po_price", "dio_compound"])
    valid_s = sub.dropna(subset=["po_price", "sea_transit"])
    valid_b = sub.dropna(subset=["billing_lag"])
    valid_gm = sub.dropna(subset=["po_price", "so_price", "dio_compound"])
    return pd.Series(
        {
            "units_all": int(len(sub)),
            "units_dio": int(len(valid_c)),
            "cogs_total": float(sub["po_price"].sum()),
            "cogs_dio": float(valid_c["po_price"].sum()),
            "rev_total": float(sub["so_price"].sum()),
            "gm_total": float(sub["gross_margin"].sum()),
            "gm_dio": float(valid_gm["gross_margin"].sum()),
            "rev_dio": float(valid_gm["so_price"].sum()),
            "sea_mean": float(sub["sea_transit"].mean()) if sub["sea_transit"].notna().any() else 0.0,
            "port_gi_mean": float(sub["port_to_gatein"].mean()) if sub["port_to_gatein"].notna().any() else 0.0,
            "dio_comp_mean": float(valid_c["dio_compound"].mean()) if len(valid_c) else 0.0,
            "dio_comp_med": float(valid_c["dio_compound"].median()) if len(valid_c) else 0.0,
            "dio_ata_mean": float(sub["dio_ata_comp"].mean()) if sub["dio_ata_comp"].notna().any() else 0.0,
            "dio_atd_mean": float(sub["dio_atd_comp"].mean()) if sub["dio_atd_comp"].notna().any() else 0.0,
            "bill_lag_mean": float(valid_b["billing_lag"].mean()) if len(valid_b) else default_bill,
            "dollar_days_comp": float((valid_c["po_price"] * valid_c["dio_compound"]).sum()),
            "dollar_days_sea": float((valid_s["po_price"] * valid_s["sea_transit"]).sum()),
        }
    )


def main() -> Path:
    df, _ = load_and_prepare()
    so_dedup, _ = load_sales_orders()
    work_dir = get_work_dir()
    reports_dir = get_reports_dir()

    out_xlsx = reports_dir / "Working_Capital_CCC_Holding_Cost_Model.xlsx"
    ss_csv = work_dir / "sku_safety_stock_table.csv"

    m = df.merge(so_dedup[["order_id", "so_create_dt"]], on="order_id", how="left")
    sku_po_med = df.groupby("sku_code")["po_price"].median()
    df["po_price_imp"] = df["po_price"].fillna(df["sku_code"].map(sku_po_med)).fillna(df["po_price"].median())

    df["dio_compound"] = df["wh_dwell"]
    df["dio_ata_comp"] = (
        (df["gate_out_date_dt"] - df["vessel_ata_date_dt"]).dt.total_seconds() / 86400.0
    ).where(lambda s: (s >= 0) & (s <= 730))
    df["dio_atd_comp"] = (
        (df["gate_out_date_dt"] - df["vessel_atd_date_dt"]).dt.total_seconds() / 86400.0
    ).where(lambda s: (s >= 5) & (s <= 730))
    df["billing_lag"] = (
        (df["sales_invoice_date_dt"] - df["gate_out_date_dt"]).dt.total_seconds() / 86400.0
    ).where(lambda s: (s >= -15) & (s <= 180))

    default_bill = float(df["billing_lag"].mean())
    yrs = [2002, 2003, 2004, 2005, 2006]
    annual_df = pd.DataFrame({y: agg_block(df[df["ata_year"] == y], default_bill) for y in yrs}).T

    so_day = m["so_create_dt"].dt.normalize()
    gi_day = m["gate_in_date_dt"].dt.normalize()
    ata_day = m["vessel_ata_date_dt"].dt.normalize()
    df["so_vs_gi"] = (so_day - gi_day).dt.days
    df["so_vs_ata"] = (so_day - ata_day).dt.days
    df["strategy"] = np.where(
        m["so_create_dt"].isna(),
        "Unmatched",
        np.where(df["so_vs_gi"] <= 0, "Pull (Pre-GateIn)", "Push (Post-GateIn)"),
    )
    df["codp_tier"] = np.select(
        [
            m["so_create_dt"].isna(),
            df["so_vs_ata"] <= 0,
            (df["so_vs_ata"] > 0) & (df["so_vs_gi"] <= 0),
            (df["so_vs_gi"] > 0) & (df["so_vs_gi"] <= 30),
            df["so_vs_gi"] > 30,
        ],
        [
            "Unmatched",
            "1. Sea Pull (Order <= ATA)",
            "2. Port Pull (ATA < Order <= GateIn)",
            "3. Fresh Push (1-30d post-GateIn)",
            "4. Aged Push (>30d post-GateIn)",
        ],
        default="Unmatched",
    )

    n_matched = int((df["strategy"] != "Unmatched").sum())
    pp_df = pd.DataFrame(
        {k: agg_block(df[df["strategy"] == k], default_bill) for k in ["Pull (Pre-GateIn)", "Push (Post-GateIn)"]}
    ).T
    tier_keys = [
        "1. Sea Pull (Order <= ATA)",
        "2. Port Pull (ATA < Order <= GateIn)",
        "3. Fresh Push (1-30d post-GateIn)",
        "4. Aged Push (>30d post-GateIn)",
    ]
    tier_df = pd.DataFrame({k: agg_block(df[df["codp_tier"] == k], default_bill) for k in tier_keys}).T

    # Top 8 active hubs dynamically selected by volume
    hub_vc = df.loc[df["actual_hub"] != "Plant_Staging_00", "actual_hub"].value_counts()
    hub_keys = list(hub_vc.head(8).index)
    wh_df = pd.DataFrame({k: agg_block(df[df["actual_hub"] == k], default_bill) for k in hub_keys}).T

    pt_keys = ["BEV", "PHEV", "HEV", "ICE"]
    pt_df = pd.DataFrame({k: agg_block(df[df["powertrain"] == k], default_bill) for k in pt_keys}).T

    snap_order = ["SOH", "Shipping", "Booked", "Gated Out", "Quality", "Offline", "Delivered", "Customer Received"]
    snap_rows = []
    for st in snap_order:
        sub = df[df["pipeline_status"] == st]
        snap_rows.append(
            {
                "status": st,
                "is_open": "Open Pipeline" if st in ["SOH", "Shipping", "Booked", "Gated Out", "Quality"] else ("Offline" if st == "Offline" else "Completed"),
                "units": int(len(sub)),
                "cogs_actual": float(sub["po_price"].sum()),
                "cogs_imputed": float(sub["po_price_imp"].sum()),
                "rev_total": float(sub["so_price"].sum()),
                "avg_po": float(sub["po_price_imp"].mean()) if len(sub) else 0.0,
            }
        )
    snap_df = pd.DataFrame(snap_rows)

    ss_tbl = pd.read_csv(ss_csv)
    excess_total_eur = float(ss_tbl["excess_eur"].sum())
    excess_total_m = excess_total_eur / 1e6
    top_over = ss_tbl.sort_values("excess_eur", ascending=False).head(15)[
        ["sku_label", "ABC_XYZ", "ann_units_12m", "ss_policy_round", "target_max_stock", "SOH", "excess_units", "po_price", "excess_eur"]
    ]

    # Build Styled Workbook
    wb = openpyxl.Workbook()
    wb.remove(wb.active)

    FONT_FAM = "Calibri"
    f_title = Font(name=FONT_FAM, size=14, bold=True, color="FFFFFF")
    f_subtitle = Font(name=FONT_FAM, size=10, italic=True, color="E8EEF5")
    f_sec = Font(name=FONT_FAM, size=11, bold=True, color="1F4E79")
    f_hdr = Font(name=FONT_FAM, size=10, bold=True, color="FFFFFF")
    f_data = Font(name=FONT_FAM, size=10, color="111111")
    f_bold = Font(name=FONT_FAM, size=10, bold=True, color="111111")
    f_input = Font(name=FONT_FAM, size=10, bold=True, color="0000FF")
    f_link = Font(name=FONT_FAM, size=10, bold=True, color="008000")
    f_note = Font(name=FONT_FAM, size=9, italic=True, color="555555")

    fill_navy = PatternFill("solid", fgColor="1F4E79")
    fill_subnavy = PatternFill("solid", fgColor="2F5597")
    fill_hdr = PatternFill("solid", fgColor="244062")
    fill_sec = PatternFill("solid", fgColor="D9E1F2")
    fill_input = PatternFill("solid", fgColor="FFF2CC")
    fill_zebra = PatternFill("solid", fgColor="F7F9FC")
    fill_total = PatternFill("solid", fgColor="E9EDF4")
    fill_green_lt = PatternFill("solid", fgColor="E2EFDA")
    fill_red_lt = PatternFill("solid", fgColor="FCE4D6")

    thin_side = Side(style="thin", color="BFBFBF")
    med_navy = Side(style="medium", color="1F4E79")
    double_bot = Side(style="double", color="1F4E79")
    border_cell = Border(left=thin_side, right=thin_side, top=thin_side, bottom=thin_side)
    border_input = Border(left=med_navy, right=med_navy, top=med_navy, bottom=med_navy)
    border_total = Border(top=thin_side, bottom=double_bot, left=thin_side, right=thin_side)

    al_left = Alignment(horizontal="left", vertical="center")
    al_right = Alignment(horizontal="right", vertical="center")
    al_center = Alignment(horizontal="center", vertical="center", wrap_text=True)

    FMT_INT = "#,##0"
    FMT_DEC1 = "#,##0.0"
    FMT_DAYS = '#,##0.0" d"'
    FMT_CCC = '+#,##0.0" d";-#,##0.0" d";0.0" d"'
    FMT_EUR = "€#,##0"
    FMT_EUR_M = '€#,##0.00" M"'
    FMT_PCT = "0.00%"

    def style_banner(ws, max_col, title, subtitle):
        ws.merge_cells(start_row=1, start_column=1, end_row=1, end_column=max_col)
        ws.merge_cells(start_row=2, start_column=1, end_row=2, end_column=max_col)
        c1, c2 = ws.cell(1, 1, title), ws.cell(2, 1, subtitle)
        c1.font, c1.fill, c1.alignment = f_title, fill_navy, Alignment(horizontal="left", vertical="center", indent=1)
        c2.font, c2.fill, c2.alignment = f_subtitle, fill_subnavy, Alignment(horizontal="left", vertical="center", indent=1)
        ws.row_dimensions[1].height = 28
        ws.row_dimensions[2].height = 20
        ws.views.sheetView[0].showGridLines = True

    def style_section_header(ws, row, max_col, text):
        ws.merge_cells(start_row=row, start_column=1, end_row=row, end_column=max_col)
        c = ws.cell(row, 1, text)
        c.font, c.fill, c.alignment = f_sec, fill_sec, Alignment(horizontal="left", vertical="center", indent=1)
        ws.row_dimensions[row].height = 22

    def style_table_headers(ws, row, headers):
        ws.row_dimensions[row].height = 28
        for idx, h in enumerate(headers, 1):
            c = ws.cell(row, idx, h)
            c.font, c.fill, c.alignment, c.border = f_hdr, fill_hdr, al_center, border_cell

    def set_col_widths(ws, widths):
        for idx, w in enumerate(widths, 1):
            ws.column_dimensions[get_column_letter(idx)].width = w

    # ── SHEET 1: Executive_Dashboard ─────────────────────────────────────────
    ws1 = wb.create_sheet("Executive_Dashboard")
    style_banner(
        ws1,
        10,
        "SYNTHETIC AUTOMOTIVE SUPPLY CHAIN — WORKING CAPITAL, CCC & CARRYING COST MODEL",
        "Stylized Synthetic Simulation | Blue cells are editable assumptions; all KPIs, tables & charts update via formulas",
    )

    style_section_header(ws1, 4, 5, "1. ADJUSTABLE MODEL ASSUMPTIONS (EDIT BLUE INPUTS)")
    style_table_headers(ws1, 5, ["Parameter", "Value", "Unit / Options", "Formula / Notes", "Impact Scope"])

    assumptions = [
        ("Incoterm / Inventory Ownership Boundary", "Gate-In (DDP/DPU)", "Dropdown", "Selects Compound-only (Gate-In), Port+Compound (ATA), or Ocean+Compound (ATD)", "DIO, CCC, Avg WC, Ocean WACC", True, None),
        ("Supplier Payment Terms (DPO)", 60, "days", "Accounts Payable credit days from inventory ownership transfer", "Cash Conversion Cycle (CCC)", True, FMT_INT),
        ("Dealer Credit Terms (DSO Base)", 30, "days", "Floorplan / dealer receivable credit terms starting at Sales Invoice Date", "Cash Conversion Cycle (CCC)", True, FMT_INT),
        ("Billing Lag Mode (Gate Out -> Invoice)", "Observed Actual", "Dropdown", "Use observed synthetic billing lag or test compressed e-invoicing target", "Total DSO & CCC", True, None),
        ("Target / Override Billing Lag", 0.5, "days", "Used only when Billing Lag Mode = 'Target Override'", "Total DSO & CCC", True, FMT_DEC1),
        ("  - Capital Cost / WACC (Compound)", 0.08, "% p.a.", "Floorplan / working-capital financing cost (base 8.0%)", "Compound Holding Cost", True, FMT_PCT),
        ("  - Yard Storage, Handling & PDI Care", 0.06, "% p.a.", "Compound storage tariff, yard moves, PDI & EV battery care (base 6.0%)", "Compound Holding Cost", True, FMT_PCT),
        ("  - Insurance, Risk & MY Obsolescence", 0.04, "% p.a.", "Cargo/yard insurance & model-year depreciation risk (base 4.0%)", "Compound Holding Cost", True, FMT_PCT),
        ("Total Compound Carrying Cost Rate", "=SUM(B11:B13)", "% p.a.", "Auto-sum of Capital + Storage/PDI + Insurance/Obsolescence (Base = 18.0%)", "All Compound Holding Costs", False, FMT_PCT),
        ("Ocean In-Transit Financing Rate (WACC)", 0.08, "% p.a.", "Applied to sea transit when Incoterm = 'Vessel ATD (FOB Origin)'", "Ocean Transit Capital Cost", True, FMT_PCT),
    ]

    for idx, (param, val, unit, note, scope, is_inp, num_fmt) in enumerate(assumptions):
        r = 6 + idx
        ws1.row_dimensions[r].height = 20
        c_p, c_v, c_u, c_n, c_s = ws1.cell(r, 1, param), ws1.cell(r, 2, val), ws1.cell(r, 3, unit), ws1.cell(r, 4, note), ws1.cell(r, 5, scope)
        for c in [c_p, c_u, c_n, c_s]:
            c.font, c.border = f_data, border_cell
        c_p.font = f_bold if not is_inp else f_data
        c_p.alignment, c_u.alignment, c_n.alignment, c_s.alignment = al_left, al_center, al_left, al_left
        if is_inp:
            c_v.font, c_v.fill, c_v.border = f_input, fill_input, border_input
            c_v.alignment = al_center if isinstance(val, str) else al_right
        else:
            c_v.font, c_v.fill, c_v.border = f_bold, fill_total, border_total
            c_v.alignment = al_right
        if num_fmt:
            c_v.number_format = num_fmt

    dv_inc = DataValidation(type="list", formula1='"Gate-In (DDP/DPU),Vessel ATA (CIF/DAP),Vessel ATD (FOB Origin)"', allow_blank=False)
    ws1.add_data_validation(dv_inc)
    dv_inc.add("B6")

    dv_bill = DataValidation(type="list", formula1='"Observed Actual,Target Override"', allow_blank=False)
    ws1.add_data_validation(dv_bill)
    dv_bill.add("B9")

    ws1.merge_cells("G4:J4")
    c_k = ws1.cell(4, 7, "2. LIVE PORTFOLIO KPI SUMMARY (REACTING TO ASSUMPTIONS)")
    c_k.font, c_k.fill, c_k.alignment = f_sec, fill_sec, Alignment(horizontal="left", vertical="center", indent=1)
    for idx, h in enumerate(["Executive Metric", "Current Model Result", "Benchmark / Context", "Formula Basis"], 7):
        c = ws1.cell(5, idx, h)
        c.font, c.fill, c.alignment, c.border = f_hdr, fill_hdr, al_center, border_cell

    kpi_rows = [
        ("Active DIO (Selected Incoterm)", "='Annual_CCC_&_WC'!L11", FMT_DAYS, "COGS-weighted across Year 2-Year 6", "Switches with B6 Incoterm"),
        ("Effective Total DSO (Credit + Billing)", "='Annual_CCC_&_WC'!M11", FMT_DAYS, "Dealer Terms (B8) + Billing Lag (B9/B10)", "Live DSO formula"),
        ("Supplier Payment Terms (DPO)", "=B7", FMT_DAYS, "Accounts Payable credit window", "Linked to B7"),
        ("Cash Conversion Cycle (CCC)", "='Annual_CCC_&_WC'!N11", FMT_CCC, "DIO + DSO - DPO (Negative = Self-Funding)", "Live CCC formula"),
        ("Year 2-Year 6 Total COGS (Wholesale)", "='Annual_CCC_&_WC'!C11", FMT_EUR_M, "Completed arrivals (Year 2-Year 6)", "Sum of annual COGS"),
        ("Total Compound Holding Cost", "='Annual_CCC_&_WC'!P11", FMT_EUR_M, "At Compound Rate (B14)", "COGS-weighted dollar-days"),
        ("Total Carrying Cost (incl. Ocean if ATD)", "='Annual_CCC_&_WC'!R11", FMT_EUR_M, "Adds Ocean WACC (B15) when Incoterm = ATD", "Live total carrying cost"),
        ("Carrying Cost per Vehicle", "='Annual_CCC_&_WC'!S11", FMT_EUR, "Total Carrying Cost / Vehicles", "Per-unit economic burden"),
        ("Carrying Cost % of Gross Margin", "='Annual_CCC_&_WC'!T11", FMT_PCT, "Share of Gross Margin eroded", "Total Carrying / Gross Margin"),
        ("Excess & Dormant SOH Carrying Burden", "='Pipeline_&_Excess_SOH'!D18*B14", FMT_EUR_M, f"Annual carry on EUR {excess_total_m:.2f}M excess SOH", "Actionable savings at B14 rate"),
    ]
    for idx, (m_lbl, formula, nfmt, ctx, basis) in enumerate(kpi_rows):
        r = 6 + idx
        c1, c2, c3, c4 = ws1.cell(r, 7, m_lbl), ws1.cell(r, 8, formula), ws1.cell(r, 9, ctx), ws1.cell(r, 10, basis)
        for c in [c1, c2, c3, c4]:
            c.border, c.font = border_cell, f_data
        c1.font = f_bold
        c2.font = f_link if "!" in formula else f_bold
        c2.fill = fill_green_lt if idx == 3 else fill_total
        c2.alignment, c2.number_format = al_right, nfmt
        c1.alignment, c3.alignment, c4.alignment = al_left, al_left, al_left

    style_section_header(ws1, 18, 5, "3. DYNAMIC CCC SENSITIVITY: DPO x DSO (USES SELECTED INCOTERM DIO)")
    style_table_headers(ws1, 19, ["Supplier DPO \\ Dealer DSO", 15, 30, 45, 60])
    for j in range(2, 6):
        ws1.cell(19, j).number_format = '#,##0" d Credit"'
    for i, dpo_v in enumerate([30, 45, 60, 75, 90]):
        r = 20 + i
        ws1.row_dimensions[r].height = 20
        c_hdr = ws1.cell(r, 1, dpo_v)
        c_hdr.font, c_hdr.fill, c_hdr.border, c_hdr.alignment = f_bold, fill_zebra, border_cell, al_center
        c_hdr.number_format = '#,##0" d DPO"'
        for j in range(2, 6):
            col_let = get_column_letter(j)
            c = ws1.cell(r, j, f"=$H$6 + {col_let}$19 + ($H$7 - $B$8) - $A{r}")
            c.font, c.border, c.alignment, c.number_format = f_bold, border_cell, al_right, FMT_CCC
            if dpo_v == 60 and j == 3:
                c.fill = fill_input

    ws1.merge_cells("G18:J18")
    c_pp = ws1.cell(18, 7, "4. PUSH vs. PULL LIVE ECONOMIC SCORECARD")
    c_pp.font, c_pp.fill, c_pp.alignment = f_sec, fill_sec, Alignment(horizontal="left", vertical="center", indent=1)
    for idx, h in enumerate(["Metric", "Pull (Pre-GateIn)", "Push (Post-GateIn)", "Push - Pull Delta"], 7):
        c = ws1.cell(19, idx, h)
        c.font, c.fill, c.alignment, c.border = f_hdr, fill_hdr, al_center, border_cell

    pp_dash_rows = [
        ("Selected DIO (days)", "='Push_vs_Pull_Economics'!I6", "='Push_vs_Pull_Economics'!I7", "=I20-H20", FMT_DAYS),
        ("Cash Conversion Cycle (CCC)", "='Push_vs_Pull_Economics'!K6", "='Push_vs_Pull_Economics'!K7", "=I21-H21", FMT_CCC),
        ("Carrying Cost / Unit (EUR)", "='Push_vs_Pull_Economics'!N6", "='Push_vs_Pull_Economics'!N7", "=I22-H22", FMT_EUR),
        ("Gross Margin / Unit (EUR)", "='Push_vs_Pull_Economics'!O6", "='Push_vs_Pull_Economics'!O7", "=I23-H23", FMT_EUR),
        ("Net Economic Margin / Unit (EUR)", "='Push_vs_Pull_Economics'!P6", "='Push_vs_Pull_Economics'!P7", "=I24-H24", FMT_EUR),
    ]
    for idx, (ml, f_pu, f_ps, f_dl, nfmt) in enumerate(pp_dash_rows):
        r = 20 + idx
        c1, c2, c3, c4 = ws1.cell(r, 7, ml), ws1.cell(r, 8, f_pu), ws1.cell(r, 9, f_ps), ws1.cell(r, 10, f_dl)
        for c in [c1, c2, c3, c4]:
            c.border, c.font = border_cell, f_data
        c1.font, c2.font, c3.font, c4.font = f_bold, f_link, f_link, f_bold
        for c in [c2, c3, c4]:
            c.alignment, c.number_format = al_right, nfmt
        if idx == 4:
            for c in [c1, c2, c3, c4]:
                c.fill = fill_green_lt

    set_col_widths(ws1, [34, 21, 16, 48, 28, 3, 28, 19, 24, 24])

    # ── SHEET 2: Annual_CCC_&_WC ─────────────────────────────────────────────
    ws2 = wb.create_sheet("Annual_CCC_&_WC")
    style_banner(
        ws2,
        21,
        "ANNUAL WORKING CAPITAL, DIO, CASH CONVERSION CYCLE & CARRYING COST (YEAR 2 - YEAR 6)",
        "All formula columns dynamically link to Executive_Dashboard assumptions (Incoterm, DPO, DSO, Billing Mode, Carrying Rates)",
    )
    style_section_header(ws2, 4, 21, "SIMULATED ANNUAL COHORT DATA & LIVE FINANCIAL MODELING BY ARRIVAL YEAR")
    headers2 = [
        "Arrival Year", "Units", "Total COGS (EUR M)", "Total Revenue (EUR M)", "Gross Margin (EUR M)",
        "Sea Transit (d)", "Port->GateIn (d)", "Compound DIO (d)", "Port+Comp DIO (d)", "Ocean+Comp DIO (d)",
        "Obs Billing Lag (d)", "Selected DIO (d)", "Effective DSO (d)", "Cash Conv Cycle (d)",
        "Avg Working Cap (EUR M)", "Compound HC (EUR M)", "Ocean WACC Cost (EUR M)", "Total Carrying Cost (EUR M)",
        "Carrying / Unit (EUR)", "Carrying % of GM", "Net Econ Margin (EUR M)",
    ]
    style_table_headers(ws2, 5, headers2)
    ws2.cell(5, 23, "Helper: Dollar-Days Comp").font = f_note
    ws2.cell(5, 24, "Helper: Dollar-Days Sea").font = f_note

    for i, y in enumerate(yrs):
        r = 6 + i
        rd = annual_df.loc[y]
        ws2.row_dimensions[r].height = 20
        vals_raw = [
            f"Year {y - 2000}",
            int(rd["units_all"]),
            rd["cogs_total"] / 1e6,
            rd["rev_total"] / 1e6,
            rd["gm_total"] / 1e6,
            rd["sea_mean"],
            rd["port_gi_mean"],
            rd["dio_comp_mean"],
            rd["dio_ata_mean"],
            rd["dio_atd_mean"],
            rd["bill_lag_mean"],
        ]
        for j, v in enumerate(vals_raw, 1):
            c = ws2.cell(r, j, v)
            c.font, c.border = f_data, border_cell
            c.alignment = al_center if j == 1 else al_right
            if j == 2:
                c.number_format = FMT_INT
            elif j in [3, 4, 5]:
                c.number_format = FMT_EUR_M
            elif j >= 6:
                c.number_format = FMT_DEC1

        ws2.cell(r, 12, f'=IF(Executive_Dashboard!$B$6="Gate-In (DDP/DPU)", H{r}, IF(Executive_Dashboard!$B$6="Vessel ATA (CIF/DAP)", I{r}, J{r}))')
        ws2.cell(r, 13, f'=Executive_Dashboard!$B$8 + IF(Executive_Dashboard!$B$9="Observed Actual", K{r}, Executive_Dashboard!$B$10)')
        ws2.cell(r, 14, f"=L{r} + M{r} - Executive_Dashboard!$B$7")
        ws2.cell(r, 15, f"=(C{r}/365)*L{r}")
        ws2.cell(r, 16, f"=(W{r}/365)*Executive_Dashboard!$B$14")
        ws2.cell(r, 17, f'=IF(Executive_Dashboard!$B$6="Vessel ATD (FOB Origin)", (X{r}/365)*Executive_Dashboard!$B$15, 0)')
        ws2.cell(r, 18, f"=P{r}+Q{r}")
        ws2.cell(r, 19, f"=(R{r}*1000000)/B{r}")
        ws2.cell(r, 20, f"=R{r}/E{r}")
        ws2.cell(r, 21, f"=E{r}-R{r}")
        ws2.cell(r, 23, rd["dollar_days_comp"] / 1e6)
        ws2.cell(r, 24, rd["dollar_days_sea"] / 1e6)

        fmts_f = {12: FMT_DEC1, 13: FMT_DEC1, 14: FMT_CCC, 15: FMT_EUR_M, 16: FMT_EUR_M, 17: FMT_EUR_M, 18: FMT_EUR_M, 19: FMT_EUR, 20: FMT_PCT, 21: FMT_EUR_M}
        for j, nf in fmts_f.items():
            c = ws2.cell(r, j)
            c.font, c.border, c.alignment, c.number_format = (f_bold if j in [14, 18, 21] else f_data), border_cell, al_right, nf
            if i % 2 == 1:
                c.fill = fill_zebra

    r_tot = 11
    ws2.row_dimensions[r_tot].height = 22
    ws2.cell(r_tot, 1, "Year 2-Year 6 Total / Avg")
    ws2.cell(r_tot, 2, "=SUM(B6:B10)")
    for col_i in [3, 4, 5, 16, 17, 18, 21, 23, 24]:
        cl = get_column_letter(col_i)
        ws2.cell(r_tot, col_i, f"=SUM({cl}6:{cl}10)")
    for col_i in [6, 7, 8, 9, 10, 11, 12, 13]:
        cl = get_column_letter(col_i)
        ws2.cell(r_tot, col_i, f"=SUMPRODUCT({cl}6:{cl}10, $C$6:$C$10)/$C$11")
    ws2.cell(r_tot, 14, "=L11 + M11 - Executive_Dashboard!$B$7")
    ws2.cell(r_tot, 15, "=(C11/365)*L11")
    ws2.cell(r_tot, 19, "=(R11*1000000)/B11")
    ws2.cell(r_tot, 20, "=R11/E11")
    tot_fmts = {2: FMT_INT, 3: FMT_EUR_M, 4: FMT_EUR_M, 5: FMT_EUR_M, 6: FMT_DEC1, 7: FMT_DEC1, 8: FMT_DEC1, 9: FMT_DEC1, 10: FMT_DEC1,
                11: FMT_DEC1, 12: FMT_DEC1, 13: FMT_DEC1, 14: FMT_CCC, 15: FMT_EUR_M, 16: FMT_EUR_M, 17: FMT_EUR_M, 18: FMT_EUR_M,
                19: FMT_EUR, 20: FMT_PCT, 21: FMT_EUR_M}
    for j in range(1, 22):
        c = ws2.cell(r_tot, j)
        c.font, c.fill, c.border = f_bold, fill_total, border_total
        c.alignment = al_left if j == 1 else al_right
        if j in tot_fmts:
            c.number_format = tot_fmts[j]

    ws2.column_dimensions["W"].hidden = True
    ws2.column_dimensions["X"].hidden = True
    set_col_widths(ws2, [20, 10, 15, 16, 16, 13, 14, 15, 15, 15, 15, 14, 14, 16, 17, 16, 17, 17, 16, 14, 17])

    # ── SHEET 3: Push_vs_Pull_Economics ──────────────────────────────────────
    ws3 = wb.create_sheet("Push_vs_Pull_Economics")
    style_banner(
        ws3,
        17,
        "PUSH vs. PULL WORKING CAPITAL, CASH CONVERSION CYCLE & NET ECONOMIC MARGIN",
        f"Matched Sales Order & Vehicle Tracking Cohort (N = {n_matched:,}) | Dynamically reacts to Executive_Dashboard assumptions",
    )
    style_section_header(ws3, 4, 17, "A. BINARY STRATEGY COMPARISON: PULL (PRE-GATE-IN) vs. PUSH (POST-GATE-IN)")
    headers3 = [
        "Strategy / CODP Tier", "Units", "COGS (EUR M)", "Gross Margin (EUR M)",
        "Compound DIO (d)", "Port+Comp DIO (d)", "Ocean+Comp DIO (d)", "Obs Billing Lag (d)",
        "Selected DIO (d)", "Effective DSO (d)", "Cash Conv Cycle (d)",
        "Avg Working Cap (EUR M)", "Total Carrying Cost (EUR M)", "Carrying / Unit (EUR)",
        "Gross Margin / Unit (EUR)", "Net Econ Margin / Unit (EUR)", "Net Econ Margin %",
    ]
    style_table_headers(ws3, 5, headers3)

    def populate_strategy_rows(ws, start_row, data_df, keys, helper_cols=(19, 20)):
        hc_w, hc_x = helper_cols
        ws.cell(5, hc_w, "Helper Dollar-Days Comp").font = f_note
        ws.cell(5, hc_x, "Helper Dollar-Days Sea").font = f_note
        ws.cell(5, hc_x + 1, "Helper Rev").font = f_note
        for i, k in enumerate(keys):
            r = start_row + i
            rd = data_df.loc[k]
            ws.row_dimensions[r].height = 20
            base_v = [k, int(rd["units_all"]), rd["cogs_total"] / 1e6, rd["gm_total"] / 1e6,
                      rd["dio_comp_mean"], rd["dio_ata_mean"], rd["dio_atd_mean"], rd["bill_lag_mean"]]
            for j, v in enumerate(base_v, 1):
                c = ws.cell(r, j, v)
                c.font, c.border = (f_bold if j == 1 else f_data), border_cell
                c.alignment = al_left if j == 1 else al_right
                if j == 2:
                    c.number_format = FMT_INT
                elif j in [3, 4]:
                    c.number_format = FMT_EUR_M
                elif j >= 5:
                    c.number_format = FMT_DEC1

            ws.cell(r, 9, f'=IF(Executive_Dashboard!$B$6="Gate-In (DDP/DPU)", E{r}, IF(Executive_Dashboard!$B$6="Vessel ATA (CIF/DAP)", F{r}, G{r}))')
            ws.cell(r, 10, f'=Executive_Dashboard!$B$8 + IF(Executive_Dashboard!$B$9="Observed Actual", H{r}, Executive_Dashboard!$B$10)')
            ws.cell(r, 11, f"=I{r} + J{r} - Executive_Dashboard!$B$7")
            ws.cell(r, 12, f"=(C{r}/365)*I{r}")
            ws.cell(r, 13, f'=({get_column_letter(hc_w)}{r}/365)*Executive_Dashboard!$B$14 + IF(Executive_Dashboard!$B$6="Vessel ATD (FOB Origin)", ({get_column_letter(hc_x)}{r}/365)*Executive_Dashboard!$B$15, 0)')
            ws.cell(r, 14, f"=(M{r}*1000000)/B{r}")
            ws.cell(r, 15, f"=(D{r}*1000000)/B{r}")
            ws.cell(r, 16, f"=O{r}-N{r}")
            ws.cell(r, 17, f"=(D{r}-M{r})/{get_column_letter(hc_x + 1)}{r}")

            ws.cell(r, hc_w, rd["dollar_days_comp"] / 1e6)
            ws.cell(r, hc_x, rd["dollar_days_sea"] / 1e6)
            ws.cell(r, hc_x + 1, rd["rev_total"] / 1e6)

            fmts3 = {9: FMT_DEC1, 10: FMT_DEC1, 11: FMT_CCC, 12: FMT_EUR_M, 13: FMT_EUR_M, 14: FMT_EUR, 15: FMT_EUR, 16: FMT_EUR, 17: FMT_PCT}
            for j, nf in fmts3.items():
                c = ws.cell(r, j)
                c.font, c.border, c.alignment, c.number_format = (f_bold if j in [11, 14, 16] else f_data), border_cell, al_right, nf

    populate_strategy_rows(ws3, 6, pp_df, ["Pull (Pre-GateIn)", "Push (Post-GateIn)"])
    ws3.row_dimensions[8].height = 22
    ws3.cell(8, 1, "Delta (Push minus Pull)")
    for j in range(2, 18):
        cl = get_column_letter(j)
        ws3.cell(8, j, f"={cl}7-{cl}6")
    delta_fmts = {2: "+#,##0;-#,##0;0", 3: '+€#,##0.00" M";-€#,##0.00" M"', 4: '+€#,##0.00" M";-€#,##0.00" M"',
                  5: FMT_CCC, 6: FMT_CCC, 7: FMT_CCC, 8: FMT_CCC, 9: FMT_CCC, 10: FMT_CCC, 11: FMT_CCC,
                  12: '+€#,##0.00" M";-€#,##0.00" M"', 13: '+€#,##0.00" M";-€#,##0.00" M"',
                  14: "+€#,##0;-€#,##0;€0", 15: "+€#,##0;-€#,##0;€0", 16: "+€#,##0;-€#,##0;€0", 17: "+0.00%;-0.00%;0.00%"}
    for j in range(1, 18):
        c = ws3.cell(8, j)
        c.font, c.fill, c.border = f_bold, fill_total, border_total
        c.alignment = al_left if j == 1 else al_right
        if j in delta_fmts:
            c.number_format = delta_fmts[j]

    style_section_header(ws3, 11, 17, "B. 4-TIER CUSTOMER ORDER DECOUPLING POINT (CODP) SPECTRUM")
    style_table_headers(ws3, 12, headers3)
    populate_strategy_rows(ws3, 13, tier_df, tier_keys)
    for col_h in ["S", "T", "U"]:
        ws3.column_dimensions[col_h].hidden = True
    set_col_widths(ws3, [32, 10, 14, 16, 14, 14, 14, 14, 14, 13, 15, 16, 17, 15, 16, 17, 14])

    # ── SHEET 4: Hub_&_Powertrain ────────────────────────────────────────────
    ws4 = wb.create_sheet("Hub_&_Powertrain")
    style_banner(
        ws4,
        13,
        "CARRYING COSTS & MARGIN EROSION BY DISTRIBUTION HUB & POWERTRAIN",
        "Dynamic carrying-cost attribution reacting to Executive_Dashboard Carrying Rate % & Incoterm selection",
    )
    headers4 = [
        "Segment", "Units", "COGS (EUR M)", "Gross Margin (EUR M)", "Compound DIO (d)", "Ocean+Comp DIO (d)",
        "Selected DIO (d)", "Avg Working Cap (EUR M)", "Compound HC (EUR M)", "Total Carrying Cost (EUR M)",
        "Carrying / Unit (EUR)", "Carrying % of GM", "Net Econ Margin (EUR M)",
    ]

    def build_segment_block(ws, sec_row, sec_title, hdr_row, start_row, seg_df, seg_keys, helper_cols=(15, 16)):
        style_section_header(ws, sec_row, 13, sec_title)
        style_table_headers(ws, hdr_row, headers4)
        hw, hx = helper_cols
        for i, k in enumerate(seg_keys):
            r = start_row + i
            rd = seg_df.loc[k]
            ws.row_dimensions[r].height = 20
            base = [k, int(rd["units_all"]), rd["cogs_total"] / 1e6, rd["gm_total"] / 1e6, rd["dio_comp_mean"], rd["dio_atd_mean"]]
            for j, v in enumerate(base, 1):
                c = ws.cell(r, j, v)
                c.font, c.border = (f_bold if j == 1 else f_data), border_cell
                c.alignment = al_left if j == 1 else al_right
                if j == 2:
                    c.number_format = FMT_INT
                elif j in [3, 4]:
                    c.number_format = FMT_EUR_M
                elif j >= 5:
                    c.number_format = FMT_DEC1

            ws.cell(r, 7, f'=IF(Executive_Dashboard!$B$6="Vessel ATD (FOB Origin)", F{r}, E{r})')
            ws.cell(r, 8, f"=(C{r}/365)*G{r}")
            ws.cell(r, 9, f"=({get_column_letter(hw)}{r}/365)*Executive_Dashboard!$B$14")
            ws.cell(r, 10, f'=I{r}+IF(Executive_Dashboard!$B$6="Vessel ATD (FOB Origin)", ({get_column_letter(hx)}{r}/365)*Executive_Dashboard!$B$15, 0)')
            ws.cell(r, 11, f"=(J{r}*1000000)/B{r}")
            ws.cell(r, 12, f"=J{r}/D{r}")
            ws.cell(r, 13, f"=D{r}-J{r}")
            ws.cell(r, hw, rd["dollar_days_comp"] / 1e6)
            ws.cell(r, hx, rd["dollar_days_sea"] / 1e6)

            fmts4 = {7: FMT_DEC1, 8: FMT_EUR_M, 9: FMT_EUR_M, 10: FMT_EUR_M, 11: FMT_EUR, 12: FMT_PCT, 13: FMT_EUR_M}
            for j, nf in fmts4.items():
                c = ws.cell(r, j)
                c.font, c.border, c.alignment, c.number_format = (f_bold if j in [10, 11, 12] else f_data), border_cell, al_right, nf

    build_segment_block(ws4, 4, "A. CARRYING COST BY DISTRIBUTION COMPOUND HUB (TOP 8 BY VOLUME)", 5, 6, wh_df, hub_keys)
    build_segment_block(ws4, 16, "B. CARRYING COST BY POWERTRAIN", 17, 18, pt_df, pt_keys)
    ws4.column_dimensions["O"].hidden = True
    ws4.column_dimensions["P"].hidden = True
    set_col_widths(ws4, [24, 10, 14, 16, 15, 16, 14, 16, 16, 17, 15, 14, 17])

    # ── SHEET 5: Pipeline_&_Excess_SOH ───────────────────────────────────────
    ws5 = wb.create_sheet("Pipeline_&_Excess_SOH")
    style_banner(
        ws5,
        9,
        "OPEN PIPELINE WORKING CAPITAL SNAPSHOT & EXCESS / DORMANT SKU AUDIT",
        f"Current inventory capital tied up by status + EUR {excess_total_m:.2f}M excess/dormant SOH release opportunity",
    )
    style_section_header(ws5, 4, 9, "A. PIPELINE WORKING CAPITAL BY CURRENT VEHICLE STATUS")
    style_table_headers(ws5, 5, ["Pipeline Status", "Bucket", "Units", "Actual COGS (EUR M)", "Imputed COGS (EUR M)", "Dealer Rev (EUR M)", "Avg COGS (EUR)", "Annual Carry @Base Rate (EUR M)", "Share of Open Pipeline"])

    for i, r_d in snap_df.iterrows():
        r = 6 + i
        ws5.row_dimensions[r].height = 20
        vals5 = [r_d["status"], r_d["is_open"], r_d["units"], r_d["cogs_actual"] / 1e6, r_d["cogs_imputed"] / 1e6, r_d["rev_total"] / 1e6, r_d["avg_po"]]
        for j, v in enumerate(vals5, 1):
            c = ws5.cell(r, j, v)
            c.font, c.border = (f_bold if j == 1 else f_data), border_cell
            c.alignment = al_left if j <= 2 else al_right
            if j == 3:
                c.number_format = FMT_INT
            elif j in [4, 5, 6]:
                c.number_format = FMT_EUR_M
            elif j == 7:
                c.number_format = FMT_EUR
        c8 = ws5.cell(r, 8, f"=E{r}*Executive_Dashboard!$B$14")
        c8.font, c8.border, c8.alignment, c8.number_format = f_data, border_cell, al_right, FMT_EUR_M
        c9 = ws5.cell(r, 9, f'=IF(B{r}="Open Pipeline", D{r}/SUM($D$6:$D$10), 0)')
        c9.font, c9.border, c9.alignment, c9.number_format = f_data, border_cell, al_right, FMT_PCT

    ws5.row_dimensions[14].height = 22
    ws5.cell(14, 1, "Active Open Pipeline Total (Rows 6-10)")
    ws5.cell(14, 2, "Open Pipeline")
    ws5.cell(14, 3, "=SUM(C6:C10)")
    ws5.cell(14, 4, "=SUM(D6:D10)")
    ws5.cell(14, 5, "=SUM(E6:E10)")
    ws5.cell(14, 6, "=SUM(F6:F10)")
    ws5.cell(14, 7, "=(E14*1000000)/C14")
    ws5.cell(14, 8, "=SUM(H6:H10)")
    ws5.cell(14, 9, "=SUM(I6:I10)")
    for j in range(1, 10):
        c = ws5.cell(14, j)
        c.font, c.fill, c.border = f_bold, fill_total, border_total
        c.alignment = al_left if j <= 2 else al_right
        if j == 3:
            c.number_format = FMT_INT
        elif j in [4, 5, 6, 8]:
            c.number_format = FMT_EUR_M
        elif j == 7:
            c.number_format = FMT_EUR
        elif j == 9:
            c.number_format = FMT_PCT

    style_section_header(ws5, 16, 9, "B. EXCESS & DORMANT SOH WORKING-CAPITAL RELEASE OPPORTUNITY (FROM SAFETY STOCK AUDIT)")
    style_table_headers(ws5, 17, ["Excess SOH Category", "Definition", "Excess Units", "Capital Tied Up (EUR M)", "Annual Carrying Cost Saved (EUR M)", "Rate Used", "", "", ""])
    ws5.cell(18, 1, "Active Overstocked + Dormant SOH")
    ws5.cell(18, 2, "SOH > (ABC-XYZ SS + 14d Cycle) + Zero-Demand Dormant")
    ws5.cell(18, 3, int(round(ss_tbl["excess_units"].sum())))
    ws5.cell(18, 4, excess_total_m)
    ws5.cell(18, 5, "=D18*Executive_Dashboard!$B$14")
    ws5.cell(18, 6, "=Executive_Dashboard!$B$14")
    for j in range(1, 7):
        c = ws5.cell(18, j)
        c.font, c.fill, c.border = f_bold, (fill_red_lt if j in [4, 5] else fill_zebra), border_cell
        c.alignment = al_left if j <= 2 else al_right
    ws5.cell(18, 3).number_format = FMT_INT
    ws5.cell(18, 4).number_format = FMT_EUR_M
    ws5.cell(18, 5).number_format = FMT_EUR_M
    ws5.cell(18, 6).number_format = FMT_PCT

    style_section_header(ws5, 21, 9, "C. TOP 15 OVERSTOCKED / DORMANT SKUs (EXCESS CAPITAL & ANNUAL HOLDING COST)")
    style_table_headers(ws5, 22, ["SKU Code", "ABC-XYZ", "12M Units", "Target SS", "Max Stock", "Actual SOH", "Excess Units", "Excess Capital (EUR)", "Annual HC @Rate (EUR)"])
    for i, (_, r_s) in enumerate(top_over.iterrows()):
        r = 23 + i
        vals_o = [r_s["sku_label"], r_s["ABC_XYZ"], int(r_s["ann_units_12m"]), int(r_s["ss_policy_round"]), int(r_s["target_max_stock"]), int(r_s["SOH"]), int(r_s["excess_units"]), float(r_s["excess_eur"])]
        for j, v in enumerate(vals_o, 1):
            c = ws5.cell(r, j, v)
            c.font, c.border = f_data, border_cell
            c.alignment = al_left if j == 1 else (al_center if j == 2 else al_right)
            if j in [3, 4, 5, 6, 7]:
                c.number_format = FMT_INT
            elif j == 8:
                c.number_format = FMT_EUR
        c9 = ws5.cell(r, 9, f"=H{r}*Executive_Dashboard!$B$14")
        c9.font, c9.border, c9.alignment, c9.number_format = f_bold, border_cell, al_right, FMT_EUR

    set_col_widths(ws5, [34, 20, 12, 18, 18, 16, 15, 22, 19])

    # ── NATIVE EXCEL CHARTS (9 CHARTS ACROSS ALL 5 SHEETS) ───────────────────
    ch1 = BarChart()
    ch1.type, ch1.grouping = "col", "clustered"
    ch1.title = "Push vs. Pull Economics (EUR / Vehicle, Live)"
    ch1.y_axis.title = "EUR / Unit"
    ch1.series.append(Series(Reference(ws1, min_col=8, min_row=22, max_row=24), title="Pull (Pre-GateIn)"))
    ch1.series.append(Series(Reference(ws1, min_col=9, min_row=22, max_row=24), title="Push (Post-GateIn)"))
    ch1.set_categories(Reference(ws1, min_col=7, min_row=22, max_row=24))
    ch1.width, ch1.height = 16.5, 9.5
    ws1.add_chart(ch1, "A26")

    ch2 = BarChart()
    ch2.type = "col"
    ch2.title = "Annual Average Working Capital & Carrying Cost (EUR M)"
    ch2.y_axis.title = "Million EUR"
    ch2.add_data(Reference(ws2, min_col=15, min_row=5, max_row=10), titles_from_data=True)
    ch2.add_data(Reference(ws2, min_col=18, min_row=5, max_row=10), titles_from_data=True)
    ch2.set_categories(Reference(ws2, min_col=1, min_row=6, max_row=10))
    ch2.width, ch2.height = 16.5, 9.5
    ws1.add_chart(ch2, "G26")

    ch3 = BarChart()
    ch3.type, ch3.title, ch3.y_axis.title = "col", "Annual Cash Conversion Cycle (CCC Days, Live)", "Days"
    ch3.add_data(Reference(ws2, min_col=14, min_row=5, max_row=10), titles_from_data=True)
    ch3.set_categories(Reference(ws2, min_col=1, min_row=6, max_row=10))
    ch3.width, ch3.height = 15, 9
    ws2.add_chart(ch3, "B14")

    ch4 = BarChart()
    ch4.type, ch4.title, ch4.y_axis.title = "col", "Annual Carrying Cost & Net Margin (EUR M)", "Million EUR"
    ch4.add_data(Reference(ws2, min_col=18, min_row=5, max_row=10), titles_from_data=True)
    ch4.add_data(Reference(ws2, min_col=21, min_row=5, max_row=10), titles_from_data=True)
    ch4.set_categories(Reference(ws2, min_col=1, min_row=6, max_row=10))
    ch4.width, ch4.height = 15, 9
    ws2.add_chart(ch4, "J14")

    ch5 = BarChart()
    ch5.type, ch5.title, ch5.y_axis.title = "col", "4-Tier CODP: Selected DIO vs. CCC (Days)", "Days"
    ch5.add_data(Reference(ws3, min_col=9, min_row=12, max_row=16), titles_from_data=True)
    ch5.add_data(Reference(ws3, min_col=11, min_row=12, max_row=16), titles_from_data=True)
    ch5.set_categories(Reference(ws3, min_col=1, min_row=13, max_row=16))
    ch5.width, ch5.height = 15.5, 9.5
    ws3.add_chart(ch5, "A19")

    ch6 = BarChart()
    ch6.type, ch6.title, ch6.y_axis.title = "col", "4-Tier CODP: Carrying Cost vs. Net Margin (EUR/Unit)", "EUR / Vehicle"
    ch6.add_data(Reference(ws3, min_col=14, min_row=12, max_row=16), titles_from_data=True)
    ch6.add_data(Reference(ws3, min_col=16, min_row=12, max_row=16), titles_from_data=True)
    ch6.set_categories(Reference(ws3, min_col=1, min_row=13, max_row=16))
    ch6.width, ch6.height = 15.5, 9.5
    ws3.add_chart(ch6, "J19")

    ch7 = BarChart()
    ch7.type, ch7.title, ch7.x_axis.title = "bar", "Carrying Cost per Vehicle (EUR) by Hub (Live)", "EUR / Unit"
    ch7.add_data(Reference(ws4, min_col=11, min_row=5, max_row=13), titles_from_data=True)
    ch7.set_categories(Reference(ws4, min_col=1, min_row=6, max_row=13))
    ch7.width, ch7.height = 16, 10
    ws4.add_chart(ch7, "A24")

    ch8 = BarChart()
    ch8.type, ch8.title, ch8.y_axis.title = "col", "Total Carrying Cost (EUR M) by Powertrain (Live)", "Million EUR"
    ch8.add_data(Reference(ws4, min_col=10, min_row=17, max_row=21), titles_from_data=True)
    ch8.set_categories(Reference(ws4, min_col=1, min_row=18, max_row=21))
    ch8.width, ch8.height = 14, 10
    ws4.add_chart(ch8, "H24")

    ch9 = BarChart()
    ch9.type, ch9.title, ch9.x_axis.title = "bar", "Open Pipeline Working Capital Tied Up (EUR M COGS)", "Million EUR"
    ch9.add_data(Reference(ws5, min_col=5, min_row=5, max_row=11), titles_from_data=True)
    ch9.set_categories(Reference(ws5, min_col=1, min_row=6, max_row=11))
    ch9.width, ch9.height = 16, 9
    ws5.add_chart(ch9, "A40")

    out_xlsx.parent.mkdir(parents=True, exist_ok=True)
    wb.save(out_xlsx)
    print(f"[OK] Saved dynamic 5-sheet Excel model -> {out_xlsx}")
    return out_xlsx


if __name__ == "__main__":
    main()
