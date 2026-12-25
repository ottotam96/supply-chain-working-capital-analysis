"""Allowlist-Based Synthetic Compliance, Zero-Drift & Reproducibility Test Suite.

Uses strict positive allowlists and generic code-hygiene invariants (clean
snake_case schemas, neutral synthetic entity prefixes, neutral dummy calendar
epoch, zero local machine paths, zero emojis, and exact zero-drift parity
between `reports/metrics_master.json` and all committed deliverables).
"""

from __future__ import annotations

import json
from pathlib import Path
import re
import zipfile

import pandas as pd
import pytest

from synthetic_generator.generate_synthetic_data import (
    SO_COLUMNS,
    VT_COLUMNS,
    SimulationConfig,
    audit_synthetic_allowlist,
    generate_synthetic_datasets,
)
from src.analytics.prep import load_and_prepare

ROOT = Path(__file__).resolve().parents[1]

SNAKE_CASE_RE = re.compile(r"^[a-z][a-z0-9_]*$")
EMOJI_RE = re.compile(r"[\U0001F300-\U0001FAFF\u2600-\u27BF]")
MODERN_YEAR_RE = re.compile(r"\b202[0-9]\b")
LOCAL_PATH_RE = re.compile(r"(/Users/[A-Za-z0-9_.-]+|/home/[A-Za-z0-9_.-]+|[A-Za-z]:\\\\Users\\\\)")

TEXT_SUFFIXES = {".py", ".md", ".html", ".json", ".csv", ".yml", ".yaml", ".txt", ".toml"}
SKIP_DIRS = {".git", ".venv", "__pycache__", ".pytest_cache", "work", "data"}


def _iter_tracked_like_files():
    for p in ROOT.rglob("*"):
        if not p.is_file():
            continue
        if set(p.relative_to(ROOT).parts) & SKIP_DIRS:
            continue
        yield p


def test_clean_snake_case_schemas() -> None:
    """Every generated raw CSV column header must be clean ASCII snake_case."""
    for col in VT_COLUMNS + SO_COLUMNS:
        assert SNAKE_CASE_RE.match(col), f"Non-snake_case schema column: {col!r}"


def test_repo_hygiene_no_emojis_no_local_paths_no_modern_years() -> None:
    violations: list[str] = []
    for path in _iter_tracked_like_files():
        rel = str(path.relative_to(ROOT))
        texts: list[tuple[str, str]] = []
        if path.suffix.lower() in TEXT_SUFFIXES:
            texts.append((rel, path.read_text(encoding="utf-8", errors="ignore")))
        elif path.suffix.lower() == ".xlsx":
            with zipfile.ZipFile(path, "r") as zf:
                for name in zf.namelist():
                    if name.endswith(".xml"):
                        texts.append((f"{rel}::{name}", zf.read(name).decode("utf-8", errors="ignore")))

        for label, content in texts:
            em = EMOJI_RE.search(content)
            if em:
                violations.append(f"{label}: emoji `{em.group(0)}`")
            if path.name != "test_nda_and_repro.py":
                lp = LOCAL_PATH_RE.search(content)
                if lp:
                    violations.append(f"{label}: local path `{lp.group(0)}`")
            if path.name not in {"LICENSE", "ci.yml", "test_nda_and_repro.py"} and path.suffix.lower() != ".xlsx":
                ym = MODERN_YEAR_RE.search(content)
                if ym:
                    violations.append(f"{label}: modern calendar year `{ym.group(0)}`")

    assert not violations, "Repository hygiene violations:\n" + "\n".join(violations[:25])


def test_synthetic_generator_determinism_allowlist_and_etl_masking(tmp_path: Path) -> None:
    cfg = SimulationConfig()
    cfg.scale.seed = 123
    cfg.scale.n_vehicles = 2500
    cfg.scale.n_total_unique_so = 4500

    vt1, so1, sum1 = generate_synthetic_datasets(cfg)
    vt2, so2, _ = generate_synthetic_datasets(cfg)

    assert len(vt1) == 2500
    assert vt1.equals(vt2)
    assert so1.equals(so2)
    assert sum1["allowlist_audit_violations"] == 0
    assert not audit_synthetic_allowlist(vt1, so1, cfg)

    vt1.to_csv(tmp_path / "vehicle_tracking_synthetic.csv", index=False)
    so1.to_csv(tmp_path / "sales_orders_synthetic.csv", index=False)

    df, _ = load_and_prepare(data_dir=tmp_path)
    assert df["deliv_is_sentinel_1900"].sum() > 0
    assert df["deliv_is_backfill_y6"].sum() > 0
    assert df.loc[df["deliv_is_backfill_y6"], "delivery_clean_dt"].isna().all()
    assert df.loc[df["deliv_is_sentinel_1900"], "delivery_clean_dt"].isna().all()


def test_committed_sku_catalog_strictly_matches_synthetic_allowlist() -> None:
    sku_csv = ROOT / "reports" / "data" / "sku_safety_stock_table.csv"
    if not sku_csv.exists():
        pytest.skip("sku_safety_stock_table.csv not generated yet.")
    df = pd.read_csv(sku_csv)
    assert df["model_code"].astype(str).str.match(r"^Model_\d{2}$").all()
    assert df["sku_label"].astype(str).str.match(r"^Model_\d{2}_MY\d{2}_Color_E\d{2}$").all()
    assert set(df["powertrain"].unique()).issubset({"ICE", "HEV", "PHEV", "BEV"})


def test_zero_drift_between_metrics_master_and_deliverables() -> None:
    master_path = ROOT / "reports" / "metrics_master.json"
    if not master_path.exists():
        pytest.skip("metrics_master.json not generated yet; run `python run_pipeline.py` first.")

    master = json.loads(master_path.read_text(encoding="utf-8"))
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    sim_html = (ROOT / "reports" / "Supply_Chain_Financial_Simulator.html").read_text(encoding="utf-8")

    for fig_num in range(1, 11):
        matches = list((ROOT / "reports" / "charts").glob(f"fig{fig_num:02d}_*.png"))
        assert len(matches) == 1 and matches[0].stat().st_size > 10_000, f"Missing or empty chart fig{fig_num:02d}"

    for rep_name in [
        "01_statistical_and_bottleneck_analysis.md",
        "02_push_pull_and_working_capital_analysis.md",
        "03_sku_safety_stock_and_inventory_audit.md",
        "04_predictive_ml_holdout_results.md",
        "05_executive_roadmap_and_roi.md",
        "06_causal_inference_ate_analysis.md",
        "Working_Capital_CCC_Holding_Cost_Model.xlsx",
        "Supply_Chain_Financial_Simulator.html",
        "data/sku_safety_stock_table.csv",
    ]:
        p = ROOT / "reports" / rep_name
        assert p.exists() and p.stat().st_size > 1_000, f"Missing or empty deliverable: {rep_name}"

    causal_rep = (ROOT / "reports" / "06_causal_inference_ate_analysis.md").read_text(encoding="utf-8")

    assert f"{master['dataset']['vt_rows']:,}" in readme
    assert f"{master['working_capital_and_ccc']['base_compound_ccc_days']:+.2f} d" in readme
    assert f"{master['causal_inference']['transshipment_aipw_ate_days']:+.2f} d" in readme
    assert f"EUR {master['causal_inference']['push_net_margin_aipw_eur']:+.2f}/u" in readme
    assert f"{master['causal_inference']['transshipment_aipw_ate_days']:+.2f} d" in causal_rep
    assert f"EUR {master['causal_inference']['push_net_margin_aipw_eur']:+.2f}" in causal_rep
    assert f"{master['ml_holdout_y6']['m1_xgb_roc_auc']:.4f}" in readme
    assert f"{master['ml_holdout_y6']['m3_xgb_breach_roc_auc']:.4f}" in readme
    assert f"EUR {master['executive_impact']['base_case_npv_3yr_eur_m']:.2f}M" in readme

    assert f'"baseCompoundDio": {master["lead_times_and_bottlenecks"]["compound_dwell_mean_days"]}' in sim_html
    assert f'"baseExcessDormantUnits": {master["safety_stock"]["excess_units"]}' in sim_html
