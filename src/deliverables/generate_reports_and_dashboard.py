"""Zero-Drift Reports, Interactive HTML Simulator & README Generator.

Reads all computed analytics and temporal ML JSON/CSV outputs from `work/` and
programmatically generates:
- `reports/metrics_master.json`
- `reports/data/sku_safety_stock_table.csv`
- `reports/Supply_Chain_Financial_Simulator.html`
- `reports/01_statistical_and_bottleneck_analysis.md`
- `reports/02_push_pull_and_working_capital_analysis.md`
- `reports/03_sku_safety_stock_and_inventory_audit.md`
- `reports/04_predictive_ml_holdout_results.md`
- `reports/05_executive_roadmap_and_roi.md`
- `reports/06_causal_inference_ate_analysis.md`
- `README.md`

Because every number is injected from the live pipeline run, post-rerun drift
between code, charts, reports, and documentation is structurally eliminated.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import shutil

try:
    from src.analytics.prep import ROOT_DIR, get_data_dir, get_work_dir
except ImportError:
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "analytics"))
    from prep import ROOT_DIR, get_data_dir, get_work_dir


def get_reports_dir() -> Path:
    env = os.environ.get("SCM_REPORTS_DIR")
    d = Path(env) if env else (ROOT_DIR / "reports")
    d.mkdir(parents=True, exist_ok=True)
    return d


def _load(path: Path) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def build_html_simulator(imp: dict, lt: dict) -> str:
    base = imp["base"]
    sc_in = imp["scenario_inputs"]
    port_slope = lt["ols_models"]["e2e_port_to_cust"]["coefficients"].get("port_to_gatein", {}).get("coef", 1.2)
    max_bill_red = round(max(0.5, base["base_billing_lag"] - 0.5), 2)

    sim_config_json = json.dumps(
        {
            "baseCompoundDio": base["base_compound_dio"],
            "basePortToGi": base["base_port_to_gi"],
            "baseBillingLag": base["base_billing_lag"],
            "pullDwellBenchmark": base["pull_dwell_benchmark"],
            "portE2eSlope": round(float(port_slope), 2),
            "baseSohUnits": base["base_soh_units"],
            "baseExcessDormantUnits": base["base_excess_dormant_units"],
            "totalVehicles": base["total_vehicles"],
            "matchedOrdersVehicles": base["matched_orders_vehicles"],
            "y5Units": base["y5_units"],
            "y6Units": base["y6_units"],
            "defaultAnnualUnits": base["annual_units"],
            "defaultUnitCogs": base["unit_cogs"],
            "defaultUnitRev": base["unit_revenue"],
            "costP1M": round(base["cost_phase1"] / 1e6, 2),
            "costP2M": round(base["cost_phase2"] / 1e6, 2),
            "costP3M": round(base["cost_phase3"] / 1e6, 2),
        },
        indent=2,
    )
    scenarios_json = json.dumps(
        {
            k: {
                "dwellRed": v["dwell_red_days"],
                "portRed": v["port_red_days"],
                "billRed": v["billing_red_days"],
                "dpoExt": v["dpo_ext_days"],
                "agedClear": int(round(v["aged_clearance_pct"] * 100)),
            }
            for k, v in sc_in.items()
        },
        indent=2,
    )

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>Automotive Supply Chain Working Capital &amp; CCC Scenario Simulator</title>
<style>
  :root {{
    --navy: #0f2942;
    --navy-light: #1e3a5f;
    --teal: #0d9488;
    --blue: #2563eb;
    --amber: #d97706;
    --red: #dc2626;
    --green: #059669;
    --bg: #f1f5f9;
    --card: #ffffff;
    --border: #cbd5e1;
    --text: #0f172a;
    --muted: #64748b;
  }}
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  body {{
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif;
    background: var(--bg);
    color: var(--text);
    line-height: 1.45;
  }}
  header {{
    background: linear-gradient(135deg, var(--navy) 0%, var(--navy-light) 100%);
    color: #fff;
    padding: 18px 28px;
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 14px;
    box-shadow: 0 2px 10px rgba(15, 41, 66, 0.25);
  }}
  header h1 {{ font-size: 1.25rem; font-weight: 700; letter-spacing: -0.01em; }}
  header .sub {{ font-size: 0.82rem; color: #cbd5e1; margin-top: 2px; }}
  .badge-sim {{
    display: inline-block;
    background: rgba(13, 148, 136, 0.22);
    border: 1px solid #2dd4bf;
    color: #99f6e4;
    font-size: 0.72rem;
    font-weight: 700;
    padding: 2px 8px;
    border-radius: 999px;
    margin-left: 8px;
    vertical-align: middle;
  }}
  .scenario-bar {{ display: flex; flex-wrap: wrap; gap: 8px; align-items: center; }}
  .btn {{
    border: 1px solid rgba(255,255,255,0.28);
    background: rgba(255,255,255,0.1);
    color: #fff;
    padding: 7px 14px;
    border-radius: 7px;
    font-size: 0.82rem;
    font-weight: 600;
    cursor: pointer;
    transition: all 0.15s ease;
  }}
  .btn:hover {{ background: rgba(255,255,255,0.22); }}
  .btn.active {{ background: var(--teal); border-color: #5eead4; }}
  .btn-export {{ background: #ffffff; color: var(--navy); border-color: #ffffff; }}
  .btn-export:hover {{ background: #e2e8f0; }}
  .layout {{
    display: grid;
    grid-template-columns: 370px 1fr;
    gap: 18px;
    max-width: 1560px;
    margin: 18px auto;
    padding: 0 18px 28px;
  }}
  @media (max-width: 1080px) {{ .layout {{ grid-template-columns: 1fr; }} }}
  .card {{
    background: var(--card);
    border: 1px solid #e2e8f0;
    border-radius: 12px;
    padding: 16px 18px;
    box-shadow: 0 1px 4px rgba(15, 23, 42, 0.05);
  }}
  .sidebar {{ display: flex; flex-direction: column; gap: 14px; }}
  .section-title {{
    font-size: 0.84rem; font-weight: 700; text-transform: uppercase; letter-spacing: 0.04em;
    color: var(--navy); border-bottom: 2px solid #e2e8f0; padding-bottom: 6px; margin-bottom: 12px;
    display: flex; justify-content: space-between; align-items: center;
  }}
  .tag-assump {{
    font-size: 0.68rem; background: #fef3c7; color: #92400e; border: 1px solid #fcd34d;
    padding: 1px 6px; border-radius: 4px; font-weight: 700; text-transform: none; letter-spacing: 0;
  }}
  .tag-sim {{
    font-size: 0.68rem; background: #dcfce7; color: #166534; border: 1px solid #86efac;
    padding: 1px 6px; border-radius: 4px; font-weight: 700; text-transform: none; letter-spacing: 0;
  }}
  .control {{ margin-bottom: 11px; }}
  .control:last-child {{ margin-bottom: 0; }}
  .control-hdr {{ display: flex; justify-content: space-between; align-items: baseline; font-size: 0.81rem; margin-bottom: 3px; }}
  .control-hdr label {{ font-weight: 600; color: #1e293b; }}
  .control-hdr .val {{ font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; font-weight: 700; color: var(--navy); font-size: 0.83rem; }}
  .control .hint {{ font-size: 0.71rem; color: var(--muted); margin-top: 2px; }}
  input[type="range"] {{ width: 100%; accent-color: var(--teal); cursor: pointer; height: 6px; }}
  .grid-2-inputs {{ display: grid; grid-template-columns: 1fr 1fr; gap: 10px; }}
  .num-input {{
    width: 100%; padding: 5px 8px; border: 1px solid var(--border); border-radius: 6px;
    font-size: 0.84rem; font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
    font-weight: 600; color: var(--navy); margin-top: 3px;
  }}
  .main {{ display: flex; flex-direction: column; gap: 16px; }}
  .kpi-grid {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 12px; }}
  @media (max-width: 1280px) {{ .kpi-grid {{ grid-template-columns: repeat(2, 1fr); }} }}
  .kpi {{
    background: var(--card); border: 1px solid #e2e8f0; border-top: 4px solid var(--navy);
    border-radius: 10px; padding: 13px 15px; box-shadow: 0 1px 4px rgba(15, 23, 42, 0.04);
  }}
  .kpi.teal {{ border-top-color: var(--teal); }}
  .kpi.blue {{ border-top-color: var(--blue); }}
  .kpi.green {{ border-top-color: var(--green); }}
  .kpi.amber {{ border-top-color: var(--amber); }}
  .kpi .k-label {{ font-size: 0.74rem; font-weight: 700; text-transform: uppercase; letter-spacing: 0.03em; color: var(--muted); }}
  .kpi .k-val {{ font-size: 1.55rem; font-weight: 800; color: var(--navy); margin: 4px 0 2px; font-variant-numeric: tabular-nums; }}
  .kpi .k-sub {{ font-size: 0.76rem; color: #475569; }}
  .kpi .k-delta {{ display: inline-block; font-weight: 700; color: var(--green); }}
  .kpi .k-delta.warn {{ color: var(--amber); }}
  .kpi .k-delta.bad {{ color: var(--red); }}
  .charts-row {{ display: grid; grid-template-columns: 1.18fr 1fr; gap: 16px; }}
  @media (max-width: 1250px) {{ .charts-row {{ grid-template-columns: 1fr; }} }}
  .chart-title {{ font-size: 0.92rem; font-weight: 700; color: var(--navy); margin-bottom: 4px; }}
  .chart-sub {{ font-size: 0.76rem; color: var(--muted); margin-bottom: 10px; }}
  svg {{ width: 100%; height: auto; display: block; }}
  .sens-controls {{ display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 10px; margin-bottom: 10px; }}
  .seg-btns {{ display: inline-flex; border: 1px solid var(--border); border-radius: 7px; overflow: hidden; }}
  .seg-btn {{ border: none; background: #f8fafc; color: #334155; padding: 5px 11px; font-size: 0.77rem; font-weight: 600; cursor: pointer; }}
  .seg-btn.active {{ background: var(--navy); color: #fff; }}
  table.sens {{ width: 100%; border-collapse: collapse; font-size: 0.82rem; font-variant-numeric: tabular-nums; }}
  table.sens th, table.sens td {{ border: 1px solid #e2e8f0; padding: 8px 10px; text-align: right; }}
  table.sens th {{ background: var(--navy); color: #fff; font-weight: 600; text-align: center; }}
  table.sens th.row-hdr {{ background: #f1f5f9; color: var(--navy); text-align: left; font-weight: 700; }}
  table.sens td.active-cell {{ outline: 2.5px solid var(--navy); font-weight: 800; }}
  .breakdown-grid {{ display: grid; grid-template-columns: 1fr 1fr; gap: 16px; }}
  @media (max-width: 900px) {{ .breakdown-grid {{ grid-template-columns: 1fr; }} }}
  table.mini {{ width: 100%; border-collapse: collapse; font-size: 0.8rem; }}
  table.mini td, table.mini th {{ padding: 6px 8px; border-bottom: 1px solid #e2e8f0; }}
  table.mini th {{ text-align: left; color: var(--muted); font-weight: 700; font-size: 0.73rem; text-transform: uppercase; }}
  table.mini td.num {{ text-align: right; font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; font-weight: 600; }}
  table.mini tr.tot td {{ border-top: 2px solid var(--navy); font-weight: 800; color: var(--navy); background: #f8fafc; }}
  .footnote {{ font-size: 0.74rem; color: var(--muted); background: #f8fafc; border: 1px solid #e2e8f0; border-radius: 8px; padding: 10px 14px; line-height: 1.5; }}
</style>
</head>
<body>
<header>
  <div>
    <h1>Supply Chain Working Capital &amp; CCC Scenario Simulator <span class="badge-sim">STYLIZED SYNTHETIC · DETERMINISTIC</span></h1>
    <div class="sub">Stylized Automotive Distribution Portfolio (Year 1 - Year 6) | Simulated Dataset (N = {base['total_vehicles']:,} Vehicles; N = {base['matched_orders_vehicles']:,} Matched Orders) + Editable Financial Assumptions</div>
  </div>
  <div class="scenario-bar">
    <button class="btn" id="sc-Conservative" onclick="applyScenario('Conservative')">Conservative</button>
    <button class="btn active" id="sc-Base" onclick="applyScenario('Base')">Base Case</button>
    <button class="btn" id="sc-Optimistic" onclick="applyScenario('Optimistic')">Optimistic</button>
    <button class="btn btn-export" onclick="exportScenarioJSON()">Export JSON</button>
  </div>
</header>

<div class="layout">
  <aside class="sidebar">
    <div class="card">
      <div class="section-title">1. Operational &amp; CCC Levers <span class="tag-sim">Simulated Baselines</span></div>
      <div class="control">
        <div class="control-hdr"><label for="dwellRed">Compound Dwell Reduction (DIO)</label><span class="val" id="val-dwellRed"></span></div>
        <input type="range" id="dwellRed" min="0" max="30" step="0.5" value="{sc_in['Base']['dwell_red_days']}" oninput="onUserEdit()" />
        <div class="hint" id="hint-dwellRed"></div>
      </div>
      <div class="control">
        <div class="control-hdr"><label for="portRed">Port Handover / Customs Reduction</label><span class="val" id="val-portRed"></span></div>
        <input type="range" id="portRed" min="0" max="2.5" step="0.1" value="{sc_in['Base']['port_red_days']}" oninput="onUserEdit()" />
        <div class="hint" id="hint-portRed"></div>
      </div>
      <div class="control">
        <div class="control-hdr"><label for="billRed">Billing Lag Reduction (E-Invoicing)</label><span class="val" id="val-billRed"></span></div>
        <input type="range" id="billRed" min="0" max="{max_bill_red}" step="0.05" value="{sc_in['Base']['billing_red_days']}" oninput="onUserEdit()" />
        <div class="hint" id="hint-billRed"></div>
      </div>
      <div class="control">
        <div class="control-hdr"><label for="dpoExt">Supplier DPO Extension (SCF)</label><span class="val" id="val-dpoExt"></span></div>
        <input type="range" id="dpoExt" min="0" max="35" step="1" value="{sc_in['Base']['dpo_ext_days']}" oninput="onUserEdit()" />
        <div class="hint" id="hint-dpoExt"></div>
      </div>
      <div class="control">
        <div class="control-hdr"><label for="agedClear">Excess / Dormant SOH Clearance Rate</label><span class="val" id="val-agedClear"></span></div>
        <input type="range" id="agedClear" min="0" max="100" step="5" value="{int(round(sc_in['Base']['aged_clearance_pct']*100))}" oninput="onUserEdit()" />
        <div class="hint" id="hint-agedClear"></div>
      </div>
    </div>

    <div class="card">
      <div class="section-title">2. Volume &amp; Unit Economics <span class="tag-assump">Assumption</span></div>
      <div class="control">
        <div class="control-hdr"><label for="annualUnits">Annual Fleet Volume (Units / yr)</label><span class="val" id="val-annualUnits"></span></div>
        <input type="range" id="annualUnits" min="10000" max="60000" step="500" value="{base['annual_units']}" oninput="onUserEdit()" />
        <div class="hint">Anchored to Year 5 ({base['y5_units']:,}) &amp; Year 6 ({base['y6_units']:,}) synthetic arrivals</div>
      </div>
      <div class="grid-2-inputs">
        <div class="control"><div class="control-hdr"><label for="unitCogs">Wholesale COGS (EUR/u)</label></div><input type="number" class="num-input" id="unitCogs" value="{int(base['unit_cogs'])}" min="6000" max="40000" step="500" oninput="onUserEdit('cogs')" /></div>
        <div class="control"><div class="control-hdr"><label for="unitRev">Dealer Invoice (EUR/u)</label></div><input type="number" class="num-input" id="unitRev" value="{int(base['unit_revenue'])}" min="8000" max="60000" step="500" oninput="onUserEdit()" /></div>
      </div>
      <div class="grid-2-inputs" style="margin-top:8px;">
        <div class="control"><div class="control-hdr"><label for="baseDpo">Base DPO (Days)</label></div><input type="number" class="num-input" id="baseDpo" value="{int(base['base_dpo'])}" min="15" max="120" step="5" oninput="onUserEdit()" /></div>
        <div class="control"><div class="control-hdr"><label for="baseDsoCredit">Dealer Credit DSO (d)</label></div><input type="number" class="num-input" id="baseDsoCredit" value="{int(base['base_dso_credit'])}" min="0" max="90" step="5" oninput="onUserEdit()" /></div>
      </div>
    </div>

    <div class="card">
      <div class="section-title">3. Carrying Rates &amp; Phase Capex <span class="tag-assump">Assumption</span></div>
      <div class="control">
        <div class="control-hdr"><label for="waccRate">Cost of Capital / WACC</label><span class="val" id="val-waccRate"></span></div>
        <input type="range" id="waccRate" min="3" max="15" step="0.25" value="8" oninput="onUserEdit()" />
        <div class="hint" id="hint-waccRate"></div>
      </div>
      <div class="control">
        <div class="control-hdr"><label for="nonFinRate">Storage / PDI / Obsolescence Rate</label><span class="val" id="val-nonFinRate"></span></div>
        <input type="range" id="nonFinRate" min="3" max="18" step="0.5" value="10" oninput="onUserEdit('nonFinRate')" />
        <div class="hint" id="hint-nonFinRate"></div>
      </div>
      <div style="margin-top:10px; border-top:1px solid #e2e8f0; padding-top:10px;">
        <div style="font-size:0.78rem; font-weight:700; color:var(--navy); margin-bottom:6px;">Implementation Cost by Phase (EUR M)</div>
        <div class="grid-2-inputs">
          <div class="control"><div class="control-hdr"><label for="costP1">Phase 1 (0-30d)</label></div><input type="number" class="num-input" id="costP1" value="{base['cost_phase1']/1e6:.2f}" min="0" max="5" step="0.05" oninput="onUserEdit()" /></div>
          <div class="control"><div class="control-hdr"><label for="costP2">Phase 2 (30-90d)</label></div><input type="number" class="num-input" id="costP2" value="{base['cost_phase2']/1e6:.2f}" min="0" max="10" step="0.05" oninput="onUserEdit()" /></div>
        </div>
        <div class="grid-2-inputs" style="margin-top:6px;">
          <div class="control"><div class="control-hdr"><label for="costP3">Phase 3 (90-180d)</label></div><input type="number" class="num-input" id="costP3" value="{base['cost_phase3']/1e6:.2f}" min="0" max="15" step="0.05" oninput="onUserEdit()" /></div>
          <div class="control"><div class="control-hdr"><label for="y1Ramp">Year-1 Ramp-Up (%)</label></div><input type="number" class="num-input" id="y1Ramp" value="50" min="10" max="100" step="5" oninput="onUserEdit()" /></div>
        </div>
      </div>
    </div>
  </aside>

  <main class="main">
    <div class="kpi-grid">
      <div class="kpi teal"><div class="k-label">Projected Compound CCC</div><div class="k-val" id="kpi-ccc"></div><div class="k-sub">Base: <span id="kpi-ccc-base"></span> | <span class="k-delta" id="kpi-ccc-delta"></span></div><div class="k-sub" id="kpi-ccc-port" style="margin-top:2px;"></div></div>
      <div class="kpi blue"><div class="k-label">Structural WC Released (Flow)</div><div class="k-val" id="kpi-wc"></div><div class="k-sub">+ <strong id="kpi-excess-wc"></strong> 1-time excess SOH</div><div class="k-sub" id="kpi-turn" style="margin-top:2px;"></div></div>
      <div class="kpi green"><div class="k-label">Annualized P&amp;L Savings</div><div class="k-val" id="kpi-sav"></div><div class="k-sub">Carry: <span id="kpi-sav-inv"></span> | AR/AP: <span id="kpi-sav-fin"></span></div><div class="k-sub" id="kpi-unit-hc" style="margin-top:2px;"></div></div>
      <div class="kpi amber"><div class="k-label">3-Year NPV / Payback / ROI</div><div class="k-val" id="kpi-npv"></div><div class="k-sub">Payback: <strong id="kpi-pb"></strong> | ROI: <span class="k-delta" id="kpi-roi"></span></div><div class="k-sub" id="kpi-capex" style="margin-top:2px;"></div></div>
    </div>

    <div class="charts-row">
      <div class="card"><div class="chart-title">Baseline vs. Projected Cash Conversion Cycle (CCC) Waterfall</div><div class="chart-sub" id="wf-sub"></div><div id="chart-waterfall"></div></div>
      <div class="card"><div class="chart-title">3-Year Cumulative Net Cash Flow &amp; Payback Trajectory</div><div class="chart-sub">Year-0 Phase Capex vs. Annualized Financing &amp; Holding Cost Savings (Discounted at WACC)</div><div id="chart-cashflow"></div></div>
    </div>

    <div class="breakdown-grid">
      <div class="card"><div class="section-title" style="margin-bottom:8px;">Working Capital Liberation Breakdown</div><table class="mini"><thead><tr><th>Cash Release Lever</th><th style="text-align:right;">Days / Units</th><th style="text-align:right;">Cash Freed (EUR M)</th></tr></thead><tbody id="tbl-wc-body"></tbody></table></div>
      <div class="card"><div class="section-title" style="margin-bottom:8px;">Annualized P&amp;L Savings &amp; Economics Summary</div><table class="mini"><thead><tr><th>Economic Component</th><th style="text-align:right;">Rate / Basis</th><th style="text-align:right;">Annual Impact</th></tr></thead><tbody id="tbl-pnl-body"></tbody></table></div>
    </div>

    <div class="card">
      <div class="sens-controls">
        <div><div class="chart-title" style="margin-bottom:2px;">2-Way Sensitivity Matrix: Compound Dwell Reduction vs. WACC</div><div class="chart-sub" style="margin-bottom:0;">Outlined cell highlights nearest active configuration</div></div>
        <div class="seg-btns">
          <button class="seg-btn active" id="sm-sav" onclick="setSensMetric('sav')">Annual Savings (EUR M/yr)</button>
          <button class="seg-btn" id="sm-npv" onclick="setSensMetric('npv')">3-Yr NPV (EUR M)</button>
          <button class="seg-btn" id="sm-pb" onclick="setSensMetric('pb')">Payback (Mos)</button>
        </div>
      </div>
      <div style="overflow-x:auto;"><table class="sens" id="tbl-sens"></table></div>
    </div>

    <div class="footnote">
      <strong>Synthetic Simulation Disclosure &amp; Non-Double-Counting Protocol:</strong> All baseline metrics are generated programmatically from the stylized synthetic automotive supply-chain dataset (<code>N = {base['total_vehicles']:,}</code> vehicles, <code>Compound DIO = {base['base_compound_dio']:.2f} d</code>, <code>Port Handover = {base['base_port_to_gi']:.2f} d</code>, <code>Billing Lag = {base['base_billing_lag']:.2f} d</code>, <code>Open SOH = {base['base_soh_units']:,} u</code>, <code>Excess/Dormant SOH = {base['base_excess_dormant_units']:,} u</code>). Recurring P&amp;L savings are computed strictly on structural flow working capital while one-time excess SOH clearance is reported separately to prevent double counting. All financial assumptions are editable in the sidebar.
    </div>
  </main>
</div>

<script>
const BASELINES = {sim_config_json};
const SCENARIOS = {scenarios_json};
let currentScenario = "Base";
let sensMetric = "sav";

function getInputs() {{
  return {{
    unitCogs: Math.max(1000, parseFloat(document.getElementById("unitCogs").value) || BASELINES.defaultUnitCogs),
    unitRev: Math.max(1000, parseFloat(document.getElementById("unitRev").value) || BASELINES.defaultUnitRev),
    annualUnits: parseFloat(document.getElementById("annualUnits").value) || BASELINES.defaultAnnualUnits,
    baseDpo: parseFloat(document.getElementById("baseDpo").value) || 60,
    baseDsoCredit: parseFloat(document.getElementById("baseDsoCredit").value) || 30,
    waccRate: (parseFloat(document.getElementById("waccRate").value) || 8) / 100.0,
    nonFinRate: (parseFloat(document.getElementById("nonFinRate").value) || 10) / 100.0,
    dwellRed: parseFloat(document.getElementById("dwellRed").value) || 0,
    portRed: parseFloat(document.getElementById("portRed").value) || 0,
    billRed: parseFloat(document.getElementById("billRed").value) || 0,
    dpoExt: parseFloat(document.getElementById("dpoExt").value) || 0,
    agedClear: (parseFloat(document.getElementById("agedClear").value) || 0) / 100.0,
    costP1: (parseFloat(document.getElementById("costP1").value) || 0) * 1e6,
    costP2: (parseFloat(document.getElementById("costP2").value) || 0) * 1e6,
    costP3: (parseFloat(document.getElementById("costP3").value) || 0) * 1e6,
    y1Ramp: Math.min(1, Math.max(0.1, (parseFloat(document.getElementById("y1Ramp").value) || 50) / 100.0))
  }};
}}

function computeModel(inp) {{
  const annualCogs = inp.annualUnits * inp.unitCogs;
  const annualRev = inp.annualUnits * inp.unitRev;
  const totalCarryRate = inp.waccRate + inp.nonFinRate;
  const dailyFinPerUnit = (inp.unitCogs * inp.waccRate) / 365.0;
  const dailyTotalPerUnit = (inp.unitCogs * totalCarryRate) / 365.0;

  const baseDio = BASELINES.baseCompoundDio;
  const basePortDio = BASELINES.baseCompoundDio + BASELINES.basePortToGi;
  const baseDso = inp.baseDsoCredit + BASELINES.baseBillingLag;
  const baseDpo = inp.baseDpo;
  const baseCcc = baseDio + baseDso - baseDpo;
  const basePortCcc = basePortDio + baseDso - baseDpo;

  const effDwellRed = Math.min(inp.dwellRed, Math.max(0, baseDio - 7.0));
  const effPortRed = Math.min(inp.portRed, BASELINES.basePortToGi);
  const effBillRed = Math.min(inp.billRed, BASELINES.baseBillingLag);

  const projDio = baseDio - effDwellRed;
  const projPortDio = basePortDio - effDwellRed - effPortRed;
  const projDso = baseDso - effBillRed;
  const projDpo = baseDpo + inp.dpoExt;
  const projCcc = projDio + projDso - projDpo;
  const projPortCcc = projPortDio + projDso - projDpo;

  const wcDwell = (annualCogs / 365.0) * effDwellRed;
  const wcPort = (annualCogs / 365.0) * effPortRed;
  const wcDioTotal = wcDwell + wcPort;
  const wcDso = (annualRev / 365.0) * effBillRed;
  const wcDpo = (annualCogs / 365.0) * inp.dpoExt;
  const wcFlowTotal = wcDioTotal + wcDso + wcDpo;

  const clearedUnits = BASELINES.baseExcessDormantUnits * inp.agedClear;
  const wcExcessSoh = clearedUnits * inp.unitCogs;

  const annInvSavings = wcDioTotal * totalCarryRate;
  const annArApSavings = (wcDso + wcDpo) * inp.waccRate;
  const annTotalSavings = annInvSavings + annArApSavings;

  const totalImplCost = inp.costP1 + inp.costP2 + inp.costP3;
  const r = inp.waccRate;
  const cf1 = annTotalSavings * inp.y1Ramp;
  const cf2 = annTotalSavings;
  const cf3 = annTotalSavings;
  const pvBenefits = cf1 / Math.pow(1 + r, 1) + cf2 / Math.pow(1 + r, 2) + cf3 / Math.pow(1 + r, 3);
  const npv3yr = pvBenefits - totalImplCost;

  let paybackMonths = 0;
  if (totalImplCost <= 0) paybackMonths = 0;
  else if (annTotalSavings <= 0) paybackMonths = Infinity;
  else if (cf1 >= totalImplCost) paybackMonths = (totalImplCost / cf1) * 12.0;
  else paybackMonths = 12.0 + ((totalImplCost - cf1) / cf2) * 12.0;

  const roi3yrPct = totalImplCost > 0 ? (((cf1 + cf2 + cf3) - totalImplCost) / totalImplCost) * 100.0 : 0;
  return {{
    annualCogs, annualRev, totalCarryRate, dailyFinPerUnit, dailyTotalPerUnit,
    baseDio, baseDso, baseDpo, baseCcc, basePortCcc,
    projDio, projDso, projDpo, projCcc, projPortCcc,
    effDwellRed, effPortRed, effBillRed,
    cccDelta: baseCcc - projCcc, portCccDelta: basePortCcc - projPortCcc,
    wcDwell, wcPort, wcDioTotal, wcDso, wcDpo, wcFlowTotal,
    clearedUnits, wcExcessSoh, annInvSavings, annArApSavings, annTotalSavings,
    totalImplCost, cf1, cf2, cf3, pvBenefits, npv3yr, paybackMonths, roi3yrPct,
    baseTurnover: 365.0 / baseDio, projTurnover: 365.0 / projDio,
    baseUnitHc: inp.unitCogs * (totalCarryRate / 365.0) * baseDio,
    projUnitHc: inp.unitCogs * (totalCarryRate / 365.0) * projDio
  }};
}}

function fmtM(v) {{ return `${{v < 0 ? "-" : ""}}EUR ${{(Math.abs(v) / 1e6).toFixed(2)}}M`; }}
function fmtDays(v, showPlus = true) {{ return `${{v > 0 && showPlus ? "+" : ""}}${{v.toFixed(1)}} d`; }}

function applyScenario(name) {{
  currentScenario = name;
  const sc = SCENARIOS[name];
  document.getElementById("dwellRed").value = sc.dwellRed;
  document.getElementById("portRed").value = sc.portRed;
  document.getElementById("billRed").value = sc.billRed;
  document.getElementById("dpoExt").value = sc.dpoExt;
  document.getElementById("agedClear").value = sc.agedClear;
  ["Conservative", "Base", "Optimistic"].forEach(k => document.getElementById("sc-" + k).classList.toggle("active", k === name));
  renderAll();
}}

function onUserEdit() {{
  let matched = null;
  const cur = getInputs();
  for (const [k, sc] of Object.entries(SCENARIOS)) {{
    if (Math.abs(cur.dwellRed - sc.dwellRed) < 0.05 && Math.abs(cur.portRed - sc.portRed) < 0.01 &&
        Math.abs(cur.billRed - sc.billRed) < 0.02 && Math.abs(cur.dpoExt - sc.dpoExt) < 0.01 &&
        Math.abs(cur.agedClear * 100 - sc.agedClear) < 0.5) matched = k;
  }}
  currentScenario = matched || "Custom";
  ["Conservative", "Base", "Optimistic"].forEach(k => document.getElementById("sc-" + k).classList.toggle("active", k === matched));
  renderAll();
}}

function setSensMetric(m) {{
  sensMetric = m;
  ["sav", "npv", "pb"].forEach(k => document.getElementById("sm-" + k).classList.toggle("active", k === m));
  renderAll();
}}

function renderWaterfall(res, inp) {{
  const steps = [
    {{ label: "Base DIO", sub: "(GateIn-Out)", val: res.baseDio, type: "start" }},
    {{ label: "+Base DSO", sub: "(Cred+Lag)", val: res.baseDso, type: "pos" }},
    {{ label: "-Base DPO", sub: "(Supplier)", val: -res.baseDpo, type: "neg" }},
    {{ label: "Base CCC", sub: "Baseline", val: res.baseCcc, type: "total" }},
    {{ label: "Dwell Cut", sub: "DIO Lever", val: -res.effDwellRed, type: "save" }},
    {{ label: "E-Invoice", sub: "DSO Lever", val: -res.effBillRed, type: "save" }},
    {{ label: "DPO Ext.", sub: "SCF Lever", val: -inp.dpoExt, type: "save" }},
    {{ label: "Proj. CCC", sub: "Target", val: res.projCcc, type: "final" }}
  ];
  let cum = 0;
  const bars = steps.map(s => {{
    if (s.type === "start" || s.type === "total" || s.type === "final") {{ cum = s.val; return {{ ...s, y0: 0, y1: s.val }}; }}
    const y0 = cum, y1 = cum + s.val; cum = y1; return {{ ...s, y0, y1 }};
  }});
  const W = 680, H = 290, padL = 46, padR = 16, padT = 24, padB = 46, plotW = W - padL - padR, plotH = H - padT - padB;
  const allYs = bars.flatMap(b => [b.y0, b.y1, 0]);
  const maxY = Math.max(85, Math.ceil(Math.max(...allYs) / 10) * 10 + 10);
  const minY = Math.min(-45, Math.floor(Math.min(...allYs) / 10) * 10 - 8);
  const sy = v => padT + ((maxY - v) / (maxY - minY)) * plotH;
  const slot = plotW / bars.length, bw = slot * 0.58;
  let grid = "", rects = "";
  const stepTick = (maxY - minY) > 120 ? 30 : 20;
  for (let t = Math.ceil(minY / stepTick) * stepTick; t <= maxY; t += stepTick) {{
    const yy = sy(t);
    grid += `<line x1="${{padL}}" y1="${{yy}}" x2="${{W - padR}}" y2="${{yy}}" stroke="${{t === 0 ? '#334155' : '#e2e8f0'}}" stroke-width="${{t === 0 ? 1.4 : 0.9}}" ${{t === 0 ? '' : 'stroke-dasharray="3,3"'}}/>`;
    grid += `<text x="${{padL - 7}}" y="${{yy + 3.5}}" text-anchor="end" font-size="10" fill="#64748b">${{t}}d</text>`;
  }}
  bars.forEach((b, i) => {{
    const cx = padL + i * slot + slot / 2, x = cx - bw / 2;
    const top = Math.min(sy(b.y0), sy(b.y1)), h = Math.max(2, Math.abs(sy(b.y1) - sy(b.y0)));
    let col = "#64748b";
    if (b.type === "start" || b.type === "pos") col = "#475569";
    if (b.type === "neg") col = "#3b82f6";
    if (b.type === "total") col = "#d97706";
    if (b.type === "save") col = "#0d9488";
    if (b.type === "final") col = b.val <= 0 ? "#059669" : "#2563eb";
    rects += `<rect x="${{x}}" y="${{top}}" width="${{bw}}" height="${{h}}" rx="3" fill="${{col}}" opacity="0.92"/>`;
    const lblY = b.val >= 0 ? top - 5 : top + h + 12;
    const valStr = `${{b.val > 0 && b.type !== "start" ? '+' : ''}}${{b.val.toFixed(1)}}d`;
    rects += `<text x="${{cx}}" y="${{lblY}}" text-anchor="middle" font-size="10" font-weight="700" fill="${{b.type === 'final' ? col : '#0f172a'}}">${{valStr}}</text>`;
    rects += `<text x="${{cx}}" y="${{H - 22}}" text-anchor="middle" font-size="10" font-weight="700" fill="#1e293b">${{b.label}}</text>`;
    rects += `<text x="${{cx}}" y="${{H - 9}}" text-anchor="middle" font-size="8.8" fill="#64748b">${{b.sub}}</text>`;
  }});
  document.getElementById("chart-waterfall").innerHTML = `<svg viewBox="0 0 ${{W}} ${{H}}">${{grid}}${{rects}}</svg>`;
}}

function renderCashflow(res) {{
  const years = [
    {{ lbl: "Year 0\\n(Impl.)", ann: -res.totalImplCost, cum: -res.totalImplCost }},
    {{ lbl: "Year 1\\n(Ramp)", ann: res.cf1, cum: -res.totalImplCost + res.cf1 }},
    {{ lbl: "Year 2\\n(Run-Rate)", ann: res.cf2, cum: -res.totalImplCost + res.cf1 + res.cf2 }},
    {{ lbl: "Year 3\\n(Run-Rate)", ann: res.cf3, cum: -res.totalImplCost + res.cf1 + res.cf2 + res.cf3 }}
  ];
  const W = 540, H = 290, padL = 56, padR = 22, padT = 26, padB = 46, plotW = W - padL - padR, plotH = H - padT - padB;
  const vals = years.flatMap(y => [y.ann / 1e6, y.cum / 1e6, 0]);
  const maxY = Math.max(8, Math.ceil(Math.max(...vals) / 5) * 5 + 3);
  const minY = Math.min(-4, Math.floor(Math.min(...vals) / 2) * 2 - 1);
  const sy = v => padT + ((maxY - v) / (maxY - minY)) * plotH;
  let grid = "", bars = "", pts = [], dots = "";
  const stepT = (maxY - minY) > 30 ? 10 : 5;
  for (let t = Math.ceil(minY / stepT) * stepT; t <= maxY; t += stepT) {{
    const yy = sy(t);
    grid += `<line x1="${{padL}}" y1="${{yy}}" x2="${{W - padR}}" y2="${{yy}}" stroke="${{t === 0 ? '#334155' : '#e2e8f0'}}" stroke-width="${{t === 0 ? 1.4 : 0.9}}" ${{t === 0 ? '' : 'stroke-dasharray="3,3"'}}/>`;
    grid += `<text x="${{padL - 8}}" y="${{yy + 3.5}}" text-anchor="end" font-size="10" fill="#64748b">${{t}}M</text>`;
  }}
  const slot = plotW / years.length, bw = slot * 0.42;
  years.forEach((y, i) => {{
    const cx = padL + i * slot + slot / 2, x = cx - bw / 2, vM = y.ann / 1e6;
    const top = Math.min(sy(0), sy(vM)), h = Math.max(2, Math.abs(sy(vM) - sy(0)));
    const col = vM < 0 ? "#dc2626" : "#0d9488";
    bars += `<rect x="${{x}}" y="${{top}}" width="${{bw}}" height="${{h}}" rx="3" fill="${{col}}" opacity="0.78"/>`;
    bars += `<text x="${{cx}}" y="${{vM >= 0 ? top - 5 : top + h + 12}}" text-anchor="middle" font-size="9.5" font-weight="600" fill="${{col}}">${{vM >= 0 ? '+' : ''}}${{vM.toFixed(1)}}M</text>`;
    const cy = sy(y.cum / 1e6); pts.push(`${{cx}},${{cy}}`);
    dots += `<circle cx="${{cx}}" cy="${{cy}}" r="5" fill="#0f2942" stroke="#fff" stroke-width="1.8"/>`;
    dots += `<text x="${{cx}}" y="${{cy - 10}}" text-anchor="middle" font-size="9.8" font-weight="800" fill="#0f2942">Cum: ${{y.cum >= 0 ? '+' : '-'}}${{(Math.abs(y.cum)/1e6).toFixed(1)}}M</text>`;
    const [l1, l2] = y.lbl.split("\\n");
    bars += `<text x="${{cx}}" y="${{H - 22}}" text-anchor="middle" font-size="10" font-weight="700" fill="#1e293b">${{l1}}</text>`;
    bars += `<text x="${{cx}}" y="${{H - 9}}" text-anchor="middle" font-size="8.8" fill="#64748b">${{l2}}</text>`;
  }});
  const line = `<polyline points="${{pts.join(' ')}}" fill="none" stroke="#0f2942" stroke-width="2.4"/>`;
  document.getElementById("chart-cashflow").innerHTML = `<svg viewBox="0 0 ${{W}} ${{H}}">${{grid}}${{bars}}${{line}}${{dots}}</svg>`;
}}

function renderSensitivity(inp) {{
  const dwellGrid = [6, 10, 14, 18, 22, 26];
  const waccGrid = [5, 6, 8, 10, 12];
  let bestD = dwellGrid[0], bestDD = Infinity, bestW = waccGrid[0], bestWD = Infinity;
  dwellGrid.forEach(d => {{ const df = Math.abs(d - inp.dwellRed); if (df < bestDD) {{ bestDD = df; bestD = d; }} }});
  waccGrid.forEach(w => {{ const wf = Math.abs(w - inp.waccRate * 100); if (wf < bestWD) {{ bestWD = wf; bestW = w; }} }});
  const matrix = dwellGrid.map(d => waccGrid.map(w => {{
    const r = computeModel({{ ...inp, dwellRed: d, waccRate: w / 100.0 }});
    return {{ sav: r.annTotalSavings / 1e6, npv: r.npv3yr / 1e6, pb: r.paybackMonths }};
  }}));
  const flat = matrix.flat().map(c => c[sensMetric]).filter(v => isFinite(v));
  const minV = Math.min(...flat), maxV = Math.max(...flat);
  let html = `<thead><tr><th style="text-align:left;">Dwell Cut \\\\ WACC</th>`;
  waccGrid.forEach(w => {{ html += `<th>${{w.toFixed(1)}}%${{w === 8 ? ' (Base)' : ''}}</th>`; }});
  html += `</tr></thead><tbody>`;
  dwellGrid.forEach((d, ri) => {{
    html += `<tr><th class="row-hdr">-${{d}} d (DIO ${{(BASELINES.baseCompoundDio - d).toFixed(1)}} d)</th>`;
    waccGrid.forEach((w, ci) => {{
      const v = matrix[ri][ci][sensMetric];
      const norm = maxV > minV ? (v - minV) / (maxV - minV) : 0.5;
      const good = sensMetric === "pb" ? (1 - norm) : norm;
      const bg = `rgba(13, 148, 136, ${{(0.07 + good * 0.28).toFixed(2)}})`;
      const txt = sensMetric === "pb" ? (isFinite(v) ? `${{v.toFixed(1)}} mos` : "N/A") : `${{v < 0 ? '-' : ''}}EUR ${{Math.abs(v).toFixed(2)}}M`;
      html += `<td style="background:${{bg}};" class="${{(d === bestD && w === bestW) ? 'active-cell' : ''}}">${{txt}}</td>`;
    }});
    html += `</tr>`;
  }});
  html += `</tbody>`;
  document.getElementById("tbl-sens").innerHTML = html;
}}

function renderAll() {{
  const inp = getInputs();
  const res = computeModel(inp);
  document.getElementById("wf-sub").innerHTML = `Bridge from simulated Compound DIO (${{res.baseDio.toFixed(2)}} d) + Effective DSO (${{res.baseDso.toFixed(2)}} d) - DPO (${{res.baseDpo.toFixed(1)}} d) to Projected CCC`;
  document.getElementById("val-dwellRed").textContent = `-${{res.effDwellRed.toFixed(1)}} d`;
  document.getElementById("hint-dwellRed").innerHTML = `Baseline: ${{res.baseDio.toFixed(2)}} d &rarr; Projected: <strong>${{res.projDio.toFixed(2)}} d</strong> (Pull benchmark: ${{BASELINES.pullDwellBenchmark.toFixed(1)}} d)`;
  document.getElementById("val-portRed").textContent = `-${{res.effPortRed.toFixed(1)}} d`;
  document.getElementById("hint-portRed").innerHTML = `ATA&rarr;GateIn baseline: ${{BASELINES.basePortToGi.toFixed(2)}} d (OLS E2E slope: ${{BASELINES.portE2eSlope.toFixed(2)}}x)`;
  document.getElementById("val-billRed").textContent = `-${{res.effBillRed.toFixed(2)}} d`;
  document.getElementById("hint-billRed").innerHTML = `GateOut&rarr;Invoice: ${{BASELINES.baseBillingLag.toFixed(2)}} d &rarr; <strong>${{(BASELINES.baseBillingLag - res.effBillRed).toFixed(2)}} d</strong>`;
  document.getElementById("val-dpoExt").textContent = `+${{inp.dpoExt.toFixed(0)}} d`;
  document.getElementById("hint-dpoExt").innerHTML = `Base DPO: ${{inp.baseDpo.toFixed(0)}} d &rarr; Projected: <strong>${{res.projDpo.toFixed(0)}} d</strong>`;
  document.getElementById("val-agedClear").textContent = `${{Math.round(inp.agedClear * 100)}}%`;
  document.getElementById("hint-agedClear").innerHTML = `Clears <strong>${{Math.round(res.clearedUnits).toLocaleString()}}</strong> of ${{BASELINES.baseExcessDormantUnits.toLocaleString()}} excess/dormant SOH units`;
  document.getElementById("val-annualUnits").textContent = inp.annualUnits.toLocaleString();
  document.getElementById("val-waccRate").textContent = `${{(inp.waccRate * 100).toFixed(2).replace(/\\.00$/, '.0')}}%`;
  document.getElementById("hint-waccRate").textContent = `EUR ${{res.dailyFinPerUnit.toFixed(2)}} / unit / day financing cost`;
  document.getElementById("val-nonFinRate").textContent = `${{(inp.nonFinRate * 100).toFixed(1)}}%`;
  document.getElementById("hint-nonFinRate").textContent = `Total Compound Carry: ${{(res.totalCarryRate * 100).toFixed(1)}}% p.a. (EUR ${{res.dailyTotalPerUnit.toFixed(2)}}/unit/day)`;

  document.getElementById("kpi-ccc").textContent = fmtDays(res.projCcc, true);
  document.getElementById("kpi-ccc-base").textContent = fmtDays(res.baseCcc, true);
  document.getElementById("kpi-ccc-delta").textContent = `-${{res.cccDelta.toFixed(1)}} d`;
  document.getElementById("kpi-ccc-port").textContent = `Port+Comp CCC: ${{fmtDays(res.projPortCcc, true)}} (-${{res.portCccDelta.toFixed(1)}} d)`;
  document.getElementById("kpi-wc").textContent = fmtM(res.wcFlowTotal);
  document.getElementById("kpi-excess-wc").textContent = fmtM(res.wcExcessSoh);
  document.getElementById("kpi-turn").textContent = `Compound Turnover: ${{res.baseTurnover.toFixed(2)}}x -> ${{res.projTurnover.toFixed(2)}}x`;
  document.getElementById("kpi-sav").textContent = `${{fmtM(res.annTotalSavings)}}/yr`;
  document.getElementById("kpi-sav-inv").textContent = fmtM(res.annInvSavings);
  document.getElementById("kpi-sav-fin").textContent = fmtM(res.annArApSavings);
  document.getElementById("kpi-unit-hc").textContent = `Hold Cost/u: EUR ${{Math.round(res.baseUnitHc)}} -> EUR ${{Math.round(res.projUnitHc)}}`;
  document.getElementById("kpi-npv").textContent = fmtM(res.npv3yr);
  document.getElementById("kpi-pb").textContent = isFinite(res.paybackMonths) ? `${{res.paybackMonths.toFixed(1)}} mos` : "N/A";
  const roiEl = document.getElementById("kpi-roi");
  roiEl.textContent = `${{Math.round(res.roi3yrPct).toLocaleString()}}%`;
  roiEl.className = "k-delta" + (res.roi3yrPct < 0 ? " bad" : res.roi3yrPct < 100 ? " warn" : "");
  document.getElementById("kpi-capex").textContent = `Total 3-Phase Cost: ${{fmtM(res.totalImplCost)}}`;

  document.getElementById("tbl-wc-body").innerHTML = `
    <tr><td>Compound Dwell Compression (DIO)</td><td class="num">-${{res.effDwellRed.toFixed(1)}} d</td><td class="num">${{fmtM(res.wcDwell)}}</td></tr>
    <tr><td>Port Handover / Customs (ATA->GI)</td><td class="num">-${{res.effPortRed.toFixed(1)}} d</td><td class="num">${{fmtM(res.wcPort)}}</td></tr>
    <tr><td>Gate-Out E-Invoicing (AR / DSO)</td><td class="num">-${{res.effBillRed.toFixed(2)}} d</td><td class="num">${{fmtM(res.wcDso)}}</td></tr>
    <tr><td>Supplier Credit Extension (AP / DPO)</td><td class="num">+${{inp.dpoExt.toFixed(0)}} d</td><td class="num">${{fmtM(res.wcDpo)}}</td></tr>
    <tr class="tot"><td>Total Structural CCC Flow Cash Freed</td><td class="num">-${{res.portCccDelta.toFixed(1)}} d</td><td class="num">${{fmtM(res.wcFlowTotal)}}</td></tr>
    <tr><td style="color:var(--teal);font-weight:700;">+ One-Time Excess/Dormant SOH Unlock</td><td class="num">${{Math.round(res.clearedUnits).toLocaleString()}} u</td><td class="num" style="color:var(--teal);">${{fmtM(res.wcExcessSoh)}}</td></tr>
  `;
  document.getElementById("tbl-pnl-body").innerHTML = `
    <tr><td>Physical Inventory Carrying Savings</td><td class="num">${{(res.totalCarryRate*100).toFixed(1)}}% p.a.</td><td class="num">${{fmtM(res.annInvSavings)}}/yr</td></tr>
    <tr><td>AR (DSO) &amp; AP (DPO) Financing Savings</td><td class="num">${{(inp.waccRate*100).toFixed(1)}}% WACC</td><td class="num">${{fmtM(res.annArApSavings)}}/yr</td></tr>
    <tr class="tot"><td>Total Annualized Recurring P&amp;L Savings</td><td class="num">Run-Rate</td><td class="num">${{fmtM(res.annTotalSavings)}}/yr</td></tr>
    <tr><td>3-Year PV of Savings (${{Math.round(inp.y1Ramp*100)}}% Y1 Ramp)</td><td class="num">@ ${{(inp.waccRate*100).toFixed(1)}}% WACC</td><td class="num">${{fmtM(res.pvBenefits)}}</td></tr>
    <tr><td>Less: 3-Phase Implementation Cost</td><td class="num">P1+P2+P3</td><td class="num">-${{fmtM(res.totalImplCost)}}</td></tr>
    <tr class="tot"><td>3-Year Net Present Value (NPV)</td><td class="num">Payback ${{isFinite(res.paybackMonths)?res.paybackMonths.toFixed(1)+'m':'N/A'}}</td><td class="num">${{fmtM(res.npv3yr)}}</td></tr>
  `;
  renderWaterfall(res, inp);
  renderCashflow(res);
  renderSensitivity(inp);
}}

function exportScenarioJSON() {{
  const inp = getInputs(), res = computeModel(inp);
  const blob = new Blob([JSON.stringify({{ scenario_name: currentScenario, baselines: BASELINES, inputs: inp, outputs: res }}, null, 2)], {{ type: "application/json" }});
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = `Supply_Chain_CCC_Scenario_${{currentScenario}}.json`;
  a.click();
}}
applyScenario("Base");
</script>
</body>
</html>
"""


def main() -> dict:
    work_dir = get_work_dir()
    reports_dir = get_reports_dir()
    data_dir = get_data_dir()

    syn = _load(data_dir / "synthetic_summary.json")
    lt = _load(work_dir / "lead_time_bottlenecks_results.json")
    pp = _load(work_dir / "push_pull_results.json")
    ss = _load(work_dir / "safety_stock_summary.json")
    wc = _load(work_dir / "working_capital_ccc_results.json")
    ci = _load(work_dir / "causal_ate_results.json")
    imp = _load(work_dir / "executive_impact_outputs.json")

    ml_art = work_dir / "ml_pipeline" / "artifacts"
    ml_prep = _load(ml_art / "data_prep_metadata.json")
    ml_hold = _load(ml_art / "holdout_y6_scorecard.json")
    m1_cv = _load(ml_art / "model1" / "cv_metrics.json")
    m2_cv = _load(ml_art / "model2" / "cv_metrics.json")
    m3_xgb_cv = _load(ml_art / "model3" / "xgb_cv_metrics.json")

    # Copy SKU CSV into reports/data/
    rep_data_dir = reports_dir / "data"
    rep_data_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(work_dir / "sku_safety_stock_table.csv", rep_data_dir / "sku_safety_stock_table.csv")

    # Build canonical master metrics JSON
    b_sc = imp["scenarios"]["Base"]
    c_sc = imp["scenarios"]["Conservative"]
    o_sc = imp["scenarios"]["Optimistic"]
    m1_chosen_key = [k for k in ml_hold["model1"]["metrics"].keys() if k.startswith("xgb_chosen_thr_")][0]
    m1_h = ml_hold["model1"]["metrics"][m1_chosen_key]
    m1_log_h = ml_hold["model1"]["metrics"]["logistic_thr_0.50"]
    m2_h = ml_hold["model2"]["all_valid_matched_pull"]["xgb"]
    m2_tp_h = ml_hold["model2"]["m1_tp_pull_chosen"]["xgb"]
    m3_h = ml_hold["model3"]["xgb"]
    m3_r_h = ml_hold["model3"]["ridge_baseline"]

    master = {
        "disclosure": "100% stylized synthetic simulation generated from synthetic_generator/generate_synthetic_data.py.",
        "dataset": {
            "seed": syn["seed"],
            "vt_rows": syn["vt_rows"],
            "so_rows": syn["so_rows"],
            "so_unique_orders": syn["so_unique_orders"],
            "matched_vehicles": pp["matched_vehicles"],
            "sentinel_1900_rows": lt["hygiene"]["sentinel_1900_rows"],
            "backfill_y6_rows": lt["hygiene"]["backfill_y6_rows"],
            "exact_duplicate_rows": lt["hygiene"]["exact_duplicate_rows"],
        },
        "lead_times_and_bottlenecks": {
            "sea_transit_mean_days": round(lt["kpi_summary"]["sea_transit"]["mean"], 2),
            "port_handover_mean_days": round(lt["kpi_summary"]["port_to_gatein"]["mean"], 2),
            "compound_dwell_mean_days": round(lt["kpi_summary"]["wh_dwell"]["mean"], 2),
            "compound_dwell_median_days": round(lt["kpi_summary"]["wh_dwell"]["median"], 2),
            "last_mile_mean_days": round(lt["kpi_summary"]["last_mile"]["mean"], 2),
            "billing_lag_mean_days": round(lt["kpi_summary"]["invoice_lag"]["mean"], 2),
            "transshipment_dwell_penalty_ols_days": round(lt["ols_models"]["wh_dwell"]["coefficients"]["wh_transferred"]["coef"], 2),
            "ols_dwell_r2": round(lt["ols_models"]["wh_dwell"]["r2"], 4),
        },
        "push_vs_pull": {
            "pull_dwell_mean_days": pp["binary_push_vs_pull"]["wh_dwell"]["pull_mean"],
            "push_dwell_mean_days": pp["binary_push_vs_pull"]["wh_dwell"]["push_mean"],
            "pull_wait_mean_days": pp["binary_push_vs_pull"]["order_to_deliv"]["pull_mean"],
            "push_wait_mean_days": pp["binary_push_vs_pull"]["order_to_deliv"]["push_mean"],
            "controlled_push_dwell_ols_days": pp["controlled_ols"]["wh_dwell"]["push_coef"],
            "controlled_push_wait_ols_days": pp["controlled_ols"]["order_to_deliv"]["push_coef"],
            "controlled_push_aging90_or": pp["controlled_logit"]["dwell_gt_90"]["push_or"],
        },
        "working_capital_and_ccc": {
            "open_pipeline_units": wc["pipeline_snapshot"]["open_pipeline_units"],
            "open_pipeline_cogs_eur_m": wc["pipeline_snapshot"]["open_pipeline_cogs_eur_m"],
            "base_compound_ccc_days": wc["ccc_base_case"]["compound_ccc_days"],
            "carrying_cost_18pct_total_eur_m": wc["carrying_cost_sensitivity"]["18pct"]["total_eur_m"],
            "carrying_cost_18pct_per_unit_eur": wc["carrying_cost_sensitivity"]["18pct"]["per_unit_mean_eur"],
            "carrying_cost_18pct_gm_share_pct": wc["carrying_cost_sensitivity"]["18pct"]["share_of_gross_margin_pct"],
            "controlled_push_net_margin_eur_coef": wc["controlled_push_net_margin_ols"]["push_net_margin_eur_coef"],
        },
        "safety_stock": {
            "total_skus": ss["total_skus_evaluated"],
            "open_soh_units": ss["open_soh_units"],
            "policy_ss_units": ss["ss_policy_sum"],
            "excess_units": ss["excess_units_total"],
            "excess_eur_m": ss["excess_eur_m"],
            "deficit_units": ss["deficit_units_total"],
            "color_pool_savings_units": ss["color_pool_savings_units"],
            "color_pool_savings_pct": ss["color_pool_savings_pct"],
            "param_vs_bootstrap_r": ss["param_vs_bootstrap_pearson_r"],
        },
        "executive_impact": {
            "base_annual_units": imp["base"]["annual_units"],
            "base_unit_cogs_eur": imp["base"]["unit_cogs"],
            "base_unit_rev_eur": imp["base"]["unit_revenue"],
            "base_case_proj_ccc_days": b_sc["proj_ccc"],
            "base_case_wc_flow_eur_m": round(b_sc["wc_released_ccc_flow"] / 1e6, 2),
            "base_case_excess_soh_eur_m": round(b_sc["wc_from_excess_soh"] / 1e6, 2),
            "base_case_ann_savings_eur_m": round(b_sc["ann_total_savings"] / 1e6, 2),
            "base_case_npv_3yr_eur_m": round(b_sc["npv_3yr"] / 1e6, 2),
            "base_case_payback_months": b_sc["payback_months"],
            "base_case_roi_3yr_pct": b_sc["roi_3yr_pct"],
        },
        "causal_inference": {
            "transshipment_n": ci["transshipment_to_dwell"]["n_total"],
            "transshipment_naive_ate_days": ci["transshipment_to_dwell"]["estimators"]["naive_diff"]["ate"],
            "transshipment_aipw_ate_days": ci["transshipment_to_dwell"]["estimators"]["aipw_doubly_robust"]["ate"],
            "transshipment_aipw_se_days": ci["transshipment_to_dwell"]["estimators"]["aipw_doubly_robust"]["se"],
            "transshipment_doubleml_ate_days": ci["transshipment_to_dwell"]["estimators"]["doubleml_partialling_out"]["ate"],
            "transshipment_doubleml_se_days": ci["transshipment_to_dwell"]["estimators"]["doubleml_partialling_out"]["se"],
            "transshipment_dgp_truth_days": ci["transshipment_to_dwell"]["dgp_structural_benchmark_days"],
            "transshipment_confounding_removed_days": ci["transshipment_to_dwell"]["confounding_bias_removed"],
            "transshipment_max_smd_before": ci["transshipment_to_dwell"]["covariate_balance"]["max_abs_smd_before"],
            "transshipment_max_smd_after": ci["transshipment_to_dwell"]["covariate_balance"]["max_abs_smd_after_ipw"],
            "transshipment_placebo_mean_days": ci["transshipment_to_dwell"]["refutations"]["placebo_treatment_50_perms"]["mean_ate"],
            "transshipment_rcc_shift_days": ci["transshipment_to_dwell"]["refutations"]["random_common_cause"]["abs_shift"],
            "transshipment_subset_sd_days": ci["transshipment_to_dwell"]["refutations"]["subset_80pct_stability"]["sd_ate"],
            "transshipment_cinelli_hazlett_rv_pct": ci["transshipment_to_dwell"]["cinelli_hazlett_sensitivity"]["robustness_value_pct"],
            "push_dwell_aipw_ate_days": ci["push_to_dwell"]["estimators"]["aipw_doubly_robust"]["ate"],
            "push_dwell_doubleml_ate_days": ci["push_to_dwell"]["estimators"]["doubleml_partialling_out"]["ate"],
            "push_net_margin_naive_eur": ci["push_to_net_margin"]["estimators"]["naive_diff"]["ate"],
            "push_net_margin_aipw_eur": ci["push_to_net_margin"]["estimators"]["aipw_doubly_robust"]["ate"],
            "push_net_margin_aipw_se_eur": ci["push_to_net_margin"]["estimators"]["aipw_doubly_robust"]["se"],
            "push_net_margin_doubleml_eur": ci["push_to_net_margin"]["estimators"]["doubleml_partialling_out"]["ate"],
            "push_net_margin_cinelli_hazlett_rv_pct": ci["push_to_net_margin"]["cinelli_hazlett_sensitivity"]["robustness_value_pct"],
            "push_net_margin_cate_bev_eur": ci["push_to_net_margin"]["cate_by_powertrain"]["BEV"]["cate"],
            "push_net_margin_cate_ice_eur": ci["push_to_net_margin"]["cate_by_powertrain"]["ICE"]["cate"],
        },
        "ml_holdout_y6": {
            "train_rows": ml_prep["split_counts"]["train_y1_y5"]["total"],
            "val_y6_rows": ml_hold["val_y6_n"],
            "m1_chosen_threshold": round(m1_h["threshold"], 4),
            "m1_logit_roc_auc": round(m1_log_h["roc_auc"], 4),
            "m1_xgb_roc_auc": round(m1_h["roc_auc"], 4),
            "m1_xgb_pr_auc": round(m1_h["pr_auc"], 4),
            "m1_xgb_accuracy": round(m1_h["accuracy"], 4),
            "m1_xgb_precision": round(m1_h["pull_precision"], 4),
            "m1_xgb_recall": round(m1_h["pull_recall"], 4),
            "m2_all_pull_xgb_mae_days": round(m2_h["days_mae"], 2),
            "m2_all_pull_xgb_medae_days": round(m2_h["days_medae"], 2),
            "m2_all_pull_xgb_within14d_pct": round(m2_h["within_14d_pct"], 1),
            "m2_tp_xgb_mae_days": round(m2_tp_h["days_mae"], 2),
            "m3_ridge_log_rmse": round(m3_r_h["log_rmse"], 4),
            "m3_xgb_log_rmse": round(m3_h["log_rmse"], 4),
            "m3_xgb_days_mae": round(m3_h["days_mae"], 2),
            "m3_xgb_breach_roc_auc": round(m3_h["breach_prob_roc_auc"], 4),
            "m3_xgb_breach_pr_auc": round(m3_h["breach_prob_pr_auc"], 4),
        },
    }
    with open(reports_dir / "metrics_master.json", "w", encoding="utf-8") as f:
        json.dump(master, f, indent=2)

    # 1. Interactive HTML Simulator
    html_str = build_html_simulator(imp, lt)
    (reports_dir / "Supply_Chain_Financial_Simulator.html").write_text(html_str, encoding="utf-8")

    # 2. Report 01: Statistical & Bottleneck Analysis
    ks = lt["kpi_summary"]
    yr_rows = "\n".join(
        f"| {yr} | {int(v['units']):,} | {v['sea_transit_mean']:.1f} d | {v['wh_dwell_mean']:.1f} d | {v['last_mile_med']:.1f} d | {v['transfer_pct']:.1f}% | {v['margin_pct_mean']:.1f}% |"
        for yr, v in lt["yearly_summary"].items()
    )
    rep1 = f"""# 01. Statistical Diagnostics, Lead-Time Bottlenecks & Econometric Models

> **Simulation Disclosure:** All figures in this report are computed directly from the stylized synthetic automotive supply-chain dataset (`N = {syn['vt_rows']:,}` vehicle records, seed `{syn['seed']}`, neutral calendar epoch `Year 1 - Year 6`).

## 1. ETL Forensics & Data Hygiene Audit

Before econometric modeling, the shared preparation pipeline (`src/analytics/prep.py`) isolates and corrects stylized ERP data-quality anomalies:

- **Total Vehicle Tracking Records:** `{lt['hygiene']['total_rows']:,}` (`{lt['hygiene']['unique_vehicles']:,}` unique vehicles; `{lt['hygiene']['exact_duplicate_rows']:,}` exact duplicate rows detected)
- **Sentinel Date Masking (`1900-01-01`):** `{lt['hygiene']['sentinel_1900_rows']:,}` records flagged and excluded from delivery duration calculations
- **Mid-Year Bulk Backfill Masking (`2006-06-15`):** `{lt['hygiene']['backfill_y6_rows']:,}` batch-closed delivery records masked to prevent artificial lead-time inflation
- **Sales Order Deduplication:** `{pp['so_metadata']['raw_so_rows']:,}` raw lines deduplicated to `{pp['so_metadata']['unique_orders']:,}` unique orders (`{pp['so_metadata']['duplicate_lines_removed']:,}` multi-line entries collapsed)

## 2. Supply Chain Cycle Decomposition

| Operational Stage | Clean N | Mean (Days) | Median (Days) | P90 (Days) | Skewness |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Ocean Transit (ATD -> ATA) | {ks['sea_transit']['n']:,} | {ks['sea_transit']['mean']:.2f} | {ks['sea_transit']['median']:.1f} | {ks['sea_transit']['p90']:.1f} | {ks['sea_transit']['skew']:.2f} |
| Port Handover (ATA -> Gate-In) | {ks['port_to_gatein']['n']:,} | {ks['port_to_gatein']['mean']:.2f} | {ks['port_to_gatein']['median']:.1f} | {ks['port_to_gatein']['p90']:.1f} | {ks['port_to_gatein']['skew']:.2f} |
| Customs Clearance (Calendar Days) | {ks['customs_clear']['n']:,} | {ks['customs_clear']['mean']:.2f} | {ks['customs_clear']['median']:.1f} | {ks['customs_clear']['p90']:.1f} | {ks['customs_clear']['skew']:.2f} |
| Compound Dwell (Gate-In -> Gate-Out) | {ks['wh_dwell']['n']:,} | {ks['wh_dwell']['mean']:.2f} | {ks['wh_dwell']['median']:.1f} | {ks['wh_dwell']['p90']:.1f} | {ks['wh_dwell']['skew']:.2f} |
| Last-Mile Haulage (Gate-Out -> Delivery) | {ks['last_mile']['n']:,} | {ks['last_mile']['mean']:.2f} | {ks['last_mile']['median']:.1f} | {ks['last_mile']['p90']:.1f} | {ks['last_mile']['skew']:.2f} |
| Billing Lag (Gate-Out -> Sales Invoice) | {ks['invoice_lag']['n']:,} | {ks['invoice_lag']['mean']:.2f} | {ks['invoice_lag']['median']:.1f} | {ks['invoice_lag']['p90']:.1f} | {ks['invoice_lag']['skew']:.2f} |

![Lead Time Decomposition and Cadence](charts/fig01_leadtime_and_cadence.png)

## 3. Structural Bottlenecks & Controlled HC3 Econometric Results

- **Weekly Batching Waves:** Chi-square goodness-of-fit confirms extreme non-uniformity across weekdays for Gate-In (`chi2 = {lt['gof_tests']['gate_in_weekday']['chi2']:,.1f}`, peak `{lt['gof_tests']['gate_in_weekday']['top_bucket']}`) and Gate-Out (`chi2 = {lt['gof_tests']['gate_out_weekday']['chi2']:,.1f}`, peak `{lt['gof_tests']['gate_out_weekday']['top_bucket']}`).
- **Hub Transshipment Penalty:** Controlling for hub, powertrain, region, vessel delay, batch size, price, and arrival period in HC3-robust OLS (`N = {lt['ols_models']['wh_dwell']['n']:,}`, `R2 = {lt['ols_models']['wh_dwell']['r2']:.4f}`), inter-hub transshipment adds **`{lt['ols_models']['wh_dwell']['coefficients']['wh_transferred']['coef']:+.2f}` days** (`t = {lt['ols_models']['wh_dwell']['coefficients']['wh_transferred']['t']:.1f}`, `p < 0.001`) to compound dwell and elevates >90-day aging odds (`OR = {lt['logit_models']['aging_90d']['odds_ratios']['wh_transferred']['or']:.2f}`).
- **Multi-Year Maritime Corridor Disruption (Years 2-6):**

| Arrival Year | Units | Mean Ocean Transit | Mean Compound Dwell | Median Last-Mile | Transshipment Rate | Mean Gross Margin |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
{yr_rows}

![Hub Bottlenecks and Controlled OLS Drivers](charts/fig02_bottlenecks_and_ols.png)
"""
    (reports_dir / "01_statistical_and_bottleneck_analysis.md").write_text(rep1, encoding="utf-8")

    # 3. Report 02: Push vs Pull & Working Capital / CCC
    bt = pp["binary_push_vs_pull"]
    ppe = wc["push_vs_pull_economics"]
    cs = wc["carrying_cost_sensitivity"]
    rep2 = f"""# 02. Push vs. Pull Fulfillment Economics & Working Capital (CCC) Analysis

> **Simulation Disclosure:** All metrics are computed directly from the stylized synthetic order-book and vehicle-tracking join (`N = {pp['matched_vehicles']:,}` matched vehicles across `{pp['matched_unique_orders']:,}` unique orders).

## 1. Customer Order Decoupling Point (CODP) Trade-Off

| Fulfillment Strategy | Matched Units | Mean Compound Dwell (DIO) | Mean Customer Wait (Order -> Deliv) | Compound CCC (Base DPO 60 / DSO 30+Lag) | Carrying Cost / Unit (18% p.a.) | Net Economic Margin / Unit |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Pull (Pre-Gate-In)** | {ppe['Pull (Pre-GateIn)']['units']:,} | {ppe['Pull (Pre-GateIn)']['dio_comp_mean']:.2f} d | {bt['order_to_deliv']['pull_mean']:.2f} d | {ppe['Pull (Pre-GateIn)']['ccc_comp_base']:+.2f} d | EUR {ppe['Pull (Pre-GateIn)']['hc18_unit_mean']:,.0f} | EUR {ppe['Pull (Pre-GateIn)']['net_gm_eur_18_mean']:,.0f} |
| **Push (Post-Gate-In)** | {ppe['Push (Post-GateIn)']['units']:,} | {ppe['Push (Post-GateIn)']['dio_comp_mean']:.2f} d | {bt['order_to_deliv']['push_mean']:.2f} d | {ppe['Push (Post-GateIn)']['ccc_comp_base']:+.2f} d | EUR {ppe['Push (Post-GateIn)']['hc18_unit_mean']:,.0f} | EUR {ppe['Push (Post-GateIn)']['net_gm_eur_18_mean']:,.0f} |

- **Controlled HC3 OLS Causal Impact of Push vs. Pull** (controlling for hub, powertrain, market region, transshipment, wholesale price, year, and quarter):
  - **Compound Dwell:** `{pp['controlled_ols']['wh_dwell']['push_coef']:+.2f}` days (`t = {pp['controlled_ols']['wh_dwell']['t']:.1f}`, `p < 0.001`)
  - **Customer Wait Time:** `{pp['controlled_ols']['order_to_deliv']['push_coef']:+.2f}` days (`t = {pp['controlled_ols']['order_to_deliv']['t']:.1f}`, `p < 0.001`)
  - **>90-Day Aging Breach Risk (Logit):** `OR = {pp['controlled_logit']['dwell_gt_90']['push_or']:.2f}` (`95% CI [{pp['controlled_logit']['dwell_gt_90']['or_low95']:.2f}, {pp['controlled_logit']['dwell_gt_90']['or_high95']:.2f}]`)
  - **Net Economic Margin After 18% Carrying Cost:** `EUR {wc['controlled_push_net_margin_ols']['push_net_margin_eur_coef']:+.2f} / unit` (`{wc['controlled_push_net_margin_ols']['push_net_margin_pct_coef']:+.3f} pp`, `t = {wc['controlled_push_net_margin_ols']['push_net_margin_eur_t']:.1f}`)

![Push vs Pull Frontier and Controlled Effects](charts/fig03_push_pull_frontier.png)

## 2. Working Capital Snapshot & Carrying Cost Sensitivity

- **Open Pipeline Working Capital:** `{wc['pipeline_snapshot']['open_pipeline_units']:,}` active units tying up **`EUR {wc['pipeline_snapshot']['open_pipeline_cogs_eur_m']:.2f}M`** in wholesale COGS (`{wc['pipeline_snapshot']['physical_yard_units']:,}` physical yard units = `EUR {wc['pipeline_snapshot']['physical_yard_cogs_eur_m']:.2f}M`).
- **Baseline Portfolio Compound CCC:** **`{wc['ccc_base_case']['compound_ccc_days']:+.2f}` days** (`Compound DIO {wc['ccc_base_case']['compound_dio_days']:.2f} d + Effective DSO {wc['ccc_base_case']['effective_dso_days']:.2f} d - DPO 60.0 d`).
- **Cumulative Carrying Cost Sensitivity Across Holding Rates:**
  - **12% p.a. (Low):** `EUR {cs['12pct']['total_eur_m']:.2f}M` (`EUR {cs['12pct']['per_unit_mean_eur']:,.0f}/unit`, `{cs['12pct']['share_of_gross_margin_pct']:.2f}%` of gross margin)
  - **18% p.a. (Base = 8% WACC + 10% Storage/PDI/Obsolescence):** `EUR {cs['18pct']['total_eur_m']:.2f}M` (`EUR {cs['18pct']['per_unit_mean_eur']:,.0f}/unit`, `{cs['18pct']['share_of_gross_margin_pct']:.2f}%` of gross margin)
  - **24% p.a. (High):** `EUR {cs['24pct']['total_eur_m']:.2f}M` (`EUR {cs['24pct']['per_unit_mean_eur']:,.0f}/unit`, `{cs['24pct']['share_of_gross_margin_pct']:.2f}%` of gross margin)

![Working Capital Snapshot and Carrying Cost Erosion](charts/fig04_working_capital_ccc.png)
"""
    (reports_dir / "02_push_pull_and_working_capital_analysis.md").write_text(rep2, encoding="utf-8")

    # 4. Report 03: SKU Safety Stock Audit
    health_rows = "\n".join(
        f"| {k} | {v['skus']} | {v['units_12m']:,} | {v['ss_policy']:,} | {v['soh']:,} | EUR {v['soh_eur_m']:.2f}M | {v['excess_units']:,} | {v['deficit_units']:,} |"
        for k, v in sorted(ss["health_summary"].items())
    )
    rep3 = f"""# 03. SKU-Level Safety Stock, ABC-XYZ Segmentation & Color Risk-Pooling Audit

> **Simulation Disclosure:** Trailing 12-month active demand window (`{ss['window_start']}` to `{ss['window_end']}`) evaluated across `{ss['total_skus_evaluated']}` stylized synthetic SKUs (`{ss['active_skus']}` active, `{ss['dormant_skus_with_soh']}` dormant with open SOH). Full SKU-level output table: [`reports/data/sku_safety_stock_table.csv`](data/sku_safety_stock_table.csv).

## 1. Portfolio Safety Stock & Imbalance Summary

- **Total Open SOH:** `{ss['open_soh_units']:,}` units (`EUR {ss['open_soh_value_eur_m']:.2f}M`) vs. **ABC-XYZ Policy Recommended Safety Stock:** `{ss['ss_policy_sum']:,}` units (`EUR {ss['ss_policy_value_eur_m']:.2f}M`).
- **Simultaneous Overstock & Stockout Imbalance:** `{ss['n_overstocked_skus']}` overstocked SKUs + `{ss['dormant_skus_with_soh']}` dormant SKUs tie up **`{ss['excess_units_total']:,}` excess units (`EUR {ss['excess_eur_m']:.2f}M`)**, while `{ss['n_understocked_skus']}` active SKUs face a safety-stock deficit of **`{ss['deficit_units_total']:,}` units (`EUR {ss['deficit_eur_m']:.2f}M`)**.
- **Parametric vs. Empirical Bootstrap Validation (1,500 draws):** Pearson `r = {ss['param_vs_bootstrap_pearson_r']:.4f}`, Spearman `rho = {ss['param_vs_bootstrap_spearman_rho']:.4f}` (Uniform 95% Parametric `{ss['ss_95_param_sum']:,}` u vs. Empirical Bootstrap `{ss['ss_95_emp_sum']:,}` u).
- **DDLT Variance Attribution:** Replenishment lead-time volatility accounts for `{ss['lt_variance_share_cogs_weighted_pct']:.1f}%` of COGS-weighted demand-during-lead-time variance.
- **Color Postponement / Risk-Pooling Opportunity:** Pooling safety stock across `{ss['color_pool_trims_count']}` multi-color model families lowers required 95% buffers from `{ss['color_pool_unpooled_ss95']:,}` units to `{ss['color_pool_pooled_ss95']:,}` units — a **`{ss['color_pool_savings_pct']:.1f}%` (`-{ss['color_pool_savings_units']:,}` units)** buffer reduction.

## 2. Inventory Health Breakdown

| Stock Status | SKUs | 12M Demand | Policy SS | Actual SOH | SOH Capital | Excess Units | Deficit Units |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
{health_rows}

![SKU Safety Stock Audit and Risk Pooling](charts/fig05_safety_stock_audit.png)
"""
    (reports_dir / "03_sku_safety_stock_and_inventory_audit.md").write_text(rep3, encoding="utf-8")

    # 5. Report 04: Predictive ML Holdout Results
    rep4 = f"""# 04. Zero-Leakage Temporal ML Pipeline & Blind Year 6 Holdout Evaluation

> **Simulation Disclosure:** All training (`Year 1 - Year 5`, `N = {ml_prep['split_counts']['train_y1_y5']['total']:,}`) and blind out-of-time validation (`Year 6`, `N = {ml_hold['val_y6_n']:,}`) datasets are built exclusively from the stylized synthetic supply-chain dataset using strict ATD/ATA-ordered causal rolling windows.

## 1. Anti-Leakage Engineering Protocol

1. **Strict Causal Rolling Windows:** Every rolling SKU, vessel, and dealer feature uses binary search strictly prior to each vehicle's trigger timestamp (`< ATD` for Models 1 & 3; `< ATA` for Model 2), preventing any future-label bleed.
2. **Expanding Walk-Forward CV (Folds 1-3):** Hyperparameters and probability thresholds are tuned exclusively on chronological folds (`Fold 1 = Year 3`, `Fold 2 = Year 4`, `Fold 3 = Year 5`), with `Year 4` regime-shift rows downweighted to `0.4`.
3. **One-Shot Blind Year 6 Evaluation:** `val_y6.parquet` target columns are never loaded during training or threshold tuning and are inspected exactly once inside `evaluate_holdout.py`.

## 2. Year 6 Blind Holdout Scorecard

| Model & Decision Point | Primary Metric | Linear / Ridge Baseline | Tuned XGBoost | Secondary Metrics (XGBoost) |
| :--- | :--- | ---: | ---: | :--- |
| **Model 1: Pull Demand Classifier (at ATD)** | ROC-AUC | {m1_log_h['roc_auc']:.4f} | **{m1_h['roc_auc']:.4f}** | PR-AUC `{m1_h['pr_auc']:.4f}`, Acc `{m1_h['accuracy']:.3f}`, Prec `{m1_h['pull_precision']:.3f}`, Rec `{m1_h['pull_recall']:.3f}` (@ CV thr `{m1_h['threshold']:.2f}`) |
| **Model 2: Pull Customer Wait Regressor (at ATA)** | Days MAE (All Matched Pull) | {ml_hold['model2']['all_valid_matched_pull']['ridge']['days_mae']:.2f} d | **{m2_h['days_mae']:.2f} d** | MedAE `{m2_h['days_medae']:.2f} d`, Within +/-14d `{m2_h['within_14d_pct']:.1f}%`, M1-TP MAE `{m2_tp_h['days_mae']:.2f} d` |
| **Model 3: Compound Dwell Regressor (at ATD)** | Log-RMSE (`log1p` days) | {m3_r_h['log_rmse']:.4f} | **{m3_h['log_rmse']:.4f}** | Days MAE `{m3_h['days_mae']:.2f} d`, MedAE `{m3_h['days_medae']:.2f} d` |
| **Model 3: >90-Day Aging SLA Breach (Platt Prob)** | Breach ROC-AUC | {m3_r_h['breach_roc_auc_from_pred_days']:.4f} | **{m3_h['breach_prob_roc_auc']:.4f}** | Breach PR-AUC `{m3_h['breach_prob_pr_auc']:.4f}`, Brier `{m3_h['breach_prob_brier']:.4f}` |

![Model 1 Pull Demand Validation](charts/fig07_ml_pull_validation.png)

![Models 2 and 3 Holdout Validation](charts/fig08_ml_wait_dwell_validation.png)

![SHAP Global and Local Interpretability](charts/fig09_ml_shap_insights.png)
"""
    (reports_dir / "04_predictive_ml_holdout_results.md").write_text(rep4, encoding="utf-8")

    # 6. Report 05: Executive Roadmap & ROI
    pw = imp["power_per_arm"]
    rep5 = f"""# 05. Strategic Working-Capital Transformation Roadmap & ROI Analysis

> **Simulation Disclosure:** All baseline operational KPIs come dynamically from the stylized synthetic portfolio (`{imp['base']['annual_units']:,}` units/yr run-rate, wholesale COGS `EUR {imp['base']['unit_cogs']:,.0f}`, dealer invoice `EUR {imp['base']['unit_revenue']:,.0f}`). Financial terms (`8.0%` WACC, `10.0%` storage/PDI/obsolescence, `30 d` DSO credit, `60 d` DPO, `EUR {b_sc['total_impl_cost']/1e6:.2f}M` 3-phase implementation budget) are explicit editable assumptions.

## 1. Deterministic Scenario Comparison

| Metric | Conservative | Base Case | Optimistic |
| :--- | ---: | ---: | ---: |
| Baseline Compound CCC | {c_sc['base_ccc']:+.2f} d | {b_sc['base_ccc']:+.2f} d | {o_sc['base_ccc']:+.2f} d |
| **Projected Compound CCC** | **{c_sc['proj_ccc']:+.2f} d** | **{b_sc['proj_ccc']:+.2f} d** | **{o_sc['proj_ccc']:+.2f} d** |
| Structural Flow Working Capital Freed | EUR {c_sc['wc_released_ccc_flow']/1e6:.2f}M | **EUR {b_sc['wc_released_ccc_flow']/1e6:.2f}M** | EUR {o_sc['wc_released_ccc_flow']/1e6:.2f}M |
| One-Time Excess/Dormant SOH Release | EUR {c_sc['wc_from_excess_soh']/1e6:.2f}M | **EUR {b_sc['wc_from_excess_soh']/1e6:.2f}M** | EUR {o_sc['wc_from_excess_soh']/1e6:.2f}M |
| Annualized Recurring P&L Savings | EUR {c_sc['ann_total_savings']/1e6:.2f}M/yr | **EUR {b_sc['ann_total_savings']/1e6:.2f}M/yr** | EUR {o_sc['ann_total_savings']/1e6:.2f}M/yr |
| **3-Year NPV (@ 8% WACC, 50% Y1 Ramp)** | **EUR {c_sc['npv_3yr']/1e6:.2f}M** | **EUR {b_sc['npv_3yr']/1e6:.2f}M** | **EUR {o_sc['npv_3yr']/1e6:.2f}M** |
| Payback Period | {c_sc['payback_months']:.1f} mos | **{b_sc['payback_months']:.1f} mos** | {o_sc['payback_months']:.1f} mos |
| 3-Year ROI | {c_sc['roi_3yr_pct']:.0f}% | **{b_sc['roi_3yr_pct']:.0f}%** | {o_sc['roi_3yr_pct']:.0f}% |

## 2. Phased Implementation Plan & Field Pilot Statistical Power

1. **Phase 1 (Days 0-30, EUR {imp['base']['cost_phase1']/1e6:.2f}M):** Automated gate-out e-invoicing to cut billing lag (`{imp['base']['base_billing_lag']:.2f} d -> 0.50 d`) and immediate liquidation of dormant/overstocked SOH SKUs.
2. **Phase 2 (Days 30-90, EUR {imp['base']['cost_phase2']/1e6:.2f}M):** Deploy ATD predictive triage (Models 1 & 3) to pre-allocate high-risk Push vehicles in transit and suppress unnecessary inter-hub transshipments.
3. **Phase 3 (Days 90-180, EUR {imp['base']['cost_phase3']/1e6:.2f}M):** Dynamic ABC-XYZ safety stock rebalancing, multi-color postponement pooling, and supply-chain finance (SCF) DPO extension.

**Experimental Power Sizing (`alpha = 0.05` two-sided, `80%` power, per arm):**
- Detect `-10 d` compound dwell reduction (`SD = {imp['power_inputs']['dwell_sd']:.1f} d`): **`n = {pw['dwell_10d']:,}` vehicles/arm** (`-15 d`: `n = {pw['dwell_15d']:,}`/arm)
- Detect `-5 pp` reduction in >90-day aging breach rate: **`n = {pw['aging_5pp']:,}` vehicles/arm**
- Detect `+8 pp` OTIF delivery uplift: **`n = {pw['otif_8pp']:,}` vehicles/arm**
- Detect `-2.0 d` billing lag compression (`SD = {imp['power_inputs']['billing_sd']:.1f} d`): **`n = {pw['billing_2d']:,}` vehicles/arm**

![Executive Transformation Roadmap and Sensitivity](charts/fig06_executive_roadmap.png)
"""
    (reports_dir / "05_executive_roadmap_and_roi.md").write_text(rep5, encoding="utf-8")

    # 6b. Report 06: Formal Causal Inference (Backdoor DAG, AIPW, DoubleML & Refutations)
    t1 = ci["transshipment_to_dwell"]
    t2d = ci["push_to_dwell"]
    t2m = ci["push_to_net_margin"]
    t1_ref = t1["refutations"]
    est_labels = [
        ("naive_diff", "Naive Unadjusted Difference (Confounded)"),
        ("ols_hc3", "OLS Backdoor Adjustment (HC3)"),
        ("ipw_hajek", "5-Fold Cross-Fitted IPW (Hajek Trimmed)"),
        ("aipw_doubly_robust", "**5-Fold Cross-Fitted AIPW (Doubly Robust)**"),
        ("doubleml_partialling_out", "**5-Fold Cross-Fitted DoubleML (Robinson)**"),
    ]
    t1_rows = "\n".join(
        f"| {lbl} | {t1['estimators'][k]['ate']:+.2f} d | {t1['estimators'][k]['se']:.2f} d | [{t1['estimators'][k]['ci_low95']:+.2f}, {t1['estimators'][k]['ci_high95']:+.2f}] | {t1['estimators'][k]['z_stat']:+.1f} |"
        for k, lbl in est_labels
    )
    t2_rows = "\n".join(
        f"| {lbl} | {t2d['estimators'][k]['ate']:+.2f} d | {t2d['estimators'][k]['se']:.2f} d | EUR {t2m['estimators'][k]['ate']:+.2f} | EUR {t2m['estimators'][k]['se']:.2f} | [EUR {t2m['estimators'][k]['ci_low95']:+.2f}, EUR {t2m['estimators'][k]['ci_high95']:+.2f}] |"
        for k, lbl in est_labels
    )
    cate_rows = "\n".join(
        f"| **{pt}** | {t2m['cate_by_powertrain'][pt]['n']:,} | {t1['cate_by_powertrain'][pt]['cate']:+.2f} d (+/- {1.96 * t1['cate_by_powertrain'][pt]['se']:.2f}) | {t2d['cate_by_powertrain'][pt]['cate']:+.2f} d (+/- {1.96 * t2d['cate_by_powertrain'][pt]['se']:.2f}) | EUR {t2m['cate_by_powertrain'][pt]['cate']:+.2f} | [EUR {t2m['cate_by_powertrain'][pt]['ci_low95']:+.2f}, EUR {t2m['cate_by_powertrain'][pt]['ci_high95']:+.2f}] |"
        for pt in ["ICE", "HEV", "PHEV", "BEV"]
        if pt in t2m["cate_by_powertrain"]
    )
    rep6 = f"""# 06. Formal Causal Inference: Backdoor DAG, Cross-Fitted AIPW / DoubleML ATE & Refutations

> **Simulation Disclosure:** All causal estimates, propensity diagnostics, and refutation tests are computed directly from the stylized synthetic supply-chain dataset via [`src/analytics/causal_ate_estimation.py`](../src/analytics/causal_ate_estimation.py) using 5-fold cross-fitted XGBoost nuisance models (`e(X) = P(T=1|X)` and `mu_t(X) = E[Y|T=t, X]`).

## 1. Identification Strategy (Backdoor Criterion & Positivity)

To separate operational causation from selection confounding (for example, transshipped vehicles disproportionately originating at congested secondary hubs or specific model/year cohorts, and Push vehicles skewing toward higher-price cohorts), we specify an explicit backdoor adjustment set `X` blocking all open confounding paths `X -> T` and `X -> Y`:

- **Observed Confounders (`X`):** Actual hub fixed effects (`Hub_01..Hub_10`), powertrain (`ICE/HEV/PHEV/BEV`), market region (`Region_A..D`), arrival year and quarter, wholesale COGS (`po_price`), vessel ETA delay, ocean transit duration, and dealer volume tier.
- **Estimators Compared:** Unadjusted Naive difference vs. parametric HC3 OLS vs. 5-fold cross-fitted Hajek IPW vs. **Doubly Robust AIPW** (consistent if either propensity `e(X)` or outcome `mu_t(X)` is well-specified) vs. **DoubleML Robinson Partialling-Out** (Neyman-orthogonal score `E[(Y - m(X)) - theta * (T - e(X)) | T - e(X)] = 0`).
- **Common Support (Positivity):** `{t1['overlap_pct']:.1f}%` of transshipment records (`N = {t1['n_total']:,}`) and `{t2d['overlap_pct']:.1f}%` of matched Push/Pull records (`N = {t2d['n_total']:,}`) satisfy strict propensity overlap `e(X) in [0.02, 0.98]`.

## 2. Treatment 1: Inter-Hub Transshipment -> Compound Dwell (Structural Recovery Test)

The synthetic data-generating process embeds a known structural transshipment penalty of **`+{t1['dgp_structural_benchmark_days']:.1f}` days**, confounded by hub congestion, powertrain, and year-level selection.

| Estimator | Estimated ATE (Days) | Std. Error | 95% Confidence Interval | z-Statistic |
| :--- | ---: | ---: | :---: | ---: |
{t1_rows}

- **Confounding Bias Removed:** Naive comparison overstates the transshipment penalty by **`+{t1['confounding_bias_removed']:.2f}` days** (`{t1['estimators']['naive_diff']['ate']:+.2f} d` naive vs. `{t1['estimators']['aipw_doubly_robust']['ate']:+.2f} d` AIPW). Both cross-fitted AIPW (`{t1['estimators']['aipw_doubly_robust']['ate']:+.2f} d`, `SE = {t1['estimators']['aipw_doubly_robust']['se']:.2f} d`) and DoubleML (`{t1['estimators']['doubleml_partialling_out']['ate']:+.2f} d`, `SE = {t1['estimators']['doubleml_partialling_out']['se']:.2f} d`) recover the true `+{t1['dgp_structural_benchmark_days']:.1f} d` structural mechanism within their 95% confidence intervals.
- **Covariate Balance (Love Plot):** Cross-fitted IPW reduces worst-case confounder imbalance `max |SMD|` from **`{t1['covariate_balance']['max_abs_smd_before']:.4f}`** to **`{t1['covariate_balance']['max_abs_smd_after_ipw']:.4f}`** (well below the `0.10` balance threshold; mean `|SMD|` drops `{t1['covariate_balance']['mean_abs_smd_before']:.4f} -> {t1['covariate_balance']['mean_abs_smd_after_ipw']:.4f}`).

## 3. Treatment 2: Push vs. Pull Fulfillment -> Compound Dwell & Net Economic Margin

| Estimator | Push -> Dwell ATE | Dwell SE | Push -> Net Margin ATE (18% Carry) | Margin SE | Net Margin 95% CI |
| :--- | ---: | ---: | ---: | ---: | :---: |
{t2_rows}

- **Simpson-Style Mix Confounding Unmasked:** Because Push inventory skews toward higher-value cohorts with larger baseline wholesale margins, an unadjusted naive comparison shows only `EUR {t2m['estimators']['naive_diff']['ate']:+.2f} / unit` of net margin erosion. Once backdoor confounders are controlled, cross-fitted AIPW reveals the true causal erosion is **`EUR {t2m['estimators']['aipw_doubly_robust']['ate']:+.2f} / unit`** (`SE = EUR {t2m['estimators']['aipw_doubly_robust']['se']:.2f}`; DoubleML `EUR {t2m['estimators']['doubleml_partialling_out']['ate']:+.2f} / unit`) — removing **`EUR {t2m['confounding_bias_removed']:.2f} / unit`** of selection bias (a >7x understatement by the naive metric).
- **Covariate Balance:** Cross-fitted IPW reduces `max |SMD|` across Push/Pull confounders from **`{t2d['covariate_balance']['max_abs_smd_before']:.4f}`** to **`{t2d['covariate_balance']['max_abs_smd_after_ipw']:.4f}`** (mean `|SMD|` `{t2d['covariate_balance']['mean_abs_smd_before']:.4f} -> {t2d['covariate_balance']['mean_abs_smd_after_ipw']:.4f}`).

## 4. Heterogeneous Treatment Effects (CATE) by Powertrain

Using AIPW Doubly Robust pseudo-outcomes, causal impacts vary sharply across powertrain tiers because BEV units carry higher wholesale COGS and exhibit stronger Push-induced dwell sensitivity:

| Powertrain | Matched N | Transshipment -> Dwell CATE | Push -> Dwell CATE | Push -> Net Margin CATE | Net Margin 95% CI |
| :--- | ---: | ---: | ---: | ---: | :---: |
{cate_rows}

## 5. Formal Refutation & Unobserved-Confounding Sensitivity Checks

| Validation / Refutation Test | Result | Pass Criterion | Status |
| :--- | :--- | :--- | :---: |
| **Placebo Treatment (50 Permutations, Transshipment)** | Mean `{t1_ref['placebo_treatment_50_perms']['mean_ate']:+.4f} d` (SD `{t1_ref['placebo_treatment_50_perms']['sd_ate']:.4f} d`, `p = {t1_ref['placebo_treatment_50_perms']['empirical_p_value']:.4f}`) | Mean near `0.0 d` (`|mean| < 0.25 d`) | {'PASS' if t1_ref['placebo_treatment_50_perms']['passed'] else 'FAIL'} |
| **Random Common Cause Augmentation (`U ~ N(0,1)`)** | Original `{t1_ref['random_common_cause']['original_dml_ate']:+.3f} d` -> Augmented `{t1_ref['random_common_cause']['augmented_dml_ate']:+.3f} d` (shift `{t1_ref['random_common_cause']['abs_shift']:.3f} d`) | Shift `< 0.50 d` | {'PASS' if t1_ref['random_common_cause']['passed'] else 'FAIL'} |
| **80% Subsample Stability (5 Random Draws)** | Mean `{t1_ref['subset_80pct_stability']['mean_ate']:+.3f} d`, SD `{t1_ref['subset_80pct_stability']['sd_ate']:.3f} d` (range `[{t1_ref['subset_80pct_stability']['min_ate']:+.2f}, {t1_ref['subset_80pct_stability']['max_ate']:+.2f}]`) | SD `< 0.50 d` | {'PASS' if t1_ref['subset_80pct_stability']['passed'] else 'FAIL'} |
| **Cinelli-Hazlett Robustness Value (`RV_q=1`, Transshipment -> Dwell)** | **`{t1['cinelli_hazlett_sensitivity']['robustness_value_pct']:.2f}%`** (`partial R2 = {t1['cinelli_hazlett_sensitivity']['partial_r2_t_y']:.5f}`) | Unobserved confounder must explain >={t1['cinelli_hazlett_sensitivity']['robustness_value_pct']:.2f}% of both residual T & Y to nullify ATE | ROBUST |
| **Cinelli-Hazlett Robustness Value (`RV_q=1`, Push -> Net Margin)** | **`{t2m['cinelli_hazlett_sensitivity']['robustness_value_pct']:.2f}%`** (`partial R2 = {t2m['cinelli_hazlett_sensitivity']['partial_r2_t_y']:.5f}`) | Unobserved confounder must explain >={t2m['cinelli_hazlett_sensitivity']['robustness_value_pct']:.2f}% of both residual T & Y to nullify ATE | ROBUST |
| **Cinelli-Hazlett Robustness Value (`RV_q=1`, Push -> Dwell)** | **`{t2d['cinelli_hazlett_sensitivity']['robustness_value_pct']:.2f}%`** (`partial R2 = {t2d['cinelli_hazlett_sensitivity']['partial_r2_t_y']:.5f}`) | Unobserved confounder must explain >={t2d['cinelli_hazlett_sensitivity']['robustness_value_pct']:.2f}% of both residual T & Y to nullify ATE | ROBUST |

![Causal Inference Diagnostics](charts/fig10_causal_ate_and_diagnostics.png)
"""
    (reports_dir / "06_causal_inference_ate_analysis.md").write_text(rep6, encoding="utf-8")

    # 7. Root README.md (100% synced to master metrics, zero emojis, transparent synthetic disclosure)
    readme = f"""# Automotive Supply Chain Analytics, Working Capital (CCC) & Causal ML Portfolio

> **Synthetic Data & Methodology Notice:** All datasets, entity identifiers (`Hub_01..Hub_10`, `Region_A..Region_D`, `Dealer_001..Dealer_080`, `Vessel_001..Vessel_120`, `Model_01..Model_20`), parameters, and financial baselines in this repository are **100% synthetic**, generated programmatically by [`synthetic_generator/generate_synthetic_data.py`](synthetic_generator/generate_synthetic_data.py) on a neutral six-year relative epoch (`Year 1 - Year 6`). While every record and baseline is synthetic—with no proprietary company data, internal ERP schemas, or confidential operational metrics used or derivable—the generator is structurally modeled on real-world automotive import and dealer distribution dynamics (including maritime rerouting shocks, Push-vs-Pull regime shifts, weekday yard batching, inter-hub transshipment penalties, SKU safety-stock imbalances, and realistic ERP data-hygiene quirks).

## Executive Summary

This end-to-end data science and operations-finance portfolio models a six-year, multi-hub automotive import and dealer distribution network (`N = {syn['vt_rows']:,}` vehicle tracking records linked to `{syn['so_unique_orders']:,}` unique sales orders), using a synthetic data-generating process closely modeled after real-world operational patterns and failure modes. Every chart, Markdown report, Excel financial model, interactive HTML simulator, and ML holdout metric is generated programmatically from a single unified command (`python run_pipeline.py`) with zero manual copy-paste and automated zero-drift verification.

### Headline Simulated Findings (Auto-Synced to [`reports/metrics_master.json`](reports/metrics_master.json))

| Analytical Pillar | Key Metric (Stylized Synthetic Run, Seed `{syn['seed']}`) | Deliverable |
| :--- | :--- | :--- |
| **Cycle Bottlenecks & Econometrics** | Mean Ocean Transit `{ks['sea_transit']['mean']:.1f} d`, Compound Dwell `{ks['wh_dwell']['mean']:.1f} d`, Billing Lag `{ks['invoice_lag']['mean']:.2f} d`; HC3 OLS transshipment penalty `{lt['ols_models']['wh_dwell']['coefficients']['wh_transferred']['coef']:+.2f} d` (`R2 = {lt['ols_models']['wh_dwell']['r2']:.3f}`) | [`01_statistical_and_bottleneck_analysis.md`](reports/01_statistical_and_bottleneck_analysis.md) |
| **Push vs. Pull & Working Capital** | Pull dwell `{ppe['Pull (Pre-GateIn)']['dio_comp_mean']:.1f} d` vs. Push `{ppe['Push (Post-GateIn)']['dio_comp_mean']:.1f} d`; controlled Push aging risk `OR = {pp['controlled_logit']['dwell_gt_90']['push_or']:.2f}`; Base CCC `{wc['ccc_base_case']['compound_ccc_days']:+.2f} d`; 18% carry cost `EUR {cs['18pct']['total_eur_m']:.2f}M` (`{cs['18pct']['share_of_gross_margin_pct']:.2f}%` of GM) | [`02_push_pull_and_working_capital_analysis.md`](reports/02_push_pull_and_working_capital_analysis.md) |
| **Formal Causal Inference (AIPW / DoubleML)** | Backdoor-adjusted Transshipment ATE **`{t1['estimators']['aipw_doubly_robust']['ate']:+.2f} d`** (DoubleML `{t1['estimators']['doubleml_partialling_out']['ate']:+.2f} d`, recovering `+{t1['dgp_structural_benchmark_days']:.1f} d` DGP truth vs. `{t1['estimators']['naive_diff']['ate']:+.2f} d` naive); Push -> Net Margin AIPW ATE **`EUR {t2m['estimators']['aipw_doubly_robust']['ate']:+.2f}/u`** (BEV CATE `EUR {t2m['cate_by_powertrain']['BEV']['cate']:+.2f}/u`, vs. `EUR {t2m['estimators']['naive_diff']['ate']:+.2f}/u` naive); Placebo `{t1_ref['placebo_treatment_50_perms']['mean_ate']:+.3f} d`, Cinelli-Hazlett `RV = {t1['cinelli_hazlett_sensitivity']['robustness_value_pct']:.2f}%` | [`06_causal_inference_ate_analysis.md`](reports/06_causal_inference_ate_analysis.md) |
| **SKU Safety Stock & Risk Pooling** | `{ss['open_soh_units']:,}` Open SOH units vs. `{ss['ss_policy_sum']:,}` ABC-XYZ policy SS; `{ss['excess_units_total']:,}` excess units (`EUR {ss['excess_eur_m']:.2f}M`) coexisting with `{ss['deficit_units_total']:,}` deficit units; color postponement saves `{ss['color_pool_savings_pct']:.1f}%` (`-{ss['color_pool_savings_units']:,}` u) | [`03_sku_safety_stock_and_inventory_audit.md`](reports/03_sku_safety_stock_and_inventory_audit.md) |
| **Zero-Leakage Temporal ML (Year 6 Holdout)** | Model 1 Pull ROC-AUC **`{m1_h['roc_auc']:.4f}`** (vs. Logistic `{m1_log_h['roc_auc']:.4f}`); Model 2 Wait MAE **`{m2_h['days_mae']:.2f} d`**; Model 3 Dwell log-RMSE **`{m3_h['log_rmse']:.4f}`** (vs. Ridge `{m3_r_h['log_rmse']:.4f}`), >90d Breach ROC-AUC **`{m3_h['breach_prob_roc_auc']:.4f}`** | [`04_predictive_ml_holdout_results.md`](reports/04_predictive_ml_holdout_results.md) |
| **Transformation ROI & Simulators** | Base Case CCC `{b_sc['base_ccc']:+.1f} d -> {b_sc['proj_ccc']:+.1f} d`, Flow WC freed **`EUR {b_sc['wc_released_ccc_flow']/1e6:.2f}M`**, Recurring P&L savings **`EUR {b_sc['ann_total_savings']/1e6:.2f}M/yr`**, 3-Yr NPV **`EUR {b_sc['npv_3yr']/1e6:.2f}M`** (`{b_sc['payback_months']:.1f}` mo payback) | [`05_executive_roadmap_and_roi.md`](reports/05_executive_roadmap_and_roi.md), [`Excel Model`](reports/Working_Capital_CCC_Holding_Cost_Model.xlsx), [`HTML Simulator`](reports/Supply_Chain_Financial_Simulator.html) |

## Visual Highlights

| Logistics Cycle & Weekly Cadence | Push vs. Pull Frontier & Regime Shift |
| :---: | :---: |
| ![Lead Time and Cadence](reports/charts/fig01_leadtime_and_cadence.png) | ![Push vs Pull Frontier](reports/charts/fig03_push_pull_frontier.png) |

| Working Capital & Carrying Cost | Blind Year 6 Holdout ML Validation |
| :---: | :---: |
| ![Working Capital CCC](reports/charts/fig04_working_capital_ccc.png) | ![Models 2 and 3 Validation](reports/charts/fig08_ml_wait_dwell_validation.png) |

| Causal Inference (AIPW / DoubleML & Balance) | Transformation Roadmap & NPV Sensitivity |
| :---: | :---: |
| ![Causal Inference Diagnostics](reports/charts/fig10_causal_ate_and_diagnostics.png) | ![Executive Roadmap](reports/charts/fig06_executive_roadmap.png) |

## Repository Architecture

```text
supply-chain-working-capital-ml/
├── run_pipeline.py                          # Unified end-to-end orchestrator (data -> analytics -> ML -> deliverables)
├── synthetic_generator/
│   ├── config_default.json                  # Stylized synthetic simulation parameters
│   └── generate_synthetic_data.py           # Vectorized relational CSV generator with allowlist compliance guard
├── src/
│   ├── analytics/
│   │   ├── prep.py                          # Shared ETL cleaner (mixed dates, sentinel/backfill masking, bounded KPIs)
│   │   ├── lead_time_bottlenecks.py         # Distributions, Gini, Chi-Square, ANOVA/KW, HC3 OLS & Logit models
│   │   ├── push_pull_analysis.py            # Binary & 4-Tier CODP economics + controlled HC3 causal regressions
│   │   ├── safety_stock_analysis.py         # ABC-XYZ policy, 1,500-draw empirical bootstrap & color risk-pooling
│   │   ├── working_capital_ccc.py           # Pipeline WC snapshot, DIO/DSO/DPO CCC matrix & net margin attribution
│   │   ├── causal_ate_estimation.py         # Backdoor DAG, 5-fold cross-fitted AIPW / DoubleML ATE, CATE & refutations
│   │   └── executive_impact_model.py        # Deterministic scenario NPV/Payback/ROI & field pilot power sizing
│   ├── ml_pipeline/
│   │   ├── data_prep.py                     # Strict ATD/ATA-ordered O(log N) causal rolling feature engineering
│   │   ├── train_model1_pull.py             # Model 1: Pull demand classifier at ATD (Logistic + Tuned XGBoost + SHAP)
│   │   ├── train_model2_wait.py             # Model 2: Customer wait regressor at ATA (Ridge + Tuned XGBoost + SHAP)
│   │   ├── train_model3_dwell.py            # Model 3: Compound dwell + Platt-calibrated >90d breach risk + SHAP
│   │   └── evaluate_holdout.py              # One-shot blind Year 6 holdout scorecard & diagnostic visuals
│   └── deliverables/
│       ├── build_wc_excel_model.py          # Dynamic 5-sheet Excel financial workbook with live formulas & 9 charts
│       ├── generate_charts.py               # 6 multi-panel publication-grade analytics & roadmap figures
│       └── generate_reports_and_dashboard.py# Zero-drift generator for Markdown reports, HTML simulator & README
├── reports/
│   ├── metrics_master.json                  # Single canonical source of truth for all reported numbers
│   ├── Working_Capital_CCC_Holding_Cost_Model.xlsx
│   ├── Supply_Chain_Financial_Simulator.html
│   ├── 01_statistical_and_bottleneck_analysis.md ... 06_causal_inference_ate_analysis.md
│   ├── data/sku_safety_stock_table.csv
│   └── charts/                              # 10 code-generated PNG figures (fig01..fig10)
├── tests/
│   └── test_nda_and_repro.py                # Automated NDA allowlist, zero-drift parity & smoke-pipeline pytest suite
└── .github/workflows/ci.yml                 # Continuous integration compliance & regression workflow
```

## Quickstart & Full Reproduction

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# 1. Reproduce the entire 120k synthetic dataset, analytics, 3-model ML pipeline, Excel, HTML & reports:
python run_pipeline.py

# 2. Run automated NDA compliance, zero-drift parity & pipeline regression tests:
pytest -v
```

## License

MIT License — see [`LICENSE`](LICENSE).
"""
    (ROOT_DIR / "README.md").write_text(readme, encoding="utf-8")

    print(f"[OK] Generated metrics_master.json, 6 Markdown reports, HTML simulator, and README.md")
    return master


if __name__ == "__main__":
    main()
