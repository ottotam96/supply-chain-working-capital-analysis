"""Unified End-to-End Pipeline Orchestrator.

Runs every stage of the stylized automotive supply-chain analytics, working-capital
financial modeling, temporal ML pipeline, and deliverable generation from scratch:
  1. Synthetic dataset generation (`synthetic_generator/generate_synthetic_data.py`)
  2. Core analytics (`lead_time_bottlenecks`, `push_pull_analysis`,
     `safety_stock_analysis`, `working_capital_ccc`, `causal_ate_estimation`,
     `executive_impact_model`)
  3. Zero-leakage temporal ML (`data_prep`, `train_model1_pull`, `train_model2_wait`,
     `train_model3_dwell`, `evaluate_holdout`)
  4. Zero-drift deliverables (`build_wc_excel_model`, `generate_charts`,
     `generate_reports_and_dashboard`)
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import subprocess
import sys
import time


ROOT = Path(__file__).resolve().parent


def run_step(title: str, cmd: list[str], env: dict[str, str]) -> None:
    print(f"\n{'=' * 78}\nSTEP: {title}\n{'=' * 78}")
    t0 = time.perf_counter()
    res = subprocess.run(cmd, cwd=str(ROOT), env=env, check=False)
    if res.returncode != 0:
        raise RuntimeError(f"Step failed ({res.returncode}): {' '.join(cmd)}")
    print(f"[DONE] {title} ({time.perf_counter() - t0:.1f}s)")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run full end-to-end synthetic supply chain & ML pipeline.")
    parser.add_argument("--n-vehicles", type=int, default=None, help="Optional vehicle count override (default: config 120,000).")
    parser.add_argument("--seed", type=int, default=None, help="Optional RNG seed override.")
    parser.add_argument("--skip-ml", action="store_true", help="Run analytics & Excel/charts only (skip ML training).")
    args = parser.parse_args()

    t_start = time.perf_counter()
    env = dict(os.environ)
    env["PYTHONPATH"] = str(ROOT) + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    mpl_dir = ROOT / "work" / ".mplconfig"
    mpl_dir.mkdir(parents=True, exist_ok=True)
    env.setdefault("MPLCONFIGDIR", str(mpl_dir))
    py = sys.executable

    gen_cmd = [py, "synthetic_generator/generate_synthetic_data.py"]
    if args.n_vehicles is not None:
        gen_cmd += ["--n-vehicles", str(args.n_vehicles)]
    if args.seed is not None:
        gen_cmd += ["--seed", str(args.seed)]

    steps = [
        ("1. Generate Stylized Synthetic Datasets", gen_cmd),
        ("2. Lead-Time Bottlenecks, Econometrics & Logit", [py, "src/analytics/lead_time_bottlenecks.py"]),
        ("3. Push vs. Pull CODP & Causal Regressions", [py, "src/analytics/push_pull_analysis.py"]),
        ("4. SKU Safety Stock, ABC-XYZ & Risk Pooling", [py, "src/analytics/safety_stock_analysis.py"]),
        ("5. Working Capital, CCC & Carrying Cost Model", [py, "src/analytics/working_capital_ccc.py"]),
        ("6. Formal Causal Inference (AIPW, DoubleML & Refutations)", [py, "src/analytics/causal_ate_estimation.py"]),
        ("7. Executive Transformation ROI & Pilot Power", [py, "src/analytics/executive_impact_model.py"]),
    ]
    if not args.skip_ml:
        steps += [
            ("8. Temporal ML Causal Data Preparation", [py, "src/ml_pipeline/data_prep.py"]),
            ("9. Train Model 1 (Pull Classifier at ATD)", [py, "src/ml_pipeline/train_model1_pull.py"]),
            ("10. Train Model 2 (Customer Wait at ATA)", [py, "src/ml_pipeline/train_model2_wait.py"]),
            ("11. Train Model 3 (Dwell + >90d Breach Risk)", [py, "src/ml_pipeline/train_model3_dwell.py"]),
            ("12. One-Shot Blind Year 6 Holdout Evaluation", [py, "src/ml_pipeline/evaluate_holdout.py"]),
        ]
    steps += [
        ("13. Build Dynamic 5-Sheet Excel Financial Model", [py, "src/deliverables/build_wc_excel_model.py"]),
        ("14. Generate Publication-Grade Analytics Charts", [py, "src/deliverables/generate_charts.py"]),
    ]
    if not args.skip_ml:
        steps.append(
            ("15. Generate Zero-Drift Reports, HTML Simulator & README", [py, "src/deliverables/generate_reports_and_dashboard.py"])
        )

    for title, cmd in steps:
        run_step(title, cmd, env)

    print(f"\n{'=' * 78}\nALL PIPELINE STAGES COMPLETED IN {time.perf_counter() - t_start:.1f}s\n{'=' * 78}")


if __name__ == "__main__":
    main()
