# 02. Push vs. Pull Fulfillment Economics & Working Capital (CCC) Analysis

> **Simulation Disclosure:** All metrics are computed directly from the stylized synthetic order-book and vehicle-tracking join (`N = 85,665` matched vehicles across `47,863` unique orders).

## 1. Customer Order Decoupling Point (CODP) Trade-Off

| Fulfillment Strategy | Matched Units | Mean Compound Dwell (DIO) | Mean Customer Wait (Order -> Deliv) | Compound CCC (Base DPO 60 / DSO 30+Lag) | Carrying Cost / Unit (18% p.a.) | Net Economic Margin / Unit |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Pull (Pre-Gate-In)** | 49,974 | 12.12 d | 34.50 d | -13.53 d | EUR 102 | EUR 6,026 |
| **Push (Post-Gate-In)** | 35,691 | 72.33 d | 12.43 d | +46.12 d | EUR 631 | EUR 6,002 |

- **Controlled HC3 OLS Causal Impact of Push vs. Pull** (controlling for hub, powertrain, market region, transshipment, wholesale price, year, and quarter):
  - **Compound Dwell:** `+58.15` days (`t = 158.1`, `p < 0.001`)
  - **Customer Wait Time:** `-22.21` days (`t = -224.4`, `p < 0.001`)
  - **>90-Day Aging Breach Risk (Logit):** `OR = 36.60` (`95% CI [33.59, 39.88]`)
  - **Net Economic Margin After 18% Carrying Cost:** `EUR -391.26 / unit` (`-1.778 pp`, `t = -54.1`)

![Push vs Pull Frontier and Controlled Effects](charts/fig03_push_pull_frontier.png)

## 2. Working Capital Snapshot & Carrying Cost Sensitivity

- **Open Pipeline Working Capital:** `12,031` active units tying up **`EUR 220.41M`** in wholesale COGS (`7,778` physical yard units = `EUR 142.40M`).
- **Baseline Portfolio Compound CCC:** **`+13.00` days** (`Compound DIO 38.89 d + Effective DSO 34.12 d - DPO 60.0 d`).
- **Cumulative Carrying Cost Sensitivity Across Holding Rates:**
  - **12% p.a. (Low):** `EUR 24.03M` (`EUR 228/unit`, `3.41%` of gross margin)
  - **18% p.a. (Base = 8% WACC + 10% Storage/PDI/Obsolescence):** `EUR 36.04M` (`EUR 341/unit`, `5.12%` of gross margin)
  - **24% p.a. (High):** `EUR 48.05M` (`EUR 455/unit`, `6.82%` of gross margin)

![Working Capital Snapshot and Carrying Cost Erosion](charts/fig04_working_capital_ccc.png)
