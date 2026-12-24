# 03. SKU-Level Safety Stock, ABC-XYZ Segmentation & Color Risk-Pooling Audit

> **Simulation Disclosure:** Trailing 12-month active demand window (`2006-06-30` to `2007-06-29`) evaluated across `200` stylized synthetic SKUs (`180` active, `20` dormant with open SOH). Full SKU-level output table: [`reports/data/sku_safety_stock_table.csv`](data/sku_safety_stock_table.csv).

## 1. Portfolio Safety Stock & Imbalance Summary

- **Total Open SOH:** `5,367` units (`EUR 98.13M`) vs. **ABC-XYZ Policy Recommended Safety Stock:** `974` units (`EUR 17.95M`).
- **Simultaneous Overstock & Stockout Imbalance:** `159` overstocked SKUs + `20` dormant SKUs tie up **`4,389` excess units (`EUR 79.99M`)**, while `11` active SKUs face a safety-stock deficit of **`246` units (`EUR 4.40M`)**.
- **Parametric vs. Empirical Bootstrap Validation (1,500 draws):** Pearson `r = 0.9994`, Spearman `rho = 0.9721` (Uniform 95% Parametric `1,013` u vs. Empirical Bootstrap `1,102` u).
- **DDLT Variance Attribution:** Replenishment lead-time volatility accounts for `42.6%` of COGS-weighted demand-during-lead-time variance.
- **Color Postponement / Risk-Pooling Opportunity:** Pooling safety stock across `20` multi-color model families lowers required 95% buffers from `928` units to `685` units — a **`26.2%` (`-243` units)** buffer reduction.

## 2. Inventory Health Breakdown

| Stock Status | SKUs | 12M Demand | Policy SS | Actual SOH | SOH Capital | Excess Units | Deficit Units |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1. Understocked (SOH < SS) | 11 | 5,940 | 382 | 136 | EUR 2.48M | 0 | 246 |
| 2. Optimal Buffer (SS <= SOH <= Max) | 10 | 1,240 | 99 | 116 | EUR 2.26M | 0 | 0 |
| 3. Overstocked (SOH > SS + 14d Cycle) | 159 | 3,958 | 493 | 4,876 | EUR 89.07M | 4,150 | 0 |
| 4. Dormant SOH (0 Demand 12M) | 20 | 0 | 0 | 239 | EUR 4.32M | 239 | 0 |

![SKU Safety Stock Audit and Risk Pooling](charts/fig05_safety_stock_audit.png)
