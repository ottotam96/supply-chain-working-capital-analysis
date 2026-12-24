# 05. Strategic Working-Capital Transformation Roadmap & ROI Analysis

> **Simulation Disclosure:** All baseline operational KPIs come dynamically from the stylized synthetic portfolio (`27,500` units/yr run-rate, wholesale COGS `EUR 17,300`, dealer invoice `EUR 23,700`). Financial terms (`8.0%` WACC, `10.0%` storage/PDI/obsolescence, `30 d` DSO credit, `60 d` DPO, `EUR 2.50M` 3-phase implementation budget) are explicit editable assumptions.

## 1. Deterministic Scenario Comparison

| Metric | Conservative | Base Case | Optimistic |
| :--- | ---: | ---: | ---: |
| Baseline Compound CCC | +13.01 d | +13.01 d | +13.01 d |
| **Projected Compound CCC** | **+3.02 d** | **-21.61 d** | **-44.61 d** |
| Structural Flow Working Capital Freed | EUR 14.63M | **EUR 48.17M** | EUR 78.80M |
| One-Time Excess/Dormant SOH Release | EUR 30.37M | **EUR 53.15M** | EUR 68.34M |
| Annualized Recurring P&L Savings | EUR 2.28M/yr | **EUR 6.07M/yr** | EUR 9.63M/yr |
| **3-Year NPV (@ 8% WACC, 50% Y1 Ramp)** | **EUR 2.32M** | **EUR 10.33M** | **EUR 17.85M** |
| Payback Period | 19.2 mos | **9.9 mos** | 6.2 mos |
| 3-Year ROI | 128% | **507%** | 863% |

## 2. Phased Implementation Plan & Field Pilot Statistical Power

1. **Phase 1 (Days 0-30, EUR 0.25M):** Automated gate-out e-invoicing to cut billing lag (`4.12 d -> 0.50 d`) and immediate liquidation of dormant/overstocked SOH SKUs.
2. **Phase 2 (Days 30-90, EUR 0.85M):** Deploy ATD predictive triage (Models 1 & 3) to pre-allocate high-risk Push vehicles in transit and suppress unnecessary inter-hub transshipments.
3. **Phase 3 (Days 90-180, EUR 1.40M):** Dynamic ABC-XYZ safety stock rebalancing, multi-color postponement pooling, and supply-chain finance (SCF) DPO extension.

**Experimental Power Sizing (`alpha = 0.05` two-sided, `80%` power, per arm):**
- Detect `-10 d` compound dwell reduction (`SD = 57.4 d`): **`n = 518` vehicles/arm** (`-15 d`: `n = 230`/arm)
- Detect `-5 pp` reduction in >90-day aging breach rate: **`n = 679` vehicles/arm**
- Detect `+8 pp` OTIF delivery uplift: **`n = 533` vehicles/arm**
- Detect `-2.0 d` billing lag compression (`SD = 4.3 d`): **`n = 72` vehicles/arm**

![Executive Transformation Roadmap and Sensitivity](charts/fig06_executive_roadmap.png)
