# Marketplace Liquidity & Unit Economics

**UrbanRent** is a fictional Brazilian residential rental marketplace (analogous to QuintoAndar).  
This project applies two-sided marketplace economics frameworks to analyze platform health, liquidity, and revenue optimization.

> All data is entirely synthetic and generated programmatically for portfolio purposes. No real company data is used.

---

## Project Overview

| Dimension | Detail |
|-----------|--------|
| **Platform type** | Two-sided rental marketplace (landlords ↔ tenants) |
| **Geography** | 12 Brazilian cities (São Paulo, Rio de Janeiro, Belo Horizonte, Curitiba, etc.) |
| **Time period** | January 2023 – June 2024 (18 months) |
| **Scale** | ~11k listings · 35k tenants · 8.5k transactions · R$21.6M GMV |
| **Take rate** | 7.0–11.5% depending on landlord segment |

---

## Repository Structure

```
marketplace-liquidity-economics/
├── data/
│   └── synthetic/            # Generated CSV files (landlords, listings, tenants, transactions)
├── notebooks/
│   ├── 01_two_sided_unit_economics.ipynb
│   ├── 02_liquidity_analysis.ipynb
│   ├── 03_take_rate_optimization.ipynb
│   └── 04_landlord_cohort_analysis.ipynb
├── scripts/
│   ├── generate_data.py      # Synthetic data generator
│   ├── build_notebooks.py    # Notebook builder (NB01–03)
│   └── build_nb04.py         # Notebook builder (NB04)
├── images/                   # All chart outputs (PNG)
├── requirements.txt
└── README.md
```

---

## Notebooks

### 01 — Two-Sided Unit Economics

**Question:** What are the acquisition costs and lifetime values on each side of the marketplace?

**Key analyses:**
- **Split CAC** by acquisition channel for supply side (landlords) and demand side (tenants)
- **LTV model** accounting for average contract duration, transaction frequency, and take rate
- **Payback period** by landlord segment (Individual / Small Portfolio / Professional)
- **Platform revenue waterfall:** GMV → platform revenue → gross profit → net contribution after CAC

**Key finding:** Organic and referral channels deliver the best LTV/CAC ratio on both sides.  
Agent Partnership has the highest CAC (~R$480) but onboards Professional landlords with higher GMV per transaction.

![Waterfall](images/01_waterfall.png)
![Supply LTV/CAC](images/01_supply_cac_ltv.png)

---

### 02 — Liquidity Analysis

**Question:** Which markets are liquid, which are cold, and what should we do about it?

**Key analyses:**
- **Match rate by region:** transactions / active listings per city
- **Time-to-match distribution:** median, P75, P90 and regional breakdown
- **Supply/Demand ratio:** registered tenants per active listing by region
- **Liquidity heatmap:** match rate by region × property category
- **Cold market matrix:** composite liquidity score to prioritize interventions

**Key finding:** Liquidity is not uniform. São Paulo Centro and Rio Zona Sul are hot (match rate >80%).  
Salvador and Fortaleza are cold with supply surplus — demand campaigns needed, not more listing acquisition.

![Liquidity Heatmap](images/02_liquidity_heatmap.png)
![Cold Market Matrix](images/02_cold_market_matrix.png)

---

### 03 — Take Rate Optimization

**Question:** Is our take rate leaving revenue on the table, or risking landlord defection?

**Key analyses:**
- **Current take rate distribution** by landlord segment
- **Elasticity model:** revenue as a function of take rate, with segment-specific elasticities (ε = -0.8 to -1.8)
- **Revenue-maximizing take rate** per segment using the arc elasticity framework
- **Sensitivity analysis:** how the optimal rate shifts across elasticity assumptions
- **Implementation roadmap:** A/B test design to measure real-world elasticity before full rollout

**Key finding:** Individual landlords can absorb a ~1pp take rate increase; Professional landlords  
are price-sensitive and require value-added services to accompany any rate change.  
Expected revenue uplift: **8–15% annualized** at optimal rates.

![Revenue Curves](images/03_revenue_curves.png)
![Recommendation](images/03_recommendation.png)

---

### 04 — Landlord Cohort Analysis

**Question:** Of the landlords who joined in a given month, how many are still active 1, 3, 6, 12 months later — and how much revenue did each cohort generate?

**Key analyses:**
- **Classic cohort retention heatmap:** retention % by entry cohort × months since joining
- **Retention curves by entry quarter:** visualizes improvement (or deterioration) in cohort quality over time
- **Kaplan-Meier survival analysis:** overall and broken down by acquisition channel
- **M1/M3/M6/M12 retention by channel:** Referral vs Organic vs Paid Search vs Agent Partnership
- **Cumulative LTV per landlord:** revenue generated per cohort member from Month 0 to Month 12
- **Supply depth:** average active listings per surviving landlord (engagement quality, not just activity)

**Key finding:** Month-1 retention is the leading indicator for long-term survival. Referral channel outperforms all others at M6. The cumulative LTV curve has a steep early slope (M0–M3) — justifying front-loaded onboarding investment.

![Cohort Heatmap](images/04_cohort_heatmap.png)
![Survival Curves](images/04_survival_curves.png)
![Cumulative LTV](images/04_cumulative_ltv.png)

---

## Setup & Reproduction

```bash
# Install dependencies
pip install -r requirements.txt

# Generate synthetic data
python scripts/generate_data.py

# (Optional) Rebuild notebooks from source
python scripts/build_notebooks.py

# Execute notebooks
jupyter nbconvert --to notebook --execute --inplace notebooks/01_two_sided_unit_economics.ipynb
jupyter nbconvert --to notebook --execute --inplace notebooks/02_liquidity_analysis.ipynb
jupyter nbconvert --to notebook --execute --inplace notebooks/03_take_rate_optimization.ipynb
jupyter nbconvert --to notebook --execute --inplace notebooks/04_landlord_cohort_analysis.ipynb
```

---

## Concepts Demonstrated

| Concept | Notebook |
|---------|----------|
| Two-sided CAC split | 01 |
| LTV by platform side | 01 |
| Payback period modeling | 01 |
| Revenue waterfall | 01 |
| Match rate analysis | 02 |
| Time-to-match distribution | 02 |
| Supply/demand ratio | 02 |
| Cold market identification | 02 |
| Liquidity composite scoring | 02 |
| Take rate elasticity model | 03 |
| Revenue-maximizing pricing | 03 |
| Sensitivity analysis | 03 |
| A/B experiment design for pricing | 03 |
| Cohort retention heatmap | 04 |
| Kaplan-Meier survival analysis | 04 |
| M1/M3/M6/M12 retention by channel | 04 |
| Cumulative LTV per cohort member | 04 |
| Supply depth (listings per surviving landlord) | 04 |

---

## Skills & Tools

`Python` · `pandas` · `numpy` · `matplotlib` · `seaborn` · `scipy` · `Jupyter`  
`Two-sided marketplace economics` · `Unit economics` · `Pricing strategy` · `Causal inference design`
