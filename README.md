# ⏳ Customer Churn Survival Analysis & Expected LTV

> **Time-to-Event Subscription Churn Modeling** with right-censoring, Kaplan-Meier & Log-Rank statistical testing, Cox Proportional Hazards, Weibull AFT, Gradient Boosted Survival, Integrated Brier Score evaluation, and survival-integrated **Expected Customer Lifetime Value (LTV)** segmentation.

[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](https://www.python.org/downloads/)
[![lifelines](https://img.shields.io/badge/lifelines-0.29%2B-2ca02c.svg)](https://lifelines.readthedocs.io/)
[![scikit-survival](https://img.shields.io/badge/scikit--survival-0.23%2B-1f77b4.svg)](https://scikit-survival.readthedocs.io/)
[![Ruff](https://img.shields.io/badge/code%20style-ruff-000000.svg)](https://docs.astral.sh/ruff/)

---

## Why Survival Analysis Beats Binary Classification for Churn

Standard churn classifiers predict a single static probability `P(Churn)` and treat an active 3-month subscriber identically to an active 60-month subscriber—ignoring **when** a customer is likely to leave and introducing bias from **right-censored observations** (active subscribers whose future churn date has not yet occurred).

Formulating churn as **Time-to-Event Survival Analysis** solves three critical business problems simultaneously:
1. **Proper Right-Censoring Handling:** Uses both observed churners (`E = 1`) and active retained customers (`E = 0`) without discarding partial observation windows.
2. **Full Retention Trajectories $\hat{S}(t)$:** Predicts each subscriber's probability of staying past *every* future month $t \in [1, 60]$, enabling proactive intervention *before* hazard spikes.
3. **Direct Expected LTV Integration:** Integrates each customer's predicted survival curve multiplied by monthly recurring revenue ($\text{Expected LTV} = \text{MonthlyCharges} \times \int_0^{60} \hat{S}(t)\,dt$) to prioritize retention budget by **dollars at risk**, not just churn probability.

> **Anti-Leakage Note:** In the IBM Telco dataset, `TotalCharges ≈ tenure × MonthlyCharges`. Because `tenure` IS the survival duration target `T`, `TotalCharges` is strictly excluded from all survival models in `src/features.py` (alongside collapsing collinear `"No internet service"` levels) to prevent duration target leakage and guarantee clean hazard ratios.

---

## 1. Exploratory Survival & Log-Rank Statistical Validation

Non-parametric **Kaplan-Meier** curves with 95% confidence bands confirm stark, statistically significant retention differences across contract cohorts (`Multivariate Log-Rank Test`, $p < 10^{-10}$):

![Kaplan-Meier Survival Curves by Contract Type](assets/kaplan_meier_contracts.png)

---

## 2. Survival Model Comparison (CoxPH vs. Weibull AFT vs. Gradient Boosted Survival)

All models were trained on a clean **80/20 stratified split** (preprocessors fit strictly inside training folds) and evaluated with **Harrell's Concordance Index (C-Index)** and **Integrated Brier Score (IBS)** over months 1–60:

<!-- SURVIVAL_MODELS_START -->
| Model | Test C-Index | 5-Fold CV C-Index (Mean ± Std) | Integrated Brier Score (1–60m) |
| :--- | :---: | :---: | :---: |
| **Cox Proportional Hazards** | 0.8475 | 0.8598 ± 0.0032 | 0.0948 |
| **Weibull AFT** | **0.8484** | 0.8608 ± 0.0031 | **0.0922** |
| **Gradient Boosted Survival** | 0.8449 | 0.8529 ± 0.0039 | 0.1034 |
<!-- SURVIVAL_MODELS_END -->

### Time-Dependent Calibration (Brier Score over Horizon)

![Time-Dependent Brier Score Comparison](assets/brier_score_over_time.png)

### Interpretable Risk Drivers (Cox Proportional Hazards Forest Plot)

Hazard Ratios (`HR = exp(β)`) quantify multiplicative churn acceleration (`HR > 1`, red) vs. retention protection (`HR < 1`, green) holding all other covariates constant:

![CoxPH Hazard Ratios](assets/cox_hazard_ratios.png)

---

## 3. Business Application: Survival-Integrated Expected LTV & Retention Tiers

Integrating each holdout customer's predicted survival curve $\hat{S}(t)$ over a 60-month horizon translates survival curves directly into **Expected Customer Lifetime Value** and actionable retention tiers:

<!-- LTV_SEGMENTS_START -->
| Retention Tier | Test Customers | Mean 12m Churn Risk | Mean Monthly Bill | Mean Expected LTV (60m) | Total LTV at Stake |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **High Risk / High LTV** | 103 (7.3%) | 42.1% | $81.41 | $1,647.33 | **$169,675** |
| **High Risk / Low LTV** | 102 (7.2%) | 50.4% | $62.88 | $1,007.73 | **$102,788** |
| **Loyal** | 1204 (85.5%) | 10.6% | $62.71 | $2,928.39 | **$3,525,777** |
<!-- LTV_SEGMENTS_END -->

### Individual Customer Survival Trajectories & Expected LTV

![Individual Survival Curves and Expected LTV](assets/individual_survival_curves.png)

### Key Business Insights & Retention Playbook
- **Contract Lock-In Is the Single Strongest Protective Lever:** Annual and two-year contracts dramatically suppress churn hazard relative to month-to-month plans (`HR << 1.0`). Converting at-risk month-to-month subscribers into 1-year plans with a targeted first-year discount yields far higher ROI than blanket discounts.
- **Prioritize `High Risk / High LTV` First:** Fiber-optic + electronic-check month-to-month subscribers combine high monthly revenue with rapid early churn hazard. Focusing high-touch retention outreach on the `High Risk / High LTV` tier protects the majority of revenue at risk while avoiding wasted spend on `Loyal` subscribers.
- **Bundle Stickiness & Auto-Pay Migration:** Security/tech-support add-ons and automatic payment methods (`Bank transfer` / `Credit card`) consistently reduce churn hazard—making auto-pay incentives and security trial bundles effective, low-cost churn reducers.

---

## Reproduction & Quickstart

Reproduce all statistical tests, models, metrics (`results/metrics.json`), and high-DPI charts (`assets/*.png`) with a single command:

```bash
python -m venv .venv
# Windows (PowerShell):
.venv\Scripts\Activate.ps1
# macOS / Linux:
# source .venv/bin/activate

pip install -r requirements.txt

# Run the complete end-to-end survival analysis pipeline
python -m src.run_pipeline
```

### Run Code Quality Checks & Unit Tests
```bash
ruff check .
ruff format --check .
pytest -v
```

---

## Repository Structure

```text
churn-survival-analysis/
├── .github/workflows/ci.yml      # GitHub Actions: Ruff + Pytest
├── assets/
│   ├── kaplan_meier_contracts.png
│   ├── cox_hazard_ratios.png
│   ├── brier_score_over_time.png
│   └── individual_survival_curves.png
├── results/
│   └── metrics.json              # Log-Rank stats, CV/Test C-index, IBS & LTV tiers
├── src/
│   ├── data.py                   # IBM Telco CSV download, validation & (T, E) targets
│   ├── features.py               # Anti-leakage survival ColumnTransformer & cleaner
│   ├── eda_survival.py           # Kaplan-Meier curves & multivariate Log-Rank tests
│   ├── train.py                  # CoxPH, Weibull AFT & Gradient Boosted Survival
│   ├── evaluate.py               # C-index, 5-fold CV, IBS & diagnostic plots
│   ├── ltv.py                    # Survival curve integration for Expected LTV tiers
│   └── run_pipeline.py           # Single-command reproducible entrypoint
├── tests/
│   └── test_survival_pipeline.py # Pytest suite (censoring, anti-leakage, C-index, LTV)
├── pyproject.toml
└── requirements.txt
```
