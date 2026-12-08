"""Exploratory survival analysis: Kaplan-Meier curves and Log-Rank statistical tests."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from lifelines import KaplanMeierFitter
from lifelines.plotting import add_at_risk_counts
from lifelines.statistics import multivariate_logrank_test

from src.data import DURATION_COL, EVENT_COL

matplotlib.use("Agg")

logger = logging.getLogger(__name__)


def _safe_median(kmf: KaplanMeierFitter) -> float | None:
    """Return finite median survival time in months, or None if >50% survive past max horizon."""
    val = float(kmf.median_survival_time_)
    return round(val, 1) if np.isfinite(val) else None


def run_cohort_logrank_analysis(
    df: pd.DataFrame,
    group_col: str,
) -> dict[str, Any]:
    """Fit Kaplan-Meier per cohort and run a multivariate Log-Rank test."""
    test_result = multivariate_logrank_test(
        event_durations=df[DURATION_COL],
        groups=df[group_col],
        event_observed=df[EVENT_COL],
    )

    cohorts: dict[str, dict[str, Any]] = {}
    for label, group_df in df.groupby(group_col):
        kmf = KaplanMeierFitter()
        kmf.fit(
            durations=group_df[DURATION_COL],
            event_observed=group_df[EVENT_COL],
            label=str(label),
        )
        cohorts[str(label)] = {
            "n_customers": int(len(group_df)),
            "n_events": int(group_df[EVENT_COL].sum()),
            "churn_rate": round(float(group_df[EVENT_COL].mean()), 4),
            "median_survival_months": _safe_median(kmf),
            "survival_at_12m": round(float(kmf.predict(12.0)), 4),
            "survival_at_24m": round(float(kmf.predict(24.0)), 4),
            "survival_at_36m": round(float(kmf.predict(36.0)), 4),
        }

    return {
        "group_column": group_col,
        "logrank_test_statistic": round(float(test_result.test_statistic), 2),
        "p_value": float(test_result.p_value),
        "p_value_formatted": (
            "< 1e-10" if test_result.p_value < 1e-10 else f"{test_result.p_value:.4e}"
        ),
        "statistically_significant_alpha_0_05": bool(test_result.p_value < 0.05),
        "cohorts": cohorts,
    }


def plot_kaplan_meier_contracts(
    df: pd.DataFrame,
    output_path: Path = Path("assets/kaplan_meier_contracts.png"),
) -> dict[str, Any]:
    """Plot publication-quality Kaplan-Meier survival curves by Contract type with 95% CI."""
    sns.set_theme(style="whitegrid", context="notebook")
    output_path.parent.mkdir(parents=True, exist_ok=True)

    contract_order = ["Month-to-month", "One year", "Two year"]
    palette = {
        "Month-to-month": "#d62728",
        "One year": "#1f77b4",
        "Two year": "#2ca02c",
    }

    fig, ax = plt.subplots(figsize=(10.5, 6.5))
    fitters: list[KaplanMeierFitter] = []

    for contract in contract_order:
        sub = df[df["Contract"] == contract]
        kmf = KaplanMeierFitter()
        kmf.fit(
            durations=sub[DURATION_COL],
            event_observed=sub[EVENT_COL],
            label=f"{contract} (n={len(sub):,})",
        )
        kmf.plot_survival_function(
            ax=ax,
            ci_show=True,
            ci_alpha=0.18,
            linewidth=2.4,
            color=palette[contract],
        )
        fitters.append(kmf)

    # Reference median survival line & Month-to-month median annotation
    ax.axhline(0.50, color="#555555", linestyle="--", linewidth=1.1, alpha=0.8)
    m2m_median = _safe_median(fitters[0])
    if m2m_median is not None:
        ax.axvline(m2m_median, color="#d62728", linestyle=":", linewidth=1.3, alpha=0.85)
        ax.annotate(
            f"Month-to-month median\nsurvival: {m2m_median:.0f} months",
            xy=(m2m_median, 0.50),
            xytext=(m2m_median + 6, 0.36),
            fontsize=9.5,
            fontweight="bold",
            color="#a61c1c",
            arrowprops={"arrowstyle": "->", "color": "#a61c1c", "lw": 1.2},
            bbox={"boxstyle": "round,pad=0.35", "facecolor": "#fff5f5", "edgecolor": "#d62728"},
        )

    contract_stats = run_cohort_logrank_analysis(df, "Contract")
    ax.text(
        0.02,
        0.06,
        (
            f"Multivariate Log-Rank Test\n"
            f"χ² = {contract_stats['logrank_test_statistic']:,.1f}, "
            f"p {contract_stats['p_value_formatted']}"
        ),
        transform=ax.transAxes,
        fontsize=9.5,
        bbox={"boxstyle": "round,pad=0.45", "facecolor": "white", "edgecolor": "#cccccc"},
    )

    ax.set_title(
        "Customer Retention Survival Curves by Contract Type (Kaplan-Meier, 95% CI)",
        fontsize=13,
        fontweight="bold",
        pad=14,
    )
    ax.set_xlabel("Subscription Tenure (Months)", fontsize=11)
    ax.set_ylabel("Survival Probability  S(t) = P(Not Churned)", fontsize=11)
    ax.set_xlim(0, 74)
    ax.set_ylim(0.0, 1.04)
    ax.legend(title="Contract Cohort", loc="lower left", bbox_to_anchor=(0.01, 0.22), frameon=True)

    add_at_risk_counts(*fitters, ax=ax, rows_to_show=["At risk"])
    plt.tight_layout()
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    logger.info("Saved Kaplan-Meier contract chart to %s", output_path)

    return contract_stats


def run_exploratory_survival_analysis(
    df: pd.DataFrame,
    assets_dir: Path = Path("assets"),
) -> dict[str, Any]:
    """Run Kaplan-Meier + Log-Rank analysis across Contract, PaymentMethod & InternetService."""
    contract_stats = plot_kaplan_meier_contracts(
        df=df,
        output_path=assets_dir / "kaplan_meier_contracts.png",
    )
    payment_stats = run_cohort_logrank_analysis(df, "PaymentMethod")
    internet_stats = run_cohort_logrank_analysis(df, "InternetService")

    return {
        "contract": contract_stats,
        "payment_method": payment_stats,
        "internet_service": internet_stats,
    }
