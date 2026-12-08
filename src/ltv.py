"""Expected Customer Lifetime Value (LTV) estimation via survival curve integration."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

matplotlib.use("Agg")

logger = logging.getLogger(__name__)


def integrate_expected_ltv(
    survival_curve: np.ndarray,
    times: np.ndarray,
    monthly_charges: float,
) -> tuple[float, float]:
    """Integrate predicted survival curve S(t) over time to estimate Expected LTV.

    Formula:
        Expected Retained Months = integral_{0}^{H} S(t) dt   (trapezoidal rule)
        Expected LTV ($)         = MonthlyCharges * Expected Retained Months

    Prepends `(t=0, S=1.0)` when `times[0] > 0` so integration starts cleanly at signup.
    """
    t = np.asarray(times, dtype=float)
    s = np.clip(np.asarray(survival_curve, dtype=float), 0.0, 1.0)
    if t[0] > 0.0:
        t = np.concatenate([[0.0], t])
        s = np.concatenate([[1.0], s])

    expected_months = float(np.trapezoid(s, t))
    expected_ltv = expected_months * float(monthly_charges)
    return round(expected_months, 2), round(expected_ltv, 2)


def compute_customer_ltv_segments(
    test_df: pd.DataFrame,
    surv_matrix: np.ndarray,
    times: np.ndarray,
    high_risk_12m_threshold: float = 0.35,
) -> pd.DataFrame:
    """Compute per-customer Expected 60-Month LTV and actionable retention tiers."""
    idx_12m = int(np.argmin(np.abs(times - 12.0)))
    idx_24m = int(np.argmin(np.abs(times - 24.0)))

    expected_months_list: list[float] = []
    expected_ltv_list: list[float] = []

    monthly_arr = test_df["MonthlyCharges"].to_numpy(dtype=float)
    for row_idx in range(len(test_df)):
        months, ltv = integrate_expected_ltv(
            survival_curve=surv_matrix[row_idx],
            times=times,
            monthly_charges=monthly_arr[row_idx],
        )
        expected_months_list.append(months)
        expected_ltv_list.append(ltv)

    result = test_df[
        ["Contract", "InternetService", "PaymentMethod", "MonthlyCharges", "duration", "event"]
    ].copy()
    result = result.reset_index(drop=True)
    result["survival_at_12m"] = np.round(surv_matrix[:, idx_12m], 4)
    result["survival_at_24m"] = np.round(surv_matrix[:, idx_24m], 4)
    result["churn_risk_12m"] = np.round(1.0 - surv_matrix[:, idx_12m], 4)
    result["expected_months_60m"] = expected_months_list
    result["expected_ltv_60m"] = expected_ltv_list

    # Segment at-risk subscribers by median Expected LTV within the high-risk group
    at_risk_mask = result["churn_risk_12m"] >= high_risk_12m_threshold
    if at_risk_mask.any():
        high_risk_median_ltv = float(result.loc[at_risk_mask, "expected_ltv_60m"].median())
    else:
        high_risk_median_ltv = float(result["expected_ltv_60m"].median())

    def _assign_tier(row: pd.Series) -> str:
        if row["churn_risk_12m"] < high_risk_12m_threshold:
            return "Loyal"
        if row["expected_ltv_60m"] >= high_risk_median_ltv:
            return "High Risk / High LTV"
        return "High Risk / Low LTV"

    result["retention_tier"] = result.apply(_assign_tier, axis=1)
    return result


def summarize_ltv_segments(ltv_df: pd.DataFrame) -> list[dict[str, Any]]:
    """Aggregate retention tier counts, risk, and total Expected LTV at stake."""
    tier_order = ["High Risk / High LTV", "High Risk / Low LTV", "Loyal"]
    action_map = {
        "High Risk / High LTV": "Priority 1: Proactive Retention Offer / Dedicated Outreach",
        "High Risk / Low LTV": "Priority 2: Automated Low-Cost Email / Self-Serve Nudge",
        "Loyal": "Priority 3: No Discount Needed (Upsell / Referral Target)",
    }

    summary: list[dict[str, Any]] = []
    for tier in tier_order:
        sub = ltv_df[ltv_df["retention_tier"] == tier]
        if sub.empty:
            continue
        summary.append(
            {
                "tier": tier,
                "customers": int(len(sub)),
                "pct_of_base": round(float(len(sub) / len(ltv_df) * 100.0), 1),
                "mean_monthly_charges": round(float(sub["MonthlyCharges"].mean()), 2),
                "mean_12m_churn_risk": round(float(sub["churn_risk_12m"].mean() * 100.0), 1),
                "mean_expected_ltv_60m": round(float(sub["expected_ltv_60m"].mean()), 2),
                "total_expected_ltv_60m": round(float(sub["expected_ltv_60m"].sum()), 2),
                "recommended_action": action_map[tier],
            }
        )
    return summary


def plot_individual_survival_curves(
    ltv_df: pd.DataFrame,
    surv_matrix: np.ndarray,
    times: np.ndarray,
    output_path: Path = Path("assets/individual_survival_curves.png"),
) -> list[dict[str, Any]]:
    """Plot predicted survival curves S(t) + Expected LTV for 4 contrasting test customers."""
    sns.set_theme(style="whitegrid", context="notebook")
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Pick 4 representative contrasting profiles across the risk spectrum
    ordered_idx = ltv_df["churn_risk_12m"].sort_values(ascending=False).index.to_numpy()
    n = len(ordered_idx)
    chosen_positions = [
        int(ordered_idx[min(2, n - 1)]),  # Highest-risk profile
        int(ordered_idx[int(n * 0.25)]),  # Elevated-risk profile
        int(ordered_idx[int(n * 0.60)]),  # Moderate/stable profile
        int(ordered_idx[max(0, n - 3)]),  # Most loyal profile
    ]

    profile_titles = [
        "Profile A (High Risk)",
        "Profile B (Elevated Risk)",
        "Profile C (Moderate)",
        "Profile D (Loyal)",
    ]
    colors = ["#d62728", "#ff7f0e", "#1f77b4", "#2ca02c"]

    t_plot = np.concatenate([[0.0], times])
    fig, ax = plt.subplots(figsize=(10.5, 6.0))
    selected_profiles: list[dict[str, Any]] = []

    for idx, title, color in zip(chosen_positions, profile_titles, colors, strict=True):
        row = ltv_df.iloc[idx]
        s_plot = np.concatenate([[1.0], surv_matrix[idx]])
        label = (
            f"{title}: {row['Contract']}, {row['InternetService']}, "
            f"\\${row['MonthlyCharges']:.0f}/mo | "
            f"12m Risk={row['churn_risk_12m'] * 100:.0f}% | "
            f"E[LTV]=\\${row['expected_ltv_60m']:,.0f}"
        )
        ax.plot(t_plot, s_plot, label=label, color=color, linewidth=2.4)
        selected_profiles.append(
            {
                "profile": title,
                "contract": str(row["Contract"]),
                "internet_service": str(row["InternetService"]),
                "monthly_charges": float(row["MonthlyCharges"]),
                "churn_risk_12m": float(row["churn_risk_12m"]),
                "expected_ltv_60m": float(row["expected_ltv_60m"]),
                "retention_tier": str(row["retention_tier"]),
            }
        )

    ax.axhline(0.50, color="#666666", linestyle="--", linewidth=1.1, alpha=0.8)
    ax.set_title(
        "Individual Predicted Survival Curves S(t) & Expected 60-Month Customer LTV",
        fontsize=13,
        fontweight="bold",
        pad=14,
    )
    ax.set_xlabel("Subscription Horizon (Months)", fontsize=11)
    ax.set_ylabel("Predicted Survival Probability  S(t)", fontsize=11)
    ax.set_xlim(0, float(times[-1]))
    ax.set_ylim(0.0, 1.04)
    ax.legend(loc="lower left", fontsize=8.8, frameon=True)

    plt.tight_layout()
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    logger.info("Saved individual survival curves chart to %s", output_path)

    return selected_profiles
