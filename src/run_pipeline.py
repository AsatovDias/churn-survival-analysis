"""Single-command reproducible survival analysis pipeline: EDA -> Models -> LTV -> README."""

from __future__ import annotations

import argparse
import json
import logging
import re
from pathlib import Path
from typing import Any

from sklearn.model_selection import train_test_split

from src.data import DEFAULT_RAW_PATH, DURATION_COL, EVENT_COL, load_survival_data
from src.eda_survival import run_exploratory_survival_analysis
from src.evaluate import evaluate_all_models
from src.ltv import (
    compute_customer_ltv_segments,
    plot_individual_survival_curves,
    summarize_ltv_segments,
)
from src.train import train_all_models

logger = logging.getLogger(__name__)

RESULTS_PATH = Path("results/metrics.json")
ASSETS_DIR = Path("assets")
README_PATH = Path("README.md")

MODEL_TABLE_START = "<!-- SURVIVAL_MODELS_START -->"
MODEL_TABLE_END = "<!-- SURVIVAL_MODELS_END -->"
LTV_TABLE_START = "<!-- LTV_SEGMENTS_START -->"
LTV_TABLE_END = "<!-- LTV_SEGMENTS_END -->"


def format_model_comparison_table(models_dict: dict[str, Any]) -> str:
    """Render Markdown comparison table for CoxPH, Weibull AFT, and Gradient Boosted Survival."""
    header = (
        "| Model | Test C-Index | 5-Fold CV C-Index (Mean ± Std) | Integrated Brier Score (1–60m) |"
    )
    lines = [
        header,
        "| :--- | :---: | :---: | :---: |",
    ]
    best_c = max(m["test_c_index"] for m in models_dict.values())
    best_ibs = min(m["integrated_brier_score"] for m in models_dict.values())

    for kind in ("coxph", "weibull_aft", "gbsa"):
        m = models_dict[kind]
        c_str = (
            f"**{m['test_c_index']:.4f}**"
            if m["test_c_index"] == best_c
            else f"{m['test_c_index']:.4f}"
        )
        ibs_str = (
            f"**{m['integrated_brier_score']:.4f}**"
            if m["integrated_brier_score"] == best_ibs
            else f"{m['integrated_brier_score']:.4f}"
        )
        cv_str = f"{m['cv_5fold_c_index_mean']:.4f} ± {m['cv_5fold_c_index_std']:.4f}"
        lines.append(f"| **{m['name']}** | {c_str} | {cv_str} | {ibs_str} |")

    return "\n".join(lines)


def format_ltv_segments_table(segments: list[dict[str, Any]]) -> str:
    """Render Markdown retention tier table with Expected 60-Month LTV."""
    lines = [
        (
            "| Retention Tier | Test Customers | Mean 12m Churn Risk | "
            "Mean Monthly Bill | Mean Expected LTV (60m) | Total LTV at Stake |"
        ),
        "| :--- | :---: | :---: | :---: | :---: | :---: |",
    ]
    for s in segments:
        lines.append(
            f"| **{s['tier']}** | {s['customers']} ({s['pct_of_base']:.1f}%) | "
            f"{s['mean_12m_churn_risk']:.1f}% | ${s['mean_monthly_charges']:.2f} | "
            f"${s['mean_expected_ltv_60m']:,.2f} | **${s['total_expected_ltv_60m']:,.0f}** |"
        )
    return "\n".join(lines)


def _replace_marker_block(text: str, start: str, end: str, body: str) -> str:
    pattern = re.compile(rf"{re.escape(start)}.*?{re.escape(end)}", flags=re.DOTALL)
    if not pattern.search(text):
        return text
    return pattern.sub(f"{start}\n{body}\n{end}", text, count=1)


def update_readme(results: dict[str, Any], readme_path: Path = README_PATH) -> bool:
    """Inject real survival model metrics and LTV tier tables into README.md."""
    if not readme_path.exists():
        return False
    content = readme_path.read_text(encoding="utf-8")
    content = _replace_marker_block(
        content,
        MODEL_TABLE_START,
        MODEL_TABLE_END,
        format_model_comparison_table(results["evaluation"]["models"]),
    )
    content = _replace_marker_block(
        content,
        LTV_TABLE_START,
        LTV_TABLE_END,
        format_ltv_segments_table(results["business_ltv"]["retention_tiers"]),
    )
    readme_path.write_text(content, encoding="utf-8")
    return True


def run_full_pipeline(
    raw_path: Path = DEFAULT_RAW_PATH,
    assets_dir: Path = ASSETS_DIR,
    results_path: Path = RESULTS_PATH,
    readme_path: Path = README_PATH,
    should_update_readme: bool = True,
) -> dict[str, Any]:
    """Execute end-to-end survival analysis pipeline and export charts + JSON metrics."""
    df = load_survival_data(raw_path=raw_path)
    logger.info(
        "Loaded survival dataset: %d subscribers | Observed churn=%.2f%% | Right-censored=%.2f%%",
        len(df),
        df[EVENT_COL].mean() * 100.0,
        (1.0 - df[EVENT_COL].mean()) * 100.0,
    )

    # 1. Exploratory Survival Analysis (Kaplan-Meier + Log-Rank tests)
    eda_summary = run_exploratory_survival_analysis(df=df, assets_dir=assets_dir)

    # 2. Clean 80/20 Train/Test split stratified by event indicator E before any preprocessing
    train_df, test_df = train_test_split(
        df,
        test_size=0.20,
        stratify=df[EVENT_COL],
        random_state=42,
    )

    # 3. Fit CoxPH, Weibull AFT, and Gradient Boosted Survival
    bundle = train_all_models(train_df=train_df, random_state=42)

    # 4. Evaluate C-Index, 5-Fold CV C-Index, Integrated Brier Score & Diagnostic Charts
    eval_summary, surv_matrices, eval_times = evaluate_all_models(
        bundle=bundle,
        train_df=train_df,
        test_df=test_df,
        assets_dir=assets_dir,
    )

    # 5. Business LTV Estimation using the top-performing survival model
    best_kind = eval_summary["best_model_by_test_c_index"]
    best_surv_matrix = surv_matrices[best_kind]
    ltv_df = compute_customer_ltv_segments(
        test_df=test_df,
        surv_matrix=best_surv_matrix,
        times=eval_times,
    )
    ltv_tiers = summarize_ltv_segments(ltv_df)
    sample_profiles = plot_individual_survival_curves(
        ltv_df=ltv_df,
        surv_matrix=best_surv_matrix,
        times=eval_times,
        output_path=assets_dir / "individual_survival_curves.png",
    )

    results: dict[str, Any] = {
        "dataset": {
            "total_subscribers": int(len(df)),
            "train_subscribers": int(len(train_df)),
            "test_subscribers": int(len(test_df)),
            "observed_churn_events": int(df[EVENT_COL].sum()),
            "right_censored_active": int((df[EVENT_COL] == 0).sum()),
            "event_rate": round(float(df[EVENT_COL].mean()), 4),
            "median_observed_tenure_months": round(float(df[DURATION_COL].median()), 1),
        },
        "eda_logrank": eda_summary,
        "evaluation": eval_summary,
        "business_ltv": {
            "model_used": best_kind,
            "horizon_months": float(eval_times[-1]),
            "mean_test_expected_ltv_60m": round(float(ltv_df["expected_ltv_60m"].mean()), 2),
            "retention_tiers": ltv_tiers,
            "contrasting_profiles": sample_profiles,
        },
    }

    results_path.parent.mkdir(parents=True, exist_ok=True)
    results_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    logger.info("Saved full survival metrics to %s", results_path)

    if should_update_readme:
        update_readme(results, readme_path=readme_path)

    return results


def main() -> None:
    """CLI entrypoint for `python -m src.run_pipeline`."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    parser = argparse.ArgumentParser(description="Run Churn Survival Analysis pipeline.")
    parser.add_argument(
        "--no-update-readme",
        action="store_true",
        help="Skip injecting generated tables into README.md.",
    )
    args = parser.parse_args()

    results = run_full_pipeline(should_update_readme=not args.no_update_readme)
    print("\n=== Survival Model Comparison (20% Holdout Test & 5-Fold CV) ===\n")
    print(format_model_comparison_table(results["evaluation"]["models"]))
    print("\n=== Customer Retention Tiers by Expected 60-Month LTV ===\n")
    print(format_ltv_segments_table(results["business_ltv"]["retention_tiers"]))


if __name__ == "__main__":
    main()
