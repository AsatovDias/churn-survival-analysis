"""Survival model evaluation: Concordance Index, 5-fold CV, IBS, and diagnostic plots."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from lifelines import CoxPHFitter
from sklearn.model_selection import StratifiedKFold
from sksurv.metrics import brier_score, concordance_index_censored, integrated_brier_score

from src.data import DURATION_COL, EVENT_COL, make_structured_survival_target
from src.features import build_survival_preprocessor, transform_to_dataframe
from src.train import (
    ModelKind,
    SurvivalModelBundle,
    fit_coxph,
    fit_gbsa,
    fit_weibull_aft,
    predict_risk_scores,
    predict_survival_matrix,
)

matplotlib.use("Agg")

logger = logging.getLogger(__name__)

MODEL_LABELS: dict[ModelKind, str] = {
    "coxph": "Cox Proportional Hazards",
    "weibull_aft": "Weibull AFT",
    "gbsa": "Gradient Boosted Survival",
}


def compute_c_index(
    durations: np.ndarray | pd.Series,
    events: np.ndarray | pd.Series,
    risk_scores: np.ndarray,
) -> float:
    """Compute Harrell's Concordance Index (C-index) handling right-censored observations."""
    c_idx = concordance_index_censored(
        np.asarray(events, dtype=bool),
        np.asarray(durations, dtype=float),
        np.asarray(risk_scores, dtype=float),
    )[0]
    return round(float(c_idx), 4)


def compute_brier_metrics(
    y_train_struct: np.ndarray,
    y_test_struct: np.ndarray,
    surv_matrix: np.ndarray,
    times: np.ndarray,
) -> tuple[float, np.ndarray, np.ndarray]:
    """Compute time-dependent Brier score curve and Integrated Brier Score (IBS)."""
    eval_times, brier_vals = brier_score(y_train_struct, y_test_struct, surv_matrix, times)
    ibs = float(integrated_brier_score(y_train_struct, y_test_struct, surv_matrix, times))
    return round(ibs, 4), np.asarray(eval_times, dtype=float), np.asarray(brier_vals, dtype=float)


def cross_validate_models(
    train_df: pd.DataFrame,
    n_splits: int = 5,
    random_state: int = 42,
) -> dict[ModelKind, dict[str, float]]:
    """Run stratified 5-fold CV (fitting scalers/encoders inside each fold) for C-index."""
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    scores: dict[ModelKind, list[float]] = {"coxph": [], "weibull_aft": [], "gbsa": []}

    events_all = train_df[EVENT_COL].to_numpy(dtype=int)

    for fold_idx, (tr_idx, val_idx) in enumerate(skf.split(train_df, events_all), start=1):
        tr_fold = train_df.iloc[tr_idx]
        val_fold = train_df.iloc[val_idx]

        # Fit preprocessor strictly inside the fold to guarantee zero leakage
        prep = build_survival_preprocessor()
        prep.fit(tr_fold)
        X_tr = transform_to_dataframe(prep, tr_fold)
        X_val = transform_to_dataframe(prep, val_fold)

        d_tr, e_tr = tr_fold[DURATION_COL], tr_fold[EVENT_COL]
        d_val, e_val = val_fold[DURATION_COL], val_fold[EVENT_COL]

        models: dict[ModelKind, Any] = {
            "coxph": fit_coxph(X_tr, d_tr, e_tr),
            "weibull_aft": fit_weibull_aft(X_tr, d_tr, e_tr),
            "gbsa": fit_gbsa(X_tr, d_tr, e_tr, random_state=random_state + fold_idx),
        }

        for kind, model in models.items():
            risks = predict_risk_scores(model, kind, X_val)
            scores[kind].append(compute_c_index(d_val, e_val, risks))

    return {
        kind: {
            "mean": round(float(np.mean(vals)), 4),
            "std": round(float(np.std(vals)), 4),
        }
        for kind, vals in scores.items()
    }


def _clean_feature_label(raw_name: str) -> str:
    """Turn encoded column names like `Contract_Two year` into readable plot labels."""
    if "_" in raw_name and raw_name[0].isupper():
        return raw_name.replace("_", ": ", 1)
    return raw_name.replace("_", " ").title()


def plot_cox_hazard_ratios(
    cox_model: CoxPHFitter,
    output_path: Path = Path("assets/cox_hazard_ratios.png"),
    top_n: int = 12,
) -> list[dict[str, Any]]:
    """Plot a publication-quality forest plot of top CoxPH Hazard Ratios with 95% CI."""
    sns.set_theme(style="whitegrid", context="notebook")
    output_path.parent.mkdir(parents=True, exist_ok=True)

    summary = cox_model.summary.copy()
    summary["abs_log_hr"] = summary["coef"].abs()
    top_df = summary.sort_values("abs_log_hr", ascending=False).head(top_n)
    top_df = top_df.sort_values("exp(coef)", ascending=True)

    labels = [_clean_feature_label(str(idx)) for idx in top_df.index]
    hrs = top_df["exp(coef)"].to_numpy(dtype=float)
    ci_low = top_df["exp(coef) lower 95%"].to_numpy(dtype=float)
    ci_high = top_df["exp(coef) upper 95%"].to_numpy(dtype=float)
    colors = ["#2ca02c" if hr < 1.0 else "#d62728" for hr in hrs]

    fig, ax = plt.subplots(figsize=(10.5, 6.2))
    y_pos = np.arange(len(labels))

    for idx in range(len(labels)):
        ax.errorbar(
            x=hrs[idx],
            y=y_pos[idx],
            xerr=[[max(0.0, hrs[idx] - ci_low[idx])], [max(0.0, ci_high[idx] - hrs[idx])]],
            fmt="o",
            color=colors[idx],
            ecolor=colors[idx],
            elinewidth=2.0,
            capsize=4,
            markersize=7.5,
        )
        ax.text(
            ci_high[idx] * 1.04,
            y_pos[idx],
            f"HR = {hrs[idx]:.2f}",
            va="center",
            fontsize=8.8,
            color="#222222",
            fontweight="bold",
        )

    ax.axvline(1.0, color="#333333", linestyle="--", linewidth=1.3)
    ax.set_xscale("log")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels, fontsize=9.8)
    ax.set_xlabel("Hazard Ratio  exp(β)  [Log Scale, 95% CI]", fontsize=11)
    ax.set_title(
        "Cox Proportional Hazards: Top Protective (HR < 1) vs. Risk-Increasing (HR > 1) Drivers",
        fontsize=12.5,
        fontweight="bold",
        pad=14,
    )
    ax.text(
        0.55,
        0.04,
        "Green (HR < 1.0): Reduces churn hazard (protective)\n"
        "Red (HR > 1.0): Accelerates churn hazard (risk driver)",
        transform=ax.transAxes,
        fontsize=9.0,
        bbox={"boxstyle": "round,pad=0.4", "facecolor": "white", "edgecolor": "#cccccc"},
    )
    x_max = float(np.max(ci_high)) * 1.45
    x_min = max(0.05, float(np.min(ci_low)) * 0.72)
    ax.set_xlim(x_min, x_max)

    plt.tight_layout()
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    logger.info("Saved Cox hazard ratio forest plot to %s", output_path)

    return [
        {
            "feature": str(idx),
            "label": _clean_feature_label(str(idx)),
            "hazard_ratio": round(float(row["exp(coef)"]), 4),
            "ci_lower_95": round(float(row["exp(coef) lower 95%"]), 4),
            "ci_upper_95": round(float(row["exp(coef) upper 95%"]), 4),
            "p_value": float(row["p"]),
        }
        for idx, row in top_df.sort_values("abs_log_hr", ascending=False).iterrows()
    ]


def plot_brier_score_over_time(
    times: np.ndarray,
    brier_curves: dict[ModelKind, np.ndarray],
    ibs_scores: dict[ModelKind, float],
    output_path: Path = Path("assets/brier_score_over_time.png"),
) -> None:
    """Plot time-dependent Brier score curves over months 1..60 across all 3 models."""
    sns.set_theme(style="whitegrid", context="notebook")
    output_path.parent.mkdir(parents=True, exist_ok=True)

    palette: dict[ModelKind, str] = {
        "coxph": "#1f77b4",
        "weibull_aft": "#ff7f0e",
        "gbsa": "#2ca02c",
    }

    fig, ax = plt.subplots(figsize=(10.0, 5.6))
    for kind in ("coxph", "weibull_aft", "gbsa"):
        ax.plot(
            times,
            brier_curves[kind],
            label=f"{MODEL_LABELS[kind]} (IBS = {ibs_scores[kind]:.4f})",
            color=palette[kind],
            linewidth=2.3,
        )

    ax.axhline(
        0.25,
        color="#888888",
        linestyle="--",
        linewidth=1.2,
        label="Uninformative Reference (Brier = 0.25)",
    )
    ax.set_title(
        "Time-Dependent Brier Score Across Subscription Horizon (Lower Is Better)",
        fontsize=13,
        fontweight="bold",
        pad=12,
    )
    ax.set_xlabel("Time Horizon (Months)", fontsize=11)
    ax.set_ylabel("Brier Score  BS(t)", fontsize=11)
    ax.set_xlim(float(times[0]), float(times[-1]))
    ax.set_ylim(0.0, 0.28)
    ax.legend(loc="upper left", frameon=True)

    plt.tight_layout()
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    logger.info("Saved Brier score comparison chart to %s", output_path)


def evaluate_all_models(
    bundle: SurvivalModelBundle,
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    assets_dir: Path = Path("assets"),
    n_splits: int = 5,
    random_state: int = 42,
) -> tuple[dict[str, Any], dict[ModelKind, np.ndarray], np.ndarray]:
    """Evaluate CoxPH, Weibull AFT, and GBSA on 5-fold CV and holdout test set."""
    X_test_df = transform_to_dataframe(bundle.preprocessor, test_df)
    y_train_struct = make_structured_survival_target(train_df[DURATION_COL], train_df[EVENT_COL])
    y_test_struct = make_structured_survival_target(test_df[DURATION_COL], test_df[EVENT_COL])

    # Time grid strictly inside test follow-up bounds (1..60 months) for sksurv IBS
    max_valid_time = min(60.0, float(test_df[DURATION_COL].max()) - 1.0)
    min_valid_time = max(1.0, float(test_df[DURATION_COL].min()) + 0.5)
    eval_times = np.arange(np.ceil(min_valid_time), np.floor(max_valid_time) + 1.0, 1.0)

    cv_results = cross_validate_models(train_df, n_splits=n_splits, random_state=random_state)

    models_map: dict[ModelKind, Any] = {
        "coxph": bundle.coxph,
        "weibull_aft": bundle.weibull_aft,
        "gbsa": bundle.gbsa,
    }

    model_metrics: dict[str, Any] = {}
    surv_matrices: dict[ModelKind, np.ndarray] = {}
    brier_curves: dict[ModelKind, np.ndarray] = {}
    ibs_scores: dict[ModelKind, float] = {}

    for kind, model in models_map.items():
        risk_scores = predict_risk_scores(model, kind, X_test_df)
        test_c_idx = compute_c_index(test_df[DURATION_COL], test_df[EVENT_COL], risk_scores)

        surv_mat = predict_survival_matrix(model, kind, X_test_df, eval_times)
        ibs, brier_t, brier_vals = compute_brier_metrics(
            y_train_struct, y_test_struct, surv_mat, eval_times
        )

        surv_matrices[kind] = surv_mat
        brier_curves[kind] = brier_vals
        ibs_scores[kind] = ibs

        model_metrics[kind] = {
            "name": MODEL_LABELS[kind],
            "test_c_index": test_c_idx,
            "cv_5fold_c_index_mean": cv_results[kind]["mean"],
            "cv_5fold_c_index_std": cv_results[kind]["std"],
            "integrated_brier_score": ibs,
        }

    top_hazard_ratios = plot_cox_hazard_ratios(
        bundle.coxph,
        output_path=assets_dir / "cox_hazard_ratios.png",
    )
    plot_brier_score_over_time(
        times=eval_times,
        brier_curves=brier_curves,
        ibs_scores=ibs_scores,
        output_path=assets_dir / "brier_score_over_time.png",
    )

    best_model_kind: ModelKind = max(
        ("coxph", "weibull_aft", "gbsa"),
        key=lambda k: model_metrics[k]["test_c_index"],
    )

    summary = {
        "best_model_by_test_c_index": best_model_kind,
        "eval_horizon_months": [float(eval_times[0]), float(eval_times[-1])],
        "models": model_metrics,
        "cox_top_hazard_ratios": top_hazard_ratios,
    }
    return summary, surv_matrices, eval_times
