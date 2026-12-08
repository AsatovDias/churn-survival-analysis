"""Survival model training: CoxPH, Weibull AFT, and Gradient Boosted Survival."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
import pandas as pd
from lifelines import CoxPHFitter, WeibullAFTFitter
from sklearn.pipeline import Pipeline
from sksurv.ensemble import GradientBoostingSurvivalAnalysis

from src.data import DURATION_COL, EVENT_COL, make_structured_survival_target
from src.features import build_survival_preprocessor, get_feature_names, transform_to_dataframe

ModelKind = Literal["coxph", "weibull_aft", "gbsa"]


@dataclass(slots=True)
class SurvivalModelBundle:
    """Container for fitted preprocessor and the three survival models."""

    preprocessor: Pipeline
    feature_names: list[str]
    coxph: CoxPHFitter
    weibull_aft: WeibullAFTFitter
    gbsa: GradientBoostingSurvivalAnalysis


def fit_coxph(
    X_train_df: pd.DataFrame,
    durations: pd.Series,
    events: pd.Series,
    penalizer: float = 0.1,
) -> CoxPHFitter:
    """Fit a regularized Cox Proportional Hazards baseline model."""
    train_frame = X_train_df.copy()
    train_frame[DURATION_COL] = durations.to_numpy(dtype=float)
    train_frame[EVENT_COL] = events.to_numpy(dtype=int)

    cph = CoxPHFitter(penalizer=penalizer)
    cph.fit(train_frame, duration_col=DURATION_COL, event_col=EVENT_COL)
    return cph


def fit_weibull_aft(
    X_train_df: pd.DataFrame,
    durations: pd.Series,
    events: pd.Series,
    penalizer: float = 0.1,
) -> WeibullAFTFitter:
    """Fit a parametric Weibull Accelerated Failure Time (AFT) model."""
    train_frame = X_train_df.copy()
    train_frame[DURATION_COL] = durations.to_numpy(dtype=float)
    train_frame[EVENT_COL] = events.to_numpy(dtype=int)

    aft = WeibullAFTFitter(penalizer=penalizer)
    aft.fit(train_frame, duration_col=DURATION_COL, event_col=EVENT_COL)
    return aft


def fit_gbsa(
    X_train_df: pd.DataFrame,
    durations: pd.Series,
    events: pd.Series,
    random_state: int = 42,
) -> GradientBoostingSurvivalAnalysis:
    """Fit a non-linear Gradient Boosted Survival Analysis model (scikit-survival)."""
    y_struct = make_structured_survival_target(durations, events)
    gbsa = GradientBoostingSurvivalAnalysis(
        loss="coxph",
        n_estimators=120,
        learning_rate=0.05,
        max_depth=3,
        min_samples_leaf=20,
        subsample=0.8,
        random_state=random_state,
    )
    gbsa.fit(X_train_df.to_numpy(dtype=float), y_struct)
    return gbsa


def predict_risk_scores(
    model: Any,
    model_kind: ModelKind,
    X_df: pd.DataFrame,
) -> np.ndarray:
    """Return higher-is-riskier churn risk scores consistently across all survival models."""
    if model_kind == "coxph":
        return np.asarray(model.predict_partial_hazard(X_df), dtype=float)
    if model_kind == "weibull_aft":
        # Shorter predicted median lifetime => higher churn risk
        medians = np.asarray(model.predict_median(X_df), dtype=float)
        return -medians
    if model_kind == "gbsa":
        return np.asarray(model.predict(X_df.to_numpy(dtype=float)), dtype=float)
    raise ValueError(f"Unsupported model kind: {model_kind}")


def predict_survival_matrix(
    model: Any,
    model_kind: ModelKind,
    X_df: pd.DataFrame,
    times: np.ndarray,
) -> np.ndarray:
    """Return predicted survival probabilities S(t) with shape `(n_samples, len(times))`.

    Guarantees valid probabilities in `[0.0, 1.0]` and monotonically non-increasing curves.
    """
    time_grid = np.asarray(times, dtype=float)

    if model_kind in {"coxph", "weibull_aft"}:
        surv_df = model.predict_survival_function(X_df, times=time_grid)
        matrix = surv_df.T.to_numpy(dtype=float)
    elif model_kind == "gbsa":
        surv_funcs = model.predict_survival_function(X_df.to_numpy(dtype=float))
        matrix = np.vstack([fn(time_grid) for fn in surv_funcs]).astype(float)
    else:
        raise ValueError(f"Unsupported model kind: {model_kind}")

    matrix = np.clip(matrix, 0.0, 1.0)
    # Enforce exact numerical monotonicity S(t1) >= S(t2) for t1 < t2
    matrix = np.minimum.accumulate(matrix, axis=1)
    return matrix


def train_all_models(
    train_df: pd.DataFrame,
    random_state: int = 42,
) -> SurvivalModelBundle:
    """Fit leakage-free preprocessor and all three survival models strictly on `train_df`."""
    preprocessor = build_survival_preprocessor()
    preprocessor.fit(train_df)
    X_train_df = transform_to_dataframe(preprocessor, train_df)
    feature_names = get_feature_names(preprocessor)

    durations = train_df[DURATION_COL]
    events = train_df[EVENT_COL]

    cox_model = fit_coxph(X_train_df, durations, events)
    weibull_model = fit_weibull_aft(X_train_df, durations, events)
    gbsa_model = fit_gbsa(X_train_df, durations, events, random_state=random_state)

    return SurvivalModelBundle(
        preprocessor=preprocessor,
        feature_names=feature_names,
        coxph=cox_model,
        weibull_aft=weibull_model,
        gbsa=gbsa_model,
    )
