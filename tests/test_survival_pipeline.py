"""Unit tests for censoring targets, leakage-free preprocessing, survival curves, and LTV math."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.data import (
    DURATION_COL,
    EVENT_COL,
    MIN_DURATION_MONTHS,
    make_structured_survival_target,
    prepare_survival_dataframe,
)
from src.evaluate import compute_c_index
from src.features import build_survival_preprocessor, transform_to_dataframe
from src.ltv import (
    compute_customer_ltv_segments,
    integrate_expected_ltv,
    summarize_ltv_segments,
)
from src.train import (
    predict_risk_scores,
    predict_survival_matrix,
    train_all_models,
)


def _make_synthetic_telco_df(n_rows: int = 240, seed: int = 42) -> pd.DataFrame:
    """Create a realistic right-censored synthetic Telco dataset for fast offline testing."""
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n_rows):
        contract = rng.choice(["Month-to-month", "One year", "Two year"], p=[0.5, 0.25, 0.25])
        internet = rng.choice(["Fiber optic", "DSL", "No"], p=[0.45, 0.35, 0.20])
        payment = rng.choice(
            [
                "Electronic check",
                "Mailed check",
                "Bank transfer (automatic)",
                "Credit card (automatic)",
            ]
        )

        # True hazard driver: month-to-month + fiber + electronic check churn much faster
        base_rate = (
            0.08 if contract == "Month-to-month" else (0.02 if contract == "One year" else 0.008)
        )
        if internet == "Fiber optic":
            base_rate *= 1.8
        if payment == "Electronic check":
            base_rate *= 1.5

        true_event_time = rng.exponential(scale=1.0 / base_rate)
        censor_time = rng.uniform(12.0, 72.0)
        observed_time = max(1, int(round(min(true_event_time, censor_time))))
        churned = "Yes" if true_event_time <= censor_time else "No"
        monthly = round(
            float(rng.uniform(75, 110) if internet == "Fiber optic" else rng.uniform(25, 70)), 2
        )

        rows.append(
            {
                "customerID": f"CUST-{i:04d}",
                "gender": rng.choice(["Male", "Female"]),
                "SeniorCitizen": int(rng.choice([0, 1], p=[0.8, 0.2])),
                "Partner": "Yes" if contract != "Month-to-month" else "No",
                "Dependents": rng.choice(["Yes", "No"]),
                "tenure": observed_time,
                "PhoneService": "Yes",
                "MultipleLines": rng.choice(["Yes", "No"]),
                "InternetService": internet,
                "OnlineSecurity": "No internet service"
                if internet == "No"
                else rng.choice(["Yes", "No"]),
                "OnlineBackup": "No internet service"
                if internet == "No"
                else rng.choice(["Yes", "No"]),
                "DeviceProtection": "No internet service"
                if internet == "No"
                else rng.choice(["Yes", "No"]),
                "TechSupport": "No internet service"
                if internet == "No"
                else rng.choice(["Yes", "No"]),
                "StreamingTV": "No internet service"
                if internet == "No"
                else rng.choice(["Yes", "No"]),
                "StreamingMovies": "No internet service"
                if internet == "No"
                else rng.choice(["Yes", "No"]),
                "Contract": contract,
                "PaperlessBilling": rng.choice(["Yes", "No"]),
                "PaymentMethod": payment,
                "MonthlyCharges": monthly,
                "TotalCharges": str(round(observed_time * monthly, 2)),
                "Churn": churned,
            }
        )
    return pd.DataFrame(rows)


def test_prepare_survival_dataframe_censoring_and_duration_floor() -> None:
    raw = _make_synthetic_telco_df(n_rows=4)
    # Inject tenure == 0 with blank TotalCharges AND a duplicate customerID
    raw.loc[0, "tenure"] = 0
    raw.loc[0, "TotalCharges"] = "   "
    raw.loc[0, "Churn"] = "No"
    raw.loc[1, "Churn"] = "Yes"
    raw = pd.concat([raw, raw.iloc[[0]]], ignore_index=True)

    prepared = prepare_survival_dataframe(raw)

    assert len(prepared) == 4
    assert "customerID" not in prepared.columns
    assert prepared.loc[0, DURATION_COL] == MIN_DURATION_MONTHS
    assert prepared.loc[0, EVENT_COL] == 0
    assert prepared.loc[1, EVENT_COL] == 1
    assert prepared.loc[0, "TotalCharges"] == 0.0
    assert (prepared[DURATION_COL] > 0).all()


def test_make_structured_survival_target_schema() -> None:
    arr = make_structured_survival_target(durations=[5.0, 12.0, 24.0], events=[1, 0, 1])
    assert arr.dtype.names == ("event", "duration")
    assert arr["event"].tolist() == [True, False, True]
    assert arr["duration"].tolist() == [5.0, 12.0, 24.0]


def test_survival_preprocessor_excludes_leakage_columns_and_has_no_nans() -> None:
    df = prepare_survival_dataframe(_make_synthetic_telco_df(n_rows=40))
    train_df, test_df = df.iloc[:30], df.iloc[30:]

    prep = build_survival_preprocessor()
    prep.fit(train_df)
    X_test = transform_to_dataframe(prep, test_df)

    assert not X_test.isna().any().any()
    forbidden = ("TotalCharges", "tenure", "duration", "event", "Churn")
    for col in X_test.columns:
        assert not any(bad in col for bad in forbidden), f"Leakage column found: {col}"
    assert "num_addon_services" in X_test.columns
    assert not any("No internet service" in col for col in X_test.columns)


def test_models_achieve_c_index_above_075_and_monotonic_survival_curves() -> None:
    df = prepare_survival_dataframe(_make_synthetic_telco_df(n_rows=260, seed=7))
    train_df = df.iloc[:190].reset_index(drop=True)
    test_df = df.iloc[190:].reset_index(drop=True)

    bundle = train_all_models(train_df, random_state=42)
    X_test = transform_to_dataframe(bundle.preprocessor, test_df)
    times = np.arange(1.0, 49.0, 1.0)

    for kind, model in [
        ("coxph", bundle.coxph),
        ("weibull_aft", bundle.weibull_aft),
        ("gbsa", bundle.gbsa),
    ]:
        risks = predict_risk_scores(model, kind, X_test)  # type: ignore[arg-type]
        c_idx = compute_c_index(test_df[DURATION_COL], test_df[EVENT_COL], risks)
        assert c_idx > 0.75, f"{kind} C-index too low: {c_idx}"

        surv_mat = predict_survival_matrix(model, kind, X_test, times)  # type: ignore[arg-type]
        assert surv_mat.shape == (len(test_df), len(times))
        assert np.all(surv_mat >= 0.0) and np.all(surv_mat <= 1.0)
        # Strictly monotonically non-increasing: S(t1) >= S(t2) for all t1 < t2
        diffs = np.diff(surv_mat, axis=1)
        assert np.all(diffs <= 1e-12), f"{kind} produced non-monotonic survival curve"


def test_integrate_expected_ltv_math_exact() -> None:
    times = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0])

    # Case 1: 100% survival over 10 months at $50/month => 10.0 months, $500.00
    months_const, ltv_const = integrate_expected_ltv(
        survival_curve=np.ones_like(times), times=times, monthly_charges=50.0
    )
    assert months_const == 10.0
    assert ltv_const == 500.0

    # Case 2: Linear decay from S(0)=1.0 to S(10)=0.0 => area = 5.0 months, $100/mo => $500.00
    linear_surv = 1.0 - (times / 10.0)
    months_lin, ltv_lin = integrate_expected_ltv(
        survival_curve=linear_surv, times=times, monthly_charges=100.0
    )
    assert months_lin == 5.0
    assert ltv_lin == 500.0


def test_compute_customer_ltv_segments_assigns_all_three_tiers() -> None:
    times = np.arange(1.0, 61.0, 1.0)
    test_df = pd.DataFrame(
        {
            "Contract": ["Month-to-month", "Month-to-month", "Two year"],
            "InternetService": ["Fiber optic", "DSL", "DSL"],
            "PaymentMethod": ["Electronic check", "Mailed check", "Credit card (automatic)"],
            "MonthlyCharges": [105.0, 40.0, 75.0],
            "duration": [5.0, 6.0, 48.0],
            "event": [1, 1, 0],
        }
    )
    # 2 high-risk customers (S(12)=0.40 -> 60% risk) with contrasting bills, 1 loyal (S(12)=0.92)
    surv_matrix = np.vstack(
        [
            np.exp(-0.075 * times),  # High Risk + High Monthly Bill -> High Risk / High LTV
            np.exp(-0.075 * times),  # High Risk + Low Monthly Bill -> High Risk / Low LTV
            np.exp(-0.007 * times),  # Low Risk -> Loyal
        ]
    )

    ltv_df = compute_customer_ltv_segments(
        test_df, surv_matrix, times, high_risk_12m_threshold=0.35
    )
    assert set(ltv_df["retention_tier"]) == {"High Risk / High LTV", "High Risk / Low LTV", "Loyal"}

    summary = summarize_ltv_segments(ltv_df)
    assert len(summary) == 3
    assert sum(row["customers"] for row in summary) == 3
