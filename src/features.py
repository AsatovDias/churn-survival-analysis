"""Leakage-free survival feature engineering and scikit-learn preprocessing pipeline.

Important anti-leakage design:
    `TotalCharges` is intentionally EXCLUDED from the survival feature matrix because
    `TotalCharges ≈ tenure * MonthlyCharges`, which directly leaks the survival duration
    target (`T = tenure`).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

INTERNET_ADDON_COLS: tuple[str, ...] = (
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
)

NUMERIC_FEATURES: list[str] = [
    "MonthlyCharges",
    "num_addon_services",
]

CATEGORICAL_FEATURES: list[str] = [
    "gender",
    "SeniorCitizen",
    "Partner",
    "Dependents",
    "PhoneService",
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "PaperlessBilling",
    "PaymentMethod",
]

# Columns explicitly forbidden from entering survival models to prevent target leakage
LEAKAGE_COLUMNS: tuple[str, ...] = ("TotalCharges", "tenure", "Churn", "duration", "event")


class SurvivalFeatureCleaner(BaseEstimator, TransformerMixin):
    """Stateless transformer preventing duration leakage and collapsing collinear dummy levels.

    Collapsing `"No internet service"` and `"No phone service"` to `"No"` on add-on columns
    eliminates exact multicollinearity with `InternetService == "No"` and `PhoneService == "No"`,
    ensuring CoxPH and Weibull AFT converge reliably with interpretable hazard ratios.
    """

    def fit(self, X: pd.DataFrame, y: pd.Series | None = None) -> SurvivalFeatureCleaner:
        """No-op fit for stateless cleaning."""
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Return cleaned feature DataFrame excluding any duration-leaking columns."""
        df = X.copy()

        # Drop target or duration-leaking columns if accidentally present
        drop_cols = [c for c in LEAKAGE_COLUMNS if c in df.columns]
        if drop_cols:
            df = df.drop(columns=drop_cols)

        # Collapse structurally redundant levels to prevent singular design matrices in CoxPH/AFT
        for col in INTERNET_ADDON_COLS:
            df[col] = df[col].astype(str).str.strip().replace({"No internet service": "No"})
        df["MultipleLines"] = (
            df["MultipleLines"].astype(str).str.strip().replace({"No phone service": "No"})
        )

        # Domain feature: count of active add-on services (stickiness proxy, zero tenure leakage)
        addon_count = np.zeros(len(df), dtype=float)
        for col in INTERNET_ADDON_COLS:
            addon_count += (df[col] == "Yes").astype(float).to_numpy()
        df["num_addon_services"] = addon_count

        df["MonthlyCharges"] = pd.to_numeric(df["MonthlyCharges"], errors="coerce").astype(float)
        df["SeniorCitizen"] = df["SeniorCitizen"].astype(str)

        return df


def build_survival_preprocessor() -> Pipeline:
    """Build a leakage-free Pipeline fit strictly on training data before encoding/scaling."""
    numeric_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "encoder",
                OneHotEncoder(drop="first", handle_unknown="ignore", sparse_output=False),
            ),
        ]
    )

    ct = ColumnTransformer(
        transformers=[
            ("num", numeric_pipe, NUMERIC_FEATURES),
            ("cat", categorical_pipe, CATEGORICAL_FEATURES),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )

    return Pipeline(
        steps=[
            ("cleaner", SurvivalFeatureCleaner()),
            ("column_transformer", ct),
        ]
    )


def get_feature_names(preprocessor: Pipeline) -> list[str]:
    """Return clean transformed column names from a fitted survival preprocessor."""
    ct: ColumnTransformer = preprocessor.named_steps["column_transformer"]
    return [str(name) for name in ct.get_feature_names_out()]


def transform_to_dataframe(preprocessor: Pipeline, X: pd.DataFrame) -> pd.DataFrame:
    """Transform raw features into a labeled DataFrame compatible with lifelines & sksurv."""
    matrix = preprocessor.transform(X)
    cols = get_feature_names(preprocessor)
    return pd.DataFrame(matrix, columns=cols, index=X.index)
