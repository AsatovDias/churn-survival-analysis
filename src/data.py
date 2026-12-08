"""Data ingestion, validation, and right-censored survival target formulation."""

from __future__ import annotations

import logging
from pathlib import Path

import httpx
import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

TELCO_CSV_URL = (
    "https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/"
    "master/data/Telco-Customer-Churn.csv"
)
DEFAULT_RAW_PATH = Path("data/raw/telco_churn.csv")

DURATION_COL = "duration"
EVENT_COL = "event"
MIN_DURATION_MONTHS = 0.5

REQUIRED_RAW_COLUMNS: tuple[str, ...] = (
    "gender",
    "SeniorCitizen",
    "Partner",
    "Dependents",
    "tenure",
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
    "MonthlyCharges",
    "TotalCharges",
    "Churn",
)


def download_telco_dataset(
    output_path: Path = DEFAULT_RAW_PATH,
    force: bool = False,
) -> Path:
    """Download the public IBM Telco Customer Churn CSV and cache it locally."""
    if output_path.exists() and not force:
        logger.info("Using cached dataset at %s", output_path)
        return output_path

    output_path.parent.mkdir(parents=True, exist_ok=True)
    logger.info("Downloading IBM Telco Churn dataset from %s", TELCO_CSV_URL)
    with httpx.Client(follow_redirects=True, timeout=30.0) as client:
        resp = client.get(TELCO_CSV_URL)
        resp.raise_for_status()
        output_path.write_text(resp.text, encoding="utf-8")

    logger.info("Saved dataset to %s (%d bytes)", output_path, output_path.stat().st_size)
    return output_path


def prepare_survival_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Validate raw Telco data and formulate right-censored survival targets `(duration, event)`.

    Survival Formulation:
        - `duration` (T): `tenure` in months. The 11 brand-new subscribers with `tenure == 0`
          receive a `0.5`-month continuity correction (mid-month onboarding) so strictly positive
          parametric survival models (e.g., Weibull AFT) remain mathematically well-defined
          without discarding right-censored customers.
        - `event` (E): `1` if `Churn == "Yes"` (observed churn event), `0` if `Churn == "No"`
          (right-censored active subscriber still retained at observation cutoff).
    """
    cleaned = df.copy()

    missing = set(REQUIRED_RAW_COLUMNS) - set(cleaned.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    # Strip whitespace across all string/object columns (pandas 2.x & 3.x safe)
    for col in cleaned.columns:
        if not pd.api.types.is_numeric_dtype(cleaned[col]):
            cleaned[col] = cleaned[col].astype(str).str.strip()

    # Drop duplicate subscribers before removing raw ID column
    if "customerID" in cleaned.columns:
        cleaned = cleaned.drop_duplicates(subset=["customerID"], keep="first")
        cleaned = cleaned.drop(columns=["customerID"])
    else:
        cleaned = cleaned.drop_duplicates(keep="first")

    # Numeric casting & validation
    cleaned["SeniorCitizen"] = pd.to_numeric(cleaned["SeniorCitizen"], errors="raise").astype(int)
    cleaned["tenure"] = pd.to_numeric(cleaned["tenure"], errors="raise").astype(float)
    cleaned["MonthlyCharges"] = pd.to_numeric(cleaned["MonthlyCharges"], errors="raise").astype(
        float
    )

    # Known IBM Telco quirk: 11 rows with tenure == 0 have blank TotalCharges strings
    cleaned["TotalCharges"] = pd.to_numeric(cleaned["TotalCharges"], errors="coerce")
    missing_tc = cleaned["TotalCharges"].isna()
    if missing_tc.any():
        logger.info(
            "Imputing %d missing TotalCharges rows with tenure * MonthlyCharges",
            int(missing_tc.sum()),
        )
        cleaned.loc[missing_tc, "TotalCharges"] = (
            cleaned.loc[missing_tc, "tenure"] * cleaned.loc[missing_tc, "MonthlyCharges"]
        )
    cleaned["TotalCharges"] = cleaned["TotalCharges"].astype(float)

    # Formulate survival duration T > 0 with documented 0.5-month floor for tenure == 0
    zero_tenure_count = int((cleaned["tenure"] <= 0).sum())
    if zero_tenure_count > 0:
        logger.info(
            "Applying %.1f-month continuity floor to %d rows with tenure == 0",
            MIN_DURATION_MONTHS,
            zero_tenure_count,
        )
    cleaned[DURATION_COL] = np.where(
        cleaned["tenure"] <= 0, MIN_DURATION_MONTHS, cleaned["tenure"]
    ).astype(float)

    # Formulate right-censoring event indicator E in {0, 1}
    if not pd.api.types.is_numeric_dtype(cleaned["Churn"]):
        event_map = {"Yes": 1, "No": 0, "1": 1, "0": 0}
        cleaned[EVENT_COL] = cleaned["Churn"].astype(str).str.strip().map(event_map)
    else:
        cleaned[EVENT_COL] = cleaned["Churn"]

    if cleaned[EVENT_COL].isna().any():
        raise ValueError("Column `Churn` contains unrecognized values.")
    cleaned[EVENT_COL] = cleaned[EVENT_COL].astype(int)

    return cleaned.reset_index(drop=True)


def make_structured_survival_target(
    durations: np.ndarray | pd.Series,
    events: np.ndarray | pd.Series,
) -> np.ndarray:
    """Create a scikit-survival structured array (`event: bool`, `duration: float64`)."""
    event_arr = np.asarray(events, dtype=bool)
    duration_arr = np.asarray(durations, dtype=float)
    structured = np.empty(len(event_arr), dtype=[("event", "?"), ("duration", "<f8")])
    structured["event"] = event_arr
    structured["duration"] = duration_arr
    return structured


def load_survival_data(
    raw_path: Path = DEFAULT_RAW_PATH,
    force_download: bool = False,
) -> pd.DataFrame:
    """Download (if needed), clean, and return the survival-ready DataFrame."""
    csv_path = download_telco_dataset(output_path=raw_path, force=force_download)
    raw_df = pd.read_csv(csv_path)
    return prepare_survival_dataframe(raw_df)
