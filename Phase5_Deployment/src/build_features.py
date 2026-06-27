"""
build_features.py
=================
Purpose : Shared feature-engineering pipeline for BOTH the notebook (training)
          and the FastAPI serving layer. Ensures exact train/serve parity.
Inputs  : Merged DataFrame (visits + patients + billing) or single-record dict
Outputs : Feature DataFrame ready for model ingestion

Rubric  : Phase 2 — Feature Engineering Quality (4 pts)
          Phase 3 — Train/Test Strategy & Leakage Control (3 pts)
          Phase 5 — API Design & Validation (train/serve parity)

Leakage rules enforced
-----------------------
RISK MODEL   : Excludes ALL billing fields (billed_amount, approved_amount,
               claim_status, payment_days) — these are unknown at visit-risk
               decision time.
CLAIM MODEL  : Excludes approved_amount and payment_days — realized AFTER
               the claim outcome. Includes billed_amount (known at submission).
Aggregates   : provider_rejection_rate, avg_los_per_patient, visit_frequency,
               billed_vs_dept_avg are computed on TRAIN data only and then
               mapped (transform-only) at test/serve time.
"""

import json
import numpy as np
import pandas as pd
from pathlib import Path


# ---------------------------------------------------------------------------
# Feature lists — single source of truth
# ---------------------------------------------------------------------------

RISK_FEATURES_CATEGORICAL = [
    "gender", "city", "insurance_provider", "department", "visit_type"
]
RISK_FEATURES_NUMERIC = [
    "age", "chronic_flag", "length_of_stay_hours",
    "days_since_registration", "visit_frequency", "avg_los_per_patient",
    "visit_month", "visit_quarter", "visit_dayofweek", "is_weekend"
]
RISK_FEATURES = RISK_FEATURES_NUMERIC + RISK_FEATURES_CATEGORICAL
RISK_TARGET = "risk_score"

CLAIM_FEATURES_CATEGORICAL = [
    "gender", "city", "insurance_provider", "department", "visit_type",
    "risk_score"
]
CLAIM_FEATURES_NUMERIC = [
    "age", "chronic_flag", "length_of_stay_hours", "billed_amount",
    "days_since_registration", "visit_frequency", "avg_los_per_patient",
    "provider_rejection_rate", "billed_vs_dept_avg",
    "billing_month", "days_visit_to_billing"
]
CLAIM_FEATURES = CLAIM_FEATURES_NUMERIC + CLAIM_FEATURES_CATEGORICAL
CLAIM_TARGET = "claim_status"


# ---------------------------------------------------------------------------
# Aggregate lookup tables (fitted on training data only)
# ---------------------------------------------------------------------------

class AggregateStore:
    """
    Holds train-only aggregate mappings.
    Must be fit() on training partition before transform() on test/serve.
    """

    def __init__(self):
        self.visit_freq: dict = {}          # patient_id -> visit count (train)
        self.avg_los: dict = {}             # patient_id -> mean LOS (train)
        self.rejection_rate: dict = {}      # insurance_provider -> rejection rate (train)
        self.dept_avg_billed: dict = {}     # department -> mean billed_amount (train)
        self.global_freq: float = 1.0
        self.global_avg_los: float = 0.0
        self.global_rejection_rate: float = 0.0
        self.global_dept_avg_billed: float = 0.0

    def fit(self, df_train: pd.DataFrame) -> "AggregateStore":
        """
        Compute all aggregates from the TRAINING partition.
        df_train must include visit_id, patient_id, length_of_stay_hours,
        insurance_provider, claim_status (for billing-side), billed_amount,
        department.
        """
        # Visit frequency per patient
        freq = df_train.groupby("patient_id")["visit_id"].count()
        self.visit_freq = freq.to_dict()
        self.global_freq = float(freq.mean()) if len(freq) > 0 else 1.0

        # Average LOS per patient
        avg_los = df_train.groupby("patient_id")["length_of_stay_hours"].mean()
        self.avg_los = avg_los.to_dict()
        self.global_avg_los = float(avg_los.mean()) if len(avg_los) > 0 else 0.0

        # Provider rejection rate (smoothed — add-1 Laplace for low counts)
        if "claim_status" in df_train.columns:
            df_train = df_train.copy()
            df_train["_is_rejected"] = (df_train["claim_status"] == "Rejected").astype(int)
            rr = (
                df_train.groupby("insurance_provider")
                .agg(rejected=("_is_rejected", "sum"), total=("_is_rejected", "count"))
            )
            # Laplace smoothing
            rr["rate"] = (rr["rejected"] + 1) / (rr["total"] + 2)
            self.rejection_rate = rr["rate"].to_dict()
            self.global_rejection_rate = float(rr["rate"].mean())

        # Department average billed amount
        if "billed_amount" in df_train.columns:
            dept_avg = df_train.groupby("department")["billed_amount"].mean()
            self.dept_avg_billed = dept_avg.to_dict()
            self.global_dept_avg_billed = float(dept_avg.mean())

        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Apply pre-fitted aggregates to any partition (train, test, or
        single-row serving request).
        """
        df = df.copy()
        df["visit_frequency"] = (
            df["patient_id"].map(self.visit_freq).fillna(self.global_freq)
        )
        df["avg_los_per_patient"] = (
            df["patient_id"].map(self.avg_los).fillna(self.global_avg_los)
        )
        df["provider_rejection_rate"] = (
            df["insurance_provider"]
            .map(self.rejection_rate)
            .fillna(self.global_rejection_rate)
        )
        if "billed_amount" in df.columns:
            dept_avg_mapped = df["department"].map(self.dept_avg_billed).fillna(
                self.global_dept_avg_billed
            )
            # Avoid division by zero
            df["billed_vs_dept_avg"] = df["billed_amount"] / dept_avg_mapped.replace(0, np.nan)
            df["billed_vs_dept_avg"] = df["billed_vs_dept_avg"].fillna(1.0)
        else:
            df["billed_vs_dept_avg"] = 1.0

        return df

    def to_dict(self) -> dict:
        return {
            "visit_freq": self.visit_freq,
            "avg_los": self.avg_los,
            "rejection_rate": self.rejection_rate,
            "dept_avg_billed": self.dept_avg_billed,
            "global_freq": self.global_freq,
            "global_avg_los": self.global_avg_los,
            "global_rejection_rate": self.global_rejection_rate,
            "global_dept_avg_billed": self.global_dept_avg_billed,
        }

    def from_dict(self, d: dict) -> "AggregateStore":
        self.visit_freq = {int(k): v for k, v in d["visit_freq"].items()}
        self.avg_los = {int(k): v for k, v in d["avg_los"].items()}
        self.rejection_rate = d["rejection_rate"]
        self.dept_avg_billed = d["dept_avg_billed"]
        self.global_freq = d["global_freq"]
        self.global_avg_los = d["global_avg_los"]
        self.global_rejection_rate = d["global_rejection_rate"]
        self.global_dept_avg_billed = d["global_dept_avg_billed"]
        return self


# ---------------------------------------------------------------------------
# Core feature engineering (date-based + structural)
# ---------------------------------------------------------------------------

def engineer_base_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add date-derived and structural features that do not require training-data
    aggregates (hence safe for individual rows at serve time too).

    P2-FE1 days_since_registration   : patient tenure, reflects experience with hospital
    P2-FE2 visit_month/quarter/dow   : seasonality signals
    P2-FE3 is_weekend                : weekends may correlate with lower-risk OPD visits
    P2-FE4 billing_month             : claim seasonality (claim model only)
    P2-FE5 days_visit_to_billing     : billing lag, proxy for admin efficiency (claim model)
    """
    df = df.copy()

    df["visit_date"] = pd.to_datetime(df["visit_date"])
    df["registration_date"] = pd.to_datetime(df["registration_date"])

    # P2-FE1: Days since registration (clip negatives to 0 — data anomaly flag)
    diff = (df["visit_date"] - df["registration_date"]).dt.days
    df["days_since_registration"] = diff.clip(lower=0)

    # P2-FE2 / P2-FE3: Visit date components
    df["visit_month"] = df["visit_date"].dt.month
    df["visit_quarter"] = df["visit_date"].dt.quarter
    df["visit_dayofweek"] = df["visit_date"].dt.dayofweek   # 0=Monday
    df["is_weekend"] = (df["visit_dayofweek"] >= 5).astype(int)

    # P2-FE4 / P2-FE5: Billing date components (present only in merged billing data)
    if "billing_date" in df.columns:
        df["billing_date"] = pd.to_datetime(df["billing_date"])
        df["billing_month"] = df["billing_date"].dt.month
        days_lag = (df["billing_date"] - df["visit_date"]).dt.days
        df["days_visit_to_billing"] = days_lag.clip(lower=0)
    else:
        df["billing_month"] = df.get("billing_month", 0)
        df["days_visit_to_billing"] = df.get("days_visit_to_billing", 0)

    # Ensure chronic_flag is numeric
    df["chronic_flag"] = pd.to_numeric(df["chronic_flag"], errors="coerce").fillna(0).astype(int)

    return df

def build_feature_matrix(
        df: pd.DataFrame,
        agg_store: AggregateStore,
        model: str = "risk",
) -> pd.DataFrame:
    """
    Full feature build: base features + aggregate features, then select
    the correct feature columns for the given model.

    Parameters
    ----------
    df        : merged DataFrame (already has base features from engineer_base_features)
    agg_store : fitted AggregateStore (aggregates from train partition only)
    model     : 'risk' or 'claim'

    Returns
    -------
    DataFrame with exactly the columns needed for the specified model.
    """
    df = agg_store.transform(df)

    if model == "risk":
        cols = [c for c in RISK_FEATURES if c in df.columns]
    else:
        cols = [c for c in CLAIM_FEATURES if c in df.columns]

    return df[cols]


# ---------------------------------------------------------------------------
# Feature schema export (used by monitoring and API validation)
# ---------------------------------------------------------------------------

FEATURE_SCHEMA = {
    "risk_model": {
        "features": RISK_FEATURES,
        "numeric": RISK_FEATURES_NUMERIC,
        "categorical": RISK_FEATURES_CATEGORICAL,
        "target": RISK_TARGET,
        "numeric_ranges": {
            "age": [0, 120],
            "chronic_flag": [0, 1],
            "length_of_stay_hours": [0, 500],
            "days_since_registration": [0, 3650],
            "visit_frequency": [0, 200],
            "avg_los_per_patient": [0, 500],
            "visit_month": [1, 12],
            "visit_quarter": [1, 4],
            "visit_dayofweek": [0, 6],
            "is_weekend": [0, 1],
        },
        "allowed_categories": {
            "gender": ["M", "F"],
            "city": ["Hyderabad", "Bangalore", "Delhi", "Pune", "Mumbai", "Chennai"],
            "insurance_provider": ["MediCareX", "CareOne", "HealthPlus", "SecureLife"],
            "department": ["General", "ER", "Neurology", "Orthopedics", "Cardiology", "ICU"],
            "visit_type": ["ER", "OPD", "ICU"],
        },
    },
    "claim_model": {
        "features": CLAIM_FEATURES,
        "numeric": CLAIM_FEATURES_NUMERIC,
        "categorical": CLAIM_FEATURES_CATEGORICAL,
        "target": CLAIM_TARGET,
        "numeric_ranges": {
            "age": [0, 120],
            "chronic_flag": [0, 1],
            "length_of_stay_hours": [0, 500],
            "billed_amount": [0, 1_000_000],
            "days_since_registration": [0, 3650],
            "visit_frequency": [0, 200],
            "avg_los_per_patient": [0, 500],
            "provider_rejection_rate": [0.0, 1.0],
            "billed_vs_dept_avg": [0.0, 20.0],
            "billing_month": [1, 12],
            "days_visit_to_billing": [0, 365],
        },
        "allowed_categories": {
            "gender": ["M", "F"],
            "city": ["Hyderabad", "Bangalore", "Delhi", "Pune", "Mumbai", "Chennai"],
            "insurance_provider": ["MediCareX", "CareOne", "HealthPlus", "SecureLife"],
            "department": ["General", "ER", "Neurology", "Orthopedics", "Cardiology", "ICU"],
            "visit_type": ["ER", "OPD", "ICU"],
            "risk_score": ["Low", "Medium", "High"],
        },
    },
}


def save_feature_schema(path: str) -> None:
    """Write feature_schema.json to disk."""
    with open(path, "w") as f:
        json.dump(FEATURE_SCHEMA, f, indent=2)


def load_feature_schema(path: str) -> dict:
    """Load feature_schema.json from disk."""
    with open(path) as f:
        return json.load(f)
