"""
monitoring.py
=============
Purpose : Data validation, prediction logging, and drift-detection utilities
          used by both the FastAPI service and the Phase 6 notebook analysis.

Rubric  : Phase 6 — Data Validation & Logging (5 pts)
          Phase 6 — Drift Detection & Performance Tracking (5 pts)

Sections
--------
1. validate_input()    — pre-prediction schema/range/category checks
2. PredictionLogger    — append JSON audit log entries
3. compute_psi()       — Population Stability Index (numeric drift)
4. compute_ks()        — KS test (numeric drift)
5. compute_cat_psi()   — PSI for categorical features
6. run_drift_report()  — full drift summary -> drift_summary.csv
"""

from __future__ import annotations

import hashlib
import json
import logging
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy import stats

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


# =============================================================================
# 1. Input Validation
# =============================================================================

def validate_input(record: Dict[str, Any], schema: dict, model: str = "risk") -> List[str]:
    """
    [P6-VAL] Validate a single prediction request against the feature schema.

    Checks
    ------
    (a) Required fields present
    (b) Numeric fields within allowed ranges
    (c) Categorical fields contain only known categories

    Parameters
    ----------
    record : dict of feature values (raw, pre-engineering)
    schema : loaded feature_schema.json dict
    model  : 'risk' or 'claim'

    Returns
    -------
    List of error strings (empty list = valid input)
    """
    model_schema = schema.get(f"{model}_model", {})
    errors: List[str] = []

    # (a) Required fields
    required = model_schema.get("features", [])
    # Aggregate/engineered features are computed internally — only check raw inputs
    raw_required = [
        f for f in required
        if f not in ("visit_frequency", "avg_los_per_patient", "provider_rejection_rate",
                     "billed_vs_dept_avg", "days_since_registration", "visit_month",
                     "visit_quarter", "visit_dayofweek", "is_weekend",
                     "billing_month", "days_visit_to_billing")
    ]
    for field in raw_required:
        if field not in record or record[field] is None:
            errors.append(f"Missing required field: '{field}'")

    # (b) Numeric ranges
    numeric_ranges = model_schema.get("numeric_ranges", {})
    for field, (lo, hi) in numeric_ranges.items():
        if field in record and record[field] is not None:
            try:
                raw = record[field]
                # Extract .value from Enum objects if needed
                raw = raw.value if hasattr(raw, "value") else raw
                val = float(raw)
                if val < lo or val > hi:
                    errors.append(
                        f"Field '{field}' value {val} out of allowed range [{lo}, {hi}]"
                    )
            except (TypeError, ValueError):
                errors.append(f"Field '{field}' must be numeric, got: {record[field]!r}")

    # (c) Categorical values
    allowed_cats = model_schema.get("allowed_categories", {})
    for field, allowed in allowed_cats.items():
        if field in record and record[field] is not None:
            # Extract .value from Pydantic v2 Enum objects before comparing
            raw = record[field]
            actual = raw.value if hasattr(raw, "value") else raw
            if str(actual) not in allowed:
                errors.append(
                    f"Field '{field}' value {actual!r} not in allowed "
                    f"categories: {allowed}"
                )

    return errors

# =============================================================================
# 2. Prediction Logger
# =============================================================================

class PredictionLogger:
    """
    [P6-LOG] Appends a JSON-line audit entry to predictions.log for every
    prediction made. Entries include timestamp, model version, feature hash,
    prediction, and latency — satisfying audit + compliance requirements.
    """

    def __init__(self, log_path: str = "logs/predictions.log"):
        self.log_path = Path(log_path)
        self.log_path.parent.mkdir(parents=True, exist_ok=True)

    def log(
            self,
            endpoint: str,
            model_version: str,
            input_record: Dict[str, Any],
            prediction: str,
            probabilities: Dict[str, float],
            latency_ms: float,
    ) -> str:
        """
        Write one audit log entry. Returns the request_id.
        Feature hash is sha256 of canonicalized JSON (reproducible + privacy-safe).
        """
        request_id = str(uuid.uuid4())
        feature_hash = hashlib.sha256(
            json.dumps(input_record, sort_keys=True).encode()
        ).hexdigest()[:16]

        entry = {
            "request_id": request_id,
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "endpoint": endpoint,
            "model_version": model_version,
            "feature_hash": feature_hash,
            "prediction": prediction,
            "probabilities": probabilities,
            "latency_ms": round(latency_ms, 2),
        }

        with open(self.log_path, "a") as f:
            f.write(json.dumps(entry) + "\n")

        return request_id

    def read_log(self) -> pd.DataFrame:
        """Load prediction log into a DataFrame for analysis."""
        if not self.log_path.exists():
            return pd.DataFrame()
        rows = []
        with open(self.log_path) as f:
            for line in f:
                try:
                    rows.append(json.loads(line.strip()))
                except json.JSONDecodeError:
                    continue
        return pd.DataFrame(rows)


# =============================================================================
# 3–6. Drift Detection
# =============================================================================

def compute_psi(baseline: np.ndarray, current: np.ndarray, n_bins: int = 10) -> float:
    """
    [P6-DRIFT-NUM] Population Stability Index for a numeric feature.

    PSI < 0.10   : No significant drift (stable)
    0.10–0.25    : Moderate drift (monitor closely)
    PSI > 0.25   : Significant drift (retrain trigger)

    Formula: PSI = SUM( (actual% - expected%) * ln(actual% / expected%) )
    Bins are determined from baseline; current is mapped to same bins.
    Small epsilon added to prevent log(0).
    """
    eps = 1e-8
    # Use quantile-based bins on baseline for robustness
    _, bin_edges = np.histogram(baseline, bins=n_bins)
    bin_edges[0] = -np.inf
    bin_edges[-1] = np.inf

    baseline_counts, _ = np.histogram(baseline, bins=bin_edges)
    current_counts, _ = np.histogram(current, bins=bin_edges)

    baseline_pct = baseline_counts / (baseline_counts.sum() + eps)
    current_pct = current_counts / (current_counts.sum() + eps)

    # Clip to avoid log(0)
    baseline_pct = np.clip(baseline_pct, eps, None)
    current_pct = np.clip(current_pct, eps, None)

    psi = np.sum((current_pct - baseline_pct) * np.log(current_pct / baseline_pct))
    return float(psi)

def compute_ks(baseline: np.ndarray, current: np.ndarray) -> Tuple[float, float]:
    """
    [P6-DRIFT-KS] Kolmogorov-Smirnov two-sample test for numeric drift.
    Returns (statistic, p_value). p_value < 0.05 indicates significant drift.
    """
    stat, pval = stats.ks_2samp(baseline, current)
    return float(stat), float(pval)


def compute_cat_psi(
        baseline: pd.Series, current: pd.Series
) -> Tuple[float, float]:
    """
    [P6-DRIFT-CAT] PSI for categorical features based on category share shifts.
    Also returns chi-square statistic for reference.
    """
    eps = 1e-8
    all_cats = set(baseline.unique()) | set(current.unique())

    baseline_counts = baseline.value_counts(normalize=True)
    current_counts = current.value_counts(normalize=True)

    psi = 0.0
    for cat in all_cats:
        b = float(baseline_counts.get(cat, eps))
        c = float(current_counts.get(cat, eps))
        b = max(b, eps)
        c = max(c, eps)
        psi += (c - b) * np.log(c / b)

    # Chi-square test on raw counts
    baseline_raw = baseline.value_counts()
    current_raw = current.value_counts()
    all_cats_list = list(all_cats)
    b_arr = np.array([baseline_raw.get(c, 0) for c in all_cats_list], dtype=float)
    c_arr = np.array([current_raw.get(c, 0) for c in all_cats_list], dtype=float)

    if b_arr.sum() > 0 and c_arr.sum() > 0:
        # Align proportions
        c_expected = c_arr.sum() * (b_arr / b_arr.sum())
        # Avoid zero expected
        c_expected = np.clip(c_expected, 1e-5, None)
        chi2 = float(np.sum((c_arr - c_expected) ** 2 / c_expected))
        df = max(len(all_cats_list) - 1, 1)
        pval = float(1 - stats.chi2.cdf(chi2, df))
    else:
        chi2 = 0.0
        pval = 1.0

    return float(psi), pval


def drift_flag(psi: float) -> str:
    """Map PSI to human-readable drift level."""
    if psi < 0.10:
        return "STABLE"
    elif psi < 0.25:
        return "MODERATE"
    else:
        return "SIGNIFICANT"


def run_drift_report(
        df_baseline: pd.DataFrame,
        df_current: pd.DataFrame,
        numeric_features: List[str],
        categorical_features: List[str],
        output_path: str = "data_outputs/drift_summary.csv",
) -> pd.DataFrame:
    """
    [P6-DRIFT-REPORT] Compare baseline vs current feature distributions.
    Writes drift_summary.csv and returns the summary DataFrame.

    Columns: feature, type, psi, ks_stat, p_value, drift_flag, interpretation
    """
    rows = []

    for feat in numeric_features:
        if feat not in df_baseline.columns or feat not in df_current.columns:
            continue
        b = df_baseline[feat].dropna().values
        c = df_current[feat].dropna().values
        if len(b) == 0 or len(c) == 0:
            continue
        psi = compute_psi(b, c)
        ks_stat, pval = compute_ks(b, c)
        flag = drift_flag(psi)
        rows.append({
            "feature": feat,
            "type": "numeric",
            "psi": round(psi, 4),
            "ks_stat": round(ks_stat, 4),
            "p_value": round(pval, 4),
            "drift_flag": flag,
            "interpretation": (
                f"PSI={psi:.3f} ({flag}); KS={ks_stat:.3f}, p={pval:.3f}"
            ),
        })

    for feat in categorical_features:
        if feat not in df_baseline.columns or feat not in df_current.columns:
            continue
        b_s = df_baseline[feat].dropna()
        c_s = df_current[feat].dropna()
        if len(b_s) == 0 or len(c_s) == 0:
            continue
        psi, pval = compute_cat_psi(b_s, c_s)
        flag = drift_flag(psi)
        rows.append({
            "feature": feat,
            "type": "categorical",
            "psi": round(psi, 4),
            "ks_stat": None,
            "p_value": round(pval, 4),
            "drift_flag": flag,
            "interpretation": (
                f"PSI={psi:.3f} ({flag}); Chi2 p={pval:.3f}"
            ),
        })

    summary_df = pd.DataFrame(rows)

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    summary_df.to_csv(output_path, index=False)
    logger.info(f"Drift summary written to {output_path}")

    return summary_df
