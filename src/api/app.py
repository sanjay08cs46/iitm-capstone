"""
app.py
======
Purpose : FastAPI prediction service for the Hospital Operations & Revenue
          Risk Intelligence Platform.

Rubric  : Phase 5 — API Design & Validation (7.5 pts)

Endpoints
---------
GET  /health          : Liveness check
GET  /version         : Model metadata / versions
POST /predict/risk    : Visit Risk Classification (Low / Medium / High)
POST /predict/claim   : Claim Outcome Classification (Paid / Pending / Rejected)

Design principles
-----------------
- Models loaded ONCE at startup (lifespan handler) — no per-request I/O
- Pydantic schemas enforce strict input validation (422 for schema errors)
- Custom 400 returned for semantic errors (out-of-range, unseen categories)
- 503 returned if model artifacts are not loaded
- Every prediction is appended to logs/predictions.log (audit trail)
- Shared src/build_features.py ensures train/serve feature parity
"""

from __future__ import annotations

import json
import sys
import time
import traceback
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Dict

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Request, status
from fastapi.responses import JSONResponse

# Resolve project root so imports work whether launched from root or deployment/
PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from src.build_features import (
    AggregateStore,
    FEATURE_SCHEMA,
    engineer_base_features,
    build_feature_matrix,
    load_feature_schema,
)
from src.api.schemas import (
    ClaimRequest,
    ClaimResponse,
    HealthResponse,
    RiskRequest,
    RiskResponse,
    VersionResponse,
)
from src.api.monitoring import PredictionLogger, validate_input

# ---------------------------------------------------------------------------
# Global model state (populated at startup)
# ---------------------------------------------------------------------------

_state: Dict[str, Any] = {
    "risk_pipeline": None,
    "claim_pipeline": None,
    "risk_agg_store": None,
    "claim_agg_store": None,
    "metadata": {},
    "feature_schema": {},
}

MODELS_DIR = PROJECT_ROOT / "models"
LOGS_DIR = PROJECT_ROOT / "logs"
LOGS_DIR.mkdir(parents=True, exist_ok=True)

prediction_logger = PredictionLogger(str(LOGS_DIR / "predictions.log"))


# ---------------------------------------------------------------------------
# Startup / shutdown (lifespan)
# ---------------------------------------------------------------------------

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load model artifacts once on startup."""
    try:
        _state["risk_pipeline"] = joblib.load(MODELS_DIR / "risk_model.joblib")
        _state["claim_pipeline"] = joblib.load(MODELS_DIR / "claim_model.joblib")

        # Load aggregate stores saved alongside model metadata
        meta_path = MODELS_DIR / "model_metadata.json"
        if meta_path.exists():
            with open(meta_path) as f:
                _state["metadata"] = json.load(f)
            # Re-hydrate aggregate stores
            agg_path = MODELS_DIR / "aggregate_stores.json"
            if agg_path.exists():
                with open(agg_path) as f:
                    agg_data = json.load(f)
                _state["risk_agg_store"] = AggregateStore().from_dict(agg_data["risk"])
                _state["claim_agg_store"] = AggregateStore().from_dict(agg_data["claim"])

        schema_path = MODELS_DIR / "feature_schema.json"
        if schema_path.exists():
            _state["feature_schema"] = load_feature_schema(str(schema_path))
        else:
            _state["feature_schema"] = FEATURE_SCHEMA

        print("✓ Models loaded successfully.")
    except FileNotFoundError as e:
        print(f"⚠ Model artifact not found: {e}. Run the notebook first.")
    yield
    # Cleanup (none needed)
    print("API shutting down.")

# ---------------------------------------------------------------------------
# App instance
# ---------------------------------------------------------------------------

app = FastAPI(
    title="Hospital Operations & Revenue Risk Intelligence API",
    description=(
        "Prediction service for (1) Visit Risk Classification and "
        "(2) Insurance Claim Outcome Classification. "
        "Part of the Healthcare Business Capstone project."
    ),
    version="1.0.0",
    lifespan=lifespan,
)


# ---------------------------------------------------------------------------
# Global exception handler — returns structured JSON for all unhandled errors
# ---------------------------------------------------------------------------

@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    return JSONResponse(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        content={
            "error": "InternalServerError",
            "message": str(exc),
            "detail": traceback.format_exc()[-500:],
        },
    )


# ---------------------------------------------------------------------------
# Helper: build a single-row DataFrame from a request
# ---------------------------------------------------------------------------

def _request_to_df(req_dict: dict) -> pd.DataFrame:
    """Convert a pydantic-validated request dict to a 1-row DataFrame."""
    # Enum values come in as their .value string
    row = {k: (v.value if hasattr(v, "value") else v) for k, v in req_dict.items()}
    return pd.DataFrame([row])


def _check_models_loaded():
    if _state["risk_pipeline"] is None or _state["claim_pipeline"] is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Model artifacts not loaded. Run the notebook to generate models first.",
        )


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------

@app.get("/health", response_model=HealthResponse, tags=["System"])
async def health():
    """
    [P5-EP1] Liveness check.
    Returns 200 if the service is running and models are loaded.
    """
    models_ok = (
            _state["risk_pipeline"] is not None
            and _state["claim_pipeline"] is not None
    )
    return HealthResponse(status="ok", models_loaded=models_ok)


@app.get("/version", response_model=VersionResponse, tags=["System"])
async def version():
    """
    [P5-EP2] Returns model version metadata.
    Useful for verifying which model version is serving predictions.
    """
    meta = _state.get("metadata", {})
    return VersionResponse(
        risk_model_version=meta.get("risk_model_version", "unknown"),
        claim_model_version=meta.get("claim_model_version", "unknown"),
        trained_at=meta.get("trained_at", "unknown"),
        risk_train_date_range=meta.get("risk_train_date_range", "unknown"),
        claim_train_date_range=meta.get("claim_train_date_range", "unknown"),
        sklearn_version=meta.get("sklearn_version", "unknown"),
    )

@app.post("/predict/risk", response_model=RiskResponse, tags=["Predictions"])
async def predict_risk(req: RiskRequest):
    """
    [P5-EP3] Predict visit risk: Low / Medium / High.

    Input validation
    ----------------
    - Pydantic enforces field types, enums, and numeric bounds (422 on failure).
    - Additional semantic validation via monitoring.validate_input() (400 on failure).
    - approved_amount / payment_days / claim_status are intentionally absent
      (billing outcome not known at visit-risk decision time — leakage prevention).
    """
    _check_models_loaded()
    t0 = time.time()

    req_dict = req.model_dump()
    # Pydantic v2 returns Enum objects from model_dump(); extract .value for plain-string validation
    req_dict_plain = {k: (v.value if hasattr(v, "value") else v) for k, v in req_dict.items()}

    # Semantic validation
    errors = validate_input(req_dict_plain, _state["feature_schema"], model="risk")
    if errors:
        raise HTTPException(status_code=400, detail={"validation_errors": errors})

    # Build feature DataFrame
    df = _request_to_df(req_dict)
    df = engineer_base_features(df)
    agg_store = _state.get("risk_agg_store") or AggregateStore()
    X = build_feature_matrix(df, agg_store, model="risk")

    # Predict
    pipeline = _state["risk_pipeline"]
    pred_class = pipeline.predict(X)[0]
    proba = pipeline.predict_proba(X)[0]
    classes = pipeline.classes_

    latency_ms = (time.time() - t0) * 1000
    proba_dict = {str(c): round(float(p), 4) for c, p in zip(classes, proba)}
    model_version = _state["metadata"].get("risk_model_version", "1.0.0")

    # Audit log
    request_id = prediction_logger.log(
        endpoint="/predict/risk",
        model_version=model_version,
        input_record=req_dict,
        prediction=str(pred_class),
        probabilities=proba_dict,
        latency_ms=latency_ms,
    )

    return RiskResponse(
        request_id=request_id,
        prediction=str(pred_class),
        class_probabilities=proba_dict,
        model_version=model_version,
        latency_ms=round(latency_ms, 2),
    )


@app.post("/predict/claim", response_model=ClaimResponse, tags=["Predictions"])
async def predict_claim(req: ClaimRequest):
    """
    [P5-EP4] Predict insurance claim outcome: Paid / Pending / Rejected.

    Input validation
    ----------------
    - approved_amount and payment_days are intentionally absent — they are
      realized AFTER the claim outcome (leakage prevention).
    - billed_amount IS included — known at claim submission time.
    """
    _check_models_loaded()
    t0 = time.time()

    req_dict = req.model_dump()
    # Pydantic v2 returns Enum objects from model_dump(); extract .value for plain-string validation
    req_dict_plain = {k: (v.value if hasattr(v, "value") else v) for k, v in req_dict.items()}

    # Semantic validation
    errors = validate_input(req_dict_plain, _state["feature_schema"], model="claim")
    if errors:
        raise HTTPException(status_code=400, detail={"validation_errors": errors})

    # Build feature DataFrame
    df = _request_to_df(req_dict)
    df = engineer_base_features(df)
    agg_store = _state.get("claim_agg_store") or AggregateStore()
    X = build_feature_matrix(df, agg_store, model="claim")

    # Predict
    pipeline = _state["claim_pipeline"]
    pred_class = pipeline.predict(X)[0]
    proba = pipeline.predict_proba(X)[0]
    classes = pipeline.classes_

    latency_ms = (time.time() - t0) * 1000
    proba_dict = {str(c): round(float(p), 4) for c, p in zip(classes, proba)}
    model_version = _state["metadata"].get("claim_model_version", "1.0.0")

    # Audit log
    request_id = prediction_logger.log(
        endpoint="/predict/claim",
        model_version=model_version,
        input_record=req_dict,
        prediction=str(pred_class),
        probabilities=proba_dict,
        latency_ms=latency_ms,
    )

    return ClaimResponse(
        request_id=request_id,
        prediction=str(pred_class),
        class_probabilities=proba_dict,
        model_version=model_version,
        latency_ms=round(latency_ms, 2),
    )
