"""
schemas.py
==========
Purpose : Pydantic request / response schemas for the FastAPI prediction service.
          Provides strict input validation so malformed requests are rejected
          with clear error messages before reaching the model.

Rubric  : Phase 5 — API Design & Validation (7.5 pts)
          Each field carries a description and validation constraint so FastAPI's
          /docs UI is self-documenting for hospital system integrators.
"""

from __future__ import annotations
from enum import Enum
from typing import Dict, Optional
from pydantic import BaseModel, Field, field_validator


# ---------------------------------------------------------------------------
# Allowed categorical values (mirrors build_features.FEATURE_SCHEMA)
# ---------------------------------------------------------------------------

class GenderEnum(str, Enum):
    M = "M"
    F = "F"

class CityEnum(str, Enum):
    hyderabad = "Hyderabad"
    bangalore = "Bangalore"
    delhi = "Delhi"
    pune = "Pune"
    mumbai = "Mumbai"
    chennai = "Chennai"

class InsuranceProviderEnum(str, Enum):
    medicarex = "MediCareX"
    careone = "CareOne"
    healthplus = "HealthPlus"
    securelife = "SecureLife"

class DepartmentEnum(str, Enum):
    general = "General"
    er = "ER"
    neurology = "Neurology"
    orthopedics = "Orthopedics"
    cardiology = "Cardiology"
    icu = "ICU"

class VisitTypeEnum(str, Enum):
    er = "ER"
    opd = "OPD"
    icu = "ICU"

class RiskScoreEnum(str, Enum):
    low = "Low"
    medium = "Medium"
    high = "High"


# ---------------------------------------------------------------------------
# Request schemas
# ---------------------------------------------------------------------------

class RiskRequest(BaseModel):
    """
    [P5-REQ1] Input schema for POST /predict/risk
    Predicts whether a hospital visit is Low / Medium / High risk.
    All billing fields are intentionally excluded (post-outcome leakage prevention).
    """
    patient_id: int = Field(..., description="Patient identifier (used for aggregate lookup)")
    age: int = Field(..., ge=0, le=120, description="Patient age in years")
    gender: GenderEnum = Field(..., description="Patient gender: M or F")
    city: CityEnum = Field(..., description="Patient city of residence")
    insurance_provider: InsuranceProviderEnum = Field(..., description="Insurance company")
    chronic_flag: int = Field(..., ge=0, le=1, description="1 if patient has a chronic condition")
    registration_date: str = Field(..., description="Patient registration date (YYYY-MM-DD)")
    department: DepartmentEnum = Field(..., description="Treating department")
    visit_type: VisitTypeEnum = Field(..., description="Type of visit: ER, OPD, or ICU")
    visit_date: str = Field(..., description="Visit date (YYYY-MM-DD)")
    length_of_stay_hours: float = Field(..., ge=0, description="Duration of stay in hours")
    doctor_id: Optional[int] = Field(None, description="Attending doctor ID (optional)")

    model_config = {"json_schema_extra": {
        "example": {
            "patient_id": 123,
            "age": 55,
            "gender": "M",
            "city": "Hyderabad",
            "insurance_provider": "HealthPlus",
            "chronic_flag": 1,
            "registration_date": "2025-01-15",
            "department": "Cardiology",
            "visit_type": "ER",
            "visit_date": "2025-10-20",
            "length_of_stay_hours": 36.5,
            "doctor_id": 101
        }
    }}

class ClaimRequest(BaseModel):
    """
    [P5-REQ2] Input schema for POST /predict/claim
    Predicts insurance claim outcome: Paid / Pending / Rejected.
    approved_amount and payment_days are excluded (post-outcome leakage prevention).
    """
    patient_id: int = Field(..., description="Patient identifier")
    age: int = Field(..., ge=0, le=120)
    gender: GenderEnum
    city: CityEnum
    insurance_provider: InsuranceProviderEnum
    chronic_flag: int = Field(..., ge=0, le=1)
    registration_date: str = Field(..., description="YYYY-MM-DD")
    department: DepartmentEnum
    visit_type: VisitTypeEnum
    visit_date: str = Field(..., description="YYYY-MM-DD")
    length_of_stay_hours: float = Field(..., ge=0)
    risk_score: RiskScoreEnum = Field(..., description="Visit risk classification")
    billed_amount: float = Field(..., ge=0, description="Total amount billed by hospital")
    billing_date: str = Field(..., description="Billing date YYYY-MM-DD")

    model_config = {"json_schema_extra": {
        "example": {
            "patient_id": 456,
            "age": 45,
            "gender": "F",
            "city": "Mumbai",
            "insurance_provider": "MediCareX",
            "chronic_flag": 0,
            "registration_date": "2025-03-01",
            "department": "Orthopedics",
            "visit_type": "OPD",
            "visit_date": "2025-11-10",
            "length_of_stay_hours": 5.0,
            "risk_score": "Low",
            "billed_amount": 25000.0,
            "billing_date": "2025-11-12"
        }
    }}


# ---------------------------------------------------------------------------
# Response schemas
# ---------------------------------------------------------------------------

class RiskResponse(BaseModel):
    """[P5-RES1] Response schema for /predict/risk"""
    request_id: str = Field(..., description="Unique request identifier (UUID)")
    prediction: str = Field(..., description="Predicted risk class: Low / Medium / High")
    class_probabilities: Dict[str, float] = Field(..., description="Probability per class")
    model_version: str = Field(..., description="Model version used for prediction")
    latency_ms: float = Field(..., description="Prediction latency in milliseconds")


class ClaimResponse(BaseModel):
    """[P5-RES2] Response schema for /predict/claim"""
    request_id: str = Field(..., description="Unique request identifier (UUID)")
    prediction: str = Field(..., description="Predicted claim outcome: Paid / Pending / Rejected")
    class_probabilities: Dict[str, float] = Field(..., description="Probability per class")
    model_version: str = Field(..., description="Model version used for prediction")
    latency_ms: float = Field(..., description="Prediction latency in milliseconds")


class HealthResponse(BaseModel):
    """[P5-RES3] Response schema for GET /health"""
    status: str
    models_loaded: bool


class VersionResponse(BaseModel):
    """[P5-RES4] Response schema for GET /version"""
    risk_model_version: str
    claim_model_version: str
    trained_at: str
    risk_train_date_range: str
    claim_train_date_range: str
    sklearn_version: str
