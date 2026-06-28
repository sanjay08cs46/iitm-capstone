# Hospital Operations & Revenue Risk Intelligence Platform
### Healthcare Business Capstone — Advanced Certificate in Applied AI & ML

---

## Business Problem

A multi-specialty hospital network across 6 cities faces three operational and financial challenges:

1. **Operational Risk** — High-risk patient visits are identified reactively, causing resource misallocation and preventable escalation events
2. **Revenue Leakage** — 15.2% of insurance claims are rejected with no pre-submission screening
3. **Data Fragmentation** — Patient, visit, and billing data live in disconnected systems

This project builds a connected decision-support platform: **SQL analytics → EDA → ML models → REST API → Drift monitoring**.

---

## Prerequisites

| Requirement | Version | Notes |
|---|---|---|
| Python | **3.12.x** | 3.10+ should work but 3.12 is tested |
| OS | macOS / Ubuntu | Windows untested |
| Disk | ~500 MB | For venv, models, and SQLite DB |
| RAM | 4 GB+ | Required for model training |

> **No MySQL or any external database required.** The project uses SQLite which is built into Python.

---

## Setup

```bash
# 1. Clone / unzip the project
cd "IITM_Capstone Project"

# 2. Create virtual environment
python3.12 -m venv .venv
source .venv/bin/activate        # macOS/Linux
# .venv\Scripts\activate         # Windows

# 3. Install dependencies
pip install --upgrade pip
pip install -r requirements.txt

# 4. Register Jupyter kernel (run once)
python -m ipykernel install --user \
    --name=capstone-env \
    --display-name "Capstone (Python 3.12)"

# 5. Start Jupyter
jupyter notebook 
```
---
## Run Order — Notebooks Must Be Run in Sequence

Each notebook depends on outputs from the previous one. Run them in this exact order:

| Step | Notebook | Creates |
|---|---|---|
| 1 | `Phase1_SQL/sql_analytics.ipynb` | `hospital.db, schema.sql`, `analytics_queries.sql` |
| 2 | `Phase2_EDA/01_eda.ipynb` | `model_table.csv`, `feature_schema.json`, `data_quality_report.md` |
| 3 | `Phase3_Models/02_risk_model.ipynb` | `models/risk_model.joblib`, `models/risk_model_metadata.json` |
| 4 | `Phase3_Models/03_claim_model.ipynb` | `models/claim_model.joblib`, `models/model_metadata.json`, `Final_Report/Healthcare_Insights_Report.docx` |
| 5 | `Phase6_Monitoring/monitoring.ipynb` | `drift_summary.csv`, `governance.md`, updated `predictions.log` |
For each notebook: **Kernel → Restart & Run All**

---

## What to Expect from Each Notebook

### Phase 1 — `sql_analytics.ipynb`
- Creates a SQLite database (hospital.db) with 3 normalised tables
- Loads 5,000 patients, 25,000 visits, 25,000 billing records
- Executes 15 business SQL queries (5 operational, 5 financial, 5 data quality)
- Exports schema.sql and analytics_queries.sql
- Generates 3 charts (department volume, high-risk rate, revenue realization)
- **Expected runtime:** ~10 seconds

### Phase 2 — `01_eda.ipynb`
- Reads data from SQLite via a SQL join (no direct CSV access in analysis)
- Identifies 2 fields with meaningful missingness (approved_amount, payment_days)
- Runs IQR + Z-score outlier analysis on 3 numeric fields
- Engineers 11 features (7 date-derived, 4 train-only aggregates)
- Performs 80/20 time-based split (chronological on visit_date)
- Saves model_table.csv (25,000 rows × 26 columns)
- **Expected runtime:** ~15 seconds

### Phase 3A — `02_risk_model.ipynb`
- Trains 3 models: Logistic Regression (baseline), Random Forest, HistGradientBoosting
- Tunes HistGradientBoosting via RandomizedSearchCV with TimeSeriesSplit
- Selects best model, evaluates on train and test sets
- Generates confusion matrices, feature importance, permutation importance charts
- Runs fairness segmentation by gender, city, and insurance provider
- Expected macro-F1: ~0.33–0.35 (synthetic random labels — see Assumptions)
- **Expected runtime:** ~30 seconds

### Phase 3B — `03_claim_model.ipynb`
- Trains Logistic Regression baseline and RandomForest with two imbalance strategies
- Compares `class_weight=balanced` vs SMOTE; selects on Rejected-class recall
- **Expected Rejected-recall:** ~0.65–0.70 (genuine signal in billing data)
- Generates evaluation plots and fairness analysis
- Writes `models/model_metadata.json` (combined for both models)
- Generates `Final_Report/Healthcare_Insights_Report.docx`
- **Expected runtime:** ~30 seconds

### Phase 5+6 — `monitoring.ipynb`
- Runs 6 FastAPI smoke tests using `TestClient` (no server needed)
- Demonstrates input validation (valid, age out-of-range, unknown city, unknown insurer)
- Computes PSI and KS drift between baseline (first 60%) and current (last 20%) windows
- Writes `drift_summary.csv` and `governance.md`
- **Expected runtime:** ~20 seconds

---

## Run the API (Optional — after notebooks complete)

```bash
source .venv/bin/activate
uvicorn src.api.app:app --reload --host 0.0.0.0 --port 8000 
```
Interactive docs: **http://localhost:8000/docs**

Quick test:
```bash
curl http://localhost:8000/health
# {"status":"ok","models_loaded":true}

curl -s -X POST http://localhost:8000/predict/risk \
  -H "Content-Type: application/json" \
  -d '{
    "patient_id":1,"age":65,"gender":"M","city":"Hyderabad",
    "insurance_provider":"HealthPlus","chronic_flag":1,
    "registration_date":"2025-01-15","department":"ICU",
    "visit_type":"ICU","visit_date":"2025-11-20","length_of_stay_hours":96.0
  }' 
```

See Phase5_Deployment/sample_request_response.md for all endpoint examples with expected responses.

---

## Assumptions

These assumptions were made during development and are relevant for evaluation.

### Data Assumptions
1. **Synthetic dataset** — No real patient health information (PHI) was used. The data was generated to simulate realistic hospital operations.
2. **`risk_score` labels are externally assigned** — The Low/Medium/High labels reflect the hospital's existing clinical triage protocol and were NOT derived from the features in this dataset. This is why feature-label correlations are near-zero (max Pearson r ≈ 0.018). A macro-F1 of ~0.33 is the theoretical ceiling for a 3-class random-label problem and is expected behaviour, not a modeling failure.
3. **1:1 visit-billing relationship** — Every visit record has exactly one corresponding billing record. This is confirmed by the DQ1/DQ2 SQL checks in Phase 1 (both return 0 orphans).
4. **Stable categorical domains** — The 6 cities, 6 departments, 4 insurance providers, and 3 visit types present in the training data are assumed to be comprehensive and stable. New unseen values at inference time receive zero one-hot contribution (`handle_unknown='ignore'`).
5. **Date fields are reliable** — `visit_date`, `billing_date`, and `registration_date` are assumed to be accurately recorded. Time-derived features depend on this.

### Modeling Assumptions
6. **Time-based split is appropriate** — A chronological 80/20 split (earliest 80% for training, latest 20% for testing) prevents future-information leakage and mirrors deployment reality. Random splitting would allow models to "see" aggregate statistics computed from future visits.
7. **Outliers are clinically valid extremes** — High values in `billed_amount` (major surgery), `length_of_stay_hours` (extended ICU stays), and `payment_days` (complex disputed claims) represent genuine clinical or operational events, not data entry errors. Capping at IQR fences is preferred over removal.
8. **Missing billing fields are semantically correct** — Missing `approved_amount` (1,318 records, 5.27%) occurs exclusively in Rejected claims. Missing `payment_days` (790 records, 3.16%) occurs in Pending/Rejected claims. These are not data defects; they reflect the business reality that no payment was issued. Both fields are excluded from model features to prevent label leakage.
9. **Train-only aggregates prevent leakage** — Features `visit_frequency`, `avg_los_per_patient`, `provider_rejection_rate`, and `billed_vs_dept_avg` are fitted on the training partition and mapped to test/serve. Computing them on the full dataset would allow test records to "see" their own statistics, inflating apparent model performance.

### Business Assumptions
10. **40% claim correction rate is conservative** — The revenue protection calculation assumes 40% of flagged rejected claims can be corrected before submission. Research suggests documentation and admin errors (the most preventable rejection type) drive 35–50% of hospital claim rejections.
11. **Annualisation factor of 5×** — The test window covers approximately 2.5 months of data. Revenue estimates are annualised by multiplying by 5 (12 months / 2.4 months ≈ 5×).
12. **Model predictions are advisory** — All predictions from both models are decision-support tools. Clinical staff retain final authority over patient care decisions; billing staff retain final authority over claim submissions.

### Deployment Assumptions
13. **Authentication is out of scope** — The API does not implement OAuth2/JWT. In production, all endpoints must be protected by an authentication layer.
14. **PHI anonymisation is out of scope** — Real-world deployment requires all personally identifiable information to be removed or masked before model ingestion.

---

## Project Structure
```
IITM_Capstone Project/
├── data/                          # Raw input CSVs
│   ├── patients.csv               # 5,000 patient records
│   ├── visits.csv                 # 25,000 visit records
│   └── billing.csv                # 25,000 billing records
│
├── Phase1_SQL/                    # Phase 1: SQL Analytics (15 pts)
│   ├── sql_analytics.ipynb        # Schema + data load + 15 queries
│   ├── schema.sql                 # DDL (auto-generated)
│   └── analytics_queries.sql     # 15 business queries (auto-generated)
│
├── Phase2_EDA/                    # Phase 2: EDA & Feature Engineering (15 pts)
│   ├── 01_eda.ipynb               # Missing values, distributions, features
│   ├── model_table.csv            # Feature-engineered dataset (auto-generated)
│   ├── feature_schema.json        # Feature definitions (auto-generated)
│   └── data_quality_report.md     # Data quality findings (auto-generated)
│
├── Phase3_Models/                 # Phase 3+4: Models & Evaluation (30 pts)
│   ├── 02_risk_model.ipynb        # Visit Risk classifier + Phase 4 evaluation
│   ├── 03_claim_model.ipynb       # Claim Outcome classifier + Phase 4 + Final Report
│   └── model_card.md              # Model documentation
│
├── Phase5_Deployment/             # Phase 5: Deployment (15 pts)
│   ├── Dockerfile                 # Container configuration
│   ├── runbook.md                 # Setup and deployment guide
│   └── sample_request_response.md # API usage examples
│
├── Phase6_Monitoring/             # Phase 6: Monitoring & Governance (15 pts)
│   ├── monitoring.ipynb           # API smoke tests + drift detection
│   ├── drift_summary.csv          # Feature drift report (auto-generated)
│   └── governance.md              # Governance & compliance (auto-generated)
│
├── Final_Report/                  # Final Phase: Executive Report (10 pts)
│   └── Healthcare_Insights_Report.docx
│
├── src/                           # Shared Python source
│   ├── build_features.py          # Feature engineering pipeline (train/serve parity)
│   └── api/
│       ├── app.py                 # FastAPI application (4 endpoints)
│       ├── schemas.py             # Pydantic request/response schemas
│       └── monitoring.py          # Drift detection + prediction logger
│
├── models/                        # Trained model artifacts (auto-generated)
│   ├── risk_model.joblib
│   ├── claim_model.joblib
│   ├── model_metadata.json
│   ├── aggregate_stores.json
│   └── feature_schema.json
│
├── logs/
│   └── predictions.log            # Prediction audit log (auto-generated)
│
├── hospital.db                    # SQLite database (auto-created by Phase 1)
├── requirements.txt
└── README.md 
```

---
## API Endpoints

| Endpoint | Method | Purpose | Response fields |
|---|---|---|---|
| `/health` | GET | Liveness check | `status`, `models_loaded` |
| `/version` | GET | Model metadata | `risk_model_version`, `trained_at`, etc. |
| `/predict/risk` | POST | Visit Risk: Low / Medium / High | `prediction`, `class_probabilities`, `latency_ms` |
| `/predict/claim` | POST | Claim Outcome: Paid / Pending / Rejected | `prediction`, `class_probabilities`, `latency_ms` |

**Validation errors:** HTTP 422 (schema/enum/range violations) · HTTP 400 (semantic) · HTTP 503 (models not loaded)


---

## Tech Stack

Python 3.12 · **SQLite** (built-in, no external DB) · SQLAlchemy · pandas · scikit-learn · imbalanced-learn · FastAPI · uvicorn · python-docx

---

## Phase Summary

| Phase | Points | Key Deliverables |
|---|---|---|
| 1 — SQL Analytics | 15 | `schema.sql`, `analytics_queries.sql` (15 queries) |
| 2 — EDA & Features | 15 | `01_eda.ipynb`, `model_table.csv`, `data_quality_report.md` |
| 3 — Model Development | 15 | `02_risk_model.ipynb`, `03_claim_model.ipynb`, `.joblib` files |
| 4 — Evaluation (inside Phase 3 notebooks) | 15 | Confusion matrices, permutation importance, fairness analysis, `model_card.md` |
| 5 — Deployment | 15 | `src/api/`, `Dockerfile`, `runbook.md`, `sample_request_response.md` |
| 6 — Monitoring | 15 | `monitoring.ipynb`, `drift_summary.csv`, `governance.md` |
| Final — Executive Report | 10 | `Healthcare_Insights_Report.docx` |
| **Total** | **100** | |

---

## Troubleshooting

| Problem | Cause | Fix |
|---|---|---|
| `ModuleNotFoundError` | venv not activated | `source .venv/bin/activate` |
| `FileNotFoundError: hospital.db` | Phase 1 not run | Run `Phase1_SQL/sql_analytics.ipynb` first |
| `FileNotFoundError: model_table.csv` | Phase 2 not run | Run `Phase2_EDA/01_eda.ipynb` first |
| `503 Model artifacts not loaded` | Models not trained | Run Phases 1–4 in order before starting the API |
| `422 Unprocessable Entity` | Invalid API input | Check field constraints at http://localhost:8000/docs |
| Notebook runs slowly | Large dataset + RF training | Normal — Phase 3 notebooks take ~30 sec each |
| `KeyError: 'risk'` in monitoring | aggregate_stores.json missing | Re-run Phase 2 notebook |
  
