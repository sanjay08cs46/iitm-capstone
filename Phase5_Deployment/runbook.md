# Deployment Runbook — Hospital Risk Intelligence API

## Prerequisites

| Requirement | Version | Notes |
|---|---|---|
| Python | 3.12.x | |
| Docker (optional) | 24.0+ | For containerised deployment |
| RAM | 4 GB+ | Models loaded into memory at startup |

No external database required — the project uses SQLite (built into Python).

---

## 1. Environment Setup

```bash
cd "path/to/IITM_Capstone Project"
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# Register Jupyter kernel
python -m ipykernel install --user --name=capstone-env --display-name "Capstone (Python 3.12)" 
```

---

## 2. Generate Model Artifacts (run notebooks in order)

The API requires trained model files. Run the notebooks in sequence:

```bash
source .venv/bin/activate
jupyter notebook 
```
Run in this order:
1. `Phase1_SQL/sql_analytics.ipynb` — creates `hospital.db` and SQL files
2. `Phase2_EDA/01_eda.ipynb` — creates `Phase2_EDA/model_table.csv`
3. `Phase3_Models/02_risk_model.ipynb` — creates `models/risk_model.joblib`
4. `Phase3_Models/03_claim_model.ipynb` — creates `models/claim_model.joblib` + executive report
5. `Phase6_Monitoring/monitoring.ipynb` — API smoke tests + drift detection

---

## 3. Run the API (local)

```bash
source .venv/bin/activate
uvicorn src.api.app:app --reload --host 0.0.0.0 --port 8000 
```

Verify:
```bash
curl http://localhost:8000/health
# Expected: {"status":"ok","models_loaded":true} 
```
Interactive docs: http://localhost:8000/docs

---

## 4. Docker Build & Run

Build from project root (context must include `src/`, `models/`, `hospital.db`):

```bash
docker build -f Phase5_Deployment/Dockerfile -t hospital-risk-api:1.0.0 .

docker run -d \
  --name hospital-api \
  -p 8000:8000 \
  -v $(pwd)/logs:/app/logs \
  hospital-risk-api:1.0.0 
```
Verify:
```bash
curl http://localhost:8000/health
docker logs hospital-api --tail 20 
```

---

## 5. Troubleshooting

| Problem | Likely Cause | Fix |
|---|---|---|
| `503 Model artifacts not loaded` | Notebooks not run yet | Run all notebooks in order |
| `ModuleNotFoundError` | venv not activated | `source .venv/bin/activate` |
| `422 Unprocessable Entity` | Invalid request field | Check schema at `/docs` |
| `hospital.db not found` | Phase 1 notebook not run | Run `Phase1_SQL/sql_analytics.ipynb` first |
 