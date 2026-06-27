# Sample API Requests and Responses
## Phase 5 | Rubric: Deployment Documentation (7.5 pts)

All examples use `curl`. Replace `localhost:8000` with your deployment host.

---

## GET /health — Liveness Check

### Request
```bash
curl -s http://localhost:8000/health 
```

### Response (200 OK — models loaded)
```json
{
"status": "ok",
"models_loaded": true
} 
```

### Response (200 OK — models not yet loaded)
```json
{
"status": "ok",
"models_loaded": false
} 
```

## GET /version — Model Version Metadata
### Request
```bash
curl -s http://localhost:8000/version 
```

### Response (200 OK)
```json
{
"risk_model_version": "1.0.0",
"claim_model_version": "1.0.0",
"trained_at": "2026-06-22T10:00:00Z",
"risk_train_date_range": "2025-01-20 to 2025-12-07",
"claim_train_date_range": "2025-01-20 to 2025-12-07",
"sklearn_version": "1.5.0"
} 
```

---

## POST /predict/risk — Visit Risk Classification

### Request (valid — High risk expected)
```bash
curl -s -X POST http://localhost:8000/predict/risk \
-H "Content-Type: application/json" \
-d '{
"patient_id": 123,
"age": 72,
"gender": "M",
"city": "Chennai",
"insurance_provider": "HealthPlus",
"chronic_flag": 1,
"registration_date": "2025-01-15",
"department": "ICU",
"visit_type": "ICU",
"visit_date": "2025-11-20",
"length_of_stay_hours": 120.0,
"doctor_id": 101
}' 
```

### Response (200 OK)
```json
{
"request_id": "a3f82c1d-9b4e-4f23-b7d1-0c45e123fd89",
"prediction": "High",
"class_probabilities": {
"High": 0.7823,
"Low": 0.0912,
"Medium": 0.1265
},
"model_version": "1.0.0",
"latency_ms": 12.43
} 
```

### Request (valid — Low risk expected)
```bash
curl -s -X POST http://localhost:8000/predict/risk \
  -H "Content-Type: application/json" \
  -d '{
    "patient_id": 500,
    "age": 28,
    "gender": "F",
    "city": "Bangalore",
    "insurance_provider": "CareOne",
    "chronic_flag": 0,
    "registration_date": "2025-06-01",
    "department": "General",
    "visit_type": "OPD",
    "visit_date": "2025-10-15",
    "length_of_stay_hours": 2.5
  }' 
```  

### Response (200 OK)
```json
{
  "request_id": "b1d04f7a-2c8a-4e17-a9c2-1f56d234ab01",
  "prediction": "Low",
  "class_probabilities": {
    "High": 0.0342,
    "Low": 0.8901,
    "Medium": 0.0757
  },
  "model_version": "1.0.0",
  "latency_ms": 8.21
} 
```

### Request (invalid — age out of range)
```bash
curl -s -X POST http://localhost:8000/predict/risk \
-H "Content-Type: application/json" \
-d '{
"patient_id": 123,
"age": 999,
"gender": "M",
"city": "Delhi",
"insurance_provider": "CareOne",
"chronic_flag": 0,
"registration_date": "2025-01-01",
"department": "General",
"visit_type": "OPD",
"visit_date": "2025-10-01",
"length_of_stay_hours": 3.0
}' 
```

### Response (422 Unprocessable Entity — Pydantic validation failure)
```json
{
"detail": [
{
"type": "less_than_equal",
"loc": ["body", "age"],
"msg": "Input should be less than or equal to 120",
"input": 999
}
]
} 
```

### Request (invalid — unknown department)
```bash
curl -s -X POST http://localhost:8000/predict/risk \
-H "Content-Type: application/json" \
-d '{
"patient_id": 123,
"age": 45,
"gender": "M",
"city": "Delhi",
"insurance_provider": "CareOne",
"chronic_flag": 0,
"registration_date": "2025-01-01",
"department": "Dermatology",
"visit_type": "OPD",
"visit_date": "2025-10-01",
"length_of_stay_hours": 3.0
}' 
```

### Response (422 — enum validation failure)
```json
{
"detail": [
{
"type": "enum",
"loc": ["body", "department"],
"msg": "Input should be 'General', 'ER', 'Neurology', 'Orthopedics', 'Cardiology' or 'ICU'",
"input": "Dermatology"
}
]
} 
```
---

## POST /predict/claim — Claim Outcome Classification

### Request (valid — Rejection risk)
```bash
curl -s -X POST http://localhost:8000/predict/claim \
-H "Content-Type: application/json" \
-d '{
"patient_id": 789,
"age": 65,
"gender": "M",
"city": "Hyderabad",
"insurance_provider": "MediCareX",
"chronic_flag": 1,
"registration_date": "2025-02-10",
"department": "Cardiology",
"visit_type": "ER",
"visit_date": "2025-11-05",
"length_of_stay_hours": 48.0,
"risk_score": "High",
"billed_amount": 95000.0,
"billing_date": "2025-11-07"
}' 
```

### Response (200 OK)
```json
{
"request_id": "c7e13b2f-4d9a-5f28-c0e3-2g67e345bc12",
"prediction": "Rejected",
"class_probabilities": {
"Paid": 0.2134,
"Pending": 0.1523,
"Rejected": 0.6343
},
"model_version": "1.0.0",
"latency_ms": 14.87
} 
```

### Request (invalid — negative billed_amount)
```bash
curl -s -X POST http://localhost:8000/predict/claim \
  -H "Content-Type: application/json" \
  -d '{
    "patient_id": 789,
    "age": 45,
    "gender": "F",
    "city": "Pune",
    "insurance_provider": "CareOne",
    "chronic_flag": 0,
    "registration_date": "2025-01-01",
    "department": "General",
    "visit_type": "OPD",
    "visit_date": "2025-10-01",
    "length_of_stay_hours": 3.0,
    "risk_score": "Low",
    "billed_amount": -500.0,
    "billing_date": "2025-10-03"
  }' 
```

### Response (422 Unprocessable Entity)
```json
{
  "detail": [
    {
      "type": "greater_than_equal",
      "loc": ["body", "billed_amount"],
      "msg": "Input should be greater than or equal to 0",
      "input": -500.0
    }
  ]
} 
```

## Error Reference
| HTTP Code | Meaning | When |
|---|---|---|
| 200 | Success | Valid request, prediction returned |
| 400 | Bad Request | Semantic validation failure (out-of-range after leakage check) |
| 422 | Unprocessable Entity | Pydantic schema violation (wrong type / enum / range) |
| 503 | Service Unavailable | Model artifacts not loaded (run notebook first) |
| 500 | Internal Server Error | Unexpected server-side error (see logs) |