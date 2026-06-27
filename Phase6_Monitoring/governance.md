# Governance & Compliance Documentation

## System Assumptions
1. All training data is anonymised/synthetic — no real PHI was processed
2. `risk_score` labels reflect the hospital existing clinical triage protocol
3. Insurance provider and department names are stable year-over-year
4. `visit_date` and `billing_date` are accurately and consistently recorded at source

## System Limitations
1. Synthetic data — models require recalibration before real-world deployment
2. `risk_score` labels have near-zero feature correlation — performance will improve on real data
3. No causal claims — models identify statistical correlations only
4. New insurers, departments, or cities receive zero OHE contribution (`handle_unknown=ignore`)
5. Predicted probabilities are not formally calibrated — treat as relative risk indicators

## Auditability
| Mechanism | Detail |
|---|---|
| Prediction audit log | `logs/predictions.log` — one JSON line per prediction with timestamp, model version, SHA-256 feature hash |
| Model versioning | `models/model_metadata.json` — records version, training date, data window, metrics, library versions |
| Feature parity | `models/aggregate_stores.json` — train-fitted aggregate maps ensure serving features match training exactly |
| Schema versioning | `models/feature_schema.json` — all features, allowed values, numeric ranges |

## Retraining Strategy
| Trigger | Threshold | Action |
|---|---|---|
| Feature PSI | > 0.25 | Initiate retrain review within 2 weeks |
| Prediction class shift | > 10pp change | Escalate to model team |
| Minority-class recall drop | > 5pp below baseline | Emergency retrain |
| New entity | New insurer, dept, or city added | Schema update + retrain |

**Retraining process:** Collect ≥3 months recent labelled data → retrain with identical `src/build_features.py` pipeline → shadow-evaluate → promote only if minority-class recall meets or exceeds baseline → archive previous version.

## Compliance
| Requirement | Implementation |
|---|---|
| PHI handling | Anonymise all PII before model ingestion in production |
| Access control | API endpoints must use OAuth2/JWT in production |
| Human-in-the-loop | All predictions advisory — clinical/billing staff retain final authority |
| Audit retention | Prediction logs retained minimum 3 years |
| Fairness monitoring | Fairness analysis by gender, city, insurer at every model version |
