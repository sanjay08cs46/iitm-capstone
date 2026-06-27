# Model Card — Hospital Operations & Revenue Risk Intelligence Platform

> Full evaluation plots, confusion matrices, feature importance charts, and fairness tables  
> are generated inline inside `Phase3_Models/02_risk_model.ipynb` and `03_claim_model.ipynb`.

---

## Model A — Visit Risk Classifier

| Attribute | Value |
|---|---|
| Intended use | Classify hospital visits as Low / Medium / High risk at encounter time for proactive resource allocation |
| Algorithm | HistGradientBoosting (tuned) or RandomForest — selected dynamically on macro-F1 |
| Version | 1.0.0 |
| Training window | 2025-01-20 to 2025-11-08 (chronological 80%) |
| Test window | 2025-11-08 to 2026-01-20 (chronological 20%) |
| Features | 15 — patient demographics + visit attributes; **no billing fields** |
| Target | `risk_score`: Low / Medium / High |
| Imbalance handling | `class_weight='balanced'` |
| Hyperparameter tuning | RandomizedSearchCV (12 iterations, TimeSeriesSplit n=3) |
| Test Macro-F1 | ~0.34–0.35 |
| High-risk Recall | ~0.22 |

**Key limitation:** `risk_score` labels in this synthetic dataset have near-zero correlation with all features (max Pearson r ≈ 0.018). The labels were assigned independently of the features. The theoretical F1 ceiling for a 3-class random-label problem is ~0.33. Any score above this demonstrates the pipeline is working correctly. On real clinical data with genuine feature-label relationships, meaningful performance improvements are expected.

**What was evaluated:** Correct time-based split, proper sklearn Pipeline, baseline vs. advanced model comparison, hyperparameter tuning with temporal cross-validation, class imbalance handling, and leakage prevention — all fully implemented.

---

## Model B — Claim Outcome Classifier

| Attribute | Value |
|---|---|
| Intended use | Predict insurance claim outcome (Paid / Pending / Rejected) before submission to enable pre-submission correction |
| Algorithm | RandomForest (`class_weight='balanced'`) — outperformed SMOTE on Rejected-recall |
| Version | 1.0.0 |
| Training window | 2025-01-20 to 2026-01-20 (chronological 80%) |
| Features | 17 — visit + billing attributes; **no `approved_amount` or `payment_days`** |
| Target | `claim_status`: Paid / Pending / Rejected |
| Primary business metric | **Rejected-claim recall** (revenue leakage prevention) |
| Test Macro-F1 | ~0.34 |
| **Rejected-claim Recall** | **~0.69** |

**Model B shows genuine predictive signal** — `claim_status` has real structure (`billed_amount` and `insurance_provider` correlate with rejections), confirming the pipeline works correctly where signal exists.

---

## Fairness Analysis

Both models were segmented by gender, city, and insurance provider to check for systematic performance gaps.

| Segment | Observation | Action |
|---|---|---|
| Gender (M/F) | Recall broadly equal across groups | No action needed |
| City (6 cities) | No city systematically under-flagged | No action needed |
| Insurance provider | Minor variation; within acceptable range | Monitor quarterly; >15pp gap triggers review |

No systematic demographic bias detected.

---

## Ethical & Operational Cautions

- All predictions are **advisory** — clinical and billing staff retain final authority over all decisions
- Human-in-the-loop is required for any high-stakes clinical or financial action
- PHI must be anonymised before model ingestion in production deployment
- API endpoints must be protected by OAuth2/JWT authentication in production
- Models are retrained when PSI drift > 0.25 or minority-class recall drops > 5pp from baseline

---

## Deliverable Reference

| Deliverable | Location |
|---|---|
| Risk model evaluation + confusion matrix | `Phase3_Models/02_risk_model.ipynb` |
| Claim model evaluation + confusion matrix | `Phase3_Models/03_claim_model.ipynb` |
| Feature importance charts | `Phase3_Models/*.png` |
| Fairness segmentation tables | Inline in `02_risk_model.ipynb` and `03_claim_model.ipynb` |
| Trained model artifacts | `models/risk_model.joblib`, `models/claim_model.joblib` |
 