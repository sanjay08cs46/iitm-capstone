-- OP1: Top 10 Departments by Visit Volume
SELECT department, COUNT(visit_id) AS total_visits
FROM   visits
GROUP BY department
ORDER BY total_visits DESC
LIMIT 10

-- OP2: Top 5 by Average LOS
SELECT department, ROUND(AVG(length_of_stay_hours), 2) AS avg_los_hours
FROM   visits
GROUP BY department
ORDER BY avg_los_hours DESC
LIMIT 5

-- OP3: % High-Risk Visits per Department
SELECT department,
       COUNT(visit_id) AS total_visits,
       SUM(CASE WHEN risk_score = "High" THEN 1 ELSE 0 END) AS high_risk_visits,
       ROUND(100.0 * SUM(CASE WHEN risk_score = "High" THEN 1 ELSE 0 END)
             / COUNT(visit_id), 2) AS pct_high_risk
FROM   visits
GROUP BY department
ORDER BY pct_high_risk DESC

-- OP4: Average Visits per Patient by City
SELECT p.city,
       COUNT(v.visit_id)            AS total_visits,
       COUNT(DISTINCT p.patient_id) AS unique_patients,
       ROUND(1.0 * COUNT(v.visit_id) / COUNT(DISTINCT p.patient_id), 2) AS avg_visits_per_patient
FROM   patients p
JOIN   visits   v ON p.patient_id = v.patient_id
GROUP BY p.city
ORDER BY avg_visits_per_patient DESC

-- OP5: Doctors with Most High-Risk Visits
SELECT doctor_id, COUNT(visit_id) AS high_risk_visits
FROM   visits
WHERE  risk_score = "High"
GROUP BY doctor_id
ORDER BY high_risk_visits DESC
LIMIT 10

-- FN1: Top Insurers by Total Billed
SELECT p.insurance_provider,
       ROUND(SUM(b.billed_amount), 2) AS total_billed
FROM   billing  b
JOIN   visits   v ON b.visit_id   = v.visit_id
JOIN   patients p ON v.patient_id = p.patient_id
GROUP BY p.insurance_provider
ORDER BY total_billed DESC
LIMIT 10

-- FN2: Insurer Rejection Rates
SELECT p.insurance_provider,
       COUNT(b.bill_id) AS total_claims,
       SUM(CASE WHEN b.claim_status = "Rejected" THEN 1 ELSE 0 END) AS rejected_claims,
       ROUND(100.0 * SUM(CASE WHEN b.claim_status = "Rejected" THEN 1 ELSE 0 END)
             / COUNT(b.bill_id), 2) AS rejection_rate_pct
FROM   billing  b
JOIN   visits   v ON b.visit_id   = v.visit_id
JOIN   patients p ON v.patient_id = p.patient_id
GROUP BY p.insurance_provider
ORDER BY rejection_rate_pct DESC
LIMIT 5

-- FN3: Average Payment Delay by Insurer
SELECT p.insurance_provider,
       ROUND(AVG(b.payment_days), 1) AS avg_payment_days,
       SUM(CASE WHEN b.payment_days IS NULL THEN 1 ELSE 0 END) AS unpaid_claims
FROM   billing  b
JOIN   visits   v ON b.visit_id   = v.visit_id
JOIN   patients p ON v.patient_id = p.patient_id
GROUP BY p.insurance_provider
ORDER BY avg_payment_days DESC

-- FN4: Revenue Realization by Department
SELECT v.department,
       ROUND(SUM(b.billed_amount), 2)                          AS total_billed,
       ROUND(SUM(COALESCE(b.approved_amount, 0)), 2)           AS total_approved,
       ROUND(100.0 * SUM(COALESCE(b.approved_amount, 0))
             / NULLIF(SUM(b.billed_amount), 0), 2)             AS realization_pct
FROM   billing b
JOIN   visits  v ON b.visit_id = v.visit_id
GROUP BY v.department
ORDER BY realization_pct ASC

-- FN5: High-Billed Zero-Approved Claims
SELECT b.bill_id, v.department, p.insurance_provider,
       b.billed_amount, b.approved_amount, b.claim_status
FROM   billing  b
JOIN   visits   v ON b.visit_id   = v.visit_id
JOIN   patients p ON v.patient_id = p.patient_id
WHERE  b.billed_amount >= 43951.0745
  AND (b.approved_amount = 0 OR b.approved_amount IS NULL)
ORDER BY b.billed_amount DESC
LIMIT 20

-- DQ1: Visits Without Billing
SELECT COUNT(v.visit_id) AS visits_without_billing
FROM   visits v LEFT JOIN billing b ON v.visit_id = b.visit_id
WHERE  b.bill_id IS NULL

-- DQ2: Billing Without Visit
SELECT COUNT(b.bill_id) AS billing_without_visit
FROM   billing b LEFT JOIN visits v ON b.visit_id = v.visit_id
WHERE  v.visit_id IS NULL

-- DQ3: Duplicate patient_id
SELECT patient_id, COUNT(*) AS cnt
FROM   patients GROUP BY patient_id HAVING COUNT(*) > 1

-- DQ4a: Missing LOS
SELECT COUNT(*) AS missing_or_invalid_los FROM visits
WHERE  length_of_stay_hours IS NULL OR length_of_stay_hours <= 0

-- DQ5: Visits with Missing Insurer
SELECT COUNT(v.visit_id) AS visits_missing_insurer
FROM   visits v JOIN patients p ON v.patient_id = p.patient_id
WHERE  p.insurance_provider IS NULL OR p.insurance_provider = ""

