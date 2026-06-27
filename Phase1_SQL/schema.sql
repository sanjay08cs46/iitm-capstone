
DROP TABLE IF EXISTS billing;
DROP TABLE IF EXISTS visits;
DROP TABLE IF EXISTS patients;

CREATE TABLE patients (
    patient_id         INTEGER  PRIMARY KEY,
    age                INTEGER  NOT NULL,
    gender             TEXT     NOT NULL,
    city               TEXT     NOT NULL,
    insurance_provider TEXT     NOT NULL,
    chronic_flag       INTEGER  NOT NULL DEFAULT 0,
    registration_date  DATE     NOT NULL
);

CREATE TABLE visits (
    visit_id             INTEGER  PRIMARY KEY,
    patient_id           INTEGER  NOT NULL,
    visit_date           DATE     NOT NULL,
    department           TEXT     NOT NULL,
    visit_type           TEXT     NOT NULL,
    length_of_stay_hours REAL,
    risk_score           TEXT,
    doctor_id            INTEGER,
    FOREIGN KEY (patient_id) REFERENCES patients(patient_id)
);

CREATE TABLE billing (
    bill_id         INTEGER  PRIMARY KEY,
    visit_id        INTEGER  NOT NULL,
    billed_amount   REAL     NOT NULL,
    approved_amount REAL,
    claim_status    TEXT     NOT NULL,
    payment_days    INTEGER,
    billing_date    DATE     NOT NULL,
    FOREIGN KEY (visit_id) REFERENCES visits(visit_id)
);

CREATE INDEX IF NOT EXISTS idx_visits_date      ON visits(visit_date);
CREATE INDEX IF NOT EXISTS idx_visits_dept      ON visits(department);
CREATE INDEX IF NOT EXISTS idx_visits_patient   ON visits(patient_id);
CREATE INDEX IF NOT EXISTS idx_patients_insurer ON patients(insurance_provider);
CREATE INDEX IF NOT EXISTS idx_billing_visit    ON billing(visit_id);
CREATE INDEX IF NOT EXISTS idx_billing_status   ON billing(claim_status);
