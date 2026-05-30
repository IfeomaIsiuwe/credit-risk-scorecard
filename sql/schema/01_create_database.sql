-- sql/schema/01_create_database.sql

CREATE TABLE IF NOT EXISTS dim_applicant (
    applicant_id SERIAL PRIMARY KEY,
    age INTEGER,
    gender VARCHAR(10),
    ethnicity VARCHAR(50),
    education_level VARCHAR(50),
    employment_status VARCHAR(50),
    occupation VARCHAR(100),
    years_employed DECIMAL(5,2),
    region VARCHAR(50),
    postcode_prefix VARCHAR(4),
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS dim_credit_history (
    credit_history_id SERIAL PRIMARY KEY,
    applicant_id INTEGER REFERENCES dim_applicant(applicant_id),
    credit_score INTEGER,
    num_credit_accounts INTEGER,
    num_open_accounts INTEGER,
    total_credit_limit DECIMAL(12,2),
    credit_utilization_pct DECIMAL(5,2),
    num_delinquencies_2yrs INTEGER,
    num_public_records INTEGER,
    months_since_last_delinquency INTEGER,
    inquiries_last_6months INTEGER,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS dim_loan_application (
    application_id SERIAL PRIMARY KEY,
    applicant_id INTEGER REFERENCES dim_applicant(applicant_id),
    loan_amount DECIMAL(12,2),
    loan_purpose VARCHAR(50),
    loan_term_months INTEGER,
    interest_rate DECIMAL(5,2),
    monthly_income DECIMAL(10,2),
    monthly_debt_payments DECIMAL(10,2),
    debt_to_income_ratio DECIMAL(5,2),
    home_ownership VARCHAR(20),
    application_date DATE,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS fact_loan_performance (
    loan_id SERIAL PRIMARY KEY,
    application_id INTEGER REFERENCES dim_loan_application(application_id),
    applicant_id INTEGER REFERENCES dim_applicant(applicant_id),
    approval_status VARCHAR(20),
    scorecard_score INTEGER,
    scorecard_grade VARCHAR(2),
    pd_predicted DECIMAL(5,4),
    approval_date DATE,
    loan_funded_date DATE,
    loan_status VARCHAR(30),
    months_since_origination INTEGER,
    default_flag BOOLEAN,
    default_date DATE,
    total_payments_made DECIMAL(12,2),
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS scorecard_config (
    config_id SERIAL PRIMARY KEY,
    model_version VARCHAR(20),
    feature_name VARCHAR(100),
    bin_label VARCHAR(50),
    bin_min DECIMAL(12,2),
    bin_max DECIMAL(12,2),
    woe DECIMAL(10,6),
    points INTEGER,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS fairness_audit_log (
    audit_id SERIAL PRIMARY KEY,
    model_version VARCHAR(20),
    audit_date DATE,
    protected_attribute VARCHAR(50),
    group_name VARCHAR(50),
    total_applications INTEGER,
    approvals INTEGER,
    approval_rate DECIMAL(5,4),
    default_rate DECIMAL(5,4),
    demographic_parity DECIMAL(5,4),
    equalized_odds_diff DECIMAL(5,4),
    disparate_impact_ratio DECIMAL(5,4),
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS model_performance_log (
    performance_id SERIAL PRIMARY KEY,
    model_version VARCHAR(20),
    evaluation_date DATE,
    dataset_type VARCHAR(20),
    auc_roc DECIMAL(5,4),
    gini_coefficient DECIMAL(5,4),
    ks_statistic DECIMAL(5,4),
    brier_score DECIMAL(5,4),
    psi_score DECIMAL(5,4),
    approval_rate DECIMAL(5,4),
    default_rate DECIMAL(5,4),
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE INDEX IF NOT EXISTS idx_applicant_gender ON dim_applicant(gender);
CREATE INDEX IF NOT EXISTS idx_applicant_ethnicity ON dim_applicant(ethnicity);
CREATE INDEX IF NOT EXISTS idx_loan_perf_applicant ON fact_loan_performance(applicant_id);
CREATE INDEX IF NOT EXISTS idx_loan_perf_approval_date ON fact_loan_performance(approval_date);
CREATE INDEX IF NOT EXISTS idx_fairness_audit_date ON fairness_audit_log(audit_date, protected_attribute);
