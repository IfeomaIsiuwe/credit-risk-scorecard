-- sql/etl/load_results_to_postgres.sql
-- ETL: Load model results into PostgreSQL for Power BI
-- Run after: python scripts/run_full_pipeline.py

-- ============================================================================
-- SECTION 1: Staging tables
-- ============================================================================

CREATE TEMP TABLE staging_applicants (
    loan_amnt DECIMAL(12,2),
    annual_inc DECIMAL(12,2),
    dti DECIMAL(5,2),
    revol_util DECIMAL(5,2),
    delinq_2yrs INTEGER,
    inq_last_6mths INTEGER,
    open_acc INTEGER,
    pub_rec INTEGER,
    total_acc INTEGER,
    credit_history_years DECIMAL(5,2),
    emp_length_numeric DECIMAL(4,2),
    term_numeric INTEGER,
    int_rate DECIMAL(5,2),
    loan_to_income DECIMAL(8,4),
    installment_to_income DECIMAL(6,4),
    has_delinquencies INTEGER,
    has_public_records INTEGER,
    multiple_inquiries INTEGER,
    high_utilization INTEGER,
    default_flag INTEGER,
    gender VARCHAR(10),
    ethnicity VARCHAR(50),
    age_group VARCHAR(20),
    estimated_age INTEGER,
    loan_status VARCHAR(50),
    loan_purpose VARCHAR(50)
);

\COPY staging_applicants FROM '/path/to/data/processed/combined_data.csv' CSV HEADER;

-- ============================================================================
-- SECTION 2: Load dimension tables
-- ============================================================================

INSERT INTO dim_applicant (
    age, gender, ethnicity, education_level, employment_status,
    occupation, years_employed, region, postcode_prefix
)
SELECT
    estimated_age,
    gender,
    ethnicity,
    'Unknown',
    CASE WHEN emp_length_numeric > 0 THEN 'Employed' ELSE 'Unemployed' END,
    'Unknown',
    emp_length_numeric,
    'US',
    'Unknown'
FROM staging_applicants;

CREATE TEMP TABLE applicant_id_map AS
SELECT
    ROW_NUMBER() OVER (ORDER BY applicant_id) AS row_num,
    applicant_id
FROM dim_applicant
ORDER BY applicant_id DESC
LIMIT (SELECT COUNT(*) FROM staging_applicants);

INSERT INTO dim_credit_history (
    applicant_id, num_credit_accounts, num_open_accounts,
    credit_utilization_pct, num_delinquencies_2yrs, num_public_records, inquiries_last_6months
)
SELECT
    m.applicant_id,
    s.total_acc,
    s.open_acc,
    s.revol_util,
    s.delinq_2yrs,
    s.pub_rec,
    s.inq_last_6mths
FROM (SELECT *, ROW_NUMBER() OVER () AS rn FROM staging_applicants) s
JOIN applicant_id_map m ON m.row_num = s.rn;

INSERT INTO dim_loan_application (
    applicant_id, loan_amount, loan_purpose, loan_term_months,
    interest_rate, monthly_income, monthly_debt_payments,
    debt_to_income_ratio, home_ownership, application_date
)
SELECT
    m.applicant_id,
    s.loan_amnt,
    COALESCE(s.loan_purpose, 'other'),
    s.term_numeric,
    s.int_rate,
    s.annual_inc / 12,
    (s.annual_inc / 12) * (s.dti / 100),
    s.dti,
    'Unknown',
    CURRENT_DATE - INTERVAL '6 months'
FROM (SELECT *, ROW_NUMBER() OVER () AS rn FROM staging_applicants) s
JOIN applicant_id_map m ON m.row_num = s.rn;

-- ============================================================================
-- SECTION 3: Load scorecard predictions
-- ============================================================================

CREATE TEMP TABLE staging_predictions (
    scorecard_score INTEGER,
    predicted_probability DECIMAL(6,4),
    decision VARCHAR(20),
    actual_default INTEGER
);

\COPY staging_predictions FROM '/path/to/data/processed/predictions.csv' CSV HEADER;

INSERT INTO fact_loan_performance (
    application_id, applicant_id, approval_status, scorecard_score,
    scorecard_grade, pd_predicted, approval_date, loan_status, default_flag
)
SELECT
    dla.application_id,
    dla.applicant_id,
    sp.decision,
    sp.scorecard_score,
    CASE
        WHEN sp.scorecard_score >= 750 THEN 'A'
        WHEN sp.scorecard_score >= 700 THEN 'B'
        WHEN sp.scorecard_score >= 650 THEN 'C'
        WHEN sp.scorecard_score >= 600 THEN 'D'
        WHEN sp.scorecard_score >= 550 THEN 'E'
        WHEN sp.scorecard_score >= 500 THEN 'F'
        ELSE 'G'
    END,
    sp.predicted_probability,
    CURRENT_DATE - INTERVAL '3 months',
    CASE WHEN sp.actual_default = 1 THEN 'Charged Off' ELSE 'Fully Paid' END,
    sp.actual_default::BOOLEAN
FROM (SELECT *, ROW_NUMBER() OVER () AS rn FROM staging_predictions) sp
JOIN applicant_id_map m ON m.row_num = sp.rn
JOIN dim_loan_application dla ON dla.applicant_id = m.applicant_id;

-- ============================================================================
-- SECTION 4: Fairness audit metrics
-- ============================================================================

INSERT INTO fairness_audit_log (
    model_version, audit_date, protected_attribute, group_name,
    total_applications, approvals, approval_rate, default_rate,
    demographic_parity, disparate_impact_ratio
)
SELECT
    'v1.0',
    CURRENT_DATE,
    'gender',
    da.gender,
    COUNT(*),
    SUM(CASE WHEN flp.approval_status = 'approved' THEN 1 ELSE 0 END),
    ROUND(AVG(CASE WHEN flp.approval_status = 'approved' THEN 1.0 ELSE 0.0 END), 4),
    ROUND(AVG(CASE WHEN flp.default_flag THEN 1.0 ELSE 0.0 END), 4),
    ABS(ROUND(AVG(CASE WHEN flp.approval_status = 'approved' THEN 1.0 ELSE 0.0 END)
        - (SELECT AVG(CASE WHEN approval_status = 'approved' THEN 1.0 ELSE 0.0 END)
           FROM fact_loan_performance), 4)),
    ROUND(
        AVG(CASE WHEN flp.approval_status = 'approved' THEN 1.0 ELSE 0.0 END) /
        NULLIF((SELECT MAX(sub.ar) FROM (
            SELECT AVG(CASE WHEN approval_status = 'approved' THEN 1.0 ELSE 0.0 END) AS ar
            FROM fact_loan_performance fp2
            JOIN dim_applicant da2 ON fp2.applicant_id = da2.applicant_id
            GROUP BY da2.gender
        ) sub), 0), 4)
FROM fact_loan_performance flp
JOIN dim_applicant da ON flp.applicant_id = da.applicant_id
GROUP BY da.gender;

INSERT INTO fairness_audit_log (
    model_version, audit_date, protected_attribute, group_name,
    total_applications, approvals, approval_rate, default_rate,
    demographic_parity, disparate_impact_ratio
)
SELECT
    'v1.0',
    CURRENT_DATE,
    'ethnicity',
    da.ethnicity,
    COUNT(*),
    SUM(CASE WHEN flp.approval_status = 'approved' THEN 1 ELSE 0 END),
    ROUND(AVG(CASE WHEN flp.approval_status = 'approved' THEN 1.0 ELSE 0.0 END), 4),
    ROUND(AVG(CASE WHEN flp.default_flag THEN 1.0 ELSE 0.0 END), 4),
    ABS(ROUND(AVG(CASE WHEN flp.approval_status = 'approved' THEN 1.0 ELSE 0.0 END)
        - (SELECT AVG(CASE WHEN approval_status = 'approved' THEN 1.0 ELSE 0.0 END)
           FROM fact_loan_performance), 4)),
    ROUND(
        AVG(CASE WHEN flp.approval_status = 'approved' THEN 1.0 ELSE 0.0 END) /
        NULLIF((SELECT MAX(sub.ar) FROM (
            SELECT AVG(CASE WHEN approval_status = 'approved' THEN 1.0 ELSE 0.0 END) AS ar
            FROM fact_loan_performance fp2
            JOIN dim_applicant da2 ON fp2.applicant_id = da2.applicant_id
            GROUP BY da2.ethnicity
        ) sub), 0), 4)
FROM fact_loan_performance flp
JOIN dim_applicant da ON flp.applicant_id = da.applicant_id
GROUP BY da.ethnicity;

-- ============================================================================
-- SECTION 5: Model performance log
-- ============================================================================

CREATE TEMP TABLE staging_scorecard (
    feature VARCHAR(100),
    bin VARCHAR(50),
    woe DECIMAL(10,6),
    points INTEGER
);

\COPY staging_scorecard FROM '/path/to/models/production/scorecard_points_table.csv' CSV HEADER;

INSERT INTO scorecard_config (model_version, feature_name, bin_label, woe, points)
SELECT 'v1.0', feature, bin, woe, points FROM staging_scorecard;

-- ============================================================================
-- VERIFICATION
-- ============================================================================

SELECT 'dim_applicant' AS tbl, COUNT(*) AS n FROM dim_applicant
UNION ALL SELECT 'dim_credit_history', COUNT(*) FROM dim_credit_history
UNION ALL SELECT 'dim_loan_application', COUNT(*) FROM dim_loan_application
UNION ALL SELECT 'fact_loan_performance', COUNT(*) FROM fact_loan_performance
UNION ALL SELECT 'fairness_audit_log', COUNT(*) FROM fairness_audit_log
UNION ALL SELECT 'scorecard_config', COUNT(*) FROM scorecard_config;

SELECT
    protected_attribute,
    group_name,
    approval_rate,
    disparate_impact_ratio,
    CASE WHEN disparate_impact_ratio >= 0.8 THEN 'PASS' ELSE 'FAIL' END AS passes_80_rule
FROM fairness_audit_log
WHERE audit_date = CURRENT_DATE
ORDER BY protected_attribute, group_name;

COMMIT;
