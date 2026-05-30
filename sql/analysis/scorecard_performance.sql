-- sql/analysis/scorecard_performance.sql
-- Analytical queries for Power BI dashboard and ad-hoc analysis

-- 1. Overall model performance summary
SELECT
    model_version,
    dataset_type,
    evaluation_date,
    auc_roc,
    gini_coefficient,
    ks_statistic,
    brier_score,
    approval_rate,
    default_rate
FROM model_performance_log
ORDER BY model_version, dataset_type;

-- 2. Approval rate by score band
SELECT
    CASE
        WHEN scorecard_score >= 750 THEN '750+ (A)'
        WHEN scorecard_score >= 700 THEN '700-749 (B)'
        WHEN scorecard_score >= 650 THEN '650-699 (C)'
        WHEN scorecard_score >= 600 THEN '600-649 (D)'
        WHEN scorecard_score >= 550 THEN '550-599 (E)'
        WHEN scorecard_score >= 500 THEN '500-549 (F)'
        ELSE 'Under 500 (G)'
    END AS score_band,
    COUNT(*) AS total_applications,
    SUM(CASE WHEN approval_status = 'approved' THEN 1 ELSE 0 END) AS approved,
    ROUND(AVG(CASE WHEN approval_status = 'approved' THEN 1.0 ELSE 0.0 END), 4) AS approval_rate,
    ROUND(AVG(CASE WHEN default_flag THEN 1.0 ELSE 0.0 END), 4) AS observed_default_rate,
    ROUND(AVG(pd_predicted), 4) AS avg_predicted_pd
FROM fact_loan_performance
GROUP BY score_band
ORDER BY MIN(scorecard_score) DESC;

-- 3. Fairness metrics by protected attribute (latest audit)
SELECT
    protected_attribute,
    group_name,
    total_applications,
    approvals,
    ROUND(approval_rate, 4) AS approval_rate,
    ROUND(disparate_impact_ratio, 4) AS disparate_impact_ratio,
    CASE WHEN disparate_impact_ratio >= 0.8 THEN 'PASS' ELSE 'FAIL' END AS passes_80_rule,
    ROUND(demographic_parity, 4) AS demographic_parity_diff
FROM fairness_audit_log
WHERE audit_date = (SELECT MAX(audit_date) FROM fairness_audit_log)
ORDER BY protected_attribute, group_name;

-- 4. Monthly approval trends
SELECT
    DATE_TRUNC('month', approval_date) AS month,
    COUNT(*) AS total_applications,
    SUM(CASE WHEN approval_status = 'approved' THEN 1 ELSE 0 END) AS approvals,
    ROUND(AVG(CASE WHEN approval_status = 'approved' THEN 1.0 ELSE 0.0 END), 4) AS approval_rate,
    ROUND(AVG(scorecard_score), 1) AS avg_score
FROM fact_loan_performance
WHERE approval_date IS NOT NULL
GROUP BY month
ORDER BY month;

-- 5. Default rate by gender and score band (intersectional analysis)
SELECT
    da.gender,
    CASE
        WHEN flp.scorecard_score >= 650 THEN 'Good (650+)'
        WHEN flp.scorecard_score >= 600 THEN 'Fair (600-649)'
        ELSE 'Poor (<600)'
    END AS score_tier,
    COUNT(*) AS applications,
    ROUND(AVG(CASE WHEN flp.default_flag THEN 1.0 ELSE 0.0 END), 4) AS default_rate,
    ROUND(AVG(flp.pd_predicted), 4) AS avg_predicted_pd
FROM fact_loan_performance flp
JOIN dim_applicant da ON flp.applicant_id = da.applicant_id
WHERE flp.loan_status IN ('Fully Paid', 'Charged Off')
GROUP BY da.gender, score_tier
ORDER BY da.gender, score_tier;

-- 6. Scorecard points by feature (from config)
SELECT
    feature_name,
    bin_label,
    woe,
    points,
    model_version
FROM scorecard_config
WHERE model_version = 'v1.0'
ORDER BY feature_name, bin_min;
