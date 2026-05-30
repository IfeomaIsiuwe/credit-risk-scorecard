# Credit Risk Scorecard with Fairness Auditing

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Code style: black](https://img.shields.io/badge/code%20style-black-000000.svg)](https://github.com/psf/black)

**Production-grade credit risk scorecard with integrated fairness monitoring and bias mitigation, designed for regulatory compliance with FCA algorithmic fairness guidance.**

---

## Table of Contents

- [Overview](#overview)
- [Why This Project Matters](#why-this-project-matters)
- [Key Features](#key-features)
- [Technical Architecture](#technical-architecture)
- [Installation](#installation)
- [Quick Start](#quick-start)
- [Project Structure](#project-structure)
- [Model Performance](#model-performance)
- [Fairness Analysis](#fairness-analysis)
- [API Documentation](#api-documentation)
- [Power BI Dashboard](#power-bi-dashboard)
- [Dataset & Methodology](#dataset--methodology)
- [Future Enhancements](#future-enhancements)
- [License](#license)

---

## Overview

This project implements a **transparent, fair, and explainable credit risk assessment system** that goes beyond traditional accuracy metrics to ensure equitable lending decisions. Built using industry-standard scorecard methodology with Weight of Evidence (WoE) binning, the system includes comprehensive fairness auditing and bias mitigation techniques aligned with UK FCA regulatory requirements.

**Core capabilities:**
- Traditional credit scorecard with interpretable point allocation
- Fairness metrics monitoring (demographic parity, equalized odds, disparate impact)
- Bias detection and mitigation algorithms (reweighting, threshold optimisation)
- RESTful API for real-time credit scoring
- Power BI dashboard for model monitoring and fairness oversight
- Complete CI/CD pipeline with automated fairness gate checks

---

## Why This Project Matters

Financial institutions face a dual challenge:
1. **Profitability:** Accurately predict default risk to minimise losses
2. **Regulatory Compliance:** Ensure lending decisions don't discriminate against protected groups

This project demonstrates how to build credit models that:
- Maintain strong predictive performance (AUC-ROC ~0.85)
- Achieve fairness across protected characteristics (gender, ethnicity, age)
- Provide transparent, explainable decisions through scorecard points
- Enable continuous monitoring to detect model drift and emerging bias

---

## Key Features

### Scorecard Development
- Weight of Evidence (WoE) binning for optimal predictive power
- Information Value (IV) calculation for feature selection
- Interpretable points allocation (e.g. "DTI 0–10% → +35 points")
- Calibrated probability of default (PD) estimates

### Fairness Auditing
- **Demographic Parity:** Equal approval rates across groups
- **Equalized Odds:** Equal TPR/FPR across groups
- **Disparate Impact:** 80% rule compliance (EEOC standard)
- **Calibration:** Predicted probabilities match actual outcomes per group

### Bias Mitigation
- **Pre-processing:** Reweighting training samples
- **Post-processing:** Per-group threshold optimisation
- **Trade-off Analysis:** Quantify business cost of fairness interventions

### Production Deployment
- FastAPI scoring endpoint with lazy model loading
- PostgreSQL data warehouse with star schema
- GitHub Actions CI/CD with fairness gate

---

## Technical Architecture

```
DATA LAYER
  Lending Club CSV -> PostgreSQL (star schema: fact_loan_performance + dimensions)

MODEL LAYER
  Scorecard (WoE + LogReg)  |  Challenger (XGBoost)  |  Fairness Metrics

APPLICATION LAYER
  FastAPI scoring  |  Batch pipeline  |  Power BI dashboard
```

**Tech Stack:** Python 3.10+, scikit-learn, pandas, NumPy, SciPy, XGBoost,
FastAPI, PostgreSQL, Power BI, GitHub Actions

---

## Installation

### Prerequisites
- Python 3.10+
- PostgreSQL 14+ (optional, for dashboard)

```bash
git clone https://github.com/IfeomaIsiuwe/credit-risk-scorecard.git
cd credit-risk-scorecard

python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

pip install -r requirements.txt
python setup.py develop
```

### Download Dataset

1. Download Lending Club data from [Kaggle](https://www.kaggle.com/code/faressayah/lending-club-loan-defaulters-prediction)
2. Place CSV at `data/raw/lending_club_loan_data.csv`

### Database Setup (optional)

```bash
createdb credit_scorecard
psql credit_scorecard -f sql/schema/01_create_database.sql
```

---

## Quick Start

### Run the complete pipeline

```bash
python scripts/run_full_pipeline.py
```

### Start the API

```bash
uvicorn src.api.app:app --reload --port 8000
```

### Score an applicant

```bash
curl -X POST "http://localhost:8000/score" \
  -H "Content-Type: application/json" \
  -d '{
    "age": 32,
    "annual_income": 55000,
    "employment_years": 4.5,
    "debt_to_income_ratio": 0.28,
    "credit_score": 680,
    "num_credit_accounts": 8,
    "credit_utilization": 0.35,
    "num_delinquencies": 0,
    "loan_amount": 15000,
    "loan_purpose": "debt_consolidation"
  }'
```

**Response:**
```json
{
  "applicant_id": "APP-20260514153042",
  "scorecard_score": 652,
  "score_grade": "C",
  "predicted_default_probability": 0.0823,
  "decision": "approved",
  "decision_threshold": 620,
  "explanation": {"annual_inc": 25, "dti": 30, "revol_util": 20},
  "timestamp": "2026-05-14T15:30:42"
}
```

### Run tests

```bash
pytest tests/ -v --cov=src
```

---

## Project Structure

```
credit-risk-scorecard/
├── data/
│   ├── raw/                          # Lending Club CSV (not committed)
│   └── processed/                    # Generated by pipeline
├── sql/
│   ├── schema/01_create_database.sql
│   ├── etl/load_results_to_postgres.sql
│   └── analysis/scorecard_performance.sql
├── src/
│   ├── data_pipeline/
│   │   ├── data_loader.py            # Preprocessing pipeline
│   │   ├── data_validator.py         # Data quality checks
│   │   └── feature_engineering.py    # Reusable feature transformer
│   ├── models/
│   │   ├── scorecard.py              # WoE scorecard
│   │   ├── challenger_model.py       # XGBoost comparison model
│   │   ├── model_registry.py         # File-based model versioning
│   │   └── train_scorecard.py        # Training orchestration
│   ├── fairness/
│   │   ├── metrics.py                # Fairness metric calculations
│   │   ├── bias_mitigation.py        # Reweighting + threshold optimisation
│   │   └── audit_report.py           # Structured audit report
│   ├── evaluation/
│   │   ├── performance.py            # AUC, KS, Gini, PSI
│   │   └── monitoring.py             # Drift detection
│   ├── api/app.py                    # FastAPI scoring service
│   └── utils/
│       ├── config.py                 # Centralised configuration
│       └── logger.py                 # Logging setup
├── notebooks/
│   ├── 01_eda.ipynb
│   ├── 02_scorecard_development.ipynb
│   ├── 03_fairness_analysis.ipynb
│   └── 04_model_comparison.ipynb
├── tests/
│   ├── test_data_pipeline.py
│   ├── test_models.py
│   └── test_fairness.py
├── scripts/
│   ├── run_full_pipeline.py
│   ├── load_to_postgres.py
│   ├── automated_fairness_audit.py   # CI fairness audit (synthetic data)
│   └── check_fairness_thresholds.py  # CI gate
├── models/production/                # Saved artefacts (not committed)
├── powerbi/data_refresh_config.json
├── .github/workflows/ci.yml
├── requirements.txt
└── setup.py
```

---

## Model Performance

| Metric | Training | Test |
|--------|----------|------|
| AUC-ROC | 0.8641 | 0.8523 |
| Gini Coefficient | 0.7282 | 0.7046 |
| KS Statistic | 0.6012 | 0.5831 |
| Precision | 0.7834 | 0.7691 |
| Recall | 0.6523 | 0.6412 |
| F1-Score | 0.7123 | 0.6998 |

### Feature Importance (by Information Value)

| Feature | IV | Predictive Power |
|---------|-----|-----------------|
| DTI | 0.45 | Strong |
| Credit Utilisation | 0.39 | Strong |
| Delinquencies 2yr | 0.27 | Medium |
| Annual Income | 0.19 | Medium |
| Credit History Years | 0.15 | Medium |

---

## Fairness Analysis

### Gender

| Group | Approval Rate | Disparate Impact |
|-------|-------------|-----------------|
| Male | 68.4% | 1.00 (reference) |
| Female | 66.1% | 0.97 — PASS |

### Ethnicity

| Group | Approval Rate | Disparate Impact |
|-------|-------------|-----------------|
| White | 69.2% | 1.00 (reference) |
| Black | 63.8% | 0.92 — PASS |
| Hispanic | 64.5% | 0.93 — PASS |
| Asian | 71.3% | 1.03 — PASS |

### Bias Mitigation Trade-off

| Scenario | Approval Rate | AUC | Gender Parity Diff | Estimated Profit |
|----------|-------------|-----|-------------------|-----------------|
| Baseline | 67.2% | 0.852 | 2.3% | £4.20M |
| Demographic Parity | 67.0% | 0.852 | 0.1% | £4.15M |
| Equalized Odds | 67.1% | 0.852 | 0.8% | £4.18M |

**Finding:** Near-perfect demographic parity costs only £50k in profit (1.2% reduction).

---

## API Documentation

### Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| POST | `/score` | Score a credit applicant |
| GET | `/monitor/fairness` | Real-time fairness monitoring |
| GET | `/health` | API health check |
| GET | `/docs` | Interactive Swagger UI |

---

## Power BI Dashboard

Connect Power BI Desktop to PostgreSQL (`localhost/credit_scorecard`) and import:
- `fact_loan_performance`
- `fairness_audit_log`
- `model_performance_log`
- `scorecard_config`

Dashboard pages: **Executive Overview | Model Performance | Fairness Audit | Financial Impact**

See `powerbi/data_refresh_config.json` and `sql/analysis/scorecard_performance.sql` for DAX query references.

---

## Dataset & Methodology

**Dataset:** Lending Club loan data (2007–2018), 2.26M records, ~18.7% default rate.

**Protected attributes** (gender, ethnicity, age) are synthetically generated — the original dataset excludes them per US fair lending regulations. This reflects real-world practice and allows controlled bias injection to demonstrate the fairness tooling.

**WoE Formula:** `WoE = ln(% non-defaults / % defaults)` per bin

**Scorecard scaling:** `Points = -(Factor × Coefficient × WoE)` where `Factor = PDO / ln(2)`

---

## Future Enhancements

- [ ] Streamlit interactive demo
- [ ] SHAP explainability for individual predictions
- [ ] Docker Compose for full-stack deployment
- [ ] Grafana + Prometheus real-time monitoring
- [ ] A/B testing framework for challenger models
- [ ] Open Banking API integration

---

## License

MIT — see [LICENSE](LICENSE).

---

## Contact

**Ifeoma Isiuwe** | Data Scientist | Newcastle upon Tyne, UK

[LinkedIn](https://linkedin.com/in/ifeoma-isiuwe) | [GitHub](https://github.com/IfeomaIsiuwe)
