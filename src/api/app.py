import os
import sys
from datetime import datetime
from typing import Dict, List, Optional

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from utils.config import Config

app = FastAPI(
    title="Credit Risk Scorecard API",
    description="Fair and transparent credit scoring system with bias monitoring",
    version="1.0.0",
)

# BUG FIX: lazy-load model so the API can start even before training runs
_model = None


def get_model():
    global _model
    if _model is None:
        if not os.path.exists(Config.MODEL_PATH):
            raise RuntimeError(
                f"Model not found at {Config.MODEL_PATH}. "
                "Run 'python scripts/run_full_pipeline.py' first."
            )
        _model = joblib.load(Config.MODEL_PATH)
    return _model


_scoring_log: List[Dict] = []

GRADE_THRESHOLDS = [(750, "A"), (700, "B"), (650, "C"), (600, "D"), (550, "E"), (500, "F")]


def score_to_grade(score: int) -> str:
    for threshold, grade in GRADE_THRESHOLDS:
        if score >= threshold:
            return grade
    return "G"


class ApplicantData(BaseModel):
    age: int = Field(..., ge=18, le=100)
    annual_income: float = Field(..., gt=0)
    employment_years: float = Field(..., ge=0)
    debt_to_income_ratio: float = Field(..., ge=0, le=1)
    credit_score: int = Field(..., ge=300, le=850)
    num_credit_accounts: int = Field(..., ge=0)
    credit_utilization: float = Field(..., ge=0, le=1)
    num_delinquencies: int = Field(..., ge=0)
    loan_amount: float = Field(..., gt=0)
    loan_purpose: str
    gender: Optional[str] = Field(None, description="For fairness monitoring only")
    ethnicity: Optional[str] = Field(None, description="For fairness monitoring only")


class ScoringResponse(BaseModel):
    applicant_id: str
    scorecard_score: int
    score_grade: str
    predicted_default_probability: float
    decision: str
    decision_threshold: int
    explanation: Dict[str, int]
    timestamp: str


class FairnessMonitoringResponse(BaseModel):
    total_scores_today: int
    approval_rate_overall: float
    approval_rate_by_gender: Dict[str, float]
    approval_rate_by_ethnicity: Dict[str, float]
    fairness_alert: Optional[str]


@app.get("/")
def root():
    return {"message": "Credit Risk Scorecard API v1.0.0", "docs": "/docs"}


@app.post("/score", response_model=ScoringResponse)
def score_applicant(applicant: ApplicantData):
    try:
        model = get_model()
    except RuntimeError as e:
        raise HTTPException(status_code=503, detail=str(e))

    try:
        features = pd.DataFrame([{
            "loan_amnt": applicant.loan_amount,
            "annual_inc": applicant.annual_income,
            "dti": applicant.debt_to_income_ratio * 100,
            "revol_util": applicant.credit_utilization * 100,
            "delinq_2yrs": applicant.num_delinquencies,
            "inq_last_6mths": 0,
            "open_acc": applicant.num_credit_accounts,
            "pub_rec": 0,
            "total_acc": applicant.num_credit_accounts,
            "credit_history_years": max(applicant.age - 22, 0),
            "emp_length_numeric": applicant.employment_years,
            "term_numeric": 36,
            "int_rate": 12.0,
            "loan_to_income": applicant.loan_amount / (applicant.annual_income + 1),
            "installment_to_income": (applicant.loan_amount / 36) / ((applicant.annual_income / 12) + 1),
            "has_delinquencies": int(applicant.num_delinquencies > 0),
            "has_public_records": 0,
            "multiple_inquiries": 0,
            "high_utilization": int(applicant.credit_utilization > 0.75),
        }])

        # Keep only features the model was trained on
        model_features = model.feature_names
        available = [f for f in model_features if f in features.columns]
        features = features[available]

        scorecard_score = int(model.predict_score(features)[0])
        default_prob = float(model.predict_proba(features)[0])

        grade = score_to_grade(scorecard_score)
        threshold = Config.APPROVAL_THRESHOLD
        if scorecard_score >= threshold:
            decision = "approved"
        elif scorecard_score >= threshold - 40:
            decision = "manual_review"
        else:
            decision = "rejected"

        scorecard_table = model.get_scorecard_table()
        explanation = {}
        for feature in available:
            rows = scorecard_table[scorecard_table["Feature"] == feature]
            if not rows.empty:
                explanation[feature] = int(rows["Points"].iloc[0])

        applicant_id = f"APP-{datetime.now().strftime('%Y%m%d%H%M%S%f')[:18]}"
        _scoring_log.append({
            "applicant_id": applicant_id,
            "score": scorecard_score,
            "decision": decision,
            "gender": applicant.gender,
            "ethnicity": applicant.ethnicity,
            "timestamp": datetime.now().isoformat(),
        })

        return ScoringResponse(
            applicant_id=applicant_id,
            scorecard_score=scorecard_score,
            score_grade=grade,
            predicted_default_probability=round(default_prob, 4),
            decision=decision,
            decision_threshold=threshold,
            explanation=explanation,
            timestamp=datetime.now().isoformat(),
        )

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Scoring error: {str(e)}")


@app.get("/monitor/fairness", response_model=FairnessMonitoringResponse)
def monitor_fairness():
    today = datetime.now().date()
    today_scores = [
        r for r in _scoring_log
        if datetime.fromisoformat(r["timestamp"]).date() == today
    ]
    if not today_scores:
        raise HTTPException(status_code=404, detail="No scores recorded today")

    df = pd.DataFrame(today_scores)
    df["approved"] = df["decision"] == "approved"
    overall = float(df["approved"].mean())

    by_gender = {}
    if df["gender"].notna().any():
        by_gender = df.groupby("gender")["approved"].mean().round(4).to_dict()

    by_ethnicity = {}
    if df["ethnicity"].notna().any():
        by_ethnicity = df.groupby("ethnicity")["approved"].mean().round(4).to_dict()

    alert = None
    if by_gender:
        diff = max(by_gender.values()) - min(by_gender.values())
        if diff > 0.05:
            alert = f"Gender approval rate disparity detected: {diff:.1%}"

    return FairnessMonitoringResponse(
        total_scores_today=len(today_scores),
        approval_rate_overall=round(overall, 4),
        approval_rate_by_gender=by_gender,
        approval_rate_by_ethnicity=by_ethnicity,
        fairness_alert=alert,
    )


@app.get("/health")
def health_check():
    model_loaded = os.path.exists(Config.MODEL_PATH)
    return {
        "status": "healthy",
        "model_loaded": model_loaded,
        "model_path": Config.MODEL_PATH,
        "timestamp": datetime.now().isoformat(),
    }
