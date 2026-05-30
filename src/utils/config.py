import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.parent.parent
DATA_DIR = PROJECT_ROOT / "data"
MODELS_DIR = PROJECT_ROOT / "models"
SQL_DIR = PROJECT_ROOT / "sql"


class Config:
    RAW_DATA_PATH = str(DATA_DIR / "raw" / "lending_club_loan_data.csv")
    PROCESSED_DATA_DIR = str(DATA_DIR / "processed")
    MODEL_OUTPUT_DIR = str(MODELS_DIR / "production")
    MODEL_PATH = str(MODELS_DIR / "production" / "scorecard_v1.joblib")

    # Scorecard parameters
    BASE_SCORE = 600
    BASE_ODDS = 50
    PDO = 20
    MAX_BINS = 5
    MIN_BIN_SIZE = 0.05
    APPROVAL_THRESHOLD = 620

    # Database (override with environment variables in production)
    DB_HOST = os.getenv("DB_HOST", "localhost")
    DB_PORT = int(os.getenv("DB_PORT", "5432"))
    DB_NAME = os.getenv("DB_NAME", "credit_scorecard")
    DB_USER = os.getenv("DB_USER", "postgres")
    DB_PASSWORD = os.getenv("DB_PASSWORD", "postgres")

    @classmethod
    def db_url(cls) -> str:
        return (
            f"postgresql://{cls.DB_USER}:{cls.DB_PASSWORD}"
            f"@{cls.DB_HOST}:{cls.DB_PORT}/{cls.DB_NAME}"
        )

    # Fairness thresholds (FCA / EEOC guidance)
    MAX_DEMOGRAPHIC_PARITY_DIFF = 0.05
    MIN_DISPARATE_IMPACT_RATIO = 0.80
    MAX_EQUALIZED_ODDS_DIFF = 0.05

    # API
    API_HOST = "0.0.0.0"
    API_PORT = 8000
