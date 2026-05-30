"""
Load model results into PostgreSQL for Power BI dashboard.
Run after: python scripts/run_full_pipeline.py
"""

import os
import sys
import pandas as pd
import psycopg2

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from utils.config import Config


def combine_processed_data():
    print("Combining processed data...")
    X = pd.read_csv("data/processed/X_train.csv")
    y = pd.read_csv("data/processed/y_train.csv")
    metadata = pd.read_csv("data/processed/metadata.csv")
    combined = pd.concat([X, y, metadata], axis=1)
    combined.to_csv("data/processed/combined_data.csv", index=False)
    print(f"Combined {len(combined):,} records -> data/processed/combined_data.csv")
    return combined


def execute_sql_file(conn, filepath: str):
    print(f"Executing {filepath}...")
    with open(filepath) as f:
        sql = f.read()
    sql = sql.replace(
        "/path/to/data/processed/combined_data.csv",
        os.path.abspath("data/processed/combined_data.csv"),
    ).replace(
        "/path/to/models/production/scorecard_points_table.csv",
        os.path.abspath("models/production/scorecard_points_table.csv"),
    )
    with conn.cursor() as cur:
        cur.execute(sql)
    conn.commit()
    print("SQL executed successfully")


def verify_load(conn):
    tables = [
        "dim_applicant", "dim_credit_history", "dim_loan_application",
        "fact_loan_performance", "fairness_audit_log", "model_performance_log",
    ]
    print("\nVerifying record counts:")
    with conn.cursor() as cur:
        for table in tables:
            cur.execute(f"SELECT COUNT(*) FROM {table}")
            count = cur.fetchone()[0]
            print(f"  {table}: {count:,}")


def main():
    for path in ("data/processed/X_train.csv", "models/production/scorecard_v1.joblib"):
        if not os.path.exists(path):
            print(f"ERROR: {path} not found. Run run_full_pipeline.py first.")
            sys.exit(1)

    combine_processed_data()

    db_params = {
        "host": Config.DB_HOST,
        "port": Config.DB_PORT,
        "database": Config.DB_NAME,
        "user": Config.DB_USER,
        "password": Config.DB_PASSWORD,
    }

    print(f"\nConnecting to PostgreSQL at {Config.DB_HOST}:{Config.DB_PORT}/{Config.DB_NAME}...")
    try:
        conn = psycopg2.connect(**db_params)
        print("Connected")
    except psycopg2.OperationalError as e:
        print(f"Connection failed: {e}")
        print("Set DB_HOST, DB_NAME, DB_USER, DB_PASSWORD environment variables if needed.")
        sys.exit(1)

    execute_sql_file(conn, "sql/etl/load_results_to_postgres.sql")
    verify_load(conn)
    conn.close()

    print("\n" + "=" * 60)
    print("DATA LOADED TO POSTGRESQL")
    print("=" * 60)
    print("\nNext: Open Power BI -> Get Data -> PostgreSQL -> credit_scorecard")


if __name__ == "__main__":
    main()
