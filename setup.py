from setuptools import setup, find_packages

setup(
    name="credit-risk-scorecard",
    version="1.0.0",
    description="Credit risk scorecard with fairness auditing",
    author="Ifeoma Isiuwe",
    author_email="your.email@example.com",
    packages=find_packages(),
    python_requires=">=3.10",
    install_requires=[
        "numpy>=1.24.3",
        "pandas>=2.0.3",
        "scikit-learn>=1.3.0",
        "scipy>=1.11.1",
        "xgboost>=2.0.0",
        "psycopg2-binary>=2.9.6",
        "sqlalchemy>=2.0.19",
        "fastapi>=0.100.0",
        "uvicorn>=0.23.1",
        "pydantic>=2.0.3",
        "joblib>=1.3.1",
    ],
    extras_require={
        "dev": [
            "pytest>=7.4.0",
            "pytest-cov>=4.1.0",
            "flake8>=6.0.0",
            "black>=23.7.0",
            "jupyter>=1.0.0",
        ]
    },
)
