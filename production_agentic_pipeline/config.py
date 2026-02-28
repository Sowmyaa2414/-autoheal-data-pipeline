"""
Configuration
=============
Central configuration for the AutoHeal self-healing data pipeline.

All values can be overridden via environment variables (loaded from ``.env``).
"""

import os
from dotenv import load_dotenv

load_dotenv()


class Config:
    """Application-wide settings."""

    # ----- Database -----
    DATABASE_CONNECTION_STRING: str = os.getenv(
        "DATABASE_CONNECTION_STRING",
        "DRIVER={ODBC Driver 17 for SQL Server};SERVER=localhost;"
        "DATABASE=ProductionPipelineDB;Trusted_Connection=yes;",
    )

    # ----- AI / LLM -----
    GROQ_API_KEY: str = os.getenv("GROQ_API_KEY", "")
    GROQ_MODEL: str = os.getenv("GROQ_MODEL", "llama-3.1-8b-instant")
    GROQ_API_URL: str = "https://api.groq.com/openai/v1/chat/completions"

    OPENAI_API_KEY: str = os.getenv("OPENAI_API_KEY", "")
    ANTHROPIC_API_KEY: str = os.getenv("ANTHROPIC_API_KEY", "")

    AVAILABLE_GROQ_MODELS: list = [
        "llama-3.1-8b-instant",
        "llama-3.1-70b-versatile",
        "llama-3.1-405b-instruct",
        "llama3-70b-8192",
        "gemma2-9b-it",
    ]

    # ----- Storage -----
    STORAGE_MODE: str = os.getenv("STORAGE_MODE", "sqlite")  # "sqlite" or "memory"
    SQLITE_DB_PATH: str = os.getenv(
        "SQLITE_DB_PATH",
        os.path.join(os.path.dirname(__file__), "autoheal.db"),
    )

    # ----- Pipeline -----
    BATCH_SIZE: int = 1000
    MAX_FILE_SIZE_MB: int = 200
    SUPPORTED_FILE_TYPES: list = ["csv", "xlsx", "json"]
    ASYNC_THRESHOLD_MB: int = 10  # files above this use async processing

    # ----- API -----
    API_HOST: str = os.getenv("API_HOST", "0.0.0.0")
    API_PORT: int = int(os.getenv("API_PORT", "8000"))

    # ----- Data Quality Rules -----
    QUALITY_RULES: dict = {
        "null_threshold": 0.05,
        "duplicate_threshold": 0.02,
        "outlier_std_threshold": 3.0,
    }

    # ----- Weighted Quality Scoring -----
    QUALITY_WEIGHTS: dict = {
        "nulls": 0.30,
        "duplicates": 0.25,
        "outliers": 0.25,
        "policy_violations": 0.20,
    }

    # ----- Reflection Loop -----
    REFLECTION_LOOP: dict = {
        "max_iterations": 15,
        "min_improvement_threshold": 0.5,
        "convergence_patience": 3,
    }

    # ----- Policy Presets (metadata only — full rules in PolicyEngine) -----
    POLICY_PRESETS: list = ["financial", "healthcare", "sales", "general"]

    @classmethod
    def validate_config(cls) -> bool:
        """Check essential configuration and warn on missing values."""
        if not cls.GROQ_API_KEY:
            print("Warning: GROQ_API_KEY not found. System will use fallback responses.")
            return False
        return True
