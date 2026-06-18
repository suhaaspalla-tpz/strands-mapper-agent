"""Configuration module for the Strands Mapper Agent."""

import os
from dotenv import load_dotenv

load_dotenv()


class Config:
    """Application configuration — mirrors Answer Sheet Service config for relevant fields."""

    # OpenAI
    OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")

    # Django API
    DJANGO_API_BASE = os.getenv("DJANGO_API_BASE", "https://transback.transpoze.ai/api")

    # Webhook
    QA_WEBHOOK_URL = os.getenv(
        "QA_WEBHOOK_URL",
        "https://transback.transpoze.ai/api/qa-data/qa-mapping/process/",
    )
    WEBHOOK_TIMEOUT = int(os.getenv("WEBHOOK_TIMEOUT", "30"))
    WEBHOOK_MAX_RETRIES = int(os.getenv("WEBHOOK_MAX_RETRIES", "3"))

    # QA Processing
    QA_MODEL = os.getenv("QA_MODEL", "gpt-5")
    EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "text-embedding-ada-002")
    QA_TOP_K = int(os.getenv("QA_TOP_K", "3"))
    QA_TEMPERATURE = float(os.getenv("QA_TEMPERATURE", "0"))
    QA_MAX_TOKENS = int(os.getenv("QA_MAX_TOKENS", "8192"))
    QA_SIMILARITY_THRESHOLD = float(os.getenv("QA_SIMILARITY_THRESHOLD", "0.70"))

    # Normalizer
    NORMALIZER_MODEL = os.getenv("NORMALIZER_MODEL", "gpt-5")
    NORMALIZER_TEMPERATURE = float(os.getenv("NORMALIZER_TEMPERATURE", "0"))
    NORMALIZER_MAX_TOKENS = int(os.getenv("NORMALIZER_MAX_TOKENS", "16384"))

    # Parallel Processing
    PARALLEL_WORKERS = int(os.getenv("PARALLEL_WORKERS", "4"))

    # Flask
    FLASK_PORT = int(os.getenv("FLASK_PORT", "8113"))
    LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO")

    @classmethod
    def validate(cls):
        """Validate required configuration."""
        if not cls.OPENAI_API_KEY:
            raise ValueError("OPENAI_API_KEY environment variable is required")
        if not cls.DJANGO_API_BASE:
            raise ValueError("DJANGO_API_BASE environment variable is required")
        return True
