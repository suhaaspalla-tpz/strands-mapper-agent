"""
Shared Strands OpenAI Model Instances
=======================================
Centralizes model configuration for all agents in the Mapper pipeline.
Each model is lazily initialized on first access to avoid import-time errors
when environment variables are not yet loaded.
"""

import logging
from functools import lru_cache

from config import Config

logger = logging.getLogger(__name__)


@lru_cache(maxsize=1)
def get_qa_model():
    """Get the QA mapping model (used by QAMappingAgent for answer extraction)."""
    from strands.models.openai import OpenAIModel

    model = OpenAIModel(
        client_args={"api_key": Config.OPENAI_API_KEY},
        model_id=Config.QA_MODEL,
        params={
            "max_completion_tokens": Config.QA_MAX_TOKENS,
            "temperature": Config.QA_TEMPERATURE,
        },
    )
    logger.info(f"QA OpenAIModel initialized: {Config.QA_MODEL}")
    return model


@lru_cache(maxsize=1)
def get_normalizer_model():
    """Get the normalizer model (used by NormalizerAgent, QuestionAnalyzerAgent)."""
    from strands.models.openai import OpenAIModel

    model = OpenAIModel(
        client_args={"api_key": Config.OPENAI_API_KEY},
        model_id=Config.NORMALIZER_MODEL,
        params={
            "max_completion_tokens": Config.NORMALIZER_MAX_TOKENS,
            "temperature": Config.NORMALIZER_TEMPERATURE,
        },
    )
    logger.info(f"Normalizer OpenAIModel initialized: {Config.NORMALIZER_MODEL}")
    return model
