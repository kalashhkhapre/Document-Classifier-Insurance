"""
Classification Module

Contains all classification components:
- Zero-shot classification using Hugging Face transformers
- Embedding-based similarity classification
- Heuristic rule-based classification
- Ensemble decision logic combining all approaches
"""

from .zero_shot_classifier import classify_zero_shot, get_zero_shot_pipeline
from .embedding_classifier import (
    classify_by_embedding,
    get_embed_model,
    build_category_index,
    load_category_index,
)
from .heuristic_rules import heuristic_classify, get_keyword_matches
from .ensemble import ensemble_classify, EnsembleResult

__all__ = [
    "classify_zero_shot",
    "get_zero_shot_pipeline",
    "classify_by_embedding",
    "get_embed_model",
    "build_category_index",
    "load_category_index",
    "heuristic_classify",
    "get_keyword_matches",
    "ensemble_classify",
    "EnsembleResult",
]
