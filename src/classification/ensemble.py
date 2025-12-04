"""
Ensemble Classification

Combines zero-shot, embedding, and heuristic classifiers into a single
robust classification decision.
"""

import logging
from typing import List, Dict, Optional
from dataclasses import dataclass
from pathlib import Path

from .zero_shot_classifier import classify_zero_shot
from .embedding_classifier import classify_by_embedding
from .heuristic_rules import heuristic_classify, rule_based_filter, apply_boost_rules

logger = logging.getLogger(__name__)


@dataclass
class EnsembleResult:
    """Result from ensemble classification."""
    label: str
    confidence: float
    zero_shot_label: Optional[str] = None
    zero_shot_score: float = 0.0
    embedding_label: Optional[str] = None
    embedding_score: float = 0.0
    heuristic_label: Optional[str] = None
    heuristic_score: float = 0.0
    all_scores: Optional[Dict[str, float]] = None


def ensemble_classify(
    text: str,
    labels: List[str],
    zero_shot_model: str,
    embedding_model: str,
    w_zero_shot: float = 0.6,
    w_embed: float = 0.4,
    w_heuristic: float = 0.0,
    min_conf: float = 0.5,
    use_gpu: bool = False,
    categories_path: Optional[str | Path] = None
) -> EnsembleResult:
    """
    Classify text using ensemble of multiple classifiers.
    
    Args:
        text: Input text to classify
        labels: List of candidate labels
        zero_shot_model: Zero-shot model identifier
        embedding_model: Embedding model identifier
        w_zero_shot: Weight for zero-shot classifier (0-1)
        w_embed: Weight for embedding classifier (0-1)
        w_heuristic: Weight for heuristic classifier (0-1)
        min_conf: Minimum confidence threshold
        use_gpu: Whether to use GPU if available
        categories_path: Path to categories.yaml for heuristics
    
    Returns:
        EnsembleResult with final classification and component scores
    """
    if not text or not text.strip():
        logger.warning("Empty text provided for ensemble classification")
        return EnsembleResult(
            label="Unknown",
            confidence=0.0
        )
    
    if not labels:
        raise ValueError("Labels list cannot be empty")
    
    logger.info("Starting ensemble classification")
    
    # Check for hard rules first
    hard_rule_label = rule_based_filter(text)
    if hard_rule_label and hard_rule_label in labels:
        logger.info(f"Hard rule matched: {hard_rule_label}")
        return EnsembleResult(
            label=hard_rule_label,
            confidence=0.95,
            heuristic_label=hard_rule_label,
            heuristic_score=0.95
        )
    
    # Initialize component results
    zs_label, zs_score, zs_all = None, 0.0, {}
    emb_label, emb_score, emb_all = None, 0.0, []
    heur_label, heur_score, heur_all = None, 0.0, {}
    
    # Run zero-shot classification
    try:
        zs_label, zs_score, zs_all = classify_zero_shot(
            text, labels, zero_shot_model, use_gpu
        )
        logger.debug(f"Zero-shot: {zs_label} ({zs_score:.3f})")
    except Exception as e:
        logger.error(f"Zero-shot classification failed: {str(e)}")
        zs_label, zs_score = labels[0], 0.0
    
    # Run embedding classification
    try:
        emb_label, emb_score, emb_all = classify_by_embedding(
            text, embedding_model, top_k=len(labels)
        )
        logger.debug(f"Embedding: {emb_label} ({emb_score:.3f})")
    except Exception as e:
        logger.error(f"Embedding classification failed: {str(e)}")
        emb_label, emb_score = labels[0], 0.0
    
    # Run heuristic classification
    try:
        heur_label, heur_score, heur_all = heuristic_classify(
            text, categories_path
        )
        if heur_label:
            logger.debug(f"Heuristic: {heur_label} ({heur_score:.3f})")
        else:
            logger.debug("Heuristic: No strong match")
    except Exception as e:
        logger.error(f"Heuristic classification failed: {str(e)}")
        heur_label, heur_score = None, 0.0
    
    # Normalize weights if heuristic is used
    total_weight = w_zero_shot + w_embed + w_heuristic
    if total_weight == 0:
        total_weight = 1.0
    
    w_zero_shot_norm = w_zero_shot / total_weight
    w_embed_norm = w_embed / total_weight
    w_heuristic_norm = w_heuristic / total_weight
    
    # Aggregate scores for each label
    aggregated_scores: Dict[str, float] = {}
    
    for label in labels:
        score = 0.0
        
        # Add zero-shot score
        if label in zs_all:
            score += w_zero_shot_norm * zs_all[label]
        
        # Add embedding score
        emb_dict = {lbl: sc for lbl, sc in emb_all}
        if label in emb_dict:
            score += w_embed_norm * emb_dict[label]
        
        # Add heuristic score
        if heur_all and label in heur_all:
            score += w_heuristic_norm * heur_all[label]
        
        aggregated_scores[label] = score
    
    # Apply boost rules if heuristic detected patterns
    if heur_all:
        aggregated_scores = apply_boost_rules(text, aggregated_scores)
    
    # Get final prediction
    if aggregated_scores:
        final_label = max(aggregated_scores, key=lambda x: aggregated_scores[x])
        final_score = aggregated_scores[final_label]
    else:
        final_label = zs_label or emb_label or labels[0]
        final_score = 0.0
    
    # Check if confidence meets threshold
    if final_score < min_conf:
        logger.warning(f"Low confidence ({final_score:.3f}), below threshold ({min_conf})")
        final_label = "Uncertain"
    
    logger.info(f"Final prediction: {final_label} (confidence: {final_score:.3f})")
    
    return EnsembleResult(
        label=final_label,
        confidence=final_score,
        zero_shot_label=zs_label,
        zero_shot_score=zs_score,
        embedding_label=emb_label,
        embedding_score=emb_score,
        heuristic_label=heur_label,
        heuristic_score=heur_score,
        all_scores=aggregated_scores
    )


def adaptive_ensemble_classify(
    text: str,
    labels: List[str],
    zero_shot_model: str,
    embedding_model: str,
    use_gpu: bool = False,
    categories_path: Optional[str | Path] = None
) -> EnsembleResult:
    """
    Adaptive ensemble that adjusts weights based on prediction characteristics.
    
    Args:
        text: Input text to classify
        labels: List of candidate labels
        zero_shot_model: Zero-shot model identifier
        embedding_model: Embedding model identifier
        use_gpu: Whether to use GPU if available
        categories_path: Path to categories.yaml
    
    Returns:
        EnsembleResult with adaptive weighted classification
    """
    # Get initial predictions
    zs_label, zs_score, _ = classify_zero_shot(text, labels, zero_shot_model, use_gpu)
    emb_label, emb_score, _ = classify_by_embedding(text, embedding_model)
    heur_label, heur_score, _ = heuristic_classify(text, categories_path)
    
    # Adaptive weight adjustment
    if zs_score > 0.85:
        # High confidence zero-shot - trust it more
        w_zs, w_emb, w_heur = 0.8, 0.15, 0.05
        logger.debug("Using high zero-shot weight (confident prediction)")
    elif emb_score > 0.85 and emb_label == zs_label:
        # Agreement between embedding and zero-shot
        w_zs, w_emb, w_heur = 0.5, 0.45, 0.05
        logger.debug("Using balanced weights (agreement)")
    elif heur_score > 0.7:
        # Strong heuristic signal
        w_zs, w_emb, w_heur = 0.4, 0.3, 0.3
        logger.debug("Using higher heuristic weight (strong keywords)")
    elif len(text.split()) < 100:
        # Short document - rely more on keywords
        w_zs, w_emb, w_heur = 0.3, 0.4, 0.3
        logger.debug("Using keyword-focused weights (short document)")
    else:
        # Default weights
        w_zs, w_emb, w_heur = 0.6, 0.35, 0.05
        logger.debug("Using default weights")
    
    return ensemble_classify(
        text, labels, zero_shot_model, embedding_model,
        w_zero_shot=w_zs,
        w_embed=w_emb,
        w_heuristic=w_heur,
        use_gpu=use_gpu,
        categories_path=categories_path
    )
