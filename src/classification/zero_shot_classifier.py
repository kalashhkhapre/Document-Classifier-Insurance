"""
Zero-Shot Classification using Hugging Face Transformers

Classifies documents without any training data using pre-trained NLI models.
"""

import logging
from typing import List, Tuple, Dict, Optional
from transformers import pipeline
import torch

logger = logging.getLogger(__name__)

# Global pipeline cache
_ZERO_SHOT_PIPELINE = None


def get_zero_shot_pipeline(model_name: str, use_gpu: bool = False) -> pipeline:
    """
    Get or create zero-shot classification pipeline.
    
    Args:
        model_name: Hugging Face model identifier
        use_gpu: Whether to use GPU if available
    
    Returns:
        Zero-shot classification pipeline
    """
    global _ZERO_SHOT_PIPELINE
    
    if _ZERO_SHOT_PIPELINE is None:
        logger.info(f"Loading zero-shot model: {model_name}")
        
        device = -1  # CPU by default
        if use_gpu and torch.cuda.is_available():
            device = 0
            logger.info("Using GPU for zero-shot classification")
        else:
            logger.info("Using CPU for zero-shot classification")
        
        _ZERO_SHOT_PIPELINE = pipeline(
            "zero-shot-classification",
            model=model_name,
            device=device
        )
        logger.info("Zero-shot pipeline loaded successfully")
    
    return _ZERO_SHOT_PIPELINE


def classify_zero_shot(
    text: str,
    labels: List[str],
    model_name: str,
    use_gpu: bool = False,
    hypothesis_template: Optional[str] = None
) -> Tuple[str, float, Dict[str, float]]:
    """
    Classify text using zero-shot classification.
    
    Args:
        text: Input text to classify
        labels: List of candidate labels
        model_name: Hugging Face model identifier
        use_gpu: Whether to use GPU if available
        hypothesis_template: Custom hypothesis template (optional)
    
    Returns:
        Tuple of (predicted_label, confidence_score, all_scores_dict)
    """
    if not text or not text.strip():
        logger.warning("Empty text provided for zero-shot classification")
        return labels[0] if labels else "Unknown", 0.0, {}
    
    if not labels:
        logger.error("No labels provided for zero-shot classification")
        raise ValueError("Labels list cannot be empty")
    
    # Truncate text if too long (models have token limits)
    max_length = 500  # words
    words = text.split()
    if len(words) > max_length:
        text = " ".join(words[:max_length])
        logger.debug(f"Truncated text to {max_length} words for classification")
    
    try:
        clf = get_zero_shot_pipeline(model_name, use_gpu)
        
        # Set custom hypothesis template if provided
        kwargs = {}
        if hypothesis_template:
            kwargs["hypothesis_template"] = hypothesis_template
        
        logger.debug(f"Classifying text with {len(labels)} labels")
        result = clf(text, labels, **kwargs)
        
        # Extract results
        predicted_label = result["labels"][0]
        confidence = float(result["scores"][0])
        
        # Create scores dictionary
        all_scores = {
            label: float(score)
            for label, score in zip(result["labels"], result["scores"])
        }
        
        logger.info(f"Zero-shot prediction: {predicted_label} (confidence: {confidence:.3f})")
        
        return predicted_label, confidence, all_scores
    
    except Exception as e:
        logger.error(f"Zero-shot classification failed: {str(e)}")
        raise


def classify_with_multi_hypothesis(
    text: str,
    labels: List[str],
    model_name: str,
    use_gpu: bool = False
) -> Tuple[str, float, Dict[str, float]]:
    """
    Classify using multiple hypothesis templates and average the results.
    
    Args:
        text: Input text to classify
        labels: List of candidate labels
        model_name: Hugging Face model identifier
        use_gpu: Whether to use GPU if available
    
    Returns:
        Tuple of (predicted_label, confidence_score, all_scores_dict)
    """
    # Different hypothesis templates for insurance documents
    templates = [
        "This document is a {}.",
        "This is an insurance {}.",
        "This text describes a {}.",
    ]
    
    # Aggregate scores across templates
    aggregated_scores: Dict[str, List[float]] = {label: [] for label in labels}
    
    for template in templates:
        try:
            _, _, scores = classify_zero_shot(
                text, labels, model_name, use_gpu, hypothesis_template=template
            )
            
            for label in labels:
                if label in scores:
                    aggregated_scores[label].append(scores[label])
        
        except Exception as e:
            logger.warning(f"Template '{template}' failed: {str(e)}")
            continue
    
    # Average scores
    averaged_scores = {
        label: sum(scores) / len(scores) if scores else 0.0
        for label, scores in aggregated_scores.items()
    }
    
    # Get best prediction
    if averaged_scores:
        predicted_label = max(averaged_scores.keys(), key=lambda x: averaged_scores[x])
        confidence = averaged_scores[predicted_label]
    else:
        predicted_label = labels[0]
        confidence = 0.0
    
    logger.info(f"Multi-hypothesis prediction: {predicted_label} (confidence: {confidence:.3f})")
    
    return predicted_label, confidence, averaged_scores


def batch_classify_zero_shot(
    texts: List[str],
    labels: List[str],
    model_name: str,
    use_gpu: bool = False
) -> List[Tuple[str, float, Dict[str, float]]]:
    """
    Batch classify multiple texts efficiently.
    
    Args:
        texts: List of input texts
        labels: List of candidate labels
        model_name: Hugging Face model identifier
        use_gpu: Whether to use GPU if available
    
    Returns:
        List of (predicted_label, confidence_score, all_scores_dict) for each text
    """
    results = []
    
    logger.info(f"Batch classifying {len(texts)} texts")
    
    for i, text in enumerate(texts):
        try:
            result = classify_zero_shot(text, labels, model_name, use_gpu)
            results.append(result)
            logger.debug(f"Classified text {i+1}/{len(texts)}")
        except Exception as e:
            logger.error(f"Failed to classify text {i+1}: {str(e)}")
            results.append((labels[0], 0.0, {}))
    
    return results
