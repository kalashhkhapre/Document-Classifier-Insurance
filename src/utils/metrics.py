"""
Metrics and Formatting Utilities

Functions for calculating metrics and formatting results.
"""

import logging
from typing import Dict, Any, Optional, List

logger = logging.getLogger(__name__)


def to_percentage(score: float, decimals: int = 2) -> float:
    """
    Convert score to percentage.
    
    Args:
        score: Score value (0-1)
        decimals: Number of decimal places
    
    Returns:
        Percentage value
    """
    return round(score * 100, decimals)


def calculate_confidence_level(confidence: float) -> str:
    """
    Convert numeric confidence to text level.
    
    Args:
        confidence: Confidence score (0-1)
    
    Returns:
        Confidence level as text
    """
    if confidence >= 0.9:
        return "Very High"
    elif confidence >= 0.75:
        return "High"
    elif confidence >= 0.6:
        return "Medium"
    elif confidence >= 0.4:
        return "Low"
    else:
        return "Very Low"


def get_confidence_color(confidence: float) -> str:
    """
    Get color code based on confidence level (for UI display).
    
    Args:
        confidence: Confidence score (0-1)
    
    Returns:
        Color name or hex code
    """
    if confidence >= 0.8:
        return "green"
    elif confidence >= 0.6:
        return "orange"
    else:
        return "red"


def format_classification_result(
    label: str,
    confidence: float,
    include_percentage: bool = True
) -> str:
    """
    Format classification result as a readable string.
    
    Args:
        label: Predicted label
        confidence: Confidence score
        include_percentage: Whether to show percentage
    
    Returns:
        Formatted result string
    """
    if include_percentage:
        percentage = to_percentage(confidence)
        return f"{label} ({percentage}%)"
    else:
        return f"{label} (confidence: {confidence:.3f})"


def calculate_ensemble_agreement(
    zero_shot_label: str,
    embedding_label: str,
    heuristic_label: Optional[str] = None
) -> Dict[str, Any]:
    """
    Calculate agreement metrics between classifiers.
    
    Args:
        zero_shot_label: Zero-shot prediction
        embedding_label: Embedding prediction
        heuristic_label: Heuristic prediction (optional)
    
    Returns:
        Dictionary with agreement metrics
    """
    predictions = [zero_shot_label, embedding_label]
    if heuristic_label:
        predictions.append(heuristic_label)
    
    # Count unique predictions
    unique_predictions = len(set(predictions))
    total_predictions = len(predictions)
    
    # Calculate agreement rate
    if unique_predictions == 1:
        agreement = "Full Agreement"
        agreement_rate = 1.0
    elif unique_predictions == 2:
        agreement = "Partial Agreement"
        agreement_rate = 0.5
    else:
        agreement = "No Agreement"
        agreement_rate = 0.0
    
    metrics = {
        "agreement": agreement,
        "agreement_rate": agreement_rate,
        "unique_predictions": unique_predictions,
        "total_classifiers": total_predictions,
        "predictions": predictions
    }
    
    return metrics


def calculate_processing_stats(
    extraction_time: float,
    classification_time: float,
    total_time: float
) -> Dict[str, float]:
    """
    Calculate processing time statistics.
    
    Args:
        extraction_time: Time for text extraction (seconds)
        classification_time: Time for classification (seconds)
        total_time: Total processing time (seconds)
    
    Returns:
        Dictionary with time statistics
    """
    stats = {
        "extraction_time": extraction_time,
        "classification_time": classification_time,
        "total_time": total_time,
        "extraction_percentage": (extraction_time / total_time * 100) if total_time > 0 else 0,
        "classification_percentage": (classification_time / total_time * 100) if total_time > 0 else 0,
    }
    
    return stats


def format_time(seconds: float) -> str:
    """
    Format time in human-readable format.
    
    Args:
        seconds: Time in seconds
    
    Returns:
        Formatted time string
    """
    if seconds < 1:
        return f"{seconds * 1000:.0f}ms"
    elif seconds < 60:
        return f"{seconds:.2f}s"
    else:
        minutes = int(seconds // 60)
        secs = seconds % 60
        return f"{minutes}m {secs:.0f}s"


def calculate_text_statistics(text: str) -> Dict[str, int]:
    """
    Calculate basic text statistics.
    
    Args:
        text: Input text
    
    Returns:
        Dictionary with text statistics
    """
    words = text.split()
    sentences = text.split('.')
    
    stats = {
        "characters": len(text),
        "characters_no_spaces": len(text.replace(" ", "")),
        "words": len(words),
        "sentences": len([s for s in sentences if s.strip()]),
        "avg_word_length": sum(len(w) for w in words) / max(len(words), 1),
        "unique_words": len(set(words)),
    }
    
    return stats


def score_to_stars(score: float, max_stars: int = 5) -> str:
    """
    Convert score to star rating.
    
    Args:
        score: Score value (0-1)
        max_stars: Maximum number of stars
    
    Returns:
        Star rating string
    """
    filled_stars = int(score * max_stars)
    empty_stars = max_stars - filled_stars
    return "★" * filled_stars + "☆" * empty_stars


def create_summary_report(
    filename: str,
    label: str,
    confidence: float,
    duration: float,
    text_length: int,
    **kwargs
) -> Dict[str, Any]:
    """
    Create a comprehensive summary report.
    
    Args:
        filename: Name of classified file
        label: Predicted label
        confidence: Confidence score
        duration: Processing duration
        text_length: Length of extracted text
        **kwargs: Additional metrics
    
    Returns:
        Dictionary with complete report
    """
    report = {
        "file": {
            "name": filename,
            "text_length": text_length,
        },
        "classification": {
            "label": label,
            "confidence": confidence,
            "confidence_percentage": to_percentage(confidence),
            "confidence_level": calculate_confidence_level(confidence),
            "confidence_color": get_confidence_color(confidence),
        },
        "performance": {
            "duration_seconds": duration,
            "duration_formatted": format_time(duration),
        },
        "additional": kwargs
    }
    
    return report


def compare_classifications(
    results: List[Dict[str, Any]]
) -> Dict[str, Any]:
    """
    Compare multiple classification results.
    
    Args:
        results: List of classification result dictionaries
    
    Returns:
        Comparison statistics
    """
    if not results:
        return {}
    
    labels = [r.get("label") for r in results]
    confidences = [r.get("confidence", 0) for r in results]
    
    comparison = {
        "total_classifications": len(results),
        "unique_labels": len(set(labels)),
        "most_common_label": max(set(labels), key=labels.count),
        "avg_confidence": sum(confidences) / len(confidences),
        "min_confidence": min(confidences),
        "max_confidence": max(confidences),
        "label_distribution": {label: labels.count(label) for label in set(labels)}
    }
    
    return comparison
