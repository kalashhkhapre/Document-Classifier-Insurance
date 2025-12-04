"""
Validation Utilities

Functions for validating files, text, and inputs.
"""

import re
import logging
from pathlib import Path
from typing import Optional, Tuple

logger = logging.getLogger(__name__)


def is_pdf(path: str | Path) -> bool:
    """
    Check if file is a PDF.
    
    Args:
        path: File path
    
    Returns:
        True if file has .pdf extension
    """
    return str(path).lower().endswith(".pdf")


def validate_file_size(
    path: str | Path,
    max_size_mb: float = 50.0
) -> Tuple[bool, Optional[str]]:
    """
    Validate file size is within acceptable limits.
    
    Args:
        path: File path
        max_size_mb: Maximum file size in megabytes
    
    Returns:
        Tuple of (is_valid, error_message)
    """
    path = Path(path)
    
    if not path.exists():
        return False, f"File does not exist: {path}"
    
    size_mb = path.stat().st_size / (1024 * 1024)
    
    if size_mb > max_size_mb:
        return False, f"File size ({size_mb:.2f} MB) exceeds maximum ({max_size_mb} MB)"
    
    logger.debug(f"File size valid: {size_mb:.2f} MB")
    return True, None


def validate_text_length(
    text: str,
    min_chars: int = 10,
    max_chars: int = 1000000
) -> Tuple[bool, Optional[str]]:
    """
    Validate text length is within acceptable range.
    
    Args:
        text: Input text
        min_chars: Minimum character count
        max_chars: Maximum character count
    
    Returns:
        Tuple of (is_valid, error_message)
    """
    if not text:
        return False, "Text is empty"
    
    length = len(text.strip())
    
    if length < min_chars:
        return False, f"Text too short ({length} chars). Minimum: {min_chars} chars"
    
    if length > max_chars:
        return False, f"Text too long ({length} chars). Maximum: {max_chars} chars"
    
    logger.debug(f"Text length valid: {length} characters")
    return True, None


def sanitize_filename(filename: str) -> str:
    """
    Sanitize filename to remove unsafe characters.
    
    Args:
        filename: Original filename
    
    Returns:
        Sanitized filename
    """
    # Remove unsafe characters
    filename = re.sub(r'[<>:"/\\|?*]', '_', filename)
    
    # Remove leading/trailing spaces and dots
    filename = filename.strip('. ')
    
    # Limit length
    if len(filename) > 255:
        name, ext = filename.rsplit('.', 1) if '.' in filename else (filename, '')
        max_name_length = 255 - len(ext) - 1
        filename = name[:max_name_length] + ('.' + ext if ext else '')
    
    return filename


def validate_pdf_file(
    path: str | Path,
    max_size_mb: float = 50.0
) -> Tuple[bool, Optional[str]]:
    """
    Comprehensive PDF file validation.
    
    Args:
        path: File path
        max_size_mb: Maximum file size in megabytes
    
    Returns:
        Tuple of (is_valid, error_message)
    """
    path = Path(path)
    
    # Check if file exists
    if not path.exists():
        return False, f"File does not exist: {path}"
    
    # Check if it's a file (not directory)
    if not path.is_file():
        return False, f"Path is not a file: {path}"
    
    # Check if it's a PDF
    if not is_pdf(path):
        return False, f"File is not a PDF: {path}"
    
    # Check file size
    is_valid, error = validate_file_size(path, max_size_mb)
    if not is_valid:
        return False, error
    
    logger.info(f"PDF file validation passed: {path.name}")
    return True, None


def validate_labels(labels: list) -> Tuple[bool, Optional[str]]:
    """
    Validate classification labels list.
    
    Args:
        labels: List of label strings
    
    Returns:
        Tuple of (is_valid, error_message)
    """
    if not labels:
        return False, "Labels list is empty"
    
    if not isinstance(labels, list):
        return False, "Labels must be a list"
    
    if not all(isinstance(label, str) for label in labels):
        return False, "All labels must be strings"
    
    if len(labels) < 2:
        return False, "At least 2 labels are required for classification"
    
    if len(labels) != len(set(labels)):
        return False, "Duplicate labels found"
    
    logger.debug(f"Labels validation passed: {len(labels)} labels")
    return True, None


def validate_confidence_threshold(threshold: float) -> Tuple[bool, Optional[str]]:
    """
    Validate confidence threshold value.
    
    Args:
        threshold: Confidence threshold (0-1)
    
    Returns:
        Tuple of (is_valid, error_message)
    """
    if not isinstance(threshold, (int, float)):
        return False, "Threshold must be a number"
    
    if threshold < 0.0 or threshold > 1.0:
        return False, "Threshold must be between 0.0 and 1.0"
    
    return True, None


def validate_ensemble_weights(
    w_zero_shot: float,
    w_embed: float,
    w_heuristic: float = 0.0
) -> Tuple[bool, Optional[str]]:
    """
    Validate ensemble weight values.
    
    Args:
        w_zero_shot: Zero-shot weight
        w_embed: Embedding weight
        w_heuristic: Heuristic weight
    
    Returns:
        Tuple of (is_valid, error_message)
    """
    weights = [w_zero_shot, w_embed, w_heuristic]
    
    # Check if all are numbers
    if not all(isinstance(w, (int, float)) for w in weights):
        return False, "All weights must be numbers"
    
    # Check if all are non-negative
    if any(w < 0 for w in weights):
        return False, "Weights cannot be negative"
    
    # Check if sum is positive
    if sum(weights) <= 0:
        return False, "Sum of weights must be greater than 0"
    
    return True, None


def is_valid_model_name(model_name: str) -> bool:
    """
    Check if model name appears to be a valid Hugging Face identifier.
    
    Args:
        model_name: Model identifier
    
    Returns:
        True if format appears valid
    """
    if not model_name or not isinstance(model_name, str):
        return False
    
    # Basic format check: should be org/model or just model
    pattern = r'^[a-zA-Z0-9_-]+(/[a-zA-Z0-9_.-]+)?$'
    return bool(re.match(pattern, model_name))


def check_file_readable(path: str | Path) -> Tuple[bool, Optional[str]]:
    """
    Check if file is readable.
    
    Args:
        path: File path
    
    Returns:
        Tuple of (is_readable, error_message)
    """
    path = Path(path)
    
    if not path.exists():
        return False, f"File does not exist: {path}"
    
    try:
        with open(path, 'rb') as f:
            f.read(1)
        return True, None
    except PermissionError:
        return False, f"Permission denied: {path}"
    except Exception as e:
        return False, f"Cannot read file: {str(e)}"
