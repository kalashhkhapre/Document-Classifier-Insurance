"""
Utility Functions Module

Contains helper functions for logging, validation, metrics, and file handling.
"""

from .logger import get_logger, configure_app_logging
from .validators import (
    is_pdf,
    validate_file_size,
    validate_text_length,
    sanitize_filename
)
from .metrics import (
    to_percentage,
    calculate_confidence_level,
    format_classification_result
)

__all__ = [
    "get_logger",
    "configure_app_logging",
    "is_pdf",
    "validate_file_size",
    "validate_text_length",
    "sanitize_filename",
    "to_percentage",
    "calculate_confidence_level",
    "format_classification_result",
]
