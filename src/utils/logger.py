"""
Logging Utilities

Provides logging functions and configuration for the application.
"""

import logging
from pathlib import Path
from typing import Optional

from config.logging_config import configure_logging as config_configure_logging


def get_logger(name: str, level: Optional[int] = None) -> logging.Logger:
    """
    Get a logger instance with the specified name.
    
    Args:
        name: Logger name (typically __name__)
        level: Optional logging level override
    
    Returns:
        Configured logger instance
    """
    logger = logging.getLogger(name)
    
    if level is not None:
        logger.setLevel(level)
    
    return logger


def configure_app_logging(level: int = logging.INFO) -> None:
    """
    Configure application-wide logging.
    
    Args:
        level: Logging level (default: INFO)
    """
    config_configure_logging(level)


def log_classification_result(
    logger: logging.Logger,
    filename: str,
    label: str,
    confidence: float,
    duration: float
) -> None:
    """
    Log classification result in a standardized format.
    
    Args:
        logger: Logger instance
        filename: Name of classified file
        label: Predicted label
        confidence: Confidence score
        duration: Processing duration in seconds
    """
    logger.info(
        f"Classification complete | "
        f"File: {filename} | "
        f"Label: {label} | "
        f"Confidence: {confidence:.2%} | "
        f"Duration: {duration:.2f}s"
    )


def log_error_with_context(
    logger: logging.Logger,
    error: Exception,
    context: str,
    **kwargs
) -> None:
    """
    Log an error with additional context.
    
    Args:
        logger: Logger instance
        error: Exception that occurred
        context: Description of what was being attempted
        **kwargs: Additional context key-value pairs
    """
    context_str = " | ".join([f"{k}={v}" for k, v in kwargs.items()])
    
    logger.error(
        f"Error during {context}: {type(error).__name__}: {str(error)}"
        f"{' | ' + context_str if context_str else ''}"
    )


def create_log_entry(
    filename: str,
    label: str,
    confidence: float,
    duration: float,
    **metadata
) -> dict:
    """
    Create a structured log entry dictionary.
    
    Args:
        filename: Name of classified file
        label: Predicted label
        confidence: Confidence score
        duration: Processing duration
        **metadata: Additional metadata
    
    Returns:
        Dictionary containing log entry
    """
    from datetime import datetime
    
    entry = {
        "timestamp": datetime.now().isoformat(),
        "filename": filename,
        "label": label,
        "confidence": confidence,
        "duration_seconds": duration,
        **metadata
    }
    
    return entry


def save_classification_log(
    entry: dict,
    log_file: str | Path = "data/output/classification_log.jsonl"
) -> None:
    """
    Save classification result to a JSONL log file.
    
    Args:
        entry: Log entry dictionary
        log_file: Path to log file
    """
    import json
    
    log_file = Path(log_file)
    log_file.parent.mkdir(parents=True, exist_ok=True)
    
    with open(log_file, "a", encoding="utf-8") as f:
        f.write(json.dumps(entry) + "\n")


def read_classification_logs(
    log_file: str | Path = "data/output/classification_log.jsonl"
) -> list:
    """
    Read all classification logs from file.
    
    Args:
        log_file: Path to log file
    
    Returns:
        List of log entry dictionaries
    """
    import json
    
    log_file = Path(log_file)
    
    if not log_file.exists():
        return []
    
    entries = []
    with open(log_file, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                entries.append(json.loads(line))
    
    return entries


def get_recent_logs(
    n: int = 10,
    log_file: str | Path = "data/output/classification_log.jsonl"
) -> list:
    """
    Get the N most recent classification logs.
    
    Args:
        n: Number of recent logs to retrieve
        log_file: Path to log file
    
    Returns:
        List of recent log entries
    """
    all_logs = read_classification_logs(log_file)
    return all_logs[-n:] if all_logs else []
