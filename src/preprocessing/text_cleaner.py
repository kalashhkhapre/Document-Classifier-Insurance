"""
Text Cleaning and Normalization

Provides functions to clean and normalize extracted text for better
classification accuracy.
"""

import re
import logging
from typing import List

logger = logging.getLogger(__name__)


def basic_clean(text: str) -> str:
    """
    Basic text cleaning: lowercase, remove special chars, normalize whitespace.
    
    Args:
        text: Input text
    
    Returns:
        Cleaned text
    """
    if not text:
        return ""
    
    # Lowercase
    text = text.lower()
    
    # Remove special characters but keep common punctuation
    text = re.sub(r"[^a-z0-9\s.,;:#/$%-]", " ", text)
    
    # Normalize whitespace
    text = re.sub(r"\s+", " ", text)
    
    return text.strip()


def advanced_clean(text: str, preserve_acronyms: bool = True) -> str:
    """
    Advanced cleaning with domain-specific rules for insurance documents.
    
    Args:
        text: Input text
        preserve_acronyms: Keep acronyms like COB, PIP, etc.
    
    Returns:
        Cleaned text
    """
    if not text:
        return ""
    
    logger.debug(f"Cleaning text of length {len(text)}")
    
    # Preserve common insurance acronyms before lowercasing
    insurance_acronyms = [
        "COB", "PIP", "UM", "UIM", "BI", "PD", "COMP", "COLL",
        "WC", "GL", "BOP", "EOI", "LOI", "ROI"
    ]
    
    if preserve_acronyms:
        for acronym in insurance_acronyms:
            text = re.sub(
                rf"\b{acronym}\b",
                f"__{acronym}__",
                text,
                flags=re.IGNORECASE
            )
    
    # Remove page numbers and headers/footers
    text = re.sub(r"page\s+\d+\s+of\s+\d+", "", text, flags=re.IGNORECASE)
    text = re.sub(r"\bpage\s+\d+\b", "", text, flags=re.IGNORECASE)
    
    # Remove excessive dashes and underscores (form fields)
    text = re.sub(r"[-_]{3,}", " ", text)
    
    # Remove email patterns (privacy)
    text = re.sub(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b", "[EMAIL]", text)
    
    # Remove phone numbers (privacy)
    text = re.sub(r"\b\d{3}[-.]?\d{3}[-.]?\d{4}\b", "[PHONE]", text)
    
    # Lowercase
    text = text.lower()
    
    # Restore acronyms
    if preserve_acronyms:
        for acronym in insurance_acronyms:
            text = text.replace(f"__{acronym.lower()}__", acronym)
    
    # Remove special characters
    text = re.sub(r"[^a-z0-9\s.,;:#/$%-]", " ", text)
    
    # Normalize whitespace
    text = re.sub(r"\s+", " ", text)
    
    cleaned = text.strip()
    logger.debug(f"Cleaned text length: {len(cleaned)}")
    
    return cleaned


def remove_noise(text: str) -> str:
    """
    Remove common OCR noise and artifacts.
    
    Args:
        text: Input text
    
    Returns:
        Text with noise removed
    """
    if not text:
        return ""
    
    # Remove repeated characters (OCR artifacts)
    text = re.sub(r"(.)\1{4,}", r"\1\1", text)
    
    # Remove standalone single characters scattered in text
    text = re.sub(r"\s[a-zA-Z]\s", " ", text)
    
    # Remove lines with mostly non-alphanumeric characters
    lines = text.split("\n")
    cleaned_lines = []
    for line in lines:
        alpha_ratio = sum(c.isalnum() for c in line) / max(len(line), 1)
        if alpha_ratio > 0.3:  # Keep lines with >30% alphanumeric
            cleaned_lines.append(line)
    
    text = "\n".join(cleaned_lines)
    
    # Normalize whitespace
    text = re.sub(r"\s+", " ", text)
    
    return text.strip()


def extract_numbers(text: str) -> List[str]:
    """
    Extract important numbers from text (policy numbers, claim numbers, etc.).
    
    Args:
        text: Input text
    
    Returns:
        List of extracted numbers
    """
    # Pattern for common insurance document numbers
    patterns = [
        r"policy\s*(?:no|number|#)?:?\s*([A-Z0-9-]+)",
        r"claim\s*(?:no|number|#)?:?\s*([A-Z0-9-]+)",
        r"invoice\s*(?:no|number|#)?:?\s*([A-Z0-9-]+)",
        r"reference\s*(?:no|number|#)?:?\s*([A-Z0-9-]+)",
    ]
    
    numbers = []
    for pattern in patterns:
        matches = re.findall(pattern, text, re.IGNORECASE)
        numbers.extend(matches)
    
    return list(set(numbers))  # Remove duplicates


def normalize_dates(text: str) -> str:
    """
    Normalize date formats to a standard format.
    
    Args:
        text: Input text
    
    Returns:
        Text with normalized dates
    """
    # MM/DD/YYYY or DD/MM/YYYY
    text = re.sub(
        r"\b(\d{1,2})[/-](\d{1,2})[/-](\d{2,4})\b",
        r"[DATE]",
        text
    )
    
    # Month DD, YYYY
    text = re.sub(
        r"\b(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\s+\d{1,2},?\s+\d{4}\b",
        "[DATE]",
        text,
        flags=re.IGNORECASE
    )
    
    return text
