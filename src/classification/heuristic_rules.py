"""
Heuristic Rule-Based Classification

Uses keyword matching and pattern recognition for insurance document classification.
"""

import re
import logging
from typing import Tuple, Dict, List, Optional
from pathlib import Path
import yaml

logger = logging.getLogger(__name__)


def load_category_keywords(categories_path: str | Path) -> Dict[str, List[str]]:
    """
    Load category keywords from YAML configuration.
    
    Args:
        categories_path: Path to categories.yaml file
    
    Returns:
        Dictionary mapping category names to keyword lists
    """
    categories_path = Path(categories_path)
    
    if not categories_path.exists():
        logger.warning(f"Categories file not found: {categories_path}")
        return {}
    
    try:
        with open(categories_path, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f)
        
        keywords = {}
        for key, value in data.get("categories", {}).items():
            category_name = value.get("name")
            category_keywords = value.get("keywords", [])
            if category_name:
                keywords[category_name] = category_keywords
        
        logger.debug(f"Loaded keywords for {len(keywords)} categories")
        return keywords
    
    except Exception as e:
        logger.error(f"Failed to load category keywords: {str(e)}")
        return {}


def get_keyword_matches(text: str, keywords: List[str]) -> Dict[str, int]:
    """
    Count keyword occurrences in text.
    
    Args:
        text: Input text (should be lowercase)
        keywords: List of keywords to search for
    
    Returns:
        Dictionary mapping keywords to occurrence counts
    """
    matches = {}
    
    for keyword in keywords:
        # Use word boundaries to avoid partial matches
        pattern = r"\b" + re.escape(keyword.lower()) + r"\b"
        count = len(re.findall(pattern, text.lower()))
        if count > 0:
            matches[keyword] = count
    
    return matches


def heuristic_classify(
    text: str,
    categories_path: Optional[str | Path] = None
) -> Tuple[Optional[str], float, Dict[str, float]]:
    """
    Classify document using heuristic keyword matching.
    
    Args:
        text: Input text to classify
        categories_path: Path to categories.yaml (optional)
    
    Returns:
        Tuple of (predicted_label, confidence_score, category_scores)
    """
    if not text or not text.strip():
        logger.warning("Empty text provided for heuristic classification")
        return None, 0.0, {}
    
    text_lower = text.lower()
    
    # Load keywords from config if provided
    if categories_path:
        category_keywords = load_category_keywords(categories_path)
    else:
        # Use hardcoded keywords as fallback
        category_keywords = get_default_keywords()
    
    if not category_keywords:
        logger.warning("No category keywords available")
        return None, 0.0, {}
    
    # Calculate scores for each category
    category_scores = {}
    
    for category, keywords in category_keywords.items():
        matches = get_keyword_matches(text_lower, keywords)
        
        if matches:
            # Score based on number of unique keywords matched and frequency
            unique_matches = len(matches)
            total_matches = sum(matches.values())
            
            # Weighted score: unique keywords matter more than frequency
            score = (unique_matches * 0.7) + (min(total_matches / 10, 1.0) * 0.3)
            category_scores[category] = score
            
            logger.debug(f"{category}: {unique_matches} keywords, {total_matches} total matches")
    
    # Get best prediction
    if category_scores:
        predicted_label = max(category_scores, key=lambda cat: category_scores[cat])
        raw_score = category_scores[predicted_label]
        
        # Normalize confidence to [0, 1]
        max_possible_score = 1.0
        confidence = min(raw_score / max_possible_score, 1.0)
        
        # Normalize all scores
        normalized_scores = {
            cat: min(score / max_possible_score, 1.0)
            for cat, score in category_scores.items()
        }
        
        logger.info(f"Heuristic prediction: {predicted_label} (confidence: {confidence:.3f})")
        
        return predicted_label, confidence, normalized_scores
    else:
        logger.info("No keyword matches found")
        return None, 0.0, {}


def get_default_keywords() -> Dict[str, List[str]]:
    """
    Get default hardcoded keywords for insurance categories.
    
    Returns:
        Dictionary mapping category names to keyword lists
    """
    return {
        "Claim Form": [
            "claim number", "claim no", "claimant", "loss date",
            "incident", "damage description", "claim form",
            "insured event", "claim details", "accident"
        ],
        "Inspection Report": [
            "inspection", "inspector", "assessment", "findings",
            "condition report", "site visit", "survey",
            "inspection date", "property condition", "inspection report"
        ],
        "Invoice": [
            "invoice", "invoice number", "invoice #", "bill",
            "amount due", "total amount", "payment terms",
            "line items", "billing", "payment due"
        ],
        "Policy Document": [
            "policy number", "policy no", "coverage", "premium",
            "insured", "effective date", "terms and conditions",
            "exclusions", "policy schedule", "policy period",
            "declarations", "endorsement"
        ],
        "Correspondence": [
            "dear", "sincerely", "regards", "letter",
            "subject", "reference", "re:", "attention",
            "to whom it may concern", "thank you", "inquiry"
        ]
    }


def apply_boost_rules(
    text: str,
    category_scores: Dict[str, float]
) -> Dict[str, float]:
    """
    Apply boost rules based on specific patterns.
    
    Args:
        text: Input text
        category_scores: Current category scores
    
    Returns:
        Updated category scores with boosts applied
    """
    text_lower = text.lower()
    boosted_scores = category_scores.copy()
    
    # Invoice-specific patterns
    if re.search(r"invoice\s*#?\s*\d+", text_lower):
        if "Invoice" in boosted_scores:
            boosted_scores["Invoice"] *= 1.3
            logger.debug("Applied invoice number boost")
    
    # Claim form patterns
    if re.search(r"claim\s*(?:no|number)\s*:?\s*[A-Z0-9-]+", text_lower, re.IGNORECASE):
        if "Claim Form" in boosted_scores:
            boosted_scores["Claim Form"] *= 1.3
            logger.debug("Applied claim number boost")
    
    # Policy document patterns
    if re.search(r"policy\s*(?:no|number)\s*:?\s*[A-Z0-9-]+", text_lower, re.IGNORECASE):
        if "Policy Document" in boosted_scores:
            boosted_scores["Policy Document"] *= 1.3
            logger.debug("Applied policy number boost")
    
    # Correspondence patterns (letter format)
    if re.search(r"dear\s+(?:sir|madam|mr|mrs|ms)", text_lower):
        if "Correspondence" in boosted_scores:
            boosted_scores["Correspondence"] *= 1.2
            logger.debug("Applied correspondence format boost")
    
    # Inspection report patterns
    if re.search(r"inspector\s+name|inspection\s+date", text_lower):
        if "Inspection Report" in boosted_scores:
            boosted_scores["Inspection Report"] *= 1.2
            logger.debug("Applied inspection report boost")
    
    return boosted_scores


def rule_based_filter(text: str) -> Optional[str]:
    """
    Apply hard rules to immediately classify certain obvious cases.
    
    Args:
        text: Input text
    
    Returns:
        Category label if hard rule matches, None otherwise
    """
    text_lower = text.lower()
    
    # Strong invoice indicators
    if "invoice" in text_lower and re.search(r"total\s*amount|amount\s*due", text_lower):
        logger.info("Hard rule: Classified as Invoice")
        return "Invoice"
    
    # Strong claim form indicators
    if re.search(r"claim\s*form", text_lower) and "claimant" in text_lower:
        logger.info("Hard rule: Classified as Claim Form")
        return "Claim Form"
    
    # Strong policy indicators
    if "policy schedule" in text_lower or "declarations page" in text_lower:
        logger.info("Hard rule: Classified as Policy Document")
        return "Policy Document"
    
    return None
