"""
Insurance-Specific Tokenization and Text Processing

Handles chunking and key phrase extraction for insurance documents.
"""

import re
import logging
from typing import List, Dict

logger = logging.getLogger(__name__)


def split_into_chunks(text: str, max_chars: int = 3000, overlap: int = 200) -> List[str]:
    """
    Split text into manageable chunks for processing.
    
    Args:
        text: Input text
        max_chars: Maximum characters per chunk
        overlap: Character overlap between chunks to maintain context
    
    Returns:
        List of text chunks
    """
    if not text:
        return []
    
    if len(text) <= max_chars:
        return [text]
    
    chunks: List[str] = []
    paragraphs = text.split("\n")
    
    current_chunk = []
    current_length = 0
    
    for paragraph in paragraphs:
        para = paragraph.strip()
        if not para:
            continue
        
        para_len = len(para)
        
        # If single paragraph exceeds max_chars, split it by sentences
        if para_len > max_chars:
            sentences = re.split(r'[.!?]+', para)
            for sentence in sentences:
                sentence = sentence.strip()
                if not sentence:
                    continue
                
                if current_length + len(sentence) > max_chars and current_chunk:
                    # Save current chunk
                    chunks.append(" ".join(current_chunk))
                    
                    # Start new chunk with overlap
                    if overlap > 0 and chunks:
                        overlap_text = chunks[-1][-overlap:]
                        current_chunk = [overlap_text, sentence]
                        current_length = len(overlap_text) + len(sentence)
                    else:
                        current_chunk = [sentence]
                        current_length = len(sentence)
                else:
                    current_chunk.append(sentence)
                    current_length += len(sentence)
        
        # Normal paragraph processing
        elif current_length + para_len > max_chars and current_chunk:
            # Save current chunk
            chunks.append(" ".join(current_chunk))
            
            # Start new chunk with overlap
            if overlap > 0 and chunks:
                overlap_text = chunks[-1][-overlap:]
                current_chunk = [overlap_text, para]
                current_length = len(overlap_text) + para_len
            else:
                current_chunk = [para]
                current_length = para_len
        else:
            current_chunk.append(para)
            current_length += para_len
    
    # Add remaining chunk
    if current_chunk:
        chunks.append(" ".join(current_chunk))
    
    logger.debug(f"Split text into {len(chunks)} chunks")
    return chunks


def extract_key_phrases(text: str) -> Dict[str, List[str]]:
    """
    Extract key insurance-related phrases and entities from text.
    
    Args:
        text: Input text
    
    Returns:
        Dictionary of extracted entities by category
    """
    entities = {
        "policy_numbers": [],
        "claim_numbers": [],
        "invoice_numbers": [],
        "dates": [],
        "amounts": [],
        "names": [],
    }
    
    # Policy numbers
    policy_patterns = [
        r"policy\s*(?:no|number|#)?:?\s*([A-Z0-9-]{5,})",
        r"\bpol\s*#?\s*([A-Z0-9-]{5,})",
    ]
    for pattern in policy_patterns:
        matches = re.findall(pattern, text, re.IGNORECASE)
        entities["policy_numbers"].extend(matches)
    
    # Claim numbers
    claim_patterns = [
        r"claim\s*(?:no|number|#)?:?\s*([A-Z0-9-]{5,})",
        r"\bclaim\s*#?\s*([A-Z0-9-]{5,})",
    ]
    for pattern in claim_patterns:
        matches = re.findall(pattern, text, re.IGNORECASE)
        entities["claim_numbers"].extend(matches)
    
    # Invoice numbers
    invoice_patterns = [
        r"invoice\s*(?:no|number|#)?:?\s*([A-Z0-9-]{3,})",
        r"\binv\s*#?\s*([A-Z0-9-]{3,})",
    ]
    for pattern in invoice_patterns:
        matches = re.findall(pattern, text, re.IGNORECASE)
        entities["invoice_numbers"].extend(matches)
    
    # Dates
    date_patterns = [
        r"\b(\d{1,2}[/-]\d{1,2}[/-]\d{2,4})\b",
        r"\b((?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\s+\d{1,2},?\s+\d{4})\b",
    ]
    for pattern in date_patterns:
        matches = re.findall(pattern, text, re.IGNORECASE)
        entities["dates"].extend(matches)
    
    # Monetary amounts
    amount_patterns = [
        r"\$\s*(\d{1,3}(?:,\d{3})*(?:\.\d{2})?)",
        r"(?:USD|usd)\s*(\d{1,3}(?:,\d{3})*(?:\.\d{2})?)",
    ]
    for pattern in amount_patterns:
        matches = re.findall(pattern, text)
        entities["amounts"].extend(matches)
    
    # Remove duplicates
    for key in entities:
        entities[key] = list(set(entities[key]))
    
    logger.debug(f"Extracted entities: {sum(len(v) for v in entities.values())} items")
    return entities


def get_document_statistics(text: str) -> Dict[str, int]:
    """
    Get basic statistics about the document text.
    
    Args:
        text: Input text
    
    Returns:
        Dictionary of text statistics
    """
    words = text.split()
    sentences = re.split(r'[.!?]+', text)
    
    stats = {
        "total_chars": len(text),
        "total_words": len(words),
        "total_sentences": len([s for s in sentences if s.strip()]),
        "avg_word_length": sum(len(w) for w in words) / max(len(words), 1),
        "unique_words": len(set(words)),
    }
    
    return stats


def detect_document_language(text: str) -> str:
    """
    Simple language detection (English vs others).
    
    Args:
        text: Input text
    
    Returns:
        Detected language code ('en' or 'unknown')
    """
    # Simple heuristic: check for common English words
    common_english_words = {
        "the", "be", "to", "of", "and", "a", "in", "that", "have",
        "it", "for", "not", "on", "with", "he", "as", "you", "do",
        "policy", "claim", "insurance", "document", "invoice"
    }
    
    words = text.lower().split()
    english_word_count = sum(1 for word in words if word in common_english_words)
    
    if len(words) == 0:
        return "unknown"
    
    english_ratio = english_word_count / len(words)
    
    return "en" if english_ratio > 0.1 else "unknown"
