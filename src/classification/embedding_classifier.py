"""
Embedding-Based Classification using Sentence Transformers

Uses semantic similarity between document embeddings and category templates
to classify documents.
"""

import logging
from typing import List, Tuple, Dict, Optional
from pathlib import Path
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer
import yaml

logger = logging.getLogger(__name__)

# Global caches
_EMBED_MODEL = None
_FAISS_INDEX = None
_ID_TO_LABEL: Dict[int, str] = {}


def get_embed_model(model_name: str) -> SentenceTransformer:
    """
    Get or create embedding model.
    
    Args:
        model_name: Sentence-Transformers model identifier
    
    Returns:
        SentenceTransformer model
    """
    global _EMBED_MODEL
    
    if _EMBED_MODEL is None:
        logger.info(f"Loading embedding model: {model_name}")
        _EMBED_MODEL = SentenceTransformer(model_name)
        logger.info("Embedding model loaded successfully")
    
    return _EMBED_MODEL


def build_category_index(
    templates_dir: str | Path,
    model_name: str,
    output_dir: str | Path
) -> Tuple[faiss.Index, Dict[int, str]]:
    """
    Build FAISS index from category template texts.
    
    Args:
        templates_dir: Directory containing template text files
        model_name: Sentence-Transformers model identifier
        output_dir: Directory to save the index
    
    Returns:
        Tuple of (FAISS index, id_to_label mapping)
    """
    templates_dir = Path(templates_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    logger.info(f"Building category index from {templates_dir}")
    
    # Load template texts
    template_files = sorted(templates_dir.glob("*.txt"))
    if not template_files:
        raise FileNotFoundError(f"No template files found in {templates_dir}")
    
    texts = []
    labels = []
    
    for i, template_file in enumerate(template_files):
        text = template_file.read_text(encoding="utf-8").strip()
        label = template_file.stem.replace("_template", "").replace("_", " ").title()
        
        texts.append(text)
        labels.append(label)
        logger.debug(f"Loaded template: {label}")
    
    # Generate embeddings
    model = get_embed_model(model_name)
    logger.info(f"Generating embeddings for {len(texts)} templates")
    embeddings = model.encode(texts, show_progress_bar=True)
    embeddings = np.asarray(embeddings).astype("float32")
    
    # Normalize embeddings for better similarity search
    faiss.normalize_L2(embeddings)
    
    # Create FAISS index
    dimension = embeddings.shape[1]
    index = faiss.IndexFlatIP(dimension)  # Inner Product (cosine similarity after normalization)
    
    # FIXED: Remove the shape[0] argument - add() only takes embeddings
    index.add(embeddings)
    
    logger.info(f"FAISS index created with {index.ntotal} vectors")
    
    # Create id to label mapping
    id_to_label = {i: label for i, label in enumerate(labels)}
    
    # Save index
    index_path = output_dir / "category_vectors.index"
    faiss.write_index(index, str(index_path))
    logger.info(f"FAISS index saved to {index_path}")
    
    # Save mapping
    mapping_path = output_dir / "id_to_label.yaml"
    with open(mapping_path, "w", encoding="utf-8") as f:
        yaml.safe_dump(id_to_label, f)
    logger.info(f"Label mapping saved to {mapping_path}")
    
    return index, id_to_label



def load_category_index(
    index_path: str | Path,
    mapping_path: str | Path
) -> Tuple[faiss.Index, Dict[int, str]]:
    """
    Load pre-built FAISS index and label mapping.
    
    Args:
        index_path: Path to FAISS index file
        mapping_path: Path to id_to_label mapping file
    
    Returns:
        Tuple of (FAISS index, id_to_label mapping)
    """
    global _FAISS_INDEX, _ID_TO_LABEL
    
    index_path = Path(index_path)
    mapping_path = Path(mapping_path)
    
    if not index_path.exists():
        raise FileNotFoundError(f"FAISS index not found: {index_path}")
    
    if not mapping_path.exists():
        raise FileNotFoundError(f"Label mapping not found: {mapping_path}")
    
    logger.info(f"Loading FAISS index from {index_path}")
    _FAISS_INDEX = faiss.read_index(str(index_path))
    
    logger.info(f"Loading label mapping from {mapping_path}")
    with open(mapping_path, "r", encoding="utf-8") as f:
        _ID_TO_LABEL = yaml.safe_load(f)
    
    # Convert string keys to int (YAML serialization issue)
    _ID_TO_LABEL = {int(k): v for k, v in _ID_TO_LABEL.items()}
    
    logger.info(f"Loaded index with {_FAISS_INDEX.ntotal} vectors and {len(_ID_TO_LABEL)} labels")
    
    return _FAISS_INDEX, _ID_TO_LABEL


def classify_by_embedding(
    text: str,
    model_name: str,
    top_k: int = 1
) -> Tuple[str, float, List[Tuple[str, float]]]:
    """
    Classify text using embedding similarity.
    
    Args:
        text: Input text to classify
        model_name: Sentence-Transformers model identifier
        top_k: Number of top predictions to return
    
    Returns:
        Tuple of (predicted_label, similarity_score, top_k_results)
    """
    global _FAISS_INDEX, _ID_TO_LABEL
    
    if _FAISS_INDEX is None:
        raise RuntimeError(
            "FAISS index not loaded. Call load_category_index() first."
        )
    
    if not text or not text.strip():
        logger.warning("Empty text provided for embedding classification")
        return "Unknown", 0.0, []
    
    try:
        # Generate embedding
        model = get_embed_model(model_name)
        embedding = model.encode([text])
        embedding = np.asarray(embedding).astype("float32")
        
        # Normalize for cosine similarity
        faiss.normalize_L2(embedding)
        
        # Search in FAISS index
        distances, indices = _FAISS_INDEX.search(embedding, top_k)
        
        # For IndexFlatIP, distances are already cosine similarities (0-1 range)
        similarities = distances[0]
        
        # Ensure all similarities are positive
        similarities = np.clip(similarities, 0, 1)
        
        # Get top results
        top_results = []
        for idx, sim in zip(indices[0], similarities):
            label = _ID_TO_LABEL.get(int(idx), "Unknown")
            top_results.append((label, float(sim)))
        
        predicted_label = top_results[0][0]
        confidence = top_results[0][1]
        
        logger.info(f"Embedding prediction: {predicted_label} (similarity: {confidence:.3f})")
        logger.debug(f"Top {top_k} results: {top_results}")
        
        return predicted_label, confidence, top_results
    
    except Exception as e:
        logger.error(f"Embedding classification failed: {str(e)}")
        raise



def get_similarity_scores(
    text: str,
    model_name: str
) -> Dict[str, float]:
    """
    Get similarity scores for all categories.
    
    Args:
        text: Input text
        model_name: Sentence-Transformers model identifier
    
    Returns:
        Dictionary mapping labels to similarity scores
    """
    global _ID_TO_LABEL
    
    if not _ID_TO_LABEL:
        raise RuntimeError("Label mapping not loaded")
    
    num_categories = len(_ID_TO_LABEL)
    _, _, top_results = classify_by_embedding(text, model_name, top_k=num_categories)
    
    scores = {label: score for label, score in top_results}
    return scores


def batch_classify_by_embedding(
    texts: List[str],
    model_name: str,
    top_k: int = 1
) -> List[Tuple[str, float, List[Tuple[str, float]]]]:
    """
    Batch classify multiple texts using embeddings.
    
    Args:
        texts: List of input texts
        model_name: Sentence-Transformers model identifier
        top_k: Number of top predictions per text
    
    Returns:
        List of (predicted_label, similarity_score, top_k_results) for each text
    """
    results = []
    
    logger.info(f"Batch embedding classification for {len(texts)} texts")
    
    for i, text in enumerate(texts):
        try:
            result = classify_by_embedding(text, model_name, top_k)
            results.append(result)
            logger.debug(f"Classified text {i+1}/{len(texts)}")
        except Exception as e:
            logger.error(f"Failed to classify text {i+1}: {str(e)}")
            results.append(("Unknown", 0.0, []))
    
    return results
