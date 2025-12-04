"""
Model Loading and Configuration

Handles loading ML models and configuration files.
"""

import logging
from pathlib import Path
from typing import Dict, Any, Tuple
import yaml

from transformers import AutoModelForSequenceClassification, AutoTokenizer, pipeline
from sentence_transformers import SentenceTransformer
import torch

logger = logging.getLogger(__name__)


def load_config(config_path: str | Path = "config/config.yaml") -> Dict[str, Any]:
    """
    Load configuration from YAML file.
    
    Args:
        config_path: Path to config.yaml file
    
    Returns:
        Configuration dictionary
    
    Raises:
        FileNotFoundError: If config file doesn't exist
    """
    config_path = Path(config_path)
    
    if not config_path.exists():
        raise FileNotFoundError(f"Configuration file not found: {config_path}")
    
    logger.info(f"Loading configuration from {config_path}")
    
    try:
        with open(config_path, "r", encoding="utf-8") as f:
            config = yaml.safe_load(f)
        
        logger.debug(f"Configuration loaded successfully")
        return config
    
    except Exception as e:
        logger.error(f"Failed to load configuration: {str(e)}")
        raise


def load_zero_shot_model(
    model_name: str,
    use_gpu: bool = False
) -> Tuple[AutoTokenizer, AutoModelForSequenceClassification]:
    """
    Load zero-shot classification model.
    
    Args:
        model_name: Hugging Face model identifier
        use_gpu: Whether to use GPU if available
    
    Returns:
        Tuple of (tokenizer, model)
    """
    logger.info(f"Loading zero-shot model: {model_name}")
    
    try:
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        model = AutoModelForSequenceClassification.from_pretrained(model_name)
        
        # Move to GPU if requested and available
        if use_gpu and torch.cuda.is_available():
            device = torch.device("cuda")
            model = model.to(device)
            logger.info(f"Model moved to GPU: {torch.cuda.get_device_name(0)}")
        else:
            logger.info("Model running on CPU")
        
        logger.info("Zero-shot model loaded successfully")
        return tokenizer, model
    
    except Exception as e:
        logger.error(f"Failed to load zero-shot model: {str(e)}")
        raise


def load_embedding_model(model_name: str) -> SentenceTransformer:
    """
    Load sentence embedding model.
    
    Args:
        model_name: Sentence-Transformers model identifier
    
    Returns:
        SentenceTransformer model
    """
    logger.info(f"Loading embedding model: {model_name}")
    
    try:
        model = SentenceTransformer(model_name)
        
        # Check if GPU is available
        if torch.cuda.is_available():
            logger.info(f"Embedding model can use GPU: {torch.cuda.get_device_name(0)}")
        else:
            logger.info("Embedding model running on CPU")
        
        logger.info("Embedding model loaded successfully")
        return model
    
    except Exception as e:
        logger.error(f"Failed to load embedding model: {str(e)}")
        raise


def initialize_models(
    config_path: str | Path = "config/config.yaml"
) -> Dict[str, Any]:
    """
    Initialize all models based on configuration.
    
    Args:
        config_path: Path to config.yaml file
    
    Returns:
        Dictionary containing loaded models and configuration
    """
    logger.info("Initializing models...")
    
    # Load configuration
    config = load_config(config_path)
    
    # Extract model settings
    classification_config = config.get("classification", {})
    zero_shot_model_name = classification_config.get("zero_shot_model")
    embedding_model_name = classification_config.get("embedding_model")
    use_gpu = classification_config.get("use_gpu", False)
    
    models = {
        "config": config,
        "zero_shot_model_name": zero_shot_model_name,
        "embedding_model_name": embedding_model_name,
        "use_gpu": use_gpu,
    }
    
    # Pre-load zero-shot pipeline
    try:
        logger.info("Pre-loading zero-shot pipeline...")
        device = 0 if use_gpu and torch.cuda.is_available() else -1
        zero_shot_pipeline = pipeline(
            "zero-shot-classification",
            model=zero_shot_model_name,
            device=device
        )
        models["zero_shot_pipeline"] = zero_shot_pipeline
        logger.info("Zero-shot pipeline loaded")
    except Exception as e:
        logger.warning(f"Could not pre-load zero-shot pipeline: {str(e)}")
    
    # Pre-load embedding model
    try:
        logger.info("Pre-loading embedding model...")
        embedding_model = SentenceTransformer(embedding_model_name)
        models["embedding_model"] = embedding_model
        logger.info("Embedding model loaded")
    except Exception as e:
        logger.warning(f"Could not pre-load embedding model: {str(e)}")
    
    logger.info("Model initialization complete")
    return models


def get_model_info(model_name: str) -> Dict[str, Any]:
    """
    Get information about a Hugging Face model.
    
    Args:
        model_name: Hugging Face model identifier
    
    Returns:
        Dictionary with model information
    """
    try:
        from transformers import AutoConfig
        
        config = AutoConfig.from_pretrained(model_name)
        
        info = {
            "model_name": model_name,
            "model_type": config.model_type if hasattr(config, "model_type") else "unknown",
            "num_labels": config.num_labels if hasattr(config, "num_labels") else None,
            "hidden_size": config.hidden_size if hasattr(config, "hidden_size") else None,
        }
        
        return info
    
    except Exception as e:
        logger.error(f"Failed to get model info: {str(e)}")
        return {"model_name": model_name, "error": str(e)}


def check_gpu_availability() -> Dict[str, Any]:
    """
    Check GPU availability and details.
    
    Returns:
        Dictionary with GPU information
    """
    gpu_info = {
        "cuda_available": torch.cuda.is_available(),
        "device_count": 0,
        "devices": [],
    }
    
    if torch.cuda.is_available():
        gpu_info["device_count"] = torch.cuda.device_count()
        
        for i in range(torch.cuda.device_count()):
            device_info = {
                "id": i,
                "name": torch.cuda.get_device_name(i),
                "memory_total_gb": torch.cuda.get_device_properties(i).total_memory / 1e9,
            }
            gpu_info["devices"].append(device_info)
        
        logger.info(f"GPU available: {gpu_info['device_count']} device(s)")
    else:
        logger.info("No GPU available, using CPU")
    
    return gpu_info


def download_models_offline(config_path: str | Path = "config/config.yaml"):
    """
    Download all models for offline use.
    
    Args:
        config_path: Path to config.yaml file
    """
    logger.info("Downloading models for offline use...")
    
    config = load_config(config_path)
    classification_config = config.get("classification", {})
    
    zero_shot_model = classification_config.get("zero_shot_model")
    embedding_model = classification_config.get("embedding_model")
    
    # Download zero-shot model
    if zero_shot_model:
        logger.info(f"Downloading zero-shot model: {zero_shot_model}")
        try:
            AutoTokenizer.from_pretrained(zero_shot_model)
            AutoModelForSequenceClassification.from_pretrained(zero_shot_model)
            logger.info(f"✓ Downloaded: {zero_shot_model}")
        except Exception as e:
            logger.error(f"✗ Failed to download {zero_shot_model}: {str(e)}")
    
    # Download embedding model
    if embedding_model:
        logger.info(f"Downloading embedding model: {embedding_model}")
        try:
            SentenceTransformer(embedding_model)
            logger.info(f"✓ Downloaded: {embedding_model}")
        except Exception as e:
            logger.error(f"✗ Failed to download {embedding_model}: {str(e)}")
    
    logger.info("Model download complete")
