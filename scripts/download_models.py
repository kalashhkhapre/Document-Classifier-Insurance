"""
Download and Cache ML Models

Pre-downloads all required Hugging Face models to avoid delays
during first classification run.
"""

import sys
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

import logging
from src.utils.logger import configure_app_logging, get_logger
from src.models.model_loader import (
    load_config,
    download_models_offline,
    check_gpu_availability,
    get_model_info
)

# Configure logging
configure_app_logging(logging.INFO)
logger = get_logger(__name__)


def display_gpu_info():
    """Display GPU availability information."""
    logger.info("Checking GPU availability...")
    gpu_info = check_gpu_availability()
    
    if gpu_info["cuda_available"]:
        logger.info(f"✅ CUDA available: {gpu_info['device_count']} GPU(s) detected")
        for device in gpu_info["devices"]:
            logger.info(f"  - GPU {device['id']}: {device['name']}")
            logger.info(f"    Memory: {device['memory_total_gb']:.2f} GB")
    else:
        logger.info("ℹ️  No GPU detected. Models will run on CPU.")
    
    logger.info("")


def display_model_info(model_name: str, model_type: str):
    """Display information about a model."""
    logger.info(f"Fetching info for {model_type}...")
    
    try:
        info = get_model_info(model_name)
        
        logger.info(f"Model: {info.get('model_name')}")
        if info.get("model_type"):
            logger.info(f"Type: {info['model_type']}")
        if info.get("hidden_size"):
            logger.info(f"Hidden size: {info['hidden_size']}")
        logger.info("")
    except Exception as e:
        logger.warning(f"Could not fetch model info: {str(e)}")


def estimate_download_size():
    """Estimate total download size."""
    logger.info("⚠️  Download Size Estimates:")
    logger.info("  - Zero-shot model (bart-large-mnli): ~1.6 GB")
    logger.info("  - Embedding model (all-MiniLM-L6-v2): ~90 MB")
    logger.info("  - Total: ~1.7 GB")
    logger.info("")
    
    response = input("Continue with download? (y/n): ").lower().strip()
    return response in ['y', 'yes']


def main():
    """Download all required models."""
    
    logger.info("=" * 70)
    logger.info("MODEL DOWNLOADER")
    logger.info("=" * 70)
    logger.info("")
    
    try:
        # Display GPU info
        display_gpu_info()
        
        # Load configuration
        logger.info("Loading configuration from config/config.yaml...")
        config = load_config("config/config.yaml")
        
        classification_config = config.get("classification", {})
        zero_shot_model = classification_config.get("zero_shot_model")
        embedding_model = classification_config.get("embedding_model")
        
        logger.info(f"Zero-shot model: {zero_shot_model}")
        logger.info(f"Embedding model: {embedding_model}")
        logger.info("")
        
        # Display model info
        if zero_shot_model:
            display_model_info(zero_shot_model, "Zero-Shot Classifier")
        
        if embedding_model:
            display_model_info(embedding_model, "Embedding Model")
        
        # Estimate download size
        if not estimate_download_size():
            logger.info("Download cancelled by user.")
            return 0
        
        # Download models
        logger.info("=" * 70)
        logger.info("DOWNLOADING MODELS")
        logger.info("=" * 70)
        logger.info("")
        logger.info("This may take several minutes depending on your internet speed...")
        logger.info("Models will be cached in: ~/.cache/huggingface/")
        logger.info("")
        
        download_models_offline("config/config.yaml")
        
        # Success
        logger.info("")
        logger.info("=" * 70)
        logger.info("✅ SUCCESS - All models downloaded!")
        logger.info("=" * 70)
        logger.info("")
        logger.info("Next steps:")
        logger.info("1. Generate embeddings: python scripts/generate_embeddings.py")
        logger.info("2. Run the app: streamlit run app.py")
        logger.info("")
        
        return 0
    
    except FileNotFoundError as e:
        logger.error(f"Configuration file not found: {str(e)}")
        logger.info("Make sure config/config.yaml exists")
        return 1
    
    except KeyboardInterrupt:
        logger.warning("")
        logger.warning("Download interrupted by user")
        return 1
    
    except Exception as e:
        logger.error(f"Failed to download models: {str(e)}")
        logger.exception("Full traceback:")
        return 1


if __name__ == "__main__":
    exit_code = main()
    sys.exit(exit_code)

