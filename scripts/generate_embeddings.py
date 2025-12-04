"""
Generate Category Embeddings and FAISS Index

Pre-computes embeddings for category templates and builds FAISS index
for fast similarity search during classification.
"""

import sys
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

import logging
from src.utils.logger import configure_app_logging, get_logger
from src.classification.embedding_classifier import build_category_index
from src.models.model_loader import load_config

# Configure logging
configure_app_logging(logging.INFO)
logger = get_logger(__name__)


def main():
    """Generate embeddings and FAISS index from category templates."""
    
    logger.info("=" * 70)
    logger.info("CATEGORY EMBEDDINGS GENERATOR")
    logger.info("=" * 70)
    
    try:
        # Load configuration
        logger.info("Loading configuration...")
        config = load_config("config/config.yaml")
        
        classification_config = config.get("classification", {})
        embedding_model = classification_config.get("embedding_model")
        
        if not embedding_model:
            logger.error("Embedding model not specified in config")
            return 1
        
        logger.info(f"Embedding model: {embedding_model}")
        
        # Set paths
        templates_dir = Path("data/templates")
        output_dir = Path("data/embeddings")
        
        # Check if templates exist
        if not templates_dir.exists():
            logger.error(f"Templates directory not found: {templates_dir}")
            logger.info("Please create template files in data/templates/")
            return 1
        
        template_files = list(templates_dir.glob("*.txt"))
        if not template_files:
            logger.error(f"No template files found in {templates_dir}")
            logger.info("Please add category template text files (e.g., claim_form_template.txt)")
            return 1
        
        logger.info(f"Found {len(template_files)} template files:")
        for template_file in template_files:
            logger.info(f"  - {template_file.name}")
        
        # Generate embeddings and build index
        logger.info("")
        logger.info("Building FAISS index from templates...")
        logger.info("This may take a few minutes on first run (downloading model)...")
        
        index, id_to_label = build_category_index(
            templates_dir=templates_dir,
            model_name=embedding_model,
            output_dir=output_dir
        )
        
        # Verify index
        logger.info("")
        logger.info("=" * 70)
        logger.info("INDEX VERIFICATION")
        logger.info("=" * 70)
        logger.info(f"Total vectors in index: {index.ntotal}")
        logger.info(f"Vector dimension: {index.d}")
        logger.info("")
        logger.info("Category mappings:")
        for idx, label in sorted(id_to_label.items()):
            logger.info(f"  ID {idx}: {label}")
        
        # Success
        logger.info("")
        logger.info("=" * 70)
        logger.info("✅ SUCCESS - Embeddings generated successfully!")
        logger.info("=" * 70)
        logger.info(f"Index saved to: {output_dir / 'category_vectors.index'}")
        logger.info(f"Mapping saved to: {output_dir / 'id_to_label.yaml'}")
        logger.info("")
        logger.info("You can now run the Streamlit app: streamlit run app.py")
        
        return 0
    
    except FileNotFoundError as e:
        logger.error(f"File not found: {str(e)}")
        logger.info("Make sure all required files and directories exist")
        return 1
    
    except Exception as e:
        logger.error(f"Failed to generate embeddings: {str(e)}")
        logger.exception("Full traceback:")
        return 1


if __name__ == "__main__":
    exit_code = main()
    sys.exit(exit_code)
