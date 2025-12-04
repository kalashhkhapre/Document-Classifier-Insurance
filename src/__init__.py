"""
Insurance Document Classifier - Core Package

This package contains the main classification pipeline including:
- PDF text extraction (PDFPlumber + Tesseract OCR)
- Text preprocessing and cleaning
- Zero-shot classification
- Embedding-based similarity classification
- Ensemble decision logic
"""

__version__ = "0.1.0"
__author__ = "Your Name"

from pathlib import Path

# Package root directory
SRC_DIR = Path(__file__).parent
PROJECT_ROOT = SRC_DIR.parent
