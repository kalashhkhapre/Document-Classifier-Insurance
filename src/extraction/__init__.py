"""
PDF Text Extraction Module

Handles extraction of text content from PDF documents using:
- PDFPlumber for native digital PDFs
- Tesseract OCR for scanned/image-based PDFs
"""

from .pdf_extractor import extract_text_from_pdf
from .ocr_engine import ocr_pdf, extract_with_fallback

__all__ = [
    "extract_text_from_pdf",
    "ocr_pdf",
    "extract_with_fallback",
]
