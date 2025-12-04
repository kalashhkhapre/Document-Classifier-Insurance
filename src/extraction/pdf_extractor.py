"""
PDF Text Extraction using PDFPlumber

Extracts text content from native digital PDFs with high fidelity.
"""

import pdfplumber
from pathlib import Path
from typing import List, Optional
import logging

logger = logging.getLogger(__name__)


def extract_text_from_pdf(pdf_path: str | Path, max_pages: int = 0) -> str:
    """
    Extract text from a PDF file using PDFPlumber.
    
    Args:
        pdf_path: Path to the PDF file
        max_pages: Maximum number of pages to process (0 = all pages)
    
    Returns:
        Extracted text as a single string
    
    Raises:
        FileNotFoundError: If PDF file doesn't exist
        Exception: If extraction fails
    """
    pdf_path = Path(pdf_path)
    
    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF file not found: {pdf_path}")
    
    if not pdf_path.suffix.lower() == ".pdf":
        raise ValueError(f"File is not a PDF: {pdf_path}")
    
    logger.info(f"Extracting text from PDF: {pdf_path.name}")
    
    texts: List[str] = []
    
    try:
        with pdfplumber.open(pdf_path) as pdf:
            total_pages = len(pdf.pages)
            pages_to_process = total_pages if max_pages == 0 else min(max_pages, total_pages)
            
            logger.debug(f"Processing {pages_to_process} of {total_pages} pages")
            
            for i, page in enumerate(pdf.pages[:pages_to_process]):
                page_text = page.extract_text()
                
                if page_text:
                    texts.append(page_text)
                    logger.debug(f"Page {i+1}: Extracted {len(page_text)} characters")
                else:
                    logger.warning(f"Page {i+1}: No text extracted")
        
        combined_text = "\n".join(texts).strip()
        logger.info(f"Successfully extracted {len(combined_text)} characters from {len(texts)} pages")
        
        return combined_text
    
    except Exception as e:
        logger.error(f"PDFPlumber extraction failed: {str(e)}")
        raise


def get_pdf_metadata(pdf_path: str | Path) -> dict:
    """
    Extract metadata from PDF file.
    
    Args:
        pdf_path: Path to the PDF file
    
    Returns:
        Dictionary containing PDF metadata
    """
    pdf_path = Path(pdf_path)
    
    try:
        with pdfplumber.open(pdf_path) as pdf:
            metadata = {
                "total_pages": len(pdf.pages),
                "metadata": pdf.metadata,
            }
            return metadata
    except Exception as e:
        logger.error(f"Failed to extract metadata: {str(e)}")
        return {"total_pages": 0, "metadata": {}}
