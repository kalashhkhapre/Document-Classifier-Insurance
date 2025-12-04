"""
OCR Engine using Tesseract

Handles text extraction from scanned PDFs and images using Tesseract OCR.
"""

import pytesseract
from pathlib import Path
from typing import List
import logging
from PIL import Image
import pdfplumber

logger = logging.getLogger(__name__)


def ocr_pdf(pdf_path: str | Path, resolution: int = 300, max_pages: int = 0) -> str:
    """
    Extract text from PDF using OCR (Tesseract).
    
    Args:
        pdf_path: Path to the PDF file
        resolution: DPI resolution for rendering (higher = better quality, slower)
        max_pages: Maximum number of pages to process (0 = all pages)
    
    Returns:
        Extracted text as a single string
    
    Raises:
        FileNotFoundError: If PDF file doesn't exist
        RuntimeError: If Tesseract is not installed
    """
    pdf_path = Path(pdf_path)
    
    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF file not found: {pdf_path}")
    
    logger.info(f"Running OCR on PDF: {pdf_path.name} at {resolution} DPI")
    
    texts: List[str] = []
    
    try:
        with pdfplumber.open(pdf_path) as pdf:
            total_pages = len(pdf.pages)
            pages_to_process = total_pages if max_pages == 0 else min(max_pages, total_pages)
            
            logger.debug(f"OCR processing {pages_to_process} of {total_pages} pages")
            
            for i, page in enumerate(pdf.pages[:pages_to_process]):
                try:
                    # Convert PDF page to image
                    img = page.to_image(resolution=resolution)
                    pil_img = img.original
                    
                    # Ensure it's a PIL Image
                    if not isinstance(pil_img, Image.Image):
                        pil_img = Image.fromarray(pil_img)
                    
                    # Run OCR
                    page_text = pytesseract.image_to_string(
                        pil_img,
                        lang="eng",
                        config="--psm 1"  # Automatic page segmentation with OSD
                    )
                    
                    if page_text.strip():
                        texts.append(page_text)
                        logger.debug(f"Page {i+1}: OCR extracted {len(page_text)} characters")
                    else:
                        logger.warning(f"Page {i+1}: No text extracted via OCR")
                
                except Exception as page_error:
                    logger.error(f"OCR failed on page {i+1}: {str(page_error)}")
                    continue
        
        combined_text = "\n".join(texts).strip()
        logger.info(f"OCR completed: Extracted {len(combined_text)} characters from {len(texts)} pages")
        
        return combined_text
    
    except pytesseract.TesseractNotFoundError:
        logger.error("Tesseract is not installed or not in PATH")
        raise RuntimeError(
            "Tesseract OCR is not installed. "
            "Install from: https://github.com/UB-Mannheim/tesseract/wiki"
        )
    except Exception as e:
        logger.error(f"OCR extraction failed: {str(e)}")
        raise


def ocr_image(image_path: str | Path) -> str:
    """
    Extract text from a single image file.
    
    Args:
        image_path: Path to the image file
    
    Returns:
        Extracted text
    """
    image_path = Path(image_path)
    
    if not image_path.exists():
        raise FileNotFoundError(f"Image file not found: {image_path}")
    
    logger.info(f"Running OCR on image: {image_path.name}")
    
    try:
        img = Image.open(image_path)
        text = pytesseract.image_to_string(img, lang="eng")
        logger.info(f"Extracted {len(text)} characters from image")
        return text.strip()
    except Exception as e:
        logger.error(f"Image OCR failed: {str(e)}")
        raise


def extract_with_fallback(pdf_path: str | Path, ocr_resolution: int = 300) -> str:
    """
    Smart extraction: Try PDFPlumber first, fallback to OCR if needed.
    
    Args:
        pdf_path: Path to the PDF file
        ocr_resolution: DPI for OCR if needed
    
    Returns:
        Extracted text
    """
    from .pdf_extractor import extract_text_from_pdf
    
    logger.info(f"Attempting smart extraction on: {Path(pdf_path).name}")
    
    # Try PDFPlumber first
    try:
        text = extract_text_from_pdf(pdf_path)
        
        # Check if meaningful text was extracted
        if text and len(text.strip()) > 50:
            logger.info("PDFPlumber extraction successful")
            return text
        else:
            logger.warning("PDFPlumber extracted insufficient text, falling back to OCR")
    except Exception as e:
        logger.warning(f"PDFPlumber failed: {str(e)}, falling back to OCR")
    
    # Fallback to OCR
    try:
        text = ocr_pdf(pdf_path, resolution=ocr_resolution)
        logger.info("OCR fallback successful")
        return text
    except Exception as e:
        logger.error(f"Both extraction methods failed: {str(e)}")
        raise RuntimeError("Failed to extract text from PDF using both PDFPlumber and OCR")
