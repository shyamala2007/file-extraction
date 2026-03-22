"""
OCR Agent - Converts uploaded PDF pages into extracted text using Tesseract OCR.
Falls back to PyPDF2 text extraction if OCR fails or Tesseract is not available.
"""

import os
import logging
from pathlib import Path

logger = logging.getLogger(__name__)

# Try importing OCR dependencies
try:
    from pdf2image import convert_from_path
    import pytesseract
    from PIL import Image
    OCR_AVAILABLE = True
    logger.info("OCR dependencies loaded successfully.")
except ImportError:
    OCR_AVAILABLE = False
    logger.warning("pdf2image/pytesseract not available. Will use PyPDF2 fallback.")

# Try PyPDF2 for text extraction fallback
try:
    import PyPDF2
    PYPDF2_AVAILABLE = True
except ImportError:
    try:
        import pypdf as PyPDF2
        PYPDF2_AVAILABLE = True
    except ImportError:
        PYPDF2_AVAILABLE = False
        logger.warning("PyPDF2 not available. Text extraction may fail.")


class OCRAgent:
    """
    Extracts text from PDF files using Tesseract OCR (preferred)
    or PyPDF2 direct text extraction (fallback).
    """

    def __init__(self, tesseract_cmd: str = None, poppler_path: str = None):
        """
        Args:
            tesseract_cmd: Path to Tesseract executable (Windows: r'C:\\Program Files\\Tesseract-OCR\\tesseract.exe')
            poppler_path: Path to Poppler bin directory (Windows only)
        """
        self.tesseract_cmd = tesseract_cmd
        self.poppler_path = poppler_path

        if OCR_AVAILABLE and tesseract_cmd:
            pytesseract.pytesseract.tesseract_cmd = tesseract_cmd
            logger.info(f"Tesseract path set to: {tesseract_cmd}")

    def extract_text(self, pdf_path: str) -> dict:
        """
        Main entry point. Tries OCR first, then falls back to PyPDF2.

        Returns:
            dict with keys:
                - text (str): Extracted raw text
                - pages (int): Number of pages processed
                - method (str): 'ocr' or 'pypdf2' or 'failed'
                - error (str|None): Error message if failed
        """
        pdf_path = str(pdf_path)
        logger.info(f"Starting text extraction for: {pdf_path}")

        if OCR_AVAILABLE:
            result = self._extract_via_ocr(pdf_path)
            if result["method"] == "ocr":
                return result

        if PYPDF2_AVAILABLE:
            logger.info("Falling back to PyPDF2 direct extraction.")
            return self._extract_via_pypdf2(pdf_path)

        return {
            "text": "",
            "pages": 0,
            "method": "failed",
            "error": "No extraction method available. Install pytesseract+pdf2image or PyPDF2."
        }

    def _extract_via_ocr(self, pdf_path: str) -> dict:
        """Uses pdf2image + pytesseract to perform OCR on each page."""
        try:
            kwargs = {}
            if self.poppler_path:
                kwargs["poppler_path"] = self.poppler_path

            images = convert_from_path(pdf_path, dpi=300, **kwargs)
            all_text = []

            for i, image in enumerate(images):
                logger.info(f"  OCR processing page {i + 1}/{len(images)}")
                page_text = pytesseract.image_to_string(image, lang="eng")
                all_text.append(f"--- Page {i + 1} ---\n{page_text.strip()}")

            full_text = "\n\n".join(all_text)
            logger.info(f"OCR extraction complete: {len(images)} pages, {len(full_text)} chars")

            return {
                "text": full_text,
                "pages": len(images),
                "method": "ocr",
                "error": None
            }

        except Exception as e:
            logger.warning(f"OCR extraction failed: {e}")
            return {
                "text": "",
                "pages": 0,
                "method": "ocr_failed",
                "error": str(e)
            }

    def _extract_via_pypdf2(self, pdf_path: str) -> dict:
        """Falls back to direct text extraction using PyPDF2."""
        try:
            all_text = []
            with open(pdf_path, "rb") as f:
                reader = PyPDF2.PdfReader(f)
                num_pages = len(reader.pages)
                for i, page in enumerate(reader.pages):
                    text = page.extract_text() or ""
                    all_text.append(f"--- Page {i + 1} ---\n{text.strip()}")

            full_text = "\n\n".join(all_text)
            logger.info(f"PyPDF2 extraction complete: {num_pages} pages, {len(full_text)} chars")

            return {
                "text": full_text,
                "pages": num_pages,
                "method": "pypdf2",
                "error": None
            }

        except Exception as e:
            logger.error(f"PyPDF2 extraction also failed: {e}")
            return {
                "text": "",
                "pages": 0,
                "method": "failed",
                "error": str(e)
            }
