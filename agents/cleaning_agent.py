"""
Cleaning Agent - Cleans raw OCR/extracted text to improve quality
before PII detection and embedding generation.
"""

import re
import logging

logger = logging.getLogger(__name__)


class CleaningAgent:
    """
    Cleans raw extracted text by:
    - Removing page separators/headers
    - Stripping excessive whitespace and blank lines
    - Removing non-printable characters
    - Normalizing unicode
    - Fixing broken hyphenation (OCR artifact)
    """

    def __init__(self):
        # Patterns that indicate OCR noise or page artifacts
        self._page_header_pattern = re.compile(r"---\s*Page\s*\d+\s*---", re.IGNORECASE)
        self._non_printable_pattern = re.compile(r"[^\x20-\x7E\n\t]")
        self._multiple_spaces = re.compile(r"[ \t]{2,}")
        self._multiple_newlines = re.compile(r"\n{3,}")
        # Hyphenation fix: word- \n word -> word word
        self._broken_hyphen = re.compile(r"(\w+)-\s*\n\s*(\w+)")

    def clean(self, raw_text: str) -> dict:
        """
        Clean raw text extracted from a PDF.

        Returns:
            dict with keys:
                - text (str): Cleaned text
                - original_length (int): char count before cleaning
                - cleaned_length (int): char count after cleaning
                - reduction_pct (float): percentage reduction
        """
        if not raw_text or not raw_text.strip():
            return {
                "text": "",
                "original_length": 0,
                "cleaned_length": 0,
                "reduction_pct": 0.0
            }

        original_length = len(raw_text)
        logger.info(f"Cleaning agent: input length = {original_length} chars")

        text = raw_text

        # Step 1: Remove page header markers
        text = self._page_header_pattern.sub("", text)

        # Step 2: Fix broken hyphenation (common OCR artifact)
        text = self._broken_hyphen.sub(r"\1\2", text)

        # Step 3: Remove non-printable / non-ASCII characters
        text = self._non_printable_pattern.sub("", text)

        # Step 4: Collapse multiple spaces/tabs into single space
        text = self._multiple_spaces.sub(" ", text)

        # Step 5: Normalize line endings
        text = text.replace("\r\n", "\n").replace("\r", "\n")

        # Step 6: Remove lines that are just whitespace
        lines = [line.rstrip() for line in text.split("\n")]
        lines = [line for line in lines if line.strip()]  # drop blank lines

        # Step 7: Rejoin and collapse triple+ newlines
        text = "\n".join(lines)
        text = self._multiple_newlines.sub("\n\n", text)

        # Step 8: Strip leading/trailing whitespace
        text = text.strip()

        cleaned_length = len(text)
        reduction_pct = round((1 - cleaned_length / max(original_length, 1)) * 100, 2)

        logger.info(
            f"Cleaning complete: {original_length} → {cleaned_length} chars "
            f"({reduction_pct}% reduction)"
        )

        return {
            "text": text,
            "original_length": original_length,
            "cleaned_length": cleaned_length,
            "reduction_pct": reduction_pct
        }

    def chunk_text(self, text: str, chunk_size: int = 500, overlap: int = 50) -> list[str]:
        """
        Split text into overlapping chunks for embedding.

        Args:
            text: Cleaned text
            chunk_size: Target character count per chunk
            overlap: Character overlap between consecutive chunks

        Returns:
            List of text chunks
        """
        if not text:
            return []

        chunks = []
        start = 0
        text_len = len(text)

        while start < text_len:
            end = start + chunk_size
            chunk = text[start:end]

            # Try to end at a sentence boundary
            if end < text_len:
                last_period = chunk.rfind(". ")
                last_newline = chunk.rfind("\n")
                boundary = max(last_period, last_newline)
                if boundary > chunk_size // 2:  # Only use if past halfway
                    chunk = chunk[:boundary + 1]

            chunks.append(chunk.strip())
            advance = max(1, len(chunk) - overlap)
            start += advance
            if start >= text_len:
                break

        logger.info(f"Text chunked into {len(chunks)} pieces (chunk_size={chunk_size}, overlap={overlap})")
        return [c for c in chunks if c]
