"""
PII Agent - Detects and redacts Personally Identifiable Information (PII)
from cleaned text using regex patterns.

Detects:
- Email addresses
- Phone numbers (Indian and international formats)
- Aadhaar numbers (12-digit, Indian ID)
- PAN card numbers (Indian tax ID)
- Credit/debit card numbers
- Social Security Numbers (US SSN)
- IP addresses
- URLs / website links
- Dates of birth
"""

import re
import logging
from typing import NamedTuple

logger = logging.getLogger(__name__)


class PIIMatch(NamedTuple):
    pii_type: str
    original: str
    start: int
    end: int


class PIIAgent:
    """
    Detects and redacts PII using compiled regex patterns.
    """

    # ──────────────────────────────────────────────────────────────────────────
    # Regex patterns (ordered from most-specific to least-specific to avoid
    # partial overlaps in substitution)
    # ──────────────────────────────────────────────────────────────────────────
    PATTERNS = {
        "CREDIT_CARD": re.compile(
            r"\b(?:\d[ -]?){13,16}\b"
        ),
        "SSN": re.compile(
            r"\b\d{3}[-\s]?\d{2}[-\s]?\d{4}\b"
        ),
        "AADHAAR": re.compile(
            r"\b\d{4}[\s-]?\d{4}[\s-]?\d{4}\b"
        ),
        "PAN": re.compile(
            r"\b[A-Z]{5}[0-9]{4}[A-Z]\b"
        ),
        "EMAIL": re.compile(
            r"\b[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}\b"
        ),
        "PHONE": re.compile(
            r"""
            (?:
                (?:\+?91[\s\-]?)?          # optional India country code
                [6-9]\d{9}                 # 10-digit Indian mobile
            |
                (?:\+?1[\s\-]?)?           # optional US country code
                \(?\d{3}\)?[\s\-]?\d{3}[\s\-]?\d{4}  # US format
            |
                \+\d{1,3}[\s\-]?\d{7,12}  # generic international
            )
            """,
            re.VERBOSE
        ),
        "IP_ADDRESS": re.compile(
            r"\b(?:\d{1,3}\.){3}\d{1,3}\b"
        ),
        "URL": re.compile(
            r"\bhttps?://[^\s]+"
        ),
        "DATE_OF_BIRTH": re.compile(
            r"\b(?:dob|date of birth|born on|birth date)[\s:]+\d{1,2}[/\-\.]\d{1,2}[/\-\.]\d{2,4}\b",
            re.IGNORECASE
        ),
    }

    def detect(self, text: str) -> list[dict]:
        """
        Detect all PII occurrences in the text.

        Returns:
            List of dicts with keys: pii_type, original, start, end
        """
        findings = []
        seen_spans = set()  # avoid duplicates from overlapping patterns

        for pii_type, pattern in self.PATTERNS.items():
            for match in pattern.finditer(text):
                span = (match.start(), match.end())
                if span not in seen_spans:
                    seen_spans.add(span)
                    findings.append({
                        "pii_type": pii_type,
                        "original": match.group(),
                        "start": match.start(),
                        "end": match.end()
                    })

        # Sort by position in text
        findings.sort(key=lambda x: x["start"])
        logger.info(f"PII detected: {len(findings)} items → {[f['pii_type'] for f in findings]}")
        return findings

    def redact(self, text: str) -> dict:
        """
        Detect and redact all PII from the text.

        Returns:
            dict with keys:
                - redacted_text (str): Text with PII replaced by [TYPE_REDACTED]
                - findings (list): List of detected PII items
                - total_redacted (int): Count of redactions made
                - summary (dict): Count per PII type
        """
        findings = self.detect(text)

        if not findings:
            return {
                "redacted_text": text,
                "findings": [],
                "total_redacted": 0,
                "summary": {}
            }

        # Redact from right-to-left to preserve character indices
        redacted = text
        summary = {}

        for item in reversed(findings):
            placeholder = f"[{item['pii_type']}_REDACTED]"
            redacted = redacted[:item["start"]] + placeholder + redacted[item["end"]:]
            summary[item["pii_type"]] = summary.get(item["pii_type"], 0) + 1

        logger.info(f"Redaction complete: {len(findings)} items redacted. Summary: {summary}")

        return {
            "redacted_text": redacted,
            "findings": findings,
            "total_redacted": len(findings),
            "summary": summary
        }
