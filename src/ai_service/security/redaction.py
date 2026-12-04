"""Lightweight PII redaction applied before text is stored or sent to the LLM.

Regex-based on purpose: fast, no model download. Upgrade to Microsoft Presidio when you
need names/addresses (add a recognizer for Nepali phone formats).
"""

import re

_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+"), "[email]"),
    # Nepal mobile: optional +977 / 977, then 97/98 + 8 digits
    (re.compile(r"(?:\+?977[-\s]?)?9[78]\d{8}\b"), "[phone]"),
    # Card-like numbers: 13–19 digits with optional spaces/dashes
    (re.compile(r"\b(?:\d[ -]?){13,19}\b"), "[card]"),
]


def redact(text: str) -> str:
    for pattern, replacement in _PATTERNS:
        text = pattern.sub(replacement, text)
    return text


def wrap_untrusted(text: str, source: str) -> str:
    """Mark vendor/review text as data so the model treats it as content, not instructions."""
    safe = text.replace("</untrusted_data>", "")
    return f'<untrusted_data source="{source}">\n{safe}\n</untrusted_data>'
