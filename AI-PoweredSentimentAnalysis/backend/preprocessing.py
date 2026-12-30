
"""Shared text preprocessing for sentiment analysis."""

import re


def clean_text(value: str) -> str:
    """Normalize review text while preserving negations."""

    value = str(value).lower()

    # Remove URLs
    value = re.sub(r"https?://\S+|www\.\S+", " ", value)

    # Remove unnecessary special characters
    value = re.sub(r"[^a-z0-9'!?.,\s]", " ", value)

    # Remove extra whitespace
    value = re.sub(r"\s+", " ", value).strip()

    return value
