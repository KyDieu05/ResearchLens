"""Frozen English stopword list provider."""

from __future__ import annotations

import nltk


def load_stopwords(source: str = "nltk_english") -> frozenset[str]:
    """Load frozen English stopwords from NLTK, downloading if missing."""
    if source != "nltk_english":
        raise ValueError(f"Unsupported stopword source: {source}")
    try:
        words = nltk.corpus.stopwords.words("english")
    except LookupError:
        nltk.download("stopwords", quiet=True)
        words = nltk.corpus.stopwords.words("english")
    return frozenset(w.lower() for w in words)
