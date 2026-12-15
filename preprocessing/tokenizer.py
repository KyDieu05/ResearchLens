"""Normalize text into alphabetic tokens using NLTK."""

import re

from nltk import word_tokenize

_ALPHABETIC_RUN = re.compile(r"[^\W\d_]+", flags=re.UNICODE)


def tokenize(text: str) -> list[str]:
    """Keep alphabetic runs within casefolded NLTK word tokens."""
    if not text.strip():
        return []
    return [
        piece
        for token in word_tokenize(text.casefold())
        for piece in _ALPHABETIC_RUN.findall(token)
        if piece.isalpha()
    ]
