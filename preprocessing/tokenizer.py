"""Convert document and query text into normalized alphabetic tokens."""

import re

from nltk import word_tokenize

_TOKEN_PATTERN = re.compile(r"[^\W\d_]+", flags=re.UNICODE)


def tokenize(text: str | None) -> list[str]:
    """Return lowercase NLTK word tokens containing only alphabetic characters."""
    if not isinstance(text, str) or not text.strip():
        return []

    lowered = text.casefold()
    try:
        tokens = word_tokenize(lowered)
    except LookupError:
        # The regex fallback keeps preprocessing usable before setup, but the
        # setup script and README document the intended NLTK resources.
        tokens = _TOKEN_PATTERN.findall(lowered)

    normalized = []
    for token in tokens:
        normalized.extend(
            piece for piece in _TOKEN_PATTERN.findall(token) if piece.isalpha()
        )
    return normalized
