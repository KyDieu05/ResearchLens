"""Porter stemmer wrapper with optional per-token cache."""

from __future__ import annotations

from functools import lru_cache
from nltk.stem import PorterStemmer as _NLTKPorterStemmer


class PorterStemmer:
    """Wrapper around NLTK PorterStemmer with fast memoization."""

    def __init__(self) -> None:
        self._stemmer = _NLTKPorterStemmer()

    @lru_cache(maxsize=200_000)
    def stem(self, token: str) -> str:
        if not token:
            return token
        return self._stemmer.stem(token)

    def stem_tokens(self, tokens: list[str]) -> list[str]:
        return [self.stem(tok) for tok in tokens]
