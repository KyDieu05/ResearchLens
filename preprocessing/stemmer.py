"""Stem normalized token sequences with NLTK's Porter stemmer."""

from collections.abc import Iterable

from nltk.stem import PorterStemmer

_STEMMER = PorterStemmer()

# This function takes an iterable of tokens (words) as input and applies the Porter stemming algorithm to each token. It returns a list of stemmed tokens.
def stem_tokens(tokens: Iterable[str]) -> list[str]:
    """Stem tokens with NLTK's Porter stemmer."""
    return [_STEMMER.stem(token) for token in tokens]
