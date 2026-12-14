"""Provide NLTK English and custom stopword removal."""

from collections.abc import Collection, Iterable

from nltk.corpus import stopwords
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

try:
    _DEFAULT_STOP_WORDS = frozenset(
        word.casefold() for word in stopwords.words("english")
    )
except LookupError:
    _DEFAULT_STOP_WORDS = frozenset(
        word.casefold() for word in ENGLISH_STOP_WORDS
    )

# This function takes an iterable of tokens (words) as input and removes English stopwords or words from a supplied stopword collection. It returns a list of tokens with the stopwords removed.
def remove_stopwords(
    tokens: Iterable[str],
    stop_words: Collection[str] | None = None,
) -> list[str]:
    """Remove English stopwords, or words from a supplied stopword collection."""
    excluded = (
        _DEFAULT_STOP_WORDS
        if stop_words is None
        else {word.casefold() for word in stop_words}
    )
    return [token for token in tokens if token.casefold() not in excluded]
