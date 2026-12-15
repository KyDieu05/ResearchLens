"""Reuse NLTK Porter stems across corpus and query preprocessing."""

from functools import lru_cache

from nltk.stem import PorterStemmer

stem = lru_cache(maxsize=200_000)(PorterStemmer().stem)
