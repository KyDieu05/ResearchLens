"""Text preprocessing and term-selection components for classical IR."""

from preprocessing.stemmer import stem_tokens
from preprocessing.stopwords import remove_stopwords
from preprocessing.term_selector import (
    calculate_term_statistics,
    filter_tokens,
    select_t1,
    select_terms,
)
from preprocessing.tokenizer import tokenize


def preprocess_text(text: str | None) -> list[str]:
    """Execute lowercase tokenization, stopword removal, and Porter stemming."""
    tokens = tokenize(text)
    tokens = remove_stopwords(tokens)
    return stem_tokens(tokens)


def preprocess_documents(
    documents: list[object],
) -> dict[str, list[str]]:
    """Preprocess documents without mutating the source objects."""
    return {
        str(document.doc_id): preprocess_text(document.text)
        for document in documents
    }


def preprocess_queries(
    queries: list[object],
    vocabulary: set[str] | None = None,
) -> dict[str, list[str]]:
    """Preprocess queries and optionally filter with a fitted vocabulary."""
    processed = {}
    for query in queries:
        processed[str(query.query_id)] = filter_tokens(
            preprocess_text(query.text),
            vocabulary,
        )
    return processed


__all__ = [
    "calculate_term_statistics",
    "filter_tokens",
    "preprocess_documents",
    "preprocess_queries",
    "preprocess_text",
    "remove_stopwords",
    "select_t1",
    "select_terms",
    "stem_tokens",
    "tokenize",
]
