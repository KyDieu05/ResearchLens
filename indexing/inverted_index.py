"""Build a term-to-document index over already processed document tokens."""

from collections.abc import Iterable, Mapping
import math
from typing import TypeAlias

from indexing.postings import Posting # module-level import to avoid circular import issues

# Type alias for the expected input format for building the index
DocumentTokens: TypeAlias = (
    Mapping[str, Iterable[str]]
    | Iterable[tuple[str, Iterable[str]]]
)


class InvertedIndex:
    """Store sorted term postings and document/corpus statistics.

    A build consumes each document's processed token iterable once. Pass a
    vocabulary to build a filtered index (for example, T2); document lengths
    then count only retained tokens.
    """

    _store_positions = False # Do not store token positions in postings with T1; only term frequencies are stored.

    def __init__(self) -> None:
        self.inverted_index: dict[str, list[Posting]] = {} # Mapping from terms to their sorted posting lists.
        self.term_frequencies: dict[str, int] = {} # Mapping from terms to their total frequency across all documents.
        self.document_lengths: dict[str, int] = {} # Mapping from document IDs to their lengths.
        self.document_count = 0 # Number of documents in the index.
        self.vocabulary_size = 0 # Number of unique terms in the index.
        self.total_terms = 0 # Total number of terms in the index.
        self.average_document_length = 0.0 # Average length of documents in the index.
        self.metadata: dict[str, object] | None = None

    def build(
        self,
        document_tokens: DocumentTokens,
        vocabulary: set[str] | None = None,
    ) -> None:
        """Build or replace this index from processed tokens.

        ``document_tokens`` can be a mapping or a one-pass iterable of
        ``(doc_id, tokens)`` pairs. Inputs are not modified and empty
        documents are retained.
        """
        self.inverted_index.clear()
        self.term_frequencies.clear()
        self.document_lengths.clear()
        self.document_count = 0
        self.vocabulary_size = 0
        self.total_terms = 0
        self.average_document_length = 0.0

        if isinstance(document_tokens, Mapping):
            document_ids = list(document_tokens)
            if any(not isinstance(doc_id, str) for doc_id in document_ids):
                raise TypeError("document IDs must be strings")
            documents = (
                (doc_id, document_tokens[doc_id])
                for doc_id in sorted(document_ids)
            )
            sort_postings = False
        else:
            documents = iter(document_tokens)
            sort_postings = True

        for doc_id, tokens in documents:
            if not isinstance(doc_id, str):
                raise TypeError("document IDs must be strings")
            if doc_id in self.document_lengths:
                raise ValueError(f"duplicate document ID: {doc_id}")
            token_counts: dict[str, int] = {}
            token_positions: dict[str, list[int]] = {}
            document_length = 0
            for position, term in enumerate(tokens):
                if not isinstance(term, str):
                    raise TypeError("indexed terms must be strings")
                if vocabulary is not None and term not in vocabulary:
                    continue
                document_length += 1
                if self._store_positions:
                    token_positions.setdefault(term, []).append(position)
                else:
                    token_counts[term] = token_counts.get(term, 0) + 1

            self.document_lengths[doc_id] = document_length
            self.total_terms += document_length
            terms = token_positions if self._store_positions else token_counts
            for term, data in terms.items():
                positions = data if self._store_positions else None
                tf = len(data) if self._store_positions else data
                self.inverted_index.setdefault(term, []).append(
                    Posting(doc_id=doc_id, tf=tf, positions=positions)
                )
                self.term_frequencies[term] = (
                    self.term_frequencies.get(term, 0) + tf
                )

        if sort_postings:
            for postings in self.inverted_index.values():
                postings.sort(key=lambda posting: posting.doc_id)
        self.document_count = len(self.document_lengths)
        if sort_postings:
            self.document_lengths = dict(sorted(self.document_lengths.items()))
        self.vocabulary_size = len(self.inverted_index)
        if self.document_count:
            self.average_document_length = (
                self.total_terms / self.document_count
            )

    def get_postings(self, term: str) -> list[Posting]:
        """Return the sorted posting list for ``term``, or an empty list."""
        return self.inverted_index.get(term, [])

    def get_tf(self, term: str, doc_id: str) -> int:
        """Return the term frequency in one document, or zero if absent."""
        postings = self.get_postings(term)
        low = 0
        high = len(postings)
        while low < high:
            middle = (low + high) // 2
            if postings[middle].doc_id < doc_id:
                low = middle + 1
            else:
                high = middle
        if low < len(postings) and postings[low].doc_id == doc_id:
            return postings[low].tf
        return 0

    def get_df(self, term: str) -> int:
        """Return the number of distinct documents containing ``term``."""
        return len(self.get_postings(term))

    def get_idf(self, term: str) -> float:
        """Return smoothed IDF: log((N + 1) / (DF + 1)) + 1."""
        return math.log(
            (self.document_count + 1) / (self.get_df(term) + 1)
        ) + 1
