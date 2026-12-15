"""Build a term-to-document index over T1 token streams."""

from bisect import bisect_left
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping
from math import log

from indexing.postings import Posting


class InvertedIndex:
    """Store sorted posting lists and document lengths, including empty documents."""

    index_type = "II"

    def __init__(self) -> None:
        self.inverted_index: dict[str, list[Posting]] = {}
        self.term_frequencies: dict[str, int] = {}
        self.document_lengths: dict[str, int] = {}
        self.metadata: dict[str, object] = {}

    @property
    def document_count(self) -> int:
        return len(self.document_lengths)

    @property
    def vocabulary_size(self) -> int:
        return len(self.inverted_index)

    @property
    def total_terms(self) -> int:
        return sum(self.document_lengths.values())

    @property
    def average_document_length(self) -> float:
        return self.total_terms / self.document_count if self.document_count else 0.0

    def build(
        self,
        document_tokens: Mapping[str, Iterable[str]],
        vocabulary: set[str] | None = None,
    ) -> None:
        """Build from T1 tokens, recording positions before vocabulary filtering."""
        if any(not isinstance(doc_id, str) for doc_id in document_tokens):
            raise TypeError("document IDs must be strings")
        index: dict[str, list[Posting]] = defaultdict(list)
        document_lengths: dict[str, int] = {}
        term_frequencies: Counter[str] = Counter()
        for doc_id in sorted(document_tokens):
            selected = (
                (position, term) for position, term in enumerate(document_tokens[doc_id])
                if vocabulary is None or term in vocabulary
            )
            length = 0
            for term, posting in self._document_postings(doc_id, selected):
                index[term].append(posting)
                term_frequencies[term] += posting.tf
                length += posting.tf
            document_lengths[doc_id] = length
        self.inverted_index = dict(index)
        self.term_frequencies = dict(term_frequencies)
        self.document_lengths = document_lengths
        self.metadata = {}

    def _document_postings(
        self, doc_id: str, tokens: Iterable[tuple[int, str]]
    ) -> Iterable[tuple[str, Posting]]:
        counts = Counter(term for _, term in tokens)
        return ((term, Posting(doc_id, tf)) for term, tf in counts.items())

    def get_postings(self, term: str) -> list[Posting]:
        return self.inverted_index.get(term, [])

    def get_posting(self, term: str, doc_id: str) -> Posting | None:
        postings = self.get_postings(term)
        position = bisect_left(postings, doc_id, key=lambda posting: posting.doc_id)
        if position < len(postings) and postings[position].doc_id == doc_id:
            return postings[position]
        return None

    def get_tf(self, term: str, doc_id: str) -> int:
        posting = self.get_posting(term, doc_id)
        return posting.tf if posting else 0

    def get_df(self, term: str) -> int:
        return len(self.get_postings(term))

    def get_idf(self, term: str) -> float:
        return log((self.document_count + 1) / (self.get_df(term) + 1)) + 1
