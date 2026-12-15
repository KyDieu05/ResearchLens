"""The inverted index variant that stores positions in each posting."""

from collections import defaultdict
from collections.abc import Iterable

from indexing.inverted_index import InvertedIndex
from indexing.postings import Posting


class PositionalIndex(InvertedIndex):
    index_type = "PII"

    def _document_postings(
        self, doc_id: str, tokens: Iterable[tuple[int, str]]
    ) -> Iterable[tuple[str, Posting]]:
        positions: dict[str, list[int]] = defaultdict(list)
        for position, term in tokens:
            positions[term].append(position)
        return (
            (term, Posting(doc_id, len(offsets), offsets))
            for term, offsets in positions.items()
        )
