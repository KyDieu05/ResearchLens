"""Build an inverted index whose postings retain token positions."""

from indexing.inverted_index import InvertedIndex


# inheritance the InvertedIndex class to create a PositionalIndex class that stores token positions in postings
class PositionalIndex(InvertedIndex):
    """Inverted index variant storing every term's zero-based positions."""

    _store_positions = True
