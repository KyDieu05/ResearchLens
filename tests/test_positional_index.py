"""Tests for positional postings and token-position preservation."""

from indexing.positional_index import PositionalIndex
from indexing.postings import Posting


def test_builds_zero_based_positions_and_matching_term_frequencies() -> None:
    index = PositionalIndex()
    index.build({
        "D1": ["machine", "learn", "machine", "model"],
        "D2": [],
    })

    assert index.get_postings("machine") == [
        Posting("D1", 2, [0, 2]),
    ]
    assert index.get_postings("learn") == [
        Posting("D1", 1, [1]),
    ]
    assert index.get_postings("model") == [
        Posting("D1", 1, [3]),
    ]
    assert index.document_lengths == {"D1": 4, "D2": 0}
    for postings in index.inverted_index.values():
        for posting in postings:
            assert posting.positions is not None
            assert posting.tf == len(posting.positions)


def test_positional_index_preserves_source_positions_when_filtering() -> None:
    index = PositionalIndex()
    index.build(
        {"D1": ["machine", "rare", "machine"]},
        vocabulary={"machine"},
    )

    assert index.document_lengths == {"D1": 2}
    assert index.get_postings("machine") == [
        Posting("D1", 2, [0, 2]),
    ]
