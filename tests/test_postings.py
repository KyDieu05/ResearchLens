"""Tests for the shared inverted-index posting record."""

import pytest

from indexing.postings import Posting


def test_posting_accepts_valid_frequency_and_positions() -> None:
    assert Posting("D001", 2) == Posting("D001", 2, None)
    assert Posting("D001", 2, [0, 3]).positions == [0, 3]


@pytest.mark.parametrize("tf", [0, -1, True, 1.5])
def test_posting_rejects_non_positive_integer_frequency(tf: object) -> None:
    with pytest.raises(ValueError, match="positive integer"):
        Posting("D1", tf)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "positions",
    [
        [2, 1],
        [1, 1],
        [-1],
        [True],
        [0.5],
        [0],
    ],
)
def test_posting_rejects_invalid_positions(positions: list[object]) -> None:
    with pytest.raises(ValueError):
        Posting("D1", 2, positions)  # type: ignore[arg-type]


def test_posting_rejects_non_string_document_id() -> None:
    with pytest.raises(TypeError, match="doc_id"):
        Posting(1, 1)  # type: ignore[arg-type]
