"""Tests for inverted-index postings and corpus statistics."""

import math

import pytest

from indexing.inverted_index import InvertedIndex
from indexing.postings import Posting
from preprocessing.term_selector import select_terms


DOCUMENT_TOKENS = {
    "D1": ["machine", "learn", "machine", "model"],
    "D2": ["machine", "neural", "network"],
    "D3": ["learn", "model", "neural"],
    "D4": ["deep", "learn", "network"],
    "D5": [],
}


def test_builds_expected_postings_and_document_statistics() -> None:
    index = InvertedIndex()
    index.build(DOCUMENT_TOKENS)

    assert index.document_lengths == {
        "D1": 4,
        "D2": 3,
        "D3": 3,
        "D4": 3,
        "D5": 0,
    }
    assert index.document_count == 5
    assert index.vocabulary_size == 6
    assert index.total_terms == 13
    assert index.average_document_length == 2.6

    assert index.get_postings("machine") == [
        Posting("D1", 2),
        Posting("D2", 1),
    ]
    assert index.get_tf("machine", "D1") == 2
    assert index.get_tf("machine", "D2") == 1
    assert index.get_tf("machine", "D3") == 0
    assert index.get_df("machine") == 2
    assert index.term_frequencies["machine"] == 3


def test_document_frequency_and_idf_match_expected_values() -> None:
    index = InvertedIndex()
    index.build(DOCUMENT_TOKENS)

    assert {
        term: index.get_df(term)
        for term in ("machine", "learn", "model", "neural", "network", "deep")
    } == {
        "machine": 2,
        "learn": 3,
        "model": 2,
        "neural": 2,
        "network": 2,
        "deep": 1,
    }
    assert index.get_idf("machine") == math.log(6 / 3) + 1
    assert index.get_df("unknown") == 0


def test_postings_are_sorted_for_non_numeric_ids_and_keep_leading_zeros() -> None:
    index = InvertedIndex()
    index.build({
        "z-doc": ["shared"],
        "010": ["shared"],
        "2": ["shared"],
        "A": ["shared"],
    })

    assert [posting.doc_id for posting in index.get_postings("shared")] == [
        "010",
        "2",
        "A",
        "z-doc",
    ]
    assert "010" in index.document_lengths


def test_t2_vocabulary_filtering_uses_filtered_lengths_and_statistics() -> None:
    vocabulary_t2 = select_terms(DOCUMENT_TOKENS)
    assert vocabulary_t2 == {
        "machine",
        "learn",
        "model",
        "neural",
        "network",
    }
    assert vocabulary_t2 < {
        term for tokens in DOCUMENT_TOKENS.values() for term in tokens
    }

    index = InvertedIndex()
    index.build(DOCUMENT_TOKENS, vocabulary=vocabulary_t2)

    assert index.document_lengths == {
        "D1": 4,
        "D2": 3,
        "D3": 3,
        "D4": 2,
        "D5": 0,
    }
    assert index.total_terms == 12
    assert index.average_document_length == 2.4
    assert "deep" not in index.inverted_index


def test_empty_corpus_and_rebuild_reset_all_statistics() -> None:
    index = InvertedIndex()
    index.build({})
    assert index.document_count == 0
    assert index.vocabulary_size == 0
    assert index.total_terms == 0
    assert index.average_document_length == 0.0
    assert index.inverted_index == {}

    index.build({"D1": ["new"]})
    assert index.document_count == 1
    assert index.get_df("machine") == 0
    assert index.get_df("new") == 1


def test_index_rejects_non_string_document_ids() -> None:
    index = InvertedIndex()
    with pytest.raises(TypeError, match="document IDs"):
        index.build({1: ["term"]})  # type: ignore[dict-item]


def test_index_consumes_one_pass_document_iterable() -> None:
    source = (
        (doc_id, tokens)
        for doc_id, tokens in [
            ("z-doc", ["term"]),
            ("010", []),
            ("2", ["term"]),
        ]
    )
    index = InvertedIndex()
    index.build(source)

    assert index.document_lengths == {"010": 0, "2": 1, "z-doc": 1}
    assert [posting.doc_id for posting in index.get_postings("term")] == [
        "2",
        "z-doc",
    ]


def test_index_rejects_duplicate_ids_in_one_pass_input() -> None:
    index = InvertedIndex()
    with pytest.raises(ValueError, match="duplicate document ID"):
        index.build([("D1", ["term"]), ("D1", ["other"])])
