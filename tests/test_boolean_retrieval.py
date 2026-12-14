"""Tests for Boolean retrieval over sorted postings."""

from indexing.inverted_index import InvertedIndex
from preprocessing import preprocess_text
from retrieval.boolean_retriever import BooleanRetriever


def make_retriever() -> BooleanRetriever:
    index = InvertedIndex()
    index.build({
        "D1": ["machine", "learn", "machine", "model"],
        "D2": ["machine", "neural", "network"],
        "D3": ["learn", "model", "neural"],
        "D4": ["deep", "learn", "network"],
        "D5": [],
    })
    return BooleanRetriever(index)


def test_and_queries_intersect_postings() -> None:
    retriever = make_retriever()

    assert retriever.and_query(["machine", "learn"]) == ["D1"]
    assert retriever.and_query(["machine", "network"]) == ["D2"]
    assert retriever.and_query(["model", "deep"]) == []


def test_or_queries_union_postings() -> None:
    retriever = make_retriever()

    assert retriever.or_query(["machine", "learn"]) == [
        "D1",
        "D2",
        "D3",
        "D4",
    ]
    assert retriever.or_query(["model", "deep"]) == ["D1", "D3", "D4"]
    assert retriever.or_query(["unknown"]) == []
    assert retriever.or_query(["machine", "machine"]) == ["D1", "D2"]


def test_empty_single_term_duplicate_and_unknown_queries() -> None:
    retriever = make_retriever()

    assert retriever.and_query([]) == []
    assert retriever.or_query([]) == []
    assert retriever.and_query(["machine"]) == ["D1", "D2"]
    assert retriever.or_query(["learn"]) == ["D1", "D3", "D4"]
    assert retriever.and_query(["machine", "machine"]) == ["D1", "D2"]
    assert retriever.and_query(["machine", "unknown"]) == []
    assert retriever.or_query(["machine", "unknown"]) == ["D1", "D2"]


def test_boolean_results_keep_string_ids_and_deterministic_order() -> None:
    index = InvertedIndex()
    index.build({
        "z-doc": ["term"],
        "010": ["term"],
        "2": ["term"],
    })
    retriever = BooleanRetriever(index)

    assert retriever.or_query(["term"]) == ["010", "2", "z-doc"]


def test_three_term_queries_are_order_independent() -> None:
    retriever = make_retriever()

    assert retriever.and_query(["neural", "learn", "model"]) == ["D3"]
    assert retriever.or_query(["neural", "machine", "model"]) == [
        "D1",
        "D2",
        "D3",
    ]
    assert retriever.or_query(["model", "neural", "machine"]) == [
        "D1",
        "D2",
        "D3",
    ]


def test_preprocessed_queries_match_index_terms_without_id_normalization() -> None:
    index = InvertedIndex()
    index.build({
        "0001": preprocess_text("Machine learning model"),
        "0002": preprocess_text("Machine neural network"),
    })
    retriever = BooleanRetriever(index)

    assert retriever.and_query(preprocess_text("machine learn")) == ["0001"]
