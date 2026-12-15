"""Unit tests for InvertedIndex, IndexManager persistence, and Boolean retrieval."""

import math
from pathlib import Path

import pytest

from indexing.index_manager import build_and_save_index, load_index, prepare_corpus_terms
from indexing.inverted_index import InvertedIndex
from ingestion.schema import Document
from retrieval.boolean_retriever import BooleanRetriever


def _sample_docs() -> list[Document]:
    return [
        Document(doc_id="d1", title="Aerodynamics Wing", text="lift drag wing slipstream"),
        Document(doc_id="d2", title="Heat Transfer", text="boundary layer slipstream"),
        Document(doc_id="d3", title="Supersonic Flow", text="wing shock wave flow"),
        Document(doc_id="d4", title="Empty Stopwords", text="the and of"),
    ]


def test_inverted_index_stats_and_roundtrip(tmp_path: Path) -> None:
    docs = _sample_docs()
    processed, selector, _ = prepare_corpus_terms("toy", "T1", docs)
    bundle = build_and_save_index(
        dataset="toy",
        term_strategy="T1",
        index_type="II",
        processed_docs=processed,
        selector=selector,
        corpus_fingerprint="fp-123",
        config={"min_df": 1},
        indexes_dir=tmp_path,
    )
    idx = bundle.index
    assert isinstance(idx, InvertedIndex)
    assert idx.corpus_size == 4
    assert idx.df("wing") == 2
    assert idx.df("slipstream") == 2
    assert idx.df("nonexistent") == 0
    assert idx.doc_length("d1") == 6
    assert idx.doc_length("d2") == 5
    assert idx.doc_length("d3") == 6
    assert idx.doc_length("d4") == 2  # "empti", "stopword" from title
    assert math.isclose(idx.avg_doc_length, (6 + 5 + 6 + 2) / 4)
    assert dict(idx.postings("wing")) == {"d1": 2, "d3": 1}

    loaded = load_index(
        dataset="toy",
        term_strategy="T1",
        index_type="II",
        indexes_dir=tmp_path,
        expected_fingerprint="fp-123",
        expected_config={"min_df": 1},
    )
    assert loaded.index.vocabulary_size == idx.vocabulary_size
    assert loaded.index.postings("wing") == idx.postings("wing")

    with pytest.raises(ValueError, match="fingerprint mismatch"):
        load_index("toy", "T1", "II", tmp_path, expected_fingerprint="wrong")


def test_boolean_and_or_precedence() -> None:
    docs = _sample_docs()
    processed, selector, _ = prepare_corpus_terms("toy", "T1", docs)
    idx = InvertedIndex.build(processed)
    retriever = BooleanRetriever(idx, selector)

    assert retriever.search_boolean("wing AND slipstream") == ["d1"]
    assert retriever.search_boolean("wing OR heat") == ["d1", "d2", "d3"]
    # AND binds tighter than OR: d2 matches "heat", d1 matches "wing AND slipstream"
    assert retriever.search_boolean("heat OR wing AND slipstream") == ["d1", "d2"]
    # Parentheses override precedence
    assert retriever.search_boolean("(heat OR wing) AND slipstream") == ["d1", "d2"]
    assert retriever.search_boolean("") == []
    assert retriever.search_boolean("unknownterm") == []
    # Phrase query on II must explicitly report unsupported
    phrase_res = retriever.search_phrase("aerodynamics wing")
    assert phrase_res.supported is False
    assert phrase_res.doc_ids == []
