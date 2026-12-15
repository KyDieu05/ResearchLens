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
    processed, selector, _ = prepare_corpus_terms("T1", docs)
    bundle = build_and_save_index(
        dataset="toy",
        term_strategy="T1",
        index_type="II",
        processed_docs=processed,
        selector=selector,
        corpus_fingerprint="fp-123",
        indexes_dir=tmp_path,
    )
    idx = bundle.index
    assert isinstance(idx, InvertedIndex)
    assert idx.document_count == 4
    assert idx.get_df("wing") == 2
    assert idx.get_df("slipstream") == 2
    assert idx.get_df("nonexistent") == 0
    assert idx.document_lengths.get("d1") == 4
    assert idx.document_lengths.get("d2") == 3
    assert idx.document_lengths.get("d3") == 4
    assert idx.document_lengths.get("d4") == 0
    assert math.isclose(idx.average_document_length, (4 + 3 + 4) / 4)
    assert {p.doc_id: p.tf for p in idx.get_postings("wing")} == {"d1": 1, "d3": 1}

    loaded = load_index(
        dataset="toy",
        term_strategy="T1",
        index_type="II",
        indexes_dir=tmp_path,
        expected_fingerprint="fp-123",
    )
    assert loaded.index.vocabulary_size == idx.vocabulary_size
    assert loaded.index.get_postings("wing") == idx.get_postings("wing")

    with pytest.raises(ValueError, match="fingerprint mismatch"):
        load_index("toy", "T1", "II", tmp_path, expected_fingerprint="wrong")


def test_boolean_and_or_precedence() -> None:
    docs = _sample_docs()
    processed, selector, _ = prepare_corpus_terms("T1", docs)
    idx = InvertedIndex()
    idx.build(processed)
    retriever = BooleanRetriever(idx, selector)

    assert retriever.search_boolean("wing AND slipstream") == ["d1"]
    assert retriever.search_boolean("wing OR boundary") == ["d1", "d2", "d3"]
    # AND binds tighter than OR: d2 matches "heat", d1 matches "wing AND slipstream"
    assert retriever.search_boolean("boundary OR wing AND slipstream") == ["d1", "d2"]
    # Parentheses override precedence
    assert retriever.search_boolean("(boundary OR wing) AND slipstream") == ["d1", "d2"]
    assert retriever.search_boolean("") == []
    assert retriever.search_boolean("unknownterm") == []
    # Phrase query on II must explicitly report unsupported
    phrase_res = retriever.search_phrase("lift drag")
    assert phrase_res.supported is False
    assert phrase_res.doc_ids == []


def test_load_rejects_redistributed_document_lengths(tmp_path: Path) -> None:
    import json

    tokens, selector, _ = prepare_corpus_terms("T1", _sample_docs())
    build_and_save_index("toy", "T1", "II", tokens, selector, "fp", tmp_path)
    path = tmp_path / "toy" / "T1" / "II" / "document_stats.json"
    stats = json.loads(path.read_text())
    stats[0]["doc_length"] -= 1
    stats[1]["doc_length"] += 1
    path.write_text(json.dumps(stats))

    with pytest.raises(ValueError, match="do not match document lengths"):
        load_index("toy", "T1", "II", tmp_path)
