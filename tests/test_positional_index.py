"""Unit tests for PositionalIndex, II/PII equivalence, and phrase query fixtures."""

import math
from pathlib import Path

from indexing.index_manager import build_and_save_index, load_index, prepare_corpus_terms
from indexing.inverted_index import InvertedIndex
from indexing.positional_index import PositionalIndex
from ingestion.schema import Document
from retrieval.boolean_retriever import BooleanRetriever


def _phrase_fixture_docs() -> list[Document]:
    return [
        # Positive exact adjacent match in text
        Document(doc_id="d_exact", title="Paper One", text="we study neural retrieval models today"),
        # Positive match with stopword gap ("of")
        Document(doc_id="d_stopgap", title="Paper Two", text="methods of neural retrieval and ranking"),
        # Reversed order: "retrieval neural" should NOT match "neural retrieval"
        Document(doc_id="d_reversed", title="Paper Three", text="retrieval neural models are studied"),
        # Cross-field boundary: "neural" ends title, "retrieval" starts text -> MUST NOT match
        Document(doc_id="d_crossfield", title="Study of neural", text="retrieval methods for science"),
        # Repeated term fixture: "deep deep learning"
        Document(doc_id="d_repeated", title="Paper Five", text="deep deep learning works"),
        # Same surviving offset across a non-stopword mismatch for exact_text_getter check
        Document(doc_id="d_other_stop", title="Paper Six", text="methods for neural retrieval exist"),
    ]


def test_ii_and_pii_expose_identical_stats(tmp_path: Path) -> None:
    docs = _phrase_fixture_docs()
    processed, selector, _ = prepare_corpus_terms("fix", "T1", docs)
    ii = InvertedIndex.build(processed)
    pii = PositionalIndex.build(processed)

    assert ii.corpus_size == pii.corpus_size
    assert ii.vocabulary_size == pii.vocabulary_size
    assert math.isclose(ii.avg_doc_length, pii.avg_doc_length)
    assert set(ii.terms()) == set(pii.terms())

    for term in ii.terms():
        assert ii.df(term) == pii.df(term)
        assert ii.postings(term) == pii.postings(term)

    for d in docs:
        assert ii.doc_length(d.doc_id) == pii.doc_length(d.doc_id)

    # Save/load round trip for PII
    build_and_save_index(
        "fix", "T1", "PII", processed, selector, "fp-pii", {"min_df": 1}, tmp_path
    )
    loaded = load_index("fix", "T1", "PII", tmp_path, expected_fingerprint="fp-pii")
    assert isinstance(loaded.index, PositionalIndex)
    assert loaded.index.positions("deep", "d_repeated") == [3, 4]


def test_phrase_queries_positive_negative_and_boundaries() -> None:
    docs = _phrase_fixture_docs()
    doc_map = {d.doc_id: (d.title, d.text) for d in docs}
    processed, selector, _ = prepare_corpus_terms("fix", "T1", docs)
    pii = PositionalIndex.build(processed)
    retriever = BooleanRetriever(pii, selector)

    # Exact adjacent phrase: matches d_exact, d_stopgap, d_other_stop; excludes d_reversed and d_crossfield
    res = retriever.search_phrase("neural retrieval")
    assert res.supported is True
    assert res.doc_ids == ["d_exact", "d_other_stop", "d_stopgap"]

    # Repeated term phrase
    res_rep = retriever.search_phrase("deep deep learning")
    assert res_rep.supported is True
    assert res_rep.doc_ids == ["d_repeated"]

    # Phrase with stopword in middle ("methods of neural retrieval")
    # Without exact_text_getter, relative offset matches both "of" and "for"
    res_gap_unverified = retriever.search_phrase("methods of neural retrieval")
    assert res_gap_unverified.supported is True
    assert res_gap_unverified.doc_ids == ["d_other_stop", "d_stopgap"]
    assert res_gap_unverified.verified_exact is False

    # With exact_text_getter, distinguishes "of" from "for"
    res_gap_verified = retriever.search_phrase(
        "methods of neural retrieval",
        exact_text_getter=lambda did: doc_map[did],
    )
    assert res_gap_verified.supported is True
    assert res_gap_verified.doc_ids == ["d_stopgap"]
    assert res_gap_verified.verified_exact is True

    # Missing term
    res_missing = retriever.search_phrase("quantum retrieval")
    assert res_missing.supported is True
    assert res_missing.doc_ids == []

    # All stopwords -> unsupported
    res_all_stop = retriever.search_phrase("of the and")
    assert res_all_stop.supported is False
    assert res_all_stop.doc_ids == []


def test_phrase_queries_t2_filtered_terms_and_accuracy_separation() -> None:
    from evaluation.index_metrics import PhraseTestCase, evaluate_phrase_queries

    docs = [
        Document("d1", "Title", "neural retrieval models"),
        Document("d2", "Title", "neural rareterm retrieval models"),
        Document("d3", "Title", "neural otherrare retrieval models"),
        Document("d4", "Other", "unrelated topic here"),
    ]
    doc_map = {d.doc_id: (d.title, d.text) for d in docs}
    proc, sel, _ = prepare_corpus_terms("t2fix", "T2", docs, min_df=2, max_df_ratio=0.95)
    ii = InvertedIndex.build(proc)
    pii = PositionalIndex.build(proc)

    cases = [
        PhraseTestCase(
            "t2_gap", "neural rareterm retrieval", ["d2"], ["d1", "d3"],
            "Internal DF-filtered term",
            expect_supported_by_index={"II": False, "PII": True},
        ),
        PhraseTestCase(
            "t2_all_filtered", "rareterm", [], [],
            "All filtered",
            expect_supported_by_index={"II": False, "PII": False},
        ),
    ]
    res_ii = evaluate_phrase_queries(BooleanRetriever(ii, sel), cases)
    assert res_ii["supported_cases"] == 0
    assert res_ii["unsupported_cases"] == 2
    assert res_ii["support_mismatch_cases"] == 0
    assert res_ii["accuracy_on_supported"] is None
    assert res_ii["overall_pass_rate"] == 1.0

    res_pii = evaluate_phrase_queries(
        BooleanRetriever(pii, sel), cases, exact_text_getter=lambda did: doc_map[did]
    )
    assert res_pii["supported_cases"] == 1
    assert res_pii["unsupported_cases"] == 1
    assert res_pii["support_mismatch_cases"] == 0
    assert res_pii["passed_on_supported"] == 1
    assert res_pii["accuracy_on_supported"] == 1.0
    assert res_pii["overall_pass_rate"] == 1.0

    # Regression: expected-supported returning unsupported (e.g., II given expect_supported=True)
    mismatch_exp_sup = evaluate_phrase_queries(
        BooleanRetriever(ii, sel),
        [PhraseTestCase("m1", "neural retrieval", ["d1"], [], "Expect supported", expect_supported=True)],
    )
    assert mismatch_exp_sup["support_mismatch_cases"] == 1
    assert mismatch_exp_sup["overall_passed_cases"] == 0
    assert mismatch_exp_sup["overall_pass_rate"] == 0.0
    assert mismatch_exp_sup["accuracy_on_supported"] is None

    # Regression: expected-unsupported returning supported (e.g., PII given expect_supported=False)
    mismatch_exp_unsup = evaluate_phrase_queries(
        BooleanRetriever(pii, sel),
        [PhraseTestCase("m2", "neural retrieval", ["d1"], [], "Expect unsupported", expect_supported=False)],
    )
    assert mismatch_exp_unsup["support_mismatch_cases"] == 1
    assert mismatch_exp_unsup["passed_on_supported"] == 1
    assert mismatch_exp_unsup["accuracy_on_supported"] == 1.0
    assert mismatch_exp_unsup["overall_passed_cases"] == 0
    assert mismatch_exp_unsup["overall_pass_rate"] == 0.0
