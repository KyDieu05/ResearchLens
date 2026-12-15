"""Unit tests for TfidfRetriever including hand-calculated cosine scores and II/PII parity."""

import math

from indexing.inverted_index import InvertedIndex
from indexing.positional_index import PositionalIndex
from ingestion.schema import Document
from preprocessing.term_selector import TermSelector
from retrieval.tfidf_retriever import TfidfRetriever


def test_tfidf_hand_calculated_cosine_and_tie_breaking() -> None:
    # 3 docs, simple non-stopwords that stem to themselves:
    # d1: "alpha beta" -> [alpha, beta]
    # d2: "alpha gamma" -> [alpha, gamma]
    # d3: "alpha alpha" -> [alpha, alpha] (test full norm vs matching norm!)
    # d_b and d_a for tie-breaking
    docs = [
        Document(doc_id="d1", title="", text="alpha beta"),
        Document(doc_id="d2", title="", text="alpha gamma"),
        Document(doc_id="d3", title="", text="alpha alpha"),
        Document(doc_id="d_b", title="", text="delta"),
        Document(doc_id="d_a", title="", text="delta"),
    ]
    selector = TermSelector(strategy="T1")
    processed, _ = selector.fit_transform(docs)
    ii = InvertedIndex()
    ii.build(processed)
    pii = PositionalIndex()
    pii.build(processed)

    r_ii = TfidfRetriever(ii, selector)
    r_pii = TfidfRetriever(pii, selector)

    # Query "alpha":
    # N = 5, df(alpha) = 3 -> idf = ln(6/4) + 1
    # d1: w(alpha)=idf, w(beta)=ln(6/2)+1 -> norm = sqrt(w_alpha^2 + w_beta^2)
    # d3: w(alpha)=2*idf -> norm = 2*idf -> cos(d3, q) = (2*idf*idf) / (2*idf*idf) = 1.0
    idf_alpha = math.log(6.0 / 4.0) + 1.0
    idf_beta = math.log(6.0 / 2.0) + 1.0
    expected_d3 = 1.0
    expected_d1 = (idf_alpha * idf_alpha) / (
        math.sqrt(idf_alpha**2 + idf_beta**2) * idf_alpha
    )

    res_ii = r_ii.search("alpha", explain=True)
    res_pii = r_pii.search("alpha", explain=True)

    assert [r.doc_id for r in res_ii] == ["d3", "d1", "d2"]
    assert [r.doc_id for r in res_pii] == ["d3", "d1", "d2"]
    assert math.isclose(res_ii[0].score, expected_d3, rel_tol=1e-12)
    assert math.isclose(res_ii[1].score, expected_d1, rel_tol=1e-12)
    for a, b in zip(res_ii, res_pii):
        assert a.doc_id == b.doc_id
        assert math.isclose(a.score, b.score, rel_tol=1e-12, abs_tol=1e-12)
    assert math.isclose(sum(res_ii[1].term_contributions.values()), res_ii[1].score, rel_tol=1e-12)

    # Tie-breaking by doc_id ascending: d_a before d_b
    res_tie = r_ii.search("delta")
    assert [r.doc_id for r in res_tie] == ["d_a", "d_b"]
    assert math.isclose(res_tie[0].score, res_tie[1].score, rel_tol=1e-12)


def test_tfidf_repeated_query_terms_oov_empty_and_zero_norm() -> None:
    docs = [
        Document(doc_id="d1", title="", text="alpha beta"),
        Document(doc_id="d2", title="", text="alpha beta beta"),
        Document(doc_id="d_empty", title="", text="the and of"),
    ]
    selector = TermSelector(strategy="T1")
    processed, _ = selector.fit_transform(docs)
    ii = InvertedIndex()
    ii.build(processed)
    r = TfidfRetriever(ii, selector)

    assert r.search("") == []
    assert r.search("the and") == []
    assert r.search("unknownword") == []

    # Query "alpha beta beta" favors d2 due to higher beta alignment
    res = r.search("alpha beta beta", top_k=1)
    assert len(res) == 1
    assert res[0].doc_id == "d2"
