"""Unit tests for BM25Retriever including hand-calculated scores and II/PII parity."""

import math

from indexing.inverted_index import InvertedIndex
from indexing.positional_index import PositionalIndex
from ingestion.schema import Document
from preprocessing.term_selector import TermSelector
from retrieval.bm25_retriever import BM25Retriever


def test_bm25_hand_calculated_and_length_normalization() -> None:
    # d1: "alpha beta" (dl=2)
    # d2: "alpha beta gamma delta" (dl=4) -> longer doc, lower score for "alpha"
    # d3: "alpha alpha gamma" (dl=3) -> higher TF=2
    docs = [
        Document(doc_id="d1", title="", text="alpha beta"),
        Document(doc_id="d2", title="", text="alpha beta gamma delta"),
        Document(doc_id="d3", title="", text="alpha alpha gamma"),
    ]
    selector = TermSelector(strategy="T1")
    processed, _ = selector.fit_transform(docs)
    ii = InvertedIndex()
    ii.build(processed)
    pii = PositionalIndex()
    pii.build(processed)

    k1, b = 1.2, 0.75
    r_ii = BM25Retriever(ii, selector, k1=k1, b=b, unique_query_terms=True)
    r_pii = BM25Retriever(pii, selector, k1=k1, b=b, unique_query_terms=True)

    N = 3
    avgdl = (2 + 4 + 3) / 3.0
    idf_alpha = math.log(1.0 + (N - 3 + 0.5) / (3 + 0.5))

    def bm25_single(tf: int, dl: int) -> float:
        norm_dl = 1.0 - b + b * (dl / avgdl)
        return idf_alpha * (tf * (k1 + 1.0)) / (tf + k1 * norm_dl)

    expected = sorted(
        [
            ("d1", bm25_single(1, 2)),
            ("d2", bm25_single(1, 4)),
            ("d3", bm25_single(2, 3)),
        ],
        key=lambda x: (-x[1], x[0]),
    )

    res_ii = r_ii.search("alpha", explain=True)
    res_pii = r_pii.search("alpha", explain=True)

    assert [r.doc_id for r in res_ii] == [d for d, _ in expected]
    for res, (_, exp_s) in zip(res_ii, expected):
        assert math.isclose(res.score, exp_s, rel_tol=1e-12)
    for a, b_hit in zip(res_ii, res_pii):
        assert a.doc_id == b_hit.doc_id
        assert math.isclose(a.score, b_hit.score, rel_tol=1e-12, abs_tol=1e-12)


def test_bm25_edge_cases_and_unique_query_term_policy() -> None:
    docs = [
        Document(doc_id="d_b", title="", text="omega"),
        Document(doc_id="d_a", title="", text="omega"),
    ]
    selector = TermSelector(strategy="T1")
    processed, _ = selector.fit_transform(docs)
    ii = InvertedIndex()
    ii.build(processed)

    r_unique = BM25Retriever(ii, selector, unique_query_terms=True)
    res_single = r_unique.search("omega")
    res_repeated = r_unique.search("omega omega omega")
    assert [r.doc_id for r in res_single] == ["d_a", "d_b"]
    assert math.isclose(res_single[0].score, res_repeated[0].score, rel_tol=1e-12)
    assert r_unique.search("") == []
    assert r_unique.search("oovterm") == []

    # Empty corpus / zero avgdl safety
    empty_proc, empty_sel = TermSelector("T1").fit_transform([Document("e1", "", "")])
    empty_idx = InvertedIndex()
    empty_idx.build(empty_proc)
    assert BM25Retriever(empty_idx, TermSelector("T1")).search("test") == []
