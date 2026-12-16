import math

import pytest
import pytrec_eval

from researchlens.evaluation import average_precision, map_at_100, precision_at_k
from researchlens.indexing import build_index
from researchlens.schema import Qrel
from researchlens.ranking import BM25Ranker, bm25_scores, tfidf_scores, top_k


# --- hand-computed formula test: 3 documents ---
# docs: d1 = [a, a, b], d2 = [a, c], d3 = [b, c]
TOK = {"d1": ["a", "a", "b"], "d2": ["a", "c"], "d3": ["b", "c"]}
N = 3
# df: a=2, b=2, c=2 -> idf = ln(3/2) for all
IDF = math.log(3 / 2)


def test_tfidf_hand_computed():
    idx = build_index(TOK)
    scores = tfidf_scores(idx, ["a"])
    # d1: tf=2 -> w=(1+ln2)*idf; d2: tf=1 -> w=idf
    w1 = (1 + math.log(2)) * IDF
    w2 = IDF
    # doc norms: d1 = sqrt(w_a^2 + w_b^2), w_b = (1+ln1)*idf = idf
    n1 = math.sqrt(w1**2 + IDF**2)
    n2 = math.sqrt(IDF**2 + IDF**2)  # a and c
    n3 = math.sqrt(IDF**2 + IDF**2)  # b and c
    assert scores["d1"] == pytest.approx(w1 / n1)
    assert scores["d2"] == pytest.approx(IDF / n2)
    assert "d3" not in scores  # no 'a', score 0
    # d1 first (its 'a' weight dominates its norm), then d2
    assert top_k(scores, 10)[0][0] == "d1"


def test_tfidf_query_tf_used():
    idx = build_index(TOK)
    scores = tfidf_scores(idx, ["a", "a", "b"])
    # d1 and the query have identical weighted vectors; d2 overlaps only on a.
    weight = 1 + math.log(2)
    assert scores["d1"] == pytest.approx(1)
    assert scores["d2"] == pytest.approx(weight / (math.sqrt(2) * math.hypot(weight, 1)))


def test_bm25_hand_computed():
    idx = build_index(TOK)
    scores = bm25_scores(idx, ["a"], k1=1.2, b=0.75)
    avgdl = sum(len(v) for v in TOK.values()) / 3  # (3+2+2)/3 = 7/3
    idf = math.log(1 + (3 - 2 + 0.5) / (2 + 0.5))
    # d1: tf=2, dl=3; d2: tf=1, dl=2
    s1 = idf * 2 * 2.2 / (2 + 1.2 * (0.25 + 0.75 * 3 / (7 / 3)))
    s2 = idf * 1 * 2.2 / (1 + 1.2 * (0.25 + 0.75 * 2 / (7 / 3)))
    assert scores["d1"] == pytest.approx(s1)
    assert scores["d2"] == pytest.approx(s2)
    assert s1 > s2


def test_bm25_duplicate_query_term_counted_once():
    idx = build_index(TOK)
    assert bm25_scores(idx, ["a", "a"]) == bm25_scores(idx, ["a"])


def test_bm25_batch_ranker_matches_scalar_scores_and_ties():
    idx = build_index({"09": ["a", "a", "b"], "2": ["a", "c"], "10": ["a", "c"], "empty": []})
    query = ["a", "b", "a", "unknown"]
    reference = top_k(bm25_scores(idx, query, k1=1.5, b=0.9))
    actual = BM25Ranker(idx, query).rank(query, k1=1.5, b=0.9)
    assert [doc for doc, _ in actual] == [doc for doc, _ in reference] == ["09", "10", "2"]
    assert [score for _, score in actual] == pytest.approx([score for _, score in reference])


def test_top_k_tie_breaks_by_doc_id():
    scores = {"d2": 1.0, "d1": 1.0, "d3": 0.5}
    assert top_k(scores, 10) == [("d1", 1.0), ("d2", 1.0), ("d3", 0.5)]


def test_top_k_caps_at_100_and_omits_nonpositive_scores():
    scores = {f"{i:03}": 1.0 for i in range(101)}
    assert top_k(scores, 200) == [(f"{i:03}", 1.0) for i in range(100)]
    assert top_k({"a": 0.0, "b": -1.0, "c": 1.0}) == [("c", 1.0)]


def test_ap_hand_computed():
    # relevant = {a, b}; ranked: x, a, y, b -> precisions 0, 1/2, 0, 2/4; AP = (1/2 + 2/4)/2 = 0.5
    assert average_precision(["x", "a", "y", "b"], {"a", "b"}) == pytest.approx(0.5)
    # all relevant at top: ranked a, b -> AP = (1/1 + 2/2)/2 = 1.0
    assert average_precision(["a", "b"], {"a", "b"}) == pytest.approx(1.0)
    # only 1 of 3 relevant found: ranked a -> AP = 1/3
    assert average_precision(["a"], {"a", "b", "c"}) == pytest.approx(1 / 3)
    assert average_precision(["x"], {"a"}) == 0.0
    assert average_precision([], {"a"}) == 0.0
    ranked = ["a", *[str(i) for i in range(99)], "b"]
    assert average_precision(ranked, {"a", "b"}) == pytest.approx(0.5)


def test_map_and_binary_relevance():
    qrels = [
        ("q1", "d1", 3), ("q1", "d2", -1), ("q1", "d3", 4),
        ("q2", "d1", -1),
    ]
    qrels = [type("Q", (), {"query_id": q, "doc_id": d, "relevance": r}) for q, d, r in qrels]
    runs = {"q1": ["d1", "d3", "d2"], "q2": ["d1"]}
    # q1: rel={d1,d3}; AP=(1/1+2/2)/2=1 ; q2: rel empty -> 0
    assert map_at_100(runs, qrels, ["q1", "q2"]) == pytest.approx(0.5)


def test_precision_at_k():
    assert precision_at_k(["a", "x", "b"], {"a", "b"}, 3) == pytest.approx(2 / 3)


def test_missing_query_contributes_zero_ap():
    qrels = [Qrel("q1", "a", 1), Qrel("q2", "b", 4)]
    assert map_at_100({"q1": ["a"]}, qrels, ["q1", "q2"]) == 0.5


@pytest.mark.parametrize("metric", [average_precision, precision_at_k])
def test_duplicate_doc_rejected_even_outside_cutoff(metric):
    with pytest.raises(ValueError, match="Duplicate"):
        metric(["a", "b", "a"], {"a"}, 2)


def test_map_matches_pytrec_eval():
    judgments = {"q1": {"a": 1, "b": 1, "x": 0}, "q2": {"c": 1}}
    qrels = [Qrel("q1", "a", 1), Qrel("q1", "b", 4), Qrel("q1", "x", -1),
             Qrel("q2", "c", 2)]
    runs = {"q1": ["x", "a", *map(str, range(98)), "b"], "q2": ["c"]}
    scores = {q: {d: float(-i) for i, d in enumerate(docs)} for q, docs in runs.items()}
    result = pytrec_eval.RelevanceEvaluator(judgments, {"map_cut.100"}).evaluate(scores)
    assert result.keys() == judgments.keys()
    expected = sum(row["map_cut_100"] for row in result.values()) / len(judgments)
    assert map_at_100(runs, qrels, list(judgments)) == pytest.approx(expected)
