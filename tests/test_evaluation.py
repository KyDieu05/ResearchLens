"""Independent hand-calculated unit tests and cross-checks for IR evaluation metrics."""

import math

import ir_measures
import numpy as np
from ir_measures import AP, P, R, RR
from sklearn.metrics import ndcg_score

from evaluation.evaluator import Evaluator
from evaluation.map import average_precision, mean_average_precision
from evaluation.precision_recall import precision_at_k, precision_recall_f1, recall_at_k
from evaluation.ranking_metrics import ndcg_at_k, reciprocal_rank
from ingestion.schema import Qrel, Query


def test_precision_recall_f1_ap_mrr_hand_computed() -> None:
    # Relevant: {d1, d3, d4} (3 docs)
    # Retrieved: [d1, d2, d3, d5] (4 docs)
    # Precision = 2/4 = 0.5, Recall = 2/3, F1 = 2*(0.5)*(2/3)/(0.5+2/3) = 4/7
    # AP = (1/1 + 2/3) / 3 = 5/9, MRR = 1.0, P@10 = 0.2, R@10 = 2/3
    rel = {"d1", "d3", "d4"}
    ret = ["d1", "d2", "d3", "d5"]

    p, r, f1 = precision_recall_f1(ret, rel)
    assert math.isclose(p, 0.5, rel_tol=1e-12)
    assert math.isclose(r, 2.0 / 3.0, rel_tol=1e-12)
    assert math.isclose(f1, 4.0 / 7.0, rel_tol=1e-12)
    assert math.isclose(average_precision(ret, rel), 5.0 / 9.0, rel_tol=1e-12)
    assert math.isclose(reciprocal_rank(ret, rel), 1.0, rel_tol=1e-12)
    assert math.isclose(precision_at_k(ret, rel, k=10), 2.0 / 10.0, rel_tol=1e-12)
    assert math.isclose(recall_at_k(ret, rel, k=10), 2.0 / 3.0, rel_tol=1e-12)


def test_duplicate_ids_empty_no_hits_and_short_rankings() -> None:
    rel = {"d1", "d2"}
    # Duplicate d1 must NOT inflate TP, Precision, or AP
    p, r, f1 = precision_recall_f1(["d1", "d1", "d3"], rel)
    assert math.isclose(p, 0.5, rel_tol=1e-12)
    assert math.isclose(r, 0.5, rel_tol=1e-12)
    assert math.isclose(average_precision(["d1", "d1", "d3"], rel), 0.5, rel_tol=1e-12)

    # Empty result -> all zero
    assert precision_recall_f1([], rel) == (0.0, 0.0, 0.0)
    assert average_precision([], rel) == 0.0
    assert reciprocal_rank([], rel) == 0.0
    assert precision_at_k([], rel, k=10) == 0.0
    assert recall_at_k([], rel, k=10) == 0.0
    assert ndcg_at_k([], {"d1": 2}, k=10) == 0.0

    # Short ranking (1 item) -> P@10 still divides by 10, R@10 divides by |R_q|=2
    assert math.isclose(precision_at_k(["d1"], rel, k=10), 0.1, rel_tol=1e-12)
    assert math.isclose(recall_at_k(["d1"], rel, k=10), 0.5, rel_tol=1e-12)

    # No hits / no positives
    assert precision_recall_f1(["d9", "d10"], rel) == (0.0, 0.0, 0.0)
    assert average_precision(["d9", "d10"], rel) == 0.0
    assert ndcg_at_k(["d9"], {"d9": -1}, k=10) == 0.0


def test_ndcg_graded_matches_hand_math_and_sklearn_reference() -> None:
    graded = {"d1": 4, "d2": 2, "d3": 1, "d4": -1, "d5": 3}
    retrieved_full = ["d2", "d4", "d1", "d6", "d5", "d3"]
    ours_full = ndcg_at_k(retrieved_full, graded, k=10)

    universe = ["d1", "d2", "d3", "d4", "d5", "d6"]
    y_true = np.array([[max(0, 2 ** max(0, graded.get(d, 0)) - 1) for d in universe]], dtype=float)
    score_map = {d: float(len(retrieved_full) - i) for i, d in enumerate(retrieved_full)}
    y_score = np.array([[score_map[d] for d in universe]], dtype=float)
    sk_val = float(ndcg_score(y_true, y_score, k=10))
    assert math.isclose(ours_full, sk_val, rel_tol=1e-12, abs_tol=1e-12)

    # Partial retrieval (< 10 results): unretrieved d3 contributes 0 to DCG, still counts in IDCG@10
    retrieved_partial = ["d2", "d4", "d1", "d6", "d5"]
    dcg_manual = (
        (2**2 - 1) / math.log2(2)
        + 0.0
        + (2**4 - 1) / math.log2(4)
        + 0.0
        + (2**3 - 1) / math.log2(6)
    )
    idcg_manual = (
        (2**4 - 1) / math.log2(2)
        + (2**3 - 1) / math.log2(3)
        + (2**2 - 1) / math.log2(4)
        + (2**1 - 1) / math.log2(5)
    )
    assert math.isclose(ndcg_at_k(retrieved_partial, graded, k=10), dcg_manual / idcg_manual, rel_tol=1e-12)


def test_evaluator_macro_averaging_ties_and_ir_measures_reference() -> None:
    queries = [Query("q1", "a"), Query("q2", "b"), Query("q3", "no positives")]
    qrels = [
        Qrel("q1", "d1", 4),
        Qrel("q1", "d3", 2),
        Qrel("q2", "d2", 1),
        Qrel("q2", "d4", 1),
        Qrel("q3", "d9", -1),
    ]
    # Note q2 tests deterministic caller rank order preserved for ties (d_a, d2)
    rankings = {
        "q1": ["d1", "d3"],
        "q2": ["d_a", "d2"],
        "q3": ["d9"],
    }
    ev = Evaluator(queries, qrels, relevance_threshold=0, top_k=100, cutoff_k=10)
    agg, per_q = ev.evaluate_rankings(rankings)

    assert agg.num_queries_total == 3
    assert agg.num_queries_evaluated == 2
    assert agg.num_queries_without_positives == 1
    # q1: P=1.0, R=1.0, F1=1.0, AP=1.0, RR=1.0, nDCG=1.0
    # q2: P=0.5, R=0.5, F1=0.5, AP=(0.5)/2=0.25, RR=0.5
    assert math.isclose(agg.macro_precision, 0.75, rel_tol=1e-12)
    assert math.isclose(agg.macro_recall, 0.75, rel_tol=1e-12)
    assert math.isclose(agg.macro_f1, 0.75, rel_tol=1e-12)
    assert math.isclose(agg.map_at_k, 0.625, rel_tol=1e-12)
    assert math.isclose(agg.mrr_at_k, 0.75, rel_tol=1e-12)
    assert math.isclose(mean_average_precision([x.ap_at_k for x in per_q]), 0.625, rel_tol=1e-12)

    ir_qrels = [ir_measures.Qrel(q.query_id, q.doc_id, q.relevance) for q in qrels if q.query_id != "q3"]
    ir_run = [
        ir_measures.ScoredDoc(qid, did, float(len(docs) - i))
        for qid, docs in rankings.items()
        if qid != "q3"
        for i, did in enumerate(docs)
    ]
    ref = ir_measures.calc_aggregate([AP @ 100, RR @ 100, P @ 10, R @ 10], ir_qrels, ir_run)
    assert math.isclose(agg.map_at_k, ref[AP @ 100], rel_tol=1e-12)
    assert math.isclose(agg.mrr_at_k, ref[RR @ 100], rel_tol=1e-12)
    assert math.isclose(agg.p_at_10, ref[P @ 10], rel_tol=1e-12)
    assert math.isclose(agg.r_at_10, ref[R @ 10], rel_tol=1e-12)
