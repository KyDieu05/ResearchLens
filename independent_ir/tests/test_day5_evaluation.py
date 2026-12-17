import math

import pytest
import pytrec_eval

from researchlens.evaluation import (
    average_precision,
    evaluate_run,
    f1_at_k,
    graded_gain,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
)
from researchlens.schema import Qrel


def test_precision_recall_f1_hand_computed():
    rel = {"d1", "d2", "d3", "d4"}
    ranked = ["d2", "x", "d1", "y", "z"]
    # top 5: 2 relevant out of 5 retrieved, 4 total relevant
    p5 = 2 / 5
    r5 = 2 / 4
    f1_5 = 2 * p5 * r5 / (p5 + r5)
    assert precision_at_k(ranked, rel, 5) == pytest.approx(p5)
    assert recall_at_k(ranked, rel, 5) == pytest.approx(r5)
    assert f1_at_k(ranked, rel, 5) == pytest.approx(f1_5)
    # top 10 when only 5 returned: P@10 divides by 10, R@10 divides by 4
    assert precision_at_k(ranked, rel, 10) == pytest.approx(2 / 10)
    assert recall_at_k(ranked, rel, 10) == pytest.approx(2 / 4)


def test_empty_and_no_relevant_return_zero():
    assert precision_at_k([], {"d1"}, 10) == 0.0
    assert recall_at_k([], {"d1"}, 10) == 0.0
    assert recall_at_k(["d1"], set(), 10) == 0.0
    assert f1_at_k([], {"d1"}, 10) == 0.0
    assert f1_at_k(["x"], {"d1"}, 10) == 0.0
    assert reciprocal_rank([], {"d1"}) == 0.0
    assert reciprocal_rank(["x", "y"], {"d1"}) == 0.0
    assert ndcg_at_k([], {"d1": 4}, k=10) == 0.0
    assert ndcg_at_k(["d1"], {}, k=10) == 0.0
    assert ndcg_at_k(["d1"], {"d1": 0}, k=10) == 0.0


def test_reciprocal_rank_hand_computed_and_cutoff():
    assert reciprocal_rank(["d1", "d2"], {"d1"}) == pytest.approx(1.0)
    assert reciprocal_rank(["x", "y", "d2", "d1"], {"d1", "d2"}) == pytest.approx(1 / 3)
    assert reciprocal_rank(["x", "y", "d1"], {"d1"}, cutoff=2) == 0.0


def test_graded_gain_cranfield_scales_and_litsearch():
    # readme scale: 1 is most relevant (gain 4), 4 is least (gain 1), -1 -> 0
    assert [graded_gain(r, "cranfield", "readme") for r in (1, 2, 3, 4, -1)] == [4, 3, 2, 1, 0]
    # ir_datasets scale: 4 is most relevant, 1 is least, -1 -> 0
    assert [graded_gain(r, "cranfield", "ir_datasets") for r in (1, 2, 3, 4, -1)] == [1, 2, 3, 4, 0]
    assert graded_gain(1, "litsearch") == 1
    assert graded_gain(0, "litsearch") == 0


def test_ndcg_hand_computed_linear_and_exp():
    gains = {"d1": 4, "d2": 2, "d3": 1}
    ranked = ["d2", "d3", "d1"]
    dcg_lin = 2 / math.log2(2) + 1 / math.log2(3) + 4 / math.log2(4)
    idcg_lin = 4 / math.log2(2) + 2 / math.log2(3) + 1 / math.log2(4)
    assert ndcg_at_k(ranked, gains, k=10) == pytest.approx(dcg_lin / idcg_lin)

    dcg_exp = (2**2 - 1) / math.log2(2) + (2**1 - 1) / math.log2(3) + (2**4 - 1) / math.log2(4)
    idcg_exp = (2**4 - 1) / math.log2(2) + (2**2 - 1) / math.log2(3) + (2**1 - 1) / math.log2(4)
    assert ndcg_at_k(ranked, gains, k=10, exp_gain=True) == pytest.approx(dcg_exp / idcg_exp)
    # Ideal order scores 1.0
    assert ndcg_at_k(["d1", "d2", "d3"], gains, k=10) == pytest.approx(1.0)


@pytest.mark.parametrize(
    "fn",
    [
        lambda r: precision_at_k(r, {"a"}, 5),
        lambda r: recall_at_k(r, {"a"}, 5),
        lambda r: f1_at_k(r, {"a"}, 5),
        lambda r: average_precision(r, {"a"}),
        lambda r: reciprocal_rank(r, {"a"}),
        lambda r: ndcg_at_k(r, {"a": 4}, k=10),
    ],
)
def test_all_metrics_reject_duplicates(fn):
    with pytest.raises(ValueError, match="Duplicate"):
        fn(["a", "b", "a"])


def test_evaluate_run_matches_pytrec_eval_all_metrics():
    # Cranfield labels: 1->4, 2->3, 3->2, 4->1, -1->0 under readme scale
    qrels = [
        Qrel("q1", "d1", 1),
        Qrel("q1", "d2", 3),
        Qrel("q1", "d3", 4),
        Qrel("q1", "d4", -1),
        Qrel("q2", "d5", 2),
        Qrel("q2", "d6", 4),
        Qrel("q3", "d7", 1),  # q3 missing from runs -> must score 0.0
    ]
    runs = {
        "q1": ["d4", "d2", "d1", "x1", "d3"],
        "q2": ["d6", "x2", "d5"],
    }
    query_ids = ["q1", "q2", "q3"]

    ours = evaluate_run(runs, qrels, query_ids, dataset="cranfield", cranfield_scale="readme", ks=(10, 100))

    # Build pytrec_eval ground truth with same readme gains (5 - rel, -1 -> 0)
    trec_qrels = {
        "q1": {"d1": 4, "d2": 2, "d3": 1, "d4": 0},
        "q2": {"d5": 3, "d6": 1},
        "q3": {"d7": 4},
    }
    trec_runs = {
        qid: {doc: float(1000 - i) for i, doc in enumerate(runs.get(qid, []))}
        for qid in query_ids
    }
    evaluator = pytrec_eval.RelevanceEvaluator(
        trec_qrels,
        {"map_cut.100", "recip_rank", "ndcg_cut.10", "P.10", "recall.10", "P.100", "recall.100"},
    )
    trec_res = evaluator.evaluate(trec_runs)

    for qid in query_ids:
        row = ours["per_query"][qid]
        ref = trec_res.get(qid, {})
        assert row["ap_at_100"] == pytest.approx(ref.get("map_cut_100", 0.0))
        assert row["mrr"] == pytest.approx(ref.get("recip_rank", 0.0))
        assert row["ndcg_at_10"] == pytest.approx(ref.get("ndcg_cut_10", 0.0))
        assert row["p_at_10"] == pytest.approx(ref.get("P_10", 0.0))
        assert row["r_at_10"] == pytest.approx(ref.get("recall_10", 0.0))
        assert row["p_at_100"] == pytest.approx(ref.get("P_100", 0.0))
        assert row["r_at_100"] == pytest.approx(ref.get("recall_100", 0.0))

    assert ours["per_query"]["q3"]["ap_at_100"] == 0.0
    assert ours["per_query"]["q3"]["ndcg_at_10"] == 0.0
    assert ours["summary"]["map_at_100"] == pytest.approx(
        sum(trec_res.get(q, {}).get("map_cut_100", 0.0) for q in query_ids) / 3
    )
    assert ours["summary"]["ndcg_at_10"] == pytest.approx(
        sum(trec_res.get(q, {}).get("ndcg_cut_10", 0.0) for q in query_ids) / 3
    )
