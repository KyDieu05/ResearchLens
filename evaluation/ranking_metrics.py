"""Ranking metrics: MRR@k and graded exponential nDCG@k via ir-measures."""

from __future__ import annotations

from typing import Mapping, Sequence

from ir_measures import RR, nDCG

from evaluation.precision_recall import eval_single_ir_measure


def reciprocal_rank(
    retrieved_ids: Sequence[str],
    relevant_ids: set[str],
    k: int = 100,
) -> float:
    """Reciprocal rank (1 / rank) of first relevant document within top-k via ir-measures."""
    if not relevant_ids or k <= 0:
        return 0.0
    return eval_single_ir_measure(RR @ k, retrieved_ids, {d: 1 for d in relevant_ids})


def ndcg_at_k(
    retrieved_ids: Sequence[str],
    graded_relevance: Mapping[str, int],
    k: int = 10,
) -> float:
    """Compute nDCG@k with exponential gain (2^rel - 1) via ir-measures."""
    if k <= 0 or not graded_relevance:
        return 0.0
    exp_gains = {
        doc_id: (2 ** int(grade) - 1) if grade > 0 else 0
        for doc_id, grade in graded_relevance.items()
    }
    if not any(g > 0 for g in exp_gains.values()):
        return 0.0
    return eval_single_ir_measure(nDCG @ k, retrieved_ids, exp_gains)
