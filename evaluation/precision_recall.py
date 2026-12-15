"""Precision, Recall, F1 (variable retrieved denominator) and ir-measures P@k / R@k."""

from __future__ import annotations

from typing import Any, Mapping, Sequence

import ir_measures
from ir_measures import P, R


def deduplicate_ranked_ids(retrieved_ids: Sequence[str]) -> list[str]:
    """Preserve rank order while removing duplicate doc_ids to prevent score inflation."""
    return list(dict.fromkeys(retrieved_ids))


def eval_single_ir_measure(
    measure: Any,
    retrieved_ids: Sequence[str],
    graded_relevance: Mapping[str, int],
) -> float:
    """Evaluate a single query on one ir-measures measure preserving exact input rank order."""
    ranked = deduplicate_ranked_ids(retrieved_ids)
    ir_qrels = [ir_measures.Qrel("q", doc_id, int(rel)) for doc_id, rel in graded_relevance.items()]
    ir_run = [
        ir_measures.ScoredDoc("q", doc_id, float(len(ranked) - idx))
        for idx, doc_id in enumerate(ranked)
    ]
    return float(ir_measures.calc_aggregate([measure], ir_qrels, ir_run)[measure])


def precision_recall_f1(
    retrieved_ids: Sequence[str],
    relevant_ids: set[str],
    k: int | None = None,
) -> tuple[float, float, float]:
    """Compute (Precision, Recall, F1) over the variable-length returned list (<= k)."""
    deduped = deduplicate_ranked_ids(retrieved_ids)
    if k is not None and k > 0:
        deduped = deduped[:k]
    if not deduped:
        return 0.0, 0.0, 0.0

    tp = sum(1 for doc_id in deduped if doc_id in relevant_ids)
    precision = tp / len(deduped)
    recall = (tp / len(relevant_ids)) if relevant_ids else 0.0
    f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0.0 else 0.0
    return precision, recall, f1


def precision_at_k(retrieved_ids: Sequence[str], relevant_ids: set[str], k: int = 10) -> float:
    """P@k delegated to ir-measures."""
    if k <= 0 or not relevant_ids:
        return 0.0
    return eval_single_ir_measure(P @ k, retrieved_ids[:k], {d: 1 for d in relevant_ids})


def recall_at_k(retrieved_ids: Sequence[str], relevant_ids: set[str], k: int = 10) -> float:
    """R@k delegated to ir-measures."""
    if k <= 0 or not relevant_ids:
        return 0.0
    return eval_single_ir_measure(R @ k, retrieved_ids[:k], {d: 1 for d in relevant_ids})
