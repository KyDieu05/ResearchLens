"""Average Precision (AP@k) and Mean Average Precision (MAP@k) via ir-measures."""

from __future__ import annotations

from typing import Sequence

import numpy as np
from ir_measures import AP

from evaluation.precision_recall import eval_single_ir_measure


def average_precision(
    retrieved_ids: Sequence[str],
    relevant_ids: set[str],
    k: int = 100,
) -> float:
    """Compute AP@k via ir-measures using total judged relevant docs |R_q|."""
    if not relevant_ids or k <= 0:
        return 0.0
    return eval_single_ir_measure(AP @ k, retrieved_ids, {d: 1 for d in relevant_ids})


def mean_average_precision(ap_scores: Sequence[float]) -> float:
    """Compute arithmetic mean of AP@k across evaluation queries."""
    return float(np.mean(ap_scores)) if ap_scores else 0.0
