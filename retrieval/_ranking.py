"""Shared sparse TF matrix builder and top-k selection helpers for rankers."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.sparse import csc_matrix

from indexing.base import BaseIndex


@dataclass(slots=True)
class RankedResult:
    """Single ranked document returned by a retriever."""

    doc_id: str
    score: float
    term_contributions: dict[str, float] = field(default_factory=dict)


def build_tf_csc(index: BaseIndex) -> tuple[csc_matrix | None, dict[str, int]]:
    """Build a raw-TF (corpus_size x vocab_size) SciPy CSC matrix from BaseIndex."""
    n = index.corpus_size
    terms = index.terms()
    v = len(terms)
    if n == 0 or v == 0:
        return None, {}

    term_to_col: dict[str, int] = {}
    indptr = np.zeros(v + 1, dtype=np.int64)
    indices_parts: list[np.ndarray] = []
    data_parts: list[np.ndarray] = []

    nnz = 0
    for col, term in enumerate(terms):
        term_to_col[term] = col
        arr = index.postings_arrays(term)
        if arr is None or len(arr[0]) == 0:
            indptr[col + 1] = nnz
            continue
        d_arr, tf_arr = arr
        indices_parts.append(d_arr)
        data_parts.append(tf_arr)
        nnz += len(d_arr)
        indptr[col + 1] = nnz

    if nnz == 0:
        return None, term_to_col

    indices = np.concatenate(indices_parts).astype(np.int32, copy=False)
    data = np.concatenate(data_parts).astype(np.float64, copy=False)
    return csc_matrix((data, indices, indptr), shape=(n, v), dtype=np.float64), term_to_col


def select_top_k_results(
    scores: np.ndarray,
    doc_ids: list[str],
    top_k: int,
    sub_matrix: csc_matrix | None = None,
    q_terms: list[str] | None = None,
    q_weights: np.ndarray | None = None,
    explain: bool = False,
) -> list[RankedResult]:
    """Select top_k positive-score docs with tie-safe np.partition and (-score, doc_id) sort."""
    nonzero_idxs = np.flatnonzero(scores > 0.0)
    if len(nonzero_idxs) == 0:
        return []

    nz_scores = scores[nonzero_idxs]
    if top_k > 0 and len(nz_scores) > top_k:
        kth_val = float(
            np.partition(nz_scores, len(nz_scores) - top_k)[len(nz_scores) - top_k]
        )
        keep = nz_scores >= (kth_val - 1e-12)
        nonzero_idxs = nonzero_idxs[keep]
        nz_scores = nz_scores[keep]

    candidates = [
        (float(s), doc_ids[int(idx)], int(idx))
        for idx, s in zip(nonzero_idxs.tolist(), nz_scores.tolist())
        if s > 0.0
    ]
    candidates.sort(key=lambda item: (-item[0], item[1]))
    if top_k > 0:
        candidates = candidates[:top_k]

    if not explain or sub_matrix is None or q_terms is None or q_weights is None:
        return [RankedResult(doc_id=did, score=s) for s, did, _ in candidates]

    top_idxs = [idx for _, _, idx in candidates]
    contrib_mat = sub_matrix[top_idxs, :].toarray() * q_weights
    return [
        RankedResult(
            doc_id=did,
            score=s,
            term_contributions={
                term: float(val)
                for term, val in zip(q_terms, contrib_mat[row_i].tolist())
                if val > 0.0
            },
        )
        for row_i, (s, did, _) in enumerate(candidates)
    ]
