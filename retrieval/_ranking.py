"""Shared sparse TF matrix builder and top-k selection helpers for rankers."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.sparse import csc_matrix

from indexing.inverted_index import InvertedIndex


@dataclass(slots=True)
class RankedResult:
    """Single ranked document returned by a retriever."""

    doc_id: str
    score: float
    term_contributions: dict[str, float] = field(default_factory=dict)


def build_tf_csc(
    index: InvertedIndex, doc_ids: list[str]
) -> tuple[csc_matrix | None, dict[str, int]]:
    """Convert sorted posting lists to raw-TF columns for either ranker."""
    terms = sorted(index.inverted_index)
    if not doc_ids or not terms:
        return None, {}

    row_by_doc = {doc_id: row for row, doc_id in enumerate(doc_ids)}
    lists = [index.get_postings(term) for term in terms]
    sizes = [len(postings) for postings in lists]
    posting_count = sum(sizes)
    rows = np.fromiter(
        (row_by_doc[posting.doc_id] for postings in lists for posting in postings),
        dtype=np.int32, count=posting_count,
    )
    tf = np.fromiter(
        (posting.tf for postings in lists for posting in postings),
        dtype=np.float64, count=posting_count,
    )
    offsets = np.cumsum([0, *sizes])
    matrix = csc_matrix((tf, rows, offsets), shape=(len(doc_ids), len(terms)))
    return matrix, {term: col for col, term in enumerate(terms)}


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
