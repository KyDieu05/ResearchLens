"""Positional Inverted Index backed by CSR-style flat NumPy uint32 arrays."""

from __future__ import annotations

import bisect
from collections import defaultdict
from typing import Sequence

import numpy as np

from indexing.base import BaseIndex
from preprocessing.term_selector import ProcessedDocument


class PositionalIndex(BaseIndex):
    """Flat NumPy CSR-packed Positional Inverted Index."""

    index_type = "PII"

    @classmethod
    def build(cls, documents: Sequence[ProcessedDocument]) -> PositionalIndex:
        """Construct a flat-array PositionalIndex from preprocessed documents."""
        doc_ids: list[str] = []
        lengths_list: list[int] = []
        temp_docs: dict[str, list[int]] = {}
        temp_tfs: dict[str, list[int]] = {}
        temp_indptr: dict[str, list[int]] = {}
        temp_flat_pos: dict[str, list[int]] = {}

        for doc_idx, doc in enumerate(documents):
            doc_ids.append(doc.doc_id)
            lengths_list.append(doc.doc_length)
            term_positions: dict[str, list[int]] = defaultdict(list)
            for term, pos in zip(doc.terms, doc.positions):
                term_positions[term].append(pos)

            for term, pos_list in term_positions.items():
                temp_docs.setdefault(term, []).append(doc_idx)
                temp_tfs.setdefault(term, []).append(len(pos_list))
                flat = temp_flat_pos.setdefault(term, [])
                indptr = temp_indptr.setdefault(term, [0])
                flat.extend(pos_list)
                indptr.append(len(flat))

        postings_map = {
            term: (
                np.asarray(d_list, dtype=np.uint32),
                np.asarray(temp_tfs[term], dtype=np.uint32),
                np.asarray(temp_indptr[term], dtype=np.uint32),
                np.asarray(temp_flat_pos[term], dtype=np.uint32),
            )
            for term, d_list in temp_docs.items()
        }
        return cls(
            doc_ids=doc_ids,
            doc_lengths=np.asarray(lengths_list, dtype=np.uint32),
            postings_map=postings_map,
        )

    def positional_postings(
        self, term: str
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None:
        """Return (doc_idxs, tfs, pos_indptr, flat_positions) for phrase queries."""
        return self._postings.get(term)

    def positions(self, term: str, doc_id: str) -> list[int]:
        """Return sorted pre-filter token offsets of term in doc_id."""
        entry = self._postings.get(term)
        if entry is None:
            return []
        idx = self._doc_id_to_idx.get(doc_id)
        if idx is None:
            return []
        d_arr, _, pos_indptr, flat_pos = entry
        pos_idx = bisect.bisect_left(d_arr, idx)
        if pos_idx < len(d_arr) and int(d_arr[pos_idx]) == idx:
            return flat_pos[int(pos_indptr[pos_idx]) : int(pos_indptr[pos_idx + 1])].tolist()
        return []
