"""Standard Inverted Index backed by compact NumPy uint32 arrays."""

from __future__ import annotations

from collections import Counter
from typing import Sequence

import numpy as np

from indexing.base import BaseIndex
from preprocessing.term_selector import ProcessedDocument


class InvertedIndex(BaseIndex):
    """NumPy-backed Inverted Index storing (doc_idxs, tfs) postings per term."""

    index_type = "II"

    @classmethod
    def build(cls, documents: Sequence[ProcessedDocument]) -> InvertedIndex:
        """Construct an InvertedIndex from preprocessed documents."""
        doc_ids: list[str] = []
        lengths_list: list[int] = []
        temp_docs: dict[str, list[int]] = {}
        temp_tfs: dict[str, list[int]] = {}

        for doc_idx, doc in enumerate(documents):
            doc_ids.append(doc.doc_id)
            lengths_list.append(doc.doc_length)
            for term, tf in Counter(doc.terms).items():
                temp_docs.setdefault(term, []).append(doc_idx)
                temp_tfs.setdefault(term, []).append(tf)

        postings_map = {
            term: (
                np.asarray(d_list, dtype=np.uint32),
                np.asarray(temp_tfs[term], dtype=np.uint32),
            )
            for term, d_list in temp_docs.items()
        }
        return cls(
            doc_ids=doc_ids,
            doc_lengths=np.asarray(lengths_list, dtype=np.uint32),
            postings_map=postings_map,
        )
