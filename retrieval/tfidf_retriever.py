"""TF-IDF Vector Space Model backed by scikit-learn TfidfTransformer & SciPy CSC."""

from __future__ import annotations

from collections import Counter

import numpy as np
from scipy.sparse import csc_matrix, csr_matrix
from sklearn.feature_extraction.text import TfidfTransformer

from indexing.base import BaseIndex
from preprocessing.term_selector import TermSelector
from retrieval._ranking import RankedResult, build_tf_csc, select_top_k_results
from retrieval.query_processor import QueryProcessor


class TfidfRetriever:
    """TF-IDF + Cosine Similarity retriever consuming any BaseIndex (II or PII)."""

    def __init__(self, index: BaseIndex, selector: TermSelector) -> None:
        self.index = index
        self.selector = selector
        self.qp = QueryProcessor(selector)
        self.corpus_size = index.corpus_size
        self._transformer = TfidfTransformer(
            norm="l2", use_idf=True, smooth_idf=True, sublinear_tf=False
        )
        tf_csc, self._term_to_col = build_tf_csc(index)
        if tf_csc is not None:
            self._normed_csc: csc_matrix | None = self._transformer.fit_transform(tf_csc).tocsc()
        else:
            self._normed_csc = None

    def search(
        self,
        query: str,
        top_k: int = 100,
        explain: bool = False,
    ) -> list[RankedResult]:
        """Rank documents by cosine similarity of TF-IDF vectors."""
        if self._normed_csc is None or self.corpus_size == 0:
            return []
        q_terms = self.qp.process_terms(query)
        if not q_terms:
            return []

        q_counts = Counter(q_terms)
        q_cols: list[int] = []
        q_terms_kept: list[str] = []
        q_tfs: list[int] = []

        for term, q_tf in q_counts.items():
            col = self._term_to_col.get(term)
            if col is not None:
                q_cols.append(col)
                q_terms_kept.append(term)
                q_tfs.append(q_tf)

        if not q_cols:
            return []

        q_row = csr_matrix(
            (q_tfs, (np.zeros(len(q_cols), dtype=np.int32), q_cols)),
            shape=(1, self._normed_csc.shape[1]),
            dtype=np.float64,
        )
        q_unit = np.asarray(
            self._transformer.transform(q_row)[0, q_cols].toarray(), dtype=np.float64
        ).ravel()
        if not np.any(q_unit):
            return []

        sub = self._normed_csc[:, q_cols]
        scores = np.asarray(sub @ q_unit, dtype=np.float64).ravel()
        return select_top_k_results(
            scores=scores,
            doc_ids=self.index.doc_ids,
            top_k=top_k,
            sub_matrix=sub,
            q_terms=q_terms_kept,
            q_weights=q_unit,
            explain=explain,
        )
