"""Okapi BM25 probabilistic retrieval model backed by vectorized SciPy CSC matrix."""

from __future__ import annotations

from collections import Counter

import numpy as np
from scipy.sparse import csc_matrix

from indexing.inverted_index import InvertedIndex
from preprocessing.term_selector import TermSelector
from retrieval._ranking import RankedResult, build_tf_csc, select_top_k_results


class BM25Retriever:
    """BM25 retriever consuming any InvertedIndex (II or PII)."""

    def __init__(
        self,
        index: InvertedIndex,
        selector: TermSelector,
        k1: float = 1.2,
        b: float = 0.75,
        unique_query_terms: bool = True,
    ) -> None:
        if k1 < 0.0:
            raise ValueError("k1 must be >= 0")
        if not (0.0 <= b <= 1.0):
            raise ValueError("b must be in [0, 1]")

        self.index = index
        self.selector = selector
        self.k1 = k1
        self.b = b
        self.unique_query_terms = unique_query_terms
        self.corpus_size = index.document_count
        self.doc_ids = sorted(index.document_lengths)
        self.avgdl = index.average_document_length
        self._term_to_col: dict[str, int] = {}
        self._bm25_csc: csc_matrix | None = None
        self._build_bm25_matrix()

    def _build_bm25_matrix(self) -> None:
        if self.corpus_size == 0 or self.avgdl <= 0.0:
            return
        tf_csc, self._term_to_col = build_tf_csc(self.index, self.doc_ids)
        if tf_csc is None:
            return

        n = self.corpus_size
        k1 = self.k1
        dl = np.array([self.index.document_lengths[doc_id] for doc_id in self.doc_ids], dtype=np.float64)
        norm_dl = 1.0 - self.b + self.b * (dl / self.avgdl)

        indptr = tf_csc.indptr
        indices = tf_csc.indices
        data = tf_csc.data
        df_per_col = np.diff(indptr)
        with np.errstate(divide="ignore", invalid="ignore"):
            idf_per_col = np.where(
                df_per_col > 0,
                np.log(1.0 + (n - df_per_col + 0.5) / (df_per_col + 0.5)),
                0.0,
            )

        # Chunked in-place scaling avoids allocating full-nnz np.repeat / temporary buffers
        chunk_cols = 4096
        num_cols = len(df_per_col)
        for c_start in range(0, num_cols, chunk_cols):
            c_end = min(c_start + chunk_cols, num_cols)
            nz_start = int(indptr[c_start])
            nz_end = int(indptr[c_end])
            if nz_start == nz_end:
                continue
            chunk_idf = np.repeat(idf_per_col[c_start:c_end], df_per_col[c_start:c_end])
            tf_slice = data[nz_start:nz_end]
            dl_slice = norm_dl[indices[nz_start:nz_end]]
            tf_slice *= (chunk_idf * (k1 + 1.0)) / (tf_slice + k1 * dl_slice)

        self._bm25_csc = tf_csc

    def search(
        self,
        query: str,
        top_k: int = 100,
        explain: bool = False,
    ) -> list[RankedResult]:
        """Rank documents using Okapi BM25."""
        if self._bm25_csc is None or self.corpus_size == 0 or self.avgdl <= 0.0:
            return []

        q_terms = self.selector.process_query(query)
        if not q_terms:
            return []

        term_weights = (
            {t: 1.0 for t in dict.fromkeys(q_terms)}
            if self.unique_query_terms
            else {t: float(c) for t, c in Counter(q_terms).items()}
        )

        q_cols: list[int] = []
        q_terms_kept: list[str] = []
        q_mults_list: list[float] = []
        for term, mult in term_weights.items():
            col = self._term_to_col.get(term)
            if col is not None:
                q_cols.append(col)
                q_terms_kept.append(term)
                q_mults_list.append(mult)

        if not q_cols:
            return []

        sub = self._bm25_csc[:, q_cols]
        q_mults = np.asarray(q_mults_list, dtype=np.float64)
        scores = (
            np.asarray(sub.sum(axis=1), dtype=np.float64).ravel()
            if self.unique_query_terms
            else np.asarray(sub @ q_mults, dtype=np.float64).ravel()
        )
        return select_top_k_results(
            scores=scores,
            doc_ids=self.doc_ids,
            top_k=top_k,
            sub_matrix=sub,
            q_terms=q_terms_kept,
            q_weights=q_mults,
            explain=explain,
        )
