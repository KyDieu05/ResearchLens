"""Boolean (AND/OR) and Positional Phrase Retrieval backed by NumPy array ops."""

from __future__ import annotations

import heapq
from dataclasses import dataclass
from typing import Callable

import numpy as np

from indexing.base import BaseIndex
from indexing.positional_index import PositionalIndex
from preprocessing.term_selector import TermSelector
from retrieval.query_processor import BooleanASTNode, QueryProcessor, parse_boolean_query

_EMPTY_U32 = np.empty(0, dtype=np.uint32)


@dataclass(frozen=True, slots=True)
class PhraseSearchResponse:
    """Structured result for phrase queries, distinguishing II limitation from PII match."""

    supported: bool
    doc_ids: list[str]
    reason: str
    surviving_terms: list[str]
    surviving_offsets: list[int]
    raw_tokens: list[str]
    verified_exact: bool = False


class BooleanRetriever:
    """Deterministic Boolean AND/OR retriever and PII phrase search engine."""

    def __init__(self, index: BaseIndex, selector: TermSelector) -> None:
        self.index = index
        self.selector = selector
        self.qp = QueryProcessor(selector)

    def _eval_term(self, raw_term: str) -> np.ndarray:
        terms = self.qp.process_terms(raw_term)
        if not terms:
            return _EMPTY_U32
        result: np.ndarray | None = None
        for t in terms:
            arr = self.index.postings_arrays(t)
            if arr is None:
                return _EMPTY_U32
            doc_arr = arr[0]
            if result is None:
                result = doc_arr
            else:
                result = np.intersect1d(result, doc_arr, assume_unique=True)
            if len(result) == 0:
                return _EMPTY_U32
        return result if result is not None else _EMPTY_U32

    def _eval_ast(self, node: BooleanASTNode) -> np.ndarray:
        if node.kind == "TERM":
            assert node.value is not None
            return self._eval_term(node.value)
        assert node.left is not None and node.right is not None
        if node.kind == "AND":
            left_arr = self._eval_ast(node.left)
            if len(left_arr) == 0:
                return _EMPTY_U32
            right_arr = self._eval_ast(node.right)
            if len(right_arr) == 0:
                return _EMPTY_U32
            return np.intersect1d(left_arr, right_arr, assume_unique=True)
        left_arr = self._eval_ast(node.left)
        right_arr = self._eval_ast(node.right)
        if len(left_arr) == 0:
            return right_arr
        if len(right_arr) == 0:
            return left_arr
        return np.union1d(left_arr, right_arr)

    def search_boolean(
        self,
        query: str,
        default_operator: str = "AND",
        top_k: int = 100,
    ) -> list[str]:
        """Execute Boolean query and return deterministic doc_id_asc results up to top_k."""
        ast = parse_boolean_query(query, default_operator=default_operator)
        if ast is None:
            return []
        matched_idxs = self._eval_ast(ast)
        if len(matched_idxs) == 0:
            return []
        if top_k > 0 and len(matched_idxs) > top_k * 2:
            return heapq.nsmallest(
                top_k, (self.index.doc_id_at(i) for i in matched_idxs.tolist())
            )
        doc_ids = sorted(self.index.doc_id_at(i) for i in matched_idxs.tolist())
        return doc_ids[:top_k] if top_k > 0 else doc_ids

    def search_phrase(
        self,
        phrase: str,
        top_k: int = 100,
        exact_text_getter: Callable[[str], tuple[str, str]] | None = None,
    ) -> PhraseSearchResponse:
        """Execute exact-offset phrase query on PII; report unsupported on II."""
        terms, offsets, raw_tokens = self.qp.process_phrase(phrase)
        if not isinstance(self.index, PositionalIndex):
            return PhraseSearchResponse(
                supported=False,
                doc_ids=[],
                reason="Inverted Index (II) stores only (doc_id, tf) without term positions and cannot verify word order or adjacency.",
                surviving_terms=terms,
                surviving_offsets=offsets,
                raw_tokens=raw_tokens,
                verified_exact=False,
            )

        if not raw_tokens:
            return PhraseSearchResponse(
                supported=True,
                doc_ids=[],
                reason="Empty phrase query.",
                surviving_terms=[],
                surviving_offsets=[],
                raw_tokens=[],
                verified_exact=True,
            )

        if not terms:
            return PhraseSearchResponse(
                supported=False,
                doc_ids=[],
                reason="All phrase tokens were filtered out by stopword/DF selection; no indexed terms remain to match.",
                surviving_terms=[],
                surviving_offsets=[],
                raw_tokens=raw_tokens,
                verified_exact=False,
            )

        posting_entries = []
        for term in terms:
            entry = self.index.positional_postings(term)
            if entry is None:
                return PhraseSearchResponse(
                    supported=True,
                    doc_ids=[],
                    reason=f"Term {term!r} not in vocabulary.",
                    surviving_terms=terms,
                    surviving_offsets=offsets,
                    raw_tokens=raw_tokens,
                    verified_exact=True,
                )
            posting_entries.append(entry)

        # Intersect doc_idxs using vectorized np.intersect1d
        common_docs = posting_entries[0][0]
        for entry in posting_entries[1:]:
            common_docs = np.intersect1d(common_docs, entry[0], assume_unique=True)
            if len(common_docs) == 0:
                return PhraseSearchResponse(
                    supported=True,
                    doc_ids=[],
                    reason="No document contains all surviving phrase terms.",
                    surviving_terms=terms,
                    surviving_offsets=offsets,
                    raw_tokens=raw_tokens,
                    verified_exact=True,
                )

        if len(terms) == 1:
            candidate_doc_ids = sorted(self.index.doc_id_at(i) for i in common_docs.tolist())
        else:
            # Locate posting row indices for common_docs in each term via np.searchsorted
            term_row_indices = [
                np.searchsorted(entry[0], common_docs) for entry in posting_entries
            ]
            rel_offsets = [off - offsets[0] for off in offsets[1:]]
            candidate_doc_idxs: list[int] = []

            ind0, flat0 = posting_entries[0][2], posting_entries[0][3]
            others = [
                (entry[2], entry[3], rel)
                for entry, rel in zip(posting_entries[1:], rel_offsets)
            ]

            for k, d_idx in enumerate(common_docs.tolist()):
                r0 = int(term_row_indices[0][k])
                pos_set = set(flat0[int(ind0[r0]) : int(ind0[r0 + 1])].tolist())
                for j, (indj, flatj, relj) in enumerate(others, start=1):
                    rj = int(term_row_indices[j][k])
                    pj_list = flatj[int(indj[rj]) : int(indj[rj + 1])].tolist()
                    pos_set.intersection_update(p - relj for p in pj_list)
                    if not pos_set:
                        break
                if pos_set:
                    candidate_doc_idxs.append(d_idx)

            candidate_doc_ids = sorted(self.index.doc_id_at(i) for i in candidate_doc_idxs)

        had_filtered_tokens = len(terms) != len(raw_tokens)
        if had_filtered_tokens and exact_text_getter is not None and candidate_doc_ids:
            verified_ids: list[str] = []
            tok_len = len(raw_tokens)
            for did in candidate_doc_ids:
                title, text = exact_text_getter(did)
                spans = self.selector.tokenizer.tokenize_fields(title, text)
                pos_to_tok = {sp.position: sp.token for sp in spans}
                for sp in spans:
                    if sp.token != raw_tokens[0]:
                        continue
                    if all(pos_to_tok.get(sp.position + k) == raw_tokens[k] for k in range(tok_len)):
                        verified_ids.append(did)
                        break
            result_ids = verified_ids[:top_k] if top_k > 0 else verified_ids
            return PhraseSearchResponse(
                supported=True,
                doc_ids=result_ids,
                reason="Matched via PII relative offsets and verified against normalized document tokens.",
                surviving_terms=terms,
                surviving_offsets=offsets,
                raw_tokens=raw_tokens,
                verified_exact=True,
            )

        result_ids = candidate_doc_ids[:top_k] if top_k > 0 else candidate_doc_ids
        return PhraseSearchResponse(
            supported=True,
            doc_ids=result_ids,
            reason=(
                "Matched via PII exact adjacent positions."
                if not had_filtered_tokens
                else "Matched via PII relative position offsets across filtered tokens (without raw-text verification)."
            ),
            surviving_terms=terms,
            surviving_offsets=offsets,
            raw_tokens=raw_tokens,
            verified_exact=not had_filtered_tokens,
        )
