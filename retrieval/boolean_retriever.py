"""Boolean AND/OR and phrase retrieval over posting lists."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

from indexing.inverted_index import InvertedIndex
from indexing.positional_index import PositionalIndex
from preprocessing.term_selector import TermSelector
from preprocessing.tokenizer import tokenize
from retrieval.query_processor import BooleanASTNode, parse_boolean_query


@dataclass(frozen=True, slots=True)
class PhraseSearchResponse:
    supported: bool
    doc_ids: list[str]
    reason: str
    surviving_terms: list[str]
    surviving_offsets: list[int]
    raw_tokens: list[str]
    verified_exact: bool = False


class BooleanRetriever:
    def __init__(self, index: InvertedIndex, selector: TermSelector) -> None:
        self.index = index
        self.selector = selector

    def _eval_ast(self, node: BooleanASTNode) -> set[str]:
        if node.kind == "TERM":
            assert node.value is not None
            matches = [
                {posting.doc_id for posting in self.index.get_postings(term)}
                for term in self.selector.process_query(node.value)
            ]
            return set.intersection(*matches) if matches else set()
        assert node.left is not None and node.right is not None
        left = self._eval_ast(node.left)
        if node.kind == "AND":
            return left & self._eval_ast(node.right) if left else left
        return left | self._eval_ast(node.right)

    def search_boolean(
        self, query: str, default_operator: str = "AND", top_k: int = 100
    ) -> list[str]:
        ast = parse_boolean_query(query, default_operator=default_operator)
        if ast is None:
            return []
        doc_ids = sorted(self._eval_ast(ast))
        return doc_ids[:top_k] if top_k > 0 else doc_ids

    def search_phrase(
        self,
        phrase: str,
        top_k: int = 100,
        exact_text_getter: Callable[[str], str] | None = None,
    ) -> PhraseSearchResponse:
        """Match shifted T1 offsets and optionally verify removed query tokens."""
        terms, offsets, raw_tokens = self.selector.process_query_with_positions(phrase)
        if not isinstance(self.index, PositionalIndex):
            return PhraseSearchResponse(
                False, [], "Inverted Index (II) stores frequencies only. Phrase search requires PII.",
                terms, offsets, raw_tokens,
            )
        if not raw_tokens:
            return PhraseSearchResponse(True, [], "Empty phrase query.", terms, offsets, raw_tokens)
        if not terms:
            return PhraseSearchResponse(
                False, [], "All phrase tokens were filtered out.", terms, offsets, raw_tokens,
            )

        unique_terms = set(terms)
        by_term = {term: self.index.get_postings(term) for term in unique_terms}
        doc_sets = [{posting.doc_id for posting in postings} for postings in by_term.values()]
        common_docs = set.intersection(*doc_sets)
        positions = {
            term: {posting.doc_id: posting.positions for posting in postings if posting.doc_id in common_docs}
            for term, postings in by_term.items()
        }
        matched = []
        for doc_id in sorted(common_docs):
            starts = [
                {position - offset for position in positions[term][doc_id] if position >= offset}
                for term, offset in zip(terms, offsets)
            ]
            if set.intersection(*starts):
                matched.append(doc_id)

        verified = len(terms) < len(raw_tokens) and exact_text_getter is not None
        if verified:
            width = len(raw_tokens)
            exact_matches = []
            for doc_id in matched:
                tokens = tokenize(exact_text_getter(doc_id))
                if any(tokens[i:i + width] == raw_tokens for i in range(len(tokens) - width + 1)):
                    exact_matches.append(doc_id)
            matched = exact_matches
        return PhraseSearchResponse(
            True,
            matched[:top_k] if top_k > 0 else matched,
            "T1 offsets matched and normalized text verified." if verified
            else "Matched relative positions in the T1 token stream.",
            terms, offsets, raw_tokens, verified_exact=verified,
        )
