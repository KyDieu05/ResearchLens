"""Retrieve documents using merge-based Boolean query semantics."""

from collections.abc import Sequence
import heapq
from typing import Protocol

from indexing.postings import Posting


class PostingIndex(Protocol):
    """Index operations required by Boolean retrieval."""

    def get_postings(self, term: str) -> list[Posting]: ...

    def get_df(self, term: str) -> int: ...


def _intersect(
    left: Sequence[Posting],
    right: Sequence[Posting],
) -> list[Posting]:
    """Intersect two doc-ID-sorted posting lists in O(len(left) + len(right))."""
    result: list[Posting] = []
    left_index = 0
    right_index = 0
    while left_index < len(left) and right_index < len(right):
        left_doc = left[left_index].doc_id
        right_doc = right[right_index].doc_id
        if left_doc == right_doc:
            result.append(left[left_index])
            left_index += 1
            right_index += 1
        elif left_doc < right_doc:
            left_index += 1
        else:
            right_index += 1
    return result


def _union(
    left: Sequence[Posting],
    right: Sequence[Posting],
) -> list[Posting]:
    """Union two doc-ID-sorted posting lists in O(len(left) + len(right))."""
    result: list[Posting] = []
    left_index = 0
    right_index = 0
    while left_index < len(left) and right_index < len(right):
        left_posting = left[left_index]
        right_posting = right[right_index]
        if left_posting.doc_id == right_posting.doc_id:
            result.append(left_posting)
            left_index += 1
            right_index += 1
        elif left_posting.doc_id < right_posting.doc_id:
            result.append(left_posting)
            left_index += 1
        else:
            result.append(right_posting)
            right_index += 1
    result.extend(left[left_index:])
    result.extend(right[right_index:])
    return result


class BooleanRetriever:
    """Run AND/OR queries over an index exposing ``get_postings``.

    AND terms are intersected in increasing document-frequency order, which
    starts with the most selective list and limits intermediate results.
    OR uses a shortest-lists-first merge tree to avoid repeatedly rescanning a
    large accumulated union. Each two-list merge is linear in its input sizes;
    for k OR lists, the merge tree takes O(S log k) time in the worst case,
    where S is the total number of input postings.
    """

    def __init__(self, index: PostingIndex) -> None:
        self.index = index

    def and_query(self, terms: list[str]) -> list[str]:
        """Return documents containing every unique term.

        Each two-list intersection is O(|P1| + |P2|). For multiple terms,
        increasing-DF order keeps intermediate intersections no larger than
        the rarest initial list.
        """
        unique_terms = sorted(set(terms))
        if not unique_terms:
            return []

        posting_lists = [
            (self.index.get_df(term), term, self.index.get_postings(term))
            for term in unique_terms
        ]
        if any(not postings for _, _, postings in posting_lists):
            return []

        posting_lists.sort(key=lambda item: (item[0], item[1]))
        matches = posting_lists[0][2]
        for _, _, postings in posting_lists[1:]:
            matches = _intersect(matches, postings)
            if not matches:
                return []
        return [posting.doc_id for posting in matches]

    def or_query(self, terms: list[str]) -> list[str]:
        """Return documents containing any unique term."""
        unique_terms = sorted(set(terms))
        if not unique_terms:
            return []

        posting_lists = [
            self.index.get_postings(term)
            for term in unique_terms
        ]
        posting_lists = [postings for postings in posting_lists if postings]
        if not posting_lists:
            return []

        merge_queue: list[tuple[int, int, list[Posting]]] = []
        for sequence, postings in enumerate(posting_lists):
            heapq.heappush(merge_queue, (len(postings), sequence, postings))
        sequence = len(merge_queue)
        while len(merge_queue) > 1:
            _, _, left = heapq.heappop(merge_queue)
            _, _, right = heapq.heappop(merge_queue)
            merged = _union(left, right)
            heapq.heappush(merge_queue, (len(merged), sequence, merged))
            sequence += 1
        return [posting.doc_id for posting in merge_queue[0][2]]