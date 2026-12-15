"""Shared base index implementation and metadata definitions for II and PII."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np


@dataclass
class IndexMetadata:
    """Metadata persisted alongside each index for provenance and cache validation."""

    schema_version: str
    index_type: str  # "II" or "PII"
    dataset: str
    term_strategy: str  # "T1" or "T2"
    corpus_fingerprint: str
    config: dict[str, Any]
    corpus_size: int
    vocabulary_size: int
    total_postings: int
    avg_doc_length: float
    build_time_sec: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class BaseIndex:
    """Common concrete base class consumed by Boolean, TF-IDF, and BM25 retrievers."""

    index_type: str = ""

    def __init__(
        self,
        doc_ids: list[str],
        doc_lengths: np.ndarray,
        postings_map: dict[str, tuple[Any, ...]],
    ) -> None:
        self._doc_ids = doc_ids
        self._doc_id_to_idx = {did: i for i, did in enumerate(doc_ids)}
        self._doc_lengths = np.asarray(doc_lengths, dtype=np.uint32)
        self._postings = postings_map
        self._corpus_size = len(doc_ids)
        self._avg_doc_length = (
            float(self._doc_lengths.mean()) if self._corpus_size > 0 else 0.0
        )

    @property
    def corpus_size(self) -> int:
        return self._corpus_size

    @property
    def avg_doc_length(self) -> float:
        return self._avg_doc_length

    @property
    def vocabulary_size(self) -> int:
        return len(self._postings)

    @property
    def doc_ids(self) -> list[str]:
        return self._doc_ids

    def doc_id_at(self, doc_idx: int) -> str:
        return self._doc_ids[doc_idx]

    def doc_index(self, doc_id: str) -> int | None:
        return self._doc_id_to_idx.get(doc_id)

    def doc_length(self, doc_id: str) -> int:
        idx = self._doc_id_to_idx.get(doc_id)
        return int(self._doc_lengths[idx]) if idx is not None else 0

    def doc_length_at(self, doc_idx: int) -> int:
        return int(self._doc_lengths[doc_idx])

    def doc_lengths_array(self) -> np.ndarray:
        return self._doc_lengths

    def df(self, term: str) -> int:
        entry = self._postings.get(term)
        return int(len(entry[0])) if entry is not None else 0

    def terms(self) -> list[str]:
        return list(self._postings.keys())

    def postings(self, term: str) -> list[tuple[str, int]]:
        entry = self._postings.get(term)
        if entry is None:
            return []
        return [(self._doc_ids[d], tf) for d, tf in zip(entry[0].tolist(), entry[1].tolist())]

    def postings_arrays(self, term: str) -> tuple[np.ndarray, np.ndarray] | None:
        entry = self._postings.get(term)
        return (entry[0], entry[1]) if entry is not None else None
