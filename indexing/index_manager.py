"""Manage experiment indexes and restore their fitted query preprocessing."""

from __future__ import annotations

import threading
import time
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import psutil

from indexing.index_storage import INDEX_FILES, load_index as read_index, save_index
from indexing.inverted_index import InvertedIndex
from indexing.positional_index import PositionalIndex
from ingestion.schema import Document
from preprocessing.term_selector import TermSelectionStats, TermSelector

# Serialize publication of an artifact set within the process. Separate CLI
# builds should use distinct output roots if they need to run concurrently.
_storage_lock = threading.Lock()


@dataclass
class IndexBundle:
    index: InvertedIndex
    selector: TermSelector
    serialized_bytes: int
    build_time_sec: float
    load_time_sec: float = 0.0


def get_rss_mb() -> float:
    return psutil.Process().memory_info().rss / (1024.0 * 1024.0)


def prepare_corpus_terms(
    term_strategy: str,
    documents: Sequence[Document],
) -> tuple[dict[str, list[str]], TermSelector, TermSelectionStats]:
    selector = TermSelector(term_strategy)
    document_tokens, stats = selector.fit_transform(documents)
    return document_tokens, selector, stats


def build_and_save_index(
    dataset: str,
    term_strategy: str,
    index_type: str,
    processed_docs: Mapping[str, list[str]],
    selector: TermSelector,
    corpus_fingerprint: str,
    indexes_dir: Path | str,
) -> IndexBundle:
    """Build II or PII and save postings with the statistics needed for token traces."""
    strat, idx_type = term_strategy.upper(), index_type.upper()
    if idx_type not in {"II", "PII"}:
        raise ValueError(f"Unsupported index type: {index_type}")
    if selector.strategy != strat or selector.vocabulary is None:
        raise ValueError("Index requires a fitted selector for the requested strategy")
    index = PositionalIndex() if idx_type == "PII" else InvertedIndex()
    started = time.perf_counter()
    index.build(processed_docs, selector.vocabulary if strat == "T2" else None)
    elapsed = time.perf_counter() - started

    target = Path(indexes_dir) / dataset / strat / idx_type
    with _storage_lock:
        save_index(index, target, {
            "dataset": dataset,
            "term_selection": strat,
            "index_type": idx_type,
            "corpus_fingerprint": corpus_fingerprint,
            "t2_parameters": {"min_df": selector.min_df, "max_df_ratio": selector.max_df_ratio},
            "build_time_sec": elapsed,
            "raw_df": dict(sorted(selector.raw_df.items())),
            "t1_df": dict(sorted(selector.t1_df.items())),
        })
        size = sum((target / name).stat().st_size for name in INDEX_FILES)
    return IndexBundle(index, selector, size, elapsed)


def load_index(
    dataset: str,
    term_strategy: str,
    index_type: str,
    indexes_dir: Path | str,
    expected_fingerprint: str | None = None,
) -> IndexBundle:
    """Load JSONL postings, validating identity, statistics, and an optional corpus hash."""
    strat, idx_type = term_strategy.upper(), index_type.upper()
    target = Path(indexes_dir) / dataset / strat / idx_type
    started = time.perf_counter()
    with _storage_lock:
        index = read_index(target)
        size = sum((target / name).stat().st_size for name in INDEX_FILES)
    meta = index.metadata
    if (meta["dataset"], meta["term_selection"], meta["index_type"]) != (dataset, strat, idx_type):
        raise ValueError(f"Index identity mismatch in {target}")
    if expected_fingerprint is not None and meta.get("corpus_fingerprint") != expected_fingerprint:
        raise ValueError(f"Corpus fingerprint mismatch for {dataset}/{strat}/{idx_type}")
    selector = TermSelector(strat, **meta["t2_parameters"])
    selector.corpus_size = index.document_count
    selector.raw_df = Counter(meta["raw_df"])
    selector.t1_df = Counter(meta["t1_df"])
    selector.vocabulary = set(index.inverted_index)
    return IndexBundle(index, selector, size, meta["build_time_sec"], time.perf_counter() - started)
