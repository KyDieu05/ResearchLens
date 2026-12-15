"""Index persistence, cache validation, and resource measurement."""

from __future__ import annotations

import json
import pickle
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import psutil

from indexing.base import BaseIndex, IndexMetadata
from indexing.inverted_index import InvertedIndex
from indexing.positional_index import PositionalIndex
from ingestion.schema import Document
from preprocessing.term_selector import ProcessedDocument, TermSelectionStats, TermSelector


@dataclass
class IndexBundle:
    """Loaded or freshly built index paired with its TermSelector and metadata."""

    index: BaseIndex
    selector: TermSelector
    metadata: IndexMetadata
    serialized_bytes: int
    load_time_sec: float


def get_rss_mb() -> float:
    """Return current process RSS memory in MiB."""
    return psutil.Process().memory_info().rss / (1024.0 * 1024.0)


def _selector_path(indexes_dir: Path, dataset: str, term_strategy: str) -> Path:
    return indexes_dir / dataset / term_strategy.upper() / "term_selector.pkl"


def _index_dir(indexes_dir: Path, dataset: str, term_strategy: str, index_type: str) -> Path:
    return indexes_dir / dataset / term_strategy.upper() / index_type.upper()


def prepare_corpus_terms(
    dataset: str,
    term_strategy: str,
    documents: Sequence[Document],
    min_df: int = 1,
    max_df_ratio: float = 1.0,
    stopword_source: str = "nltk_english",
    indexes_dir: Path | str | None = None,
) -> tuple[list[ProcessedDocument], TermSelector, TermSelectionStats]:
    """Run T1/T2 term selection on corpus documents and optionally persist TermSelector."""
    selector = TermSelector(
        strategy=term_strategy,
        min_df=min_df,
        max_df_ratio=max_df_ratio,
        stopword_source=stopword_source,
    )
    processed_docs, stats = selector.fit_transform(documents)
    if indexes_dir is not None:
        sel_path = _selector_path(Path(indexes_dir), dataset, term_strategy)
        sel_path.parent.mkdir(parents=True, exist_ok=True)
        with sel_path.open("wb") as f:
            pickle.dump(selector, f, protocol=pickle.HIGHEST_PROTOCOL)
    return processed_docs, selector, stats


def build_and_save_index(
    dataset: str,
    term_strategy: str,
    index_type: str,
    processed_docs: Sequence[ProcessedDocument],
    selector: TermSelector,
    corpus_fingerprint: str,
    config: dict[str, Any],
    indexes_dir: Path | str,
    schema_version: str = "2.0",
) -> IndexBundle:
    """Build II or PII from preprocessed docs, save to disk, and measure build metrics."""
    idx_type = index_type.upper()
    if idx_type not in {"II", "PII"}:
        raise ValueError(f"Unsupported index_type: {index_type}")

    t0 = time.perf_counter()
    if idx_type == "II":
        index: BaseIndex = InvertedIndex.build(processed_docs)
    else:
        index = PositionalIndex.build(processed_docs)
    build_time = time.perf_counter() - t0

    total_postings = sum(index.df(t) for t in index.terms())
    metadata = IndexMetadata(
        schema_version=schema_version,
        index_type=idx_type,
        dataset=dataset,
        term_strategy=term_strategy.upper(),
        corpus_fingerprint=corpus_fingerprint,
        config=config,
        corpus_size=index.corpus_size,
        vocabulary_size=index.vocabulary_size,
        total_postings=total_postings,
        avg_doc_length=index.avg_doc_length,
        build_time_sec=build_time,
    )

    base = Path(indexes_dir)
    sel_path = _selector_path(base, dataset, term_strategy)
    sel_path.parent.mkdir(parents=True, exist_ok=True)
    if not sel_path.exists():
        with sel_path.open("wb") as f:
            pickle.dump(selector, f, protocol=pickle.HIGHEST_PROTOCOL)

    target_dir = _index_dir(base, dataset, term_strategy, idx_type)
    target_dir.mkdir(parents=True, exist_ok=True)
    meta_path = target_dir / "meta.json"
    pkl_path = target_dir / "index.pkl"

    meta_path.write_text(
        json.dumps(metadata.to_dict(), indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    with pkl_path.open("wb") as f:
        pickle.dump(index, f, protocol=pickle.HIGHEST_PROTOCOL)

    serialized_bytes = meta_path.stat().st_size + pkl_path.stat().st_size
    return IndexBundle(
        index=index,
        selector=selector,
        metadata=metadata,
        serialized_bytes=serialized_bytes,
        load_time_sec=0.0,
    )


def load_index(
    dataset: str,
    term_strategy: str,
    index_type: str,
    indexes_dir: Path | str,
    expected_fingerprint: str | None = None,
    expected_config: dict[str, Any] | None = None,
    expected_schema_version: str = "2.0",
) -> IndexBundle:
    """Load persisted index + TermSelector and validate fingerprint/config."""
    base = Path(indexes_dir)
    idx_type = index_type.upper()
    strat = term_strategy.upper()
    sel_path = _selector_path(base, dataset, strat)
    target_dir = _index_dir(base, dataset, strat, idx_type)
    meta_path = target_dir / "meta.json"
    pkl_path = target_dir / "index.pkl"

    if not meta_path.exists() or not pkl_path.exists() or not sel_path.exists():
        raise FileNotFoundError(
            f"Missing persisted index artifacts for {dataset}/{strat}/{idx_type} in {target_dir}"
        )

    meta_dict = json.loads(meta_path.read_text(encoding="utf-8"))
    if meta_dict.get("schema_version") != expected_schema_version:
        raise ValueError(
            f"Index schema mismatch: expected {expected_schema_version}, got {meta_dict.get('schema_version')}"
        )
    if expected_fingerprint is not None and meta_dict.get("corpus_fingerprint") != expected_fingerprint:
        raise ValueError(
            f"Corpus fingerprint mismatch for {dataset}/{strat}/{idx_type}: cache is stale"
        )
    if expected_config is not None and meta_dict.get("config") != expected_config:
        raise ValueError(
            f"Config mismatch for {dataset}/{strat}/{idx_type}: cache is stale"
        )

    t0 = time.perf_counter()
    with sel_path.open("rb") as f:
        selector: TermSelector = pickle.load(f)
    with pkl_path.open("rb") as f:
        index: BaseIndex = pickle.load(f)
    load_time = time.perf_counter() - t0

    metadata = IndexMetadata(**meta_dict)
    serialized_bytes = meta_path.stat().st_size + pkl_path.stat().st_size
    return IndexBundle(
        index=index,
        selector=selector,
        metadata=metadata,
        serialized_bytes=serialized_bytes,
        load_time_sec=load_time,
    )
