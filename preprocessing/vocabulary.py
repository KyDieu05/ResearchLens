"""Fit T1/T2 vocabularies and serialize reproducible term artifacts."""

from __future__ import annotations

import csv
import json
import os
from pathlib import Path
from typing import Any

from ingestion.schema import DatasetBundle
from preprocessing import preprocess_documents, preprocess_queries
from preprocessing.term_selector import (
    calculate_term_statistics,
    select_t1,
    select_terms,
)

VOCABULARY_VERSION = "1.0"
STATISTICS_COLUMNS = [
    "term",
    "tf",
    "df",
    "df_ratio",
    "idf",
    "selected_T1",
    "selected_T2",
]
PREPROCESSING_CONFIG = {
    "tokenizer": "nltk_word_tokenize",
    "lowercase": True,
    "alphabetic_only": True,
    "stopword_removal": True,
    "stopword_language": "english",
    "stemmer": "porter",
}


def _write_json_atomic(data: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = path.with_suffix(path.suffix + ".tmp")
    try:
        with temp_path.open("w", encoding="utf-8", newline="") as file:
            json.dump(
                data,
                file,
                ensure_ascii=False,
                indent=2,
                allow_nan=False,
            )
        os.replace(temp_path, path)
    finally:
        if temp_path.exists():
            temp_path.unlink()


def _write_csv_atomic(
    statistics: list[dict[str, object]],
    path: Path,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = path.with_suffix(path.suffix + ".tmp")
    try:
        with temp_path.open(
            "w",
            encoding="utf-8",
            newline="",
        ) as file:
            writer = csv.DictWriter(
                file,
                fieldnames=STATISTICS_COLUMNS,
                extrasaction="ignore",
                lineterminator="\n",
            )
            writer.writeheader()
            for row in statistics:
                writer.writerow({
                    key: (
                        str(row[key]).lower()
                        if key in {"selected_T1", "selected_T2"}
                        else row[key]
                    )
                    for key in STATISTICS_COLUMNS
                })
        os.replace(temp_path, path)
    finally:
        if temp_path.exists():
            temp_path.unlink()


def _write_document_tokens_atomic(
    document_tokens: dict[str, list[str]],
    path: Path,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = path.with_suffix(path.suffix + ".tmp")
    try:
        with temp_path.open("w", encoding="utf-8", newline="") as file:
            for doc_id, tokens in document_tokens.items():
                file.write(json.dumps(
                    {"doc_id": doc_id, "tokens": tokens},
                    ensure_ascii=False,
                    allow_nan=False,
                ))
                file.write("\n")
        os.replace(temp_path, path)
    finally:
        if temp_path.exists():
            temp_path.unlink()


def save_vocabulary(
    dataset_name: str,
    configuration_name: str,
    vocabulary: set[str],
    statistics: list[dict[str, object]],
    output_dir: str | Path,
    min_df: int | None = None,
    max_df_ratio: float | None = None,
) -> dict[str, Path]:
    """Save vocabulary JSON and an all-T1 term statistics CSV."""
    base_dir = Path(output_dir) / configuration_name
    base_dir.mkdir(parents=True, exist_ok=True)

    metadata: dict[str, Any] = {
        "dataset_name": dataset_name,
        "vocabulary_version": VOCABULARY_VERSION,
        "configuration_name": configuration_name,
        "vocabulary_size": len(vocabulary),
        "preprocessing": dict(PREPROCESSING_CONFIG),
        "terms": sorted(vocabulary),
    }
    if configuration_name == "T2":
        metadata["t2_parameters"] = {
            "min_df": min_df,
            "max_df_ratio": max_df_ratio,
        }

    vocabulary_path = base_dir / "vocabulary.json"
    statistics_path = base_dir / "term_statistics.csv"
    _write_json_atomic(metadata, vocabulary_path)
    _write_csv_atomic(statistics, statistics_path)
    return {
        "vocabulary": vocabulary_path,
        "term_statistics": statistics_path,
    }


def process_dataset(
    bundle: DatasetBundle,
    output_dir: str | Path,
    min_df: int = 2,
    max_df_ratio: float = 0.85,
    document_tokens_path: str | Path | None = None,
) -> dict[str, Any]:
    """Preprocess documents/queries and save tokens, vocabularies, and stats.

    The token artifact is JSONL with one ``{"doc_id", "tokens"}`` record per
    document. Pass its path explicitly when vocabulary and processed data are
    stored in separate directories.
    """
    document_tokens = preprocess_documents(bundle.documents)
    t1 = select_t1(document_tokens)
    t2 = select_terms(
        document_tokens,
        min_df=min_df,
        max_df_ratio=max_df_ratio,
    )
    statistics = calculate_term_statistics(document_tokens, t1, t2)

    base_dir = Path(output_dir)
    base_dir.mkdir(parents=True, exist_ok=True)
    tokens_path = (
        Path(document_tokens_path)
        if document_tokens_path is not None
        else base_dir / "document_tokens.jsonl"
    )
    _write_document_tokens_atomic(document_tokens, tokens_path)
    t1_paths = save_vocabulary(
        bundle.name,
        "T1",
        t1,
        statistics,
        base_dir,
    )
    t2_paths = save_vocabulary(
        bundle.name,
        "T2",
        t2,
        statistics,
        base_dir,
        min_df=min_df,
        max_df_ratio=max_df_ratio,
    )

    return {
        "document_tokens": document_tokens,
        "query_tokens_t1": preprocess_queries(bundle.queries),
        "query_tokens_t2": preprocess_queries(bundle.queries, t2),
        "vocabulary_t1": t1,
        "vocabulary_t2": t2,
        "statistics": statistics,
        "empty_document_count": sum(
            1 for document in bundle.documents
            if not document.text or not document.text.strip()
        ),
        "paths": {
            "T1": t1_paths,
            "T2": t2_paths,
            "document_tokens": tokens_path,
        },
    }
