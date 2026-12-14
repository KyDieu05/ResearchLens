"""Atomic persistence for inverted and positional inverted indexes."""

from __future__ import annotations

import json
import math
import os
from collections.abc import Callable, Iterable, Mapping
from pathlib import Path
from typing import Any

from indexing.inverted_index import InvertedIndex
from indexing.positional_index import PositionalIndex
from indexing.postings import Posting

INDEX_FORMAT_VERSION = "1.0"
IDF_FORMULA = "log((N + 1) / (DF + 1)) + 1"
_INDEX_FILES = (
    "postings.jsonl",
    "term_stats.json",
    "document_stats.json",
    "metadata.json",
)


def _write_atomic(path: Path, writer: Callable[[Any], None]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_suffix(path.suffix + ".tmp")
    try:
        with temporary_path.open("w", encoding="utf-8", newline="") as file:
            writer(file)
        os.replace(temporary_path, path)
    finally:
        if temporary_path.exists():
            temporary_path.unlink()


def _write_json_array(file: Any, rows: Iterable[dict[str, object]]) -> None:
    file.write("[")
    first = True
    for row in rows:
        if not first:
            file.write(",")
        file.write("\n")
        file.write(json.dumps(row, ensure_ascii=False, allow_nan=False))
        first = False
    if not first:
        file.write("\n")
    file.write("]\n")


def _index_type(index: InvertedIndex) -> str:
    if isinstance(index, PositionalIndex):
        return "PII"
    if isinstance(index, InvertedIndex):
        return "II"
    raise TypeError("index must be an InvertedIndex or PositionalIndex")


def save_index(
    index: InvertedIndex,
    output_dir: str | Path,
    metadata: Mapping[str, object],
) -> Path:
    """Persist an index, writing metadata last as the artifact-set marker."""
    index_type = _index_type(index)
    if not isinstance(metadata, Mapping):
        raise TypeError("metadata must be a mapping")

    saved_metadata = dict(metadata)
    dataset = saved_metadata.get("dataset")
    term_selection = saved_metadata.get("term_selection")
    if not isinstance(dataset, str) or not dataset:
        raise ValueError("metadata.dataset must be a non-empty string")
    if term_selection not in {"T1", "T2"}:
        raise ValueError("metadata.term_selection must be 'T1' or 'T2'")
    if saved_metadata.get("index_type") != index_type:
        raise ValueError(
            f"metadata.index_type must be {index_type!r} for this index"
        )
    if term_selection == "T2" and not isinstance(
        saved_metadata.get("t2_parameters"), Mapping
    ):
        raise ValueError("T2 metadata must include t2_parameters")

    total_postings = sum(
        len(postings) for postings in index.inverted_index.values()
    )
    saved_metadata.update({
        "document_count": index.document_count,
        "vocabulary_size": index.vocabulary_size,
        "total_terms": index.total_terms,
        "total_postings": total_postings,
        "average_document_length": index.average_document_length,
        "idf_formula": IDF_FORMULA,
        "index_format_version": INDEX_FORMAT_VERSION,
    })
    directory = Path(output_dir)
    directory.mkdir(parents=True, exist_ok=True)

    def write_postings(file: Any) -> None:
        for term in sorted(index.inverted_index):
            for posting in index.inverted_index[term]:
                row: dict[str, object] = {
                    "term": term,
                    "doc_id": posting.doc_id,
                    "tf": posting.tf,
                }
                if index_type == "PII":
                    row["positions"] = posting.positions
                json.dump(row, file, ensure_ascii=False, allow_nan=False)
                file.write("\n")

    def term_statistics() -> Iterable[dict[str, object]]:
        for term in sorted(index.inverted_index):
            yield {
                "term": term,
                "df": index.get_df(term),
                "total_tf": index.term_frequencies[term],
                "idf": index.get_idf(term),
            }

    def document_statistics() -> Iterable[dict[str, object]]:
        for doc_id in sorted(index.document_lengths):
            length = index.document_lengths[doc_id]
            yield {
                "doc_id": doc_id,
                "doc_length": length,
                "is_empty": length == 0,
            }

    _write_atomic(directory / "postings.jsonl", write_postings)
    _write_atomic(
        directory / "term_stats.json",
        lambda file: _write_json_array(file, term_statistics()),
    )
    _write_atomic(
        directory / "document_stats.json",
        lambda file: _write_json_array(file, document_statistics()),
    )
    _write_atomic(
        directory / "metadata.json",
        lambda file: json.dump(
            saved_metadata,
            file,
            ensure_ascii=False,
            indent=2,
            allow_nan=False,
        ),
    )
    return directory


def _load_json(path: Path) -> Any:
    try:
        with path.open("r", encoding="utf-8") as file:
            return json.load(file)
    except json.JSONDecodeError as error:
        raise ValueError(f"Invalid JSON in {path}: {error}") from error
    except UnicodeDecodeError as error:
        raise ValueError(f"Invalid UTF-8 in {path}: {error}") from error


def _require_int(value: object, field: str, path: Path) -> int:
    if type(value) is not int or value < 0:
        raise ValueError(f"{path}: {field} must be a non-negative integer")
    return value


def _validate_metadata(metadata: object, path: Path) -> dict[str, Any]:
    if not isinstance(metadata, dict):
        raise ValueError(f"{path}: expected a JSON object")
    if metadata.get("index_format_version") != INDEX_FORMAT_VERSION:
        raise ValueError(
            f"{path}: unsupported index format version "
            f"{metadata.get('index_format_version')!r}; "
            f"expected {INDEX_FORMAT_VERSION!r}"
        )
    if not isinstance(metadata.get("dataset"), str) or not metadata["dataset"]:
        raise ValueError(f"{path}: dataset must be a non-empty string")
    if metadata.get("term_selection") not in {"T1", "T2"}:
        raise ValueError(f"{path}: invalid term_selection")
    if metadata.get("index_type") not in {"II", "PII"}:
        raise ValueError(f"{path}: invalid index_type")
    if metadata.get("term_selection") == "T2" and not isinstance(
        metadata.get("t2_parameters"), dict
    ):
        raise ValueError(f"{path}: T2 metadata must include t2_parameters")
    if metadata.get("idf_formula") != IDF_FORMULA:
        raise ValueError(f"{path}: unsupported or missing IDF formula")
    for key in (
        "document_count",
        "vocabulary_size",
        "total_terms",
        "total_postings",
    ):
        _require_int(metadata.get(key), key, path)
    average = metadata.get("average_document_length")
    if type(average) not in {int, float} or not math.isfinite(average):
        raise ValueError(
            f"{path}: average_document_length must be a finite number"
        )
    return metadata


def _read_document_stats(path: Path) -> dict[str, int]:
    rows = _load_json(path)
    if not isinstance(rows, list):
        raise ValueError(f"{path}: expected a JSON array")
    document_lengths: dict[str, int] = {}
    previous_id: str | None = None
    for row in rows:
        if not isinstance(row, dict) or set(row) != {
            "doc_id",
            "doc_length",
            "is_empty",
        }:
            raise ValueError(f"{path}: invalid document statistics row")
        doc_id = row["doc_id"]
        if not isinstance(doc_id, str):
            raise ValueError(f"{path}: doc_id must be a string")
        if doc_id in document_lengths:
            raise ValueError(f"{path}: duplicate document ID {doc_id!r}")
        if previous_id is not None and doc_id < previous_id:
            raise ValueError(f"{path}: document rows are not sorted")
        previous_id = doc_id
        length = _require_int(row["doc_length"], "doc_length", path)
        if type(row["is_empty"]) is not bool or row["is_empty"] != (length == 0):
            raise ValueError(f"{path}: inconsistent is_empty for {doc_id!r}")
        document_lengths[doc_id] = length
    return document_lengths


def _read_term_stats(path: Path) -> dict[str, dict[str, object]]:
    rows = _load_json(path)
    if not isinstance(rows, list):
        raise ValueError(f"{path}: expected a JSON array")
    term_stats: dict[str, dict[str, object]] = {}
    previous_term: str | None = None
    for row in rows:
        if not isinstance(row, dict) or set(row) != {
            "term",
            "df",
            "total_tf",
            "idf",
        }:
            raise ValueError(f"{path}: invalid term statistics row")
        term = row["term"]
        if not isinstance(term, str):
            raise ValueError(f"{path}: term must be a string")
        if term in term_stats:
            raise ValueError(f"{path}: duplicate term {term!r}")
        if previous_term is not None and term < previous_term:
            raise ValueError(f"{path}: term rows are not sorted")
        previous_term = term
        _require_int(row["df"], "df", path)
        _require_int(row["total_tf"], "total_tf", path)
        idf = row["idf"]
        if type(idf) not in {int, float} or not math.isfinite(idf):
            raise ValueError(f"{path}: idf must be a finite number")
        term_stats[term] = row
    return term_stats


def load_index(input_dir: str | Path) -> InvertedIndex:
    """Load and validate a persisted II or PII artifact set."""
    directory = Path(input_dir)
    paths = {name: directory / name for name in _INDEX_FILES}
    paths["document_stats.json"] = directory / "document_stats.json"
    for path in paths.values():
        if not path.is_file():
            raise FileNotFoundError(f"Required index file not found: {path}")

    metadata = _validate_metadata(
        _load_json(paths["metadata.json"]),
        paths["metadata.json"],
    )
    positional = metadata["index_type"] == "PII"
    index: InvertedIndex = PositionalIndex() if positional else InvertedIndex()
    index.document_lengths = _read_document_stats(paths["document_stats.json"])
    term_stats = _read_term_stats(paths["term_stats.json"])
    expected_terms = iter(sorted(term_stats))
    expected_term = next(expected_terms, None)
    previous_term: str | None = None
    previous_doc_id: str | None = None
    total_postings = 0

    try:
        with paths["postings.jsonl"].open("r", encoding="utf-8") as file:
            for line_number, line in enumerate(file, start=1):
                if not line.strip():
                    continue
                try:
                    row = json.loads(line)
                except json.JSONDecodeError as error:
                    raise ValueError(
                        f"Invalid JSON at {paths['postings.jsonl']}, "
                        f"line {line_number}: {error}"
                    ) from error
                expected_fields = (
                    {"term", "doc_id", "tf", "positions"}
                    if positional
                    else {"term", "doc_id", "tf"}
                )
                if not isinstance(row, dict) or set(row) != expected_fields:
                    raise ValueError(
                        f"{paths['postings.jsonl']}, line {line_number}: "
                        "invalid posting fields"
                    )
                term = row["term"]
                if not isinstance(term, str) or not term:
                    raise ValueError(
                        f"{paths['postings.jsonl']}, line {line_number}: "
                        "term must be a non-empty string"
                    )
                if term != previous_term:
                    if previous_term is not None and term < previous_term:
                        raise ValueError(
                            f"{paths['postings.jsonl']}: terms are not sorted"
                        )
                    if expected_term != term:
                        raise ValueError(
                            f"{paths['postings.jsonl']}: term {term!r} does "
                            "not match term_stats.json"
                        )
                    previous_term = term
                    previous_doc_id = None
                    index.inverted_index[term] = []
                    index.term_frequencies[term] = 0
                    expected_term = next(expected_terms, None)
                doc_id = row["doc_id"]
                if not isinstance(doc_id, str):
                    raise ValueError(
                        f"{paths['postings.jsonl']}, line {line_number}: "
                        "doc_id must be a string"
                    )
                if doc_id not in index.document_lengths:
                    raise ValueError(
                        f"{paths['postings.jsonl']}, line {line_number}: "
                        f"unknown document ID {doc_id!r}"
                    )
                if previous_doc_id is not None and doc_id <= previous_doc_id:
                    raise ValueError(
                        f"{paths['postings.jsonl']}, line {line_number}: "
                        "postings must have unique, sorted document IDs"
                    )
                previous_doc_id = doc_id
                try:
                    posting = Posting(
                        doc_id,
                        row["tf"],
                        row["positions"] if positional else None,
                    )
                except (TypeError, ValueError) as error:
                    raise ValueError(
                        f"{paths['postings.jsonl']}, line {line_number}: "
                        f"invalid posting for {term!r}: {error}"
                    ) from error
                index.inverted_index[term].append(posting)
                index.term_frequencies[term] += posting.tf
                total_postings += 1
    except UnicodeDecodeError as error:
        raise ValueError(
            f"Invalid UTF-8 in {paths['postings.jsonl']}: {error}"
        ) from error

    if expected_term is not None:
        raise ValueError(
            f"{paths['postings.jsonl']}: missing term {expected_term!r}"
        )
    for term, postings in index.inverted_index.items():
        stats = term_stats[term]
        expected_idf = math.log(
            (len(index.document_lengths) + 1) / (len(postings) + 1)
        ) + 1
        if (
            stats["df"] != len(postings)
            or stats["total_tf"] != index.term_frequencies[term]
            or not math.isclose(
                float(stats["idf"]),
                expected_idf,
                rel_tol=1e-12,
                abs_tol=1e-12,
            )
        ):
            raise ValueError(
                f"{paths['term_stats.json']}: inconsistent statistics "
                f"for term {term!r}"
            )
    index.document_count = len(index.document_lengths)
    index.vocabulary_size = len(index.inverted_index)
    index.total_terms = sum(index.document_lengths.values())
    index.average_document_length = (
        index.total_terms / index.document_count if index.document_count else 0.0
    )
    if sum(index.term_frequencies.values()) != index.total_terms:
        raise ValueError(
            f"{directory}: total term frequency does not match document lengths"
        )
    expected_metadata_stats = {
        "document_count": index.document_count,
        "vocabulary_size": index.vocabulary_size,
        "total_terms": index.total_terms,
        "total_postings": total_postings,
    }
    for key, actual in expected_metadata_stats.items():
        if metadata[key] != actual:
            raise ValueError(
                f"{paths['metadata.json']}: {key} mismatch "
                f"(expected {metadata[key]}, got {actual})"
            )
    if not math.isclose(
        float(metadata["average_document_length"]),
        index.average_document_length,
        rel_tol=1e-12,
        abs_tol=1e-12,
    ):
        raise ValueError(
            f"{paths['metadata.json']}: average_document_length mismatch"
        )
    index.metadata = metadata
    return index
