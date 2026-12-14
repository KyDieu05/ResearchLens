"""Generate validated T1 token JSONL artifacts from processed documents."""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from itertools import zip_longest
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from preprocessing import preprocess_text

_MISSING = object()


def _read_json(path: Path) -> dict[str, Any]:
    try:
        with path.open("r", encoding="utf-8") as file:
            value = json.load(file)
    except json.JSONDecodeError as error:
        raise ValueError(f"Invalid JSON in {path}: {error}") from error
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object in {path}")
    return value


def _expected_t1_total(
    statistics_path: Path,
    vocabulary: set[str],
) -> int:
    total_tokens = 0
    selected_count = 0
    with statistics_path.open("r", encoding="utf-8", newline="") as file:
        reader = csv.DictReader(file)
        expected_columns = {
            "term",
            "tf",
            "selected_T1",
        }
        if reader.fieldnames is None or not expected_columns.issubset(
            reader.fieldnames
        ):
            raise ValueError(f"Invalid T1 term statistics header: {statistics_path}")
        for line_number, row in enumerate(reader, start=2):
            if row["selected_T1"].lower() != "true":
                continue
            term = row["term"]
            if term not in vocabulary:
                raise ValueError(
                    f"{statistics_path}, line {line_number}: selected T1 term "
                    f"{term!r} is absent from the T1 vocabulary"
                )
            try:
                total_tokens += int(row["tf"])
            except (TypeError, ValueError) as error:
                raise ValueError(
                    f"{statistics_path}, line {line_number}: invalid T1 tf"
                ) from error
            selected_count += 1
    if selected_count != len(vocabulary):
        raise ValueError(
            f"T1 statistics/vocabulary size mismatch in {statistics_path}: "
            f"{selected_count} selected terms vs {len(vocabulary)} vocabulary terms"
        )
    return total_tokens


def _load_document_line(
    line: str,
    source_path: Path,
    line_number: int,
) -> tuple[str, str]:
    try:
        record = json.loads(line)
    except json.JSONDecodeError as error:
        raise ValueError(
            f"Invalid JSON at {source_path}, line {line_number}: {error}"
        ) from error
    if not isinstance(record, dict):
        raise ValueError(
            f"Expected a JSON object at {source_path}, line {line_number}"
        )
    doc_id = record.get("doc_id")
    text = record.get("text")
    if not isinstance(doc_id, str):
        raise ValueError(
            f"{source_path}, line {line_number}: doc_id must be a string"
        )
    if not isinstance(text, str):
        raise ValueError(
            f"{source_path}, line {line_number}: text must be a string"
        )
    return doc_id, text


def generate_dataset_tokens(dataset_name: str, dataset_dir: Path) -> dict[str, Any]:
    """Create one validated T1 token artifact without loading the corpus."""
    source_path = dataset_dir / "documents.jsonl"
    manifest_path = dataset_dir / "manifest.json"
    vocabulary_path = dataset_dir / "vocabulary" / "T1" / "vocabulary.json"
    statistics_path = (
        dataset_dir / "vocabulary" / "T1" / "term_statistics.csv"
    )
    for path in (source_path, manifest_path, vocabulary_path, statistics_path):
        if not path.is_file():
            raise FileNotFoundError(f"Required preprocessing artifact not found: {path}")

    manifest = _read_json(manifest_path)
    if manifest.get("dataset_name") != dataset_name:
        raise ValueError(f"{manifest_path}: dataset_name does not match {dataset_name}")
    expected_documents = manifest.get("statistics", {}).get("num_documents")
    if type(expected_documents) is not int or expected_documents < 0:
        raise ValueError(f"{manifest_path}: invalid num_documents")

    vocabulary_data = _read_json(vocabulary_path)
    if (
        vocabulary_data.get("dataset_name") != dataset_name
        or vocabulary_data.get("configuration_name") != "T1"
    ):
        raise ValueError(f"{vocabulary_path}: not the expected dataset T1 vocabulary")
    terms = vocabulary_data.get("terms")
    if not isinstance(terms, list) or any(not isinstance(term, str) for term in terms):
        raise ValueError(f"{vocabulary_path}: terms must be a string array")
    vocabulary = set(terms)
    if len(vocabulary) != len(terms):
        raise ValueError(f"{vocabulary_path}: duplicate vocabulary terms")
    if vocabulary_data.get("vocabulary_size") != len(vocabulary):
        raise ValueError(f"{vocabulary_path}: vocabulary_size mismatch")
    expected_tokens = _expected_t1_total(statistics_path, vocabulary)

    output_path = dataset_dir / "document_tokens" / "T1.jsonl"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = output_path.with_suffix(output_path.suffix + ".tmp")
    started = time.perf_counter()
    source_count = 0
    seen_source_ids: set[str] = set()
    try:
        with (
            source_path.open("r", encoding="utf-8") as source,
            temporary_path.open("w", encoding="utf-8", newline="") as output,
        ):
            for line_number, line in enumerate(source, start=1):
                doc_id, text = _load_document_line(line, source_path, line_number)
                if doc_id in seen_source_ids:
                    raise ValueError(
                        f"{source_path}, line {line_number}: duplicate doc_id "
                        f"{doc_id!r}"
                    )
                seen_source_ids.add(doc_id)
                tokens = preprocess_text(text)
                output.write(json.dumps(
                    {"doc_id": doc_id, "tokens": tokens},
                    ensure_ascii=False,
                    allow_nan=False,
                ))
                output.write("\n")
                source_count += 1
        if source_count != expected_documents:
            raise ValueError(
                f"{source_path}: manifest says {expected_documents} documents, "
                f"found {source_count}"
            )

        total_tokens = 0
        empty_documents = 0
        observed_terms: set[str] = set()
        out_of_vocabulary: set[str] = set()
        verified_count = 0
        seen_output_ids: set[str] = set()
        with (
            source_path.open("r", encoding="utf-8") as source,
            temporary_path.open("r", encoding="utf-8") as generated,
        ):
            for line_number, (source_line, output_line) in enumerate(
                zip_longest(source, generated, fillvalue=_MISSING),
                start=1,
            ):
                if source_line is _MISSING or output_line is _MISSING:
                    raise ValueError(
                        f"{temporary_path}: record count differs from {source_path}"
                    )
                source_doc_id, _ = _load_document_line(
                    source_line, source_path, line_number
                )
                try:
                    token_record = json.loads(output_line)
                except json.JSONDecodeError as error:
                    raise ValueError(
                        f"Invalid JSON at {temporary_path}, line {line_number}: "
                        f"{error}"
                    ) from error
                if not isinstance(token_record, dict) or set(token_record) != {
                    "doc_id",
                    "tokens",
                }:
                    raise ValueError(
                        f"{temporary_path}, line {line_number}: "
                        "expected doc_id and tokens"
                    )
                doc_id = token_record["doc_id"]
                tokens = token_record["tokens"]
                if not isinstance(doc_id, str) or doc_id != source_doc_id:
                    raise ValueError(
                        f"{temporary_path}, line {line_number}: document ID "
                        "does not match source order"
                    )
                if doc_id in seen_output_ids:
                    raise ValueError(
                        f"{temporary_path}, line {line_number}: duplicate "
                        f"doc_id {doc_id!r}"
                    )
                seen_output_ids.add(doc_id)
                if not isinstance(tokens, list) or any(
                    not isinstance(token, str) for token in tokens
                ):
                    raise ValueError(
                        f"{temporary_path}, line {line_number}: "
                        "tokens must be a string array"
                    )
                if not tokens:
                    empty_documents += 1
                total_tokens += len(tokens)
                observed_terms.update(tokens)
                out_of_vocabulary.update(
                    token for token in tokens if token not in vocabulary
                )
                verified_count += 1

        if verified_count != expected_documents:
            raise ValueError(
                f"{temporary_path}: expected {expected_documents} records, "
                f"validated {verified_count}"
            )
        if out_of_vocabulary:
            examples = sorted(out_of_vocabulary)[:20]
            raise ValueError(
                f"{dataset_name}: {len(out_of_vocabulary)} tokens are absent "
                f"from T1 vocabulary; examples: {examples}"
            )
        if total_tokens != expected_tokens:
            raise ValueError(
                f"{dataset_name}: generated {total_tokens} tokens but persisted "
                f"T1 statistics sum to {expected_tokens}"
            )

        os.replace(temporary_path, output_path)
    finally:
        if temporary_path.exists():
            temporary_path.unlink()

    elapsed_seconds = time.perf_counter() - started
    return {
        "dataset": dataset_name,
        "path": output_path,
        "documents": verified_count,
        "total_tokens": total_tokens,
        "empty_documents": empty_documents,
        "observed_vocabulary_terms": len(observed_terms),
        "vocabulary_size": len(vocabulary),
        "out_of_vocabulary_terms": len(out_of_vocabulary),
        "size_bytes": output_path.stat().st_size,
        "elapsed_seconds": elapsed_seconds,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "datasets",
        nargs="*",
        choices=("cranfield", "litsearch"),
        default=["cranfield", "litsearch"],
        help="datasets to process (default: both, Cranfield first)",
    )
    arguments = parser.parse_args()
    for dataset_name in arguments.datasets:
        result = generate_dataset_tokens(
            dataset_name,
            PROJECT_ROOT / "data" / "processed" / dataset_name,
        )
        print(
            f"{result['dataset']}: documents={result['documents']}, "
            f"tokens={result['total_tokens']}, "
            f"empty_token_documents={result['empty_documents']}, "
            f"vocabulary_coverage="
            f"{result['observed_vocabulary_terms']}/"
            f"{result['vocabulary_size']} distinct terms, "
            f"out_of_vocabulary_terms={result['out_of_vocabulary_terms']}, "
            f"size_bytes={result['size_bytes']}, "
            f"elapsed_seconds={result['elapsed_seconds']:.2f}, "
            f"path={result['path']}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
