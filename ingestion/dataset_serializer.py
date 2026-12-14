
from __future__ import annotations

import csv
import json
import os

from pathlib import Path
from dataclasses import asdict
from typing import Any

from ingestion.schema import (
    Document,
    Query,
    Qrel,
    DatasetBundle,
)


FORMAT_VERSION = "1.0"


# ============================================================
# 1. JSON UTILITIES
# ============================================================

def _write_json_atomic(data: Any, output_path: Path) -> None:
    """
    Write JSON atomically to avoid leaving incomplete files.
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)

    temp_path = output_path.with_suffix(
        output_path.suffix + ".tmp"
    )

    try:
        with temp_path.open(
            "w",
            encoding="utf-8",
            newline=""
        ) as file:
            json.dump(
                data,
                file,
                ensure_ascii=False,
                indent=2,
                allow_nan=False,
            )

        os.replace(temp_path, output_path)

    finally:
        if temp_path.exists():
            temp_path.unlink()


def _write_jsonl_atomic(
    records: list[dict[str, Any]],
    output_path: Path,
) -> None:
    """
    Write a list of dictionaries in JSON Lines format.
    Each line represents one record.
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)

    temp_path = output_path.with_suffix(
        output_path.suffix + ".tmp"
    )

    try:
        with temp_path.open(
            "w",
            encoding="utf-8",
            newline=""
        ) as file:

            for record in records:
                line = json.dumps(
                    record,
                    ensure_ascii=False,
                    allow_nan=False,
                )
                file.write(line + "\n")

        os.replace(temp_path, output_path)

    finally:
        if temp_path.exists():
            temp_path.unlink()


def _read_jsonl(input_path: Path) -> list[dict[str, Any]]:
    """
    Read JSON Lines into a list of dictionaries.
    """
    records = []

    with input_path.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):

            line = line.strip()

            if not line:
                continue

            try:
                record = json.loads(line)

            except json.JSONDecodeError as error:
                raise ValueError(
                    f"Invalid JSON at {input_path}, "
                    f"line {line_number}: {error}"
                ) from error

            if not isinstance(record, dict):
                raise ValueError(
                    f"Expected a JSON object at "
                    f"{input_path}, line {line_number}"
                )

            records.append(record)

    return records


# ============================================================
# 2. SERIALIZATION
# ============================================================

def save_dataset_bundle(
    bundle: DatasetBundle,
    output_dir: str | Path,
) -> Path:
    """
    Serialize a DatasetBundle into:

        output_dir/
            documents.jsonl
            queries.jsonl
            qrels.tsv
            manifest.json

    Returns:
        Path to the output directory.
    """

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # --------------------------------------------------------
    # Documents
    # --------------------------------------------------------

    document_records = [
        asdict(document)
        for document in bundle.documents
    ]

    _write_jsonl_atomic(
        document_records,
        output_dir / "documents.jsonl",
    )

    # --------------------------------------------------------
    # Queries
    # --------------------------------------------------------

    query_records = [
        asdict(query)
        for query in bundle.queries
    ]

    _write_jsonl_atomic(
        query_records,
        output_dir / "queries.jsonl",
    )

    # --------------------------------------------------------
    # Qrels
    # --------------------------------------------------------

    qrels_path = output_dir / "qrels.tsv"
    temp_qrels_path = output_dir / "qrels.tsv.tmp"

    try:
        with temp_qrels_path.open(
            "w",
            encoding="utf-8",
            newline=""
        ) as file:

            writer = csv.writer(
                file,
                delimiter="\t",
                lineterminator="\n",
            )

            writer.writerow([
                "query_id",
                "doc_id",
                "relevance",
            ])

            for qrel in bundle.qrels:
                writer.writerow([
                    qrel.query_id,
                    qrel.doc_id,
                    qrel.relevance,
                ])

        os.replace(temp_qrels_path, qrels_path)

    finally:
        if temp_qrels_path.exists():
            temp_qrels_path.unlink()

    # --------------------------------------------------------
    # Manifest
    # --------------------------------------------------------

    manifest = {
        "format_version": FORMAT_VERSION,
        "dataset_name": bundle.name,
        "statistics": {
            "num_documents": len(bundle.documents),
            "num_queries": len(bundle.queries),
            "num_qrels": len(bundle.qrels),
        },
        "files": {
            "documents": "documents.jsonl",
            "queries": "queries.jsonl",
            "qrels": "qrels.tsv",
        },
    }

    _write_json_atomic(
        manifest,
        output_dir / "manifest.json",
    )

    return output_dir


# ============================================================
# 3. DESERIALIZATION
# ============================================================

def load_processed_bundle(
    input_dir: str | Path,
) -> DatasetBundle:
    """
    Load a previously serialized DatasetBundle.
    """

    input_dir = Path(input_dir)

    manifest_path = input_dir / "manifest.json"
    documents_path = input_dir / "documents.jsonl"
    queries_path = input_dir / "queries.jsonl"
    qrels_path = input_dir / "qrels.tsv"

    required_files = [
        manifest_path,
        documents_path,
        queries_path,
        qrels_path,
    ]

    for path in required_files:
        if not path.is_file():
            raise FileNotFoundError(
                f"Required dataset file not found: {path}"
            )

    # --------------------------------------------------------
    # Manifest
    # --------------------------------------------------------

    with manifest_path.open("r", encoding="utf-8") as file:
        manifest = json.load(file)

    version = manifest.get("format_version")

    if version != FORMAT_VERSION:
        raise ValueError(
            f"Unsupported format version: {version}. "
            f"Expected: {FORMAT_VERSION}"
        )

    dataset_name = manifest["dataset_name"]

    # --------------------------------------------------------
    # Documents
    # --------------------------------------------------------

    document_records = _read_jsonl(documents_path)

    documents = [
        Document(
            doc_id=str(record["doc_id"]),
            text=record["text"],
            title=record.get("title", ""),
            metadata=record.get("metadata", {}),
        )
        for record in document_records
    ]

    # --------------------------------------------------------
    # Queries
    # --------------------------------------------------------

    query_records = _read_jsonl(queries_path)

    queries = [
        Query(
            query_id=str(record["query_id"]),
            text=record["text"],
            metadata=record.get("metadata", {}),
        )
        for record in query_records
    ]

    # --------------------------------------------------------
    # Qrels
    # --------------------------------------------------------

    qrels = []

    with qrels_path.open(
        "r",
        encoding="utf-8",
        newline=""
    ) as file:

        reader = csv.DictReader(
            file,
            delimiter="\t",
        )

        expected_columns = [
            "query_id",
            "doc_id",
            "relevance",
        ]

        if reader.fieldnames != expected_columns:
            raise ValueError(
                f"Invalid qrels header: {reader.fieldnames}"
            )

        for row_number, row in enumerate(reader, start=2):
            try:
                qrels.append(
                    Qrel(
                        query_id=row["query_id"],
                        doc_id=row["doc_id"],
                        relevance=int(row["relevance"]),
                    )
                )

            except (TypeError, ValueError) as error:
                raise ValueError(
                    f"Invalid qrel at line {row_number}: {row}"
                ) from error

    # --------------------------------------------------------
    # Reconstruct DatasetBundle
    # --------------------------------------------------------

    bundle = DatasetBundle(
        name=dataset_name,
        documents=documents,
        queries=queries,
        qrels=qrels,
    )

    # --------------------------------------------------------
    # Verify manifest statistics
    # --------------------------------------------------------

    expected_stats = manifest.get("statistics", {})

    actual_stats = {
        "num_documents": len(bundle.documents),
        "num_queries": len(bundle.queries),
        "num_qrels": len(bundle.qrels),
    }

    for key, actual_value in actual_stats.items():
        expected_value = expected_stats.get(key)

        if expected_value != actual_value:
            raise ValueError(
                f"Manifest mismatch for {key}: "
                f"expected {expected_value}, "
                f"got {actual_value}"
            )

    return bundle


# ============================================================
# 4. ROUND-TRIP VALIDATION
# ============================================================

def validate_roundtrip(
    original: DatasetBundle,
    restored: DatasetBundle,
) -> dict[str, Any]:
    """
    Compare original and restored DatasetBundle objects.

    Uses dataclass equality to verify that all fields,
    including nested metadata, remain unchanged.
    """

    checks = {
        "dataset_name": original.name == restored.name,
        "documents": original.documents == restored.documents,
        "queries": original.queries == restored.queries,
        "qrels": original.qrels == restored.qrels,
    }

    result = {
        "dataset_name": original.name,
        "passed": all(checks.values()),
        "checks": checks,
        "original_statistics": {
            "documents": len(original.documents),
            "queries": len(original.queries),
            "qrels": len(original.qrels),
        },
        "restored_statistics": {
            "documents": len(restored.documents),
            "queries": len(restored.queries),
            "qrels": len(restored.qrels),
        },
    }

    return result
