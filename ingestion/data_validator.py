"""Validation, deduplication reporting, and manifest generation for normalized datasets."""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from ingestion.schema import Document, Qrel, Query


@dataclass
class ValidationReport:
    """Detailed dataset validation report without silent drops."""

    dataset_name: str
    raw_doc_count: int
    raw_query_count: int
    raw_qrel_count: int
    valid_doc_count: int
    valid_query_count: int
    valid_qrel_count: int
    duplicate_doc_ids: list[str] = field(default_factory=list)
    duplicate_query_ids: list[str] = field(default_factory=list)
    duplicate_qrels: list[tuple[str, str]] = field(default_factory=list)
    empty_doc_fields: dict[str, int] = field(default_factory=dict)
    empty_query_texts: int = 0
    orphan_qrel_queries: list[str] = field(default_factory=list)
    orphan_qrel_docs: list[str] = field(default_factory=list)
    relevance_distribution: dict[str, int] = field(default_factory=dict)
    raw_relevance_distribution: dict[str, int] = field(default_factory=dict)
    exclusions: list[dict[str, Any]] = field(default_factory=list)
    expected_counts: dict[str, int] = field(default_factory=dict)
    count_discrepancies: dict[str, str] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def sha256_file(path: Path | str) -> str:
    """Compute SHA-256 hex digest of a file using stdlib file_digest."""
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def _clean_text(value: str) -> str:
    """Normalize whitespace and strip NUL bytes/invalid surrogates."""
    cleaned = value.replace("\x00", " ").encode("utf-8", errors="replace").decode("utf-8")
    return " ".join(cleaned.split())


def validate_and_normalize(
    dataset_name: str,
    documents: list[Document],
    queries: list[Query],
    qrels: list[Qrel],
    expected_counts: dict[str, int] | None = None,
) -> tuple[list[Document], list[Query], list[Qrel], ValidationReport]:
    """Validate IDs, fields, qrel references, and record all exclusions explicitly."""
    exclusions: list[dict[str, Any]] = []

    seen_doc_ids: set[str] = set()
    dup_doc_ids: list[str] = []
    empty_title = 0
    empty_text = 0
    empty_both = 0
    clean_docs: list[Document] = []

    for doc in documents:
        doc_id = str(doc.doc_id).strip()
        if not doc_id:
            exclusions.append({"type": "document", "id": "", "reason": "empty_doc_id"})
            continue
        if doc_id in seen_doc_ids:
            dup_doc_ids.append(doc_id)
            exclusions.append({"type": "document", "id": doc_id, "reason": "duplicate_doc_id"})
            continue
        seen_doc_ids.add(doc_id)

        title = _clean_text(doc.title)
        text = _clean_text(doc.text)
        if not title:
            empty_title += 1
        if not text:
            empty_text += 1
        if not title and not text:
            empty_both += 1

        clean_docs.append(
            Document(doc_id=doc_id, title=title, text=text, metadata=doc.metadata)
        )

    seen_query_ids: set[str] = set()
    dup_query_ids: list[str] = []
    empty_query_texts = 0
    clean_queries: list[Query] = []

    for q in queries:
        qid = str(q.query_id).strip()
        if not qid:
            exclusions.append({"type": "query", "id": "", "reason": "empty_query_id"})
            continue
        if qid in seen_query_ids:
            dup_query_ids.append(qid)
            exclusions.append({"type": "query", "id": qid, "reason": "duplicate_query_id"})
            continue
        seen_query_ids.add(qid)

        qtext = _clean_text(q.text)
        if not qtext:
            empty_query_texts += 1

        clean_queries.append(Query(query_id=qid, text=qtext, metadata=q.metadata))

    seen_qrel_pairs: dict[tuple[str, str], Qrel] = {}
    dup_qrels: list[tuple[str, str]] = []
    orphan_queries: list[str] = []
    orphan_docs: list[str] = []
    rel_dist: Counter[str] = Counter()
    raw_rel_dist: Counter[str] = Counter()
    clean_qrels: list[Qrel] = []

    for qrel in qrels:
        qid = str(qrel.query_id).strip()
        did = str(qrel.doc_id).strip()
        pair = (qid, did)

        if qid not in seen_query_ids:
            orphan_queries.append(qid)
            exclusions.append(
                {
                    "type": "qrel",
                    "query_id": qid,
                    "doc_id": did,
                    "reason": "orphan_query_id",
                }
            )
            continue
        if did not in seen_doc_ids:
            orphan_docs.append(did)
            exclusions.append(
                {
                    "type": "qrel",
                    "query_id": qid,
                    "doc_id": did,
                    "reason": "orphan_doc_id",
                }
            )
            continue

        if pair in seen_qrel_pairs:
            dup_qrels.append(pair)
            existing = seen_qrel_pairs[pair]
            exclusions.append(
                {
                    "type": "qrel",
                    "query_id": qid,
                    "doc_id": did,
                    "reason": "duplicate_qrel_pair",
                    "kept_relevance": existing.relevance,
                    "dropped_relevance": qrel.relevance,
                }
            )
            continue

        normalized_qrel = Qrel(
            query_id=qid,
            doc_id=did,
            relevance=int(qrel.relevance),
            raw_relevance=qrel.raw_relevance,
        )
        seen_qrel_pairs[pair] = normalized_qrel
        clean_qrels.append(normalized_qrel)
        rel_dist[str(normalized_qrel.relevance)] += 1
        if normalized_qrel.raw_relevance is not None:
            raw_rel_dist[str(normalized_qrel.raw_relevance)] += 1

    discrepancies: dict[str, str] = {}
    exp = expected_counts or {}
    if "documents" in exp and len(clean_docs) != exp["documents"]:
        discrepancies["documents"] = (
            f"expected {exp['documents']}, observed {len(clean_docs)}"
        )
    if "queries" in exp and len(clean_queries) != exp["queries"]:
        discrepancies["queries"] = (
            f"expected {exp['queries']}, observed {len(clean_queries)}"
        )
    if "qrels" in exp and len(clean_qrels) != exp["qrels"]:
        discrepancies["qrels"] = (
            f"expected {exp['qrels']}, observed {len(clean_qrels)}"
        )

    report = ValidationReport(
        dataset_name=dataset_name,
        raw_doc_count=len(documents),
        raw_query_count=len(queries),
        raw_qrel_count=len(qrels),
        valid_doc_count=len(clean_docs),
        valid_query_count=len(clean_queries),
        valid_qrel_count=len(clean_qrels),
        duplicate_doc_ids=dup_doc_ids,
        duplicate_query_ids=dup_query_ids,
        duplicate_qrels=dup_qrels,
        empty_doc_fields={
            "empty_title": empty_title,
            "empty_text": empty_text,
            "empty_both": empty_both,
        },
        empty_query_texts=empty_query_texts,
        orphan_qrel_queries=sorted(set(orphan_queries)),
        orphan_qrel_docs=sorted(set(orphan_docs)),
        relevance_distribution=dict(sorted(rel_dist.items())),
        raw_relevance_distribution=dict(sorted(raw_rel_dist.items())),
        exclusions=exclusions,
        expected_counts=exp,
        count_discrepancies=discrepancies,
    )
    return clean_docs, clean_queries, clean_qrels, report


def write_manifest(
    manifest_path: Path | str,
    dataset_name: str,
    source_info: dict[str, Any],
    file_paths: dict[str, Path],
    report: ValidationReport,
) -> dict[str, Any]:
    """Write corpus manifest JSON with checksums and validation summary."""
    checksums = {name: sha256_file(path) for name, path in file_paths.items()}
    manifest = {
        "dataset": dataset_name,
        "source": source_info,
        "checksums_sha256": checksums,
        "validation": report.to_dict(),
    }
    target = Path(manifest_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    return manifest
