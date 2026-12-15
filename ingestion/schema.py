"""Unified schema and JSONL/TSV serialization for ResearchLens datasets."""

from __future__ import annotations

import csv
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Iterable


@dataclass(slots=True)
class Document:
    """Normalized corpus document."""

    doc_id: str
    title: str
    text: str
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Document:
        return cls(
            doc_id=str(data["doc_id"]),
            title=str(data.get("title") or ""),
            text=str(data.get("text") or ""),
            metadata=dict(data.get("metadata") or {}),
        )


@dataclass(slots=True)
class Query:
    """Normalized evaluation or search query."""

    query_id: str
    text: str
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Query:
        return cls(
            query_id=str(data["query_id"]),
            text=str(data.get("text") or ""),
            metadata=dict(data.get("metadata") or {}),
        )


@dataclass(slots=True)
class Qrel:
    """Normalized relevance judgment."""

    query_id: str
    doc_id: str
    relevance: int
    raw_relevance: int | None = None


def write_documents_jsonl(documents: Iterable[Document], path: Path | str) -> int:
    """Write normalized documents to JSONL and return count written."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with target.open("w", encoding="utf-8") as f:
        for doc in documents:
            f.write(json.dumps(doc.to_dict(), ensure_ascii=False) + "\n")
            count += 1
    return count


def read_documents_jsonl(path: Path | str) -> list[Document]:
    """Read normalized documents from JSONL."""
    docs: list[Document] = []
    with Path(path).open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                docs.append(Document.from_dict(json.loads(line)))
    return docs


def write_queries_jsonl(queries: Iterable[Query], path: Path | str) -> int:
    """Write normalized queries to JSONL and return count written."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with target.open("w", encoding="utf-8") as f:
        for q in queries:
            f.write(json.dumps(q.to_dict(), ensure_ascii=False) + "\n")
            count += 1
    return count


def read_queries_jsonl(path: Path | str) -> list[Query]:
    """Read normalized queries from JSONL."""
    queries: list[Query] = []
    with Path(path).open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                queries.append(Query.from_dict(json.loads(line)))
    return queries


def write_qrels_tsv(qrels: Iterable[Qrel], path: Path | str) -> int:
    """Write normalized qrels to TSV (query_id, doc_id, relevance, raw_relevance)."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with target.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, delimiter="\t", lineterminator="\n")
        writer.writerow(["query_id", "doc_id", "relevance", "raw_relevance"])
        for qrel in qrels:
            raw_val = "" if qrel.raw_relevance is None else str(qrel.raw_relevance)
            writer.writerow([qrel.query_id, qrel.doc_id, qrel.relevance, raw_val])
            count += 1
    return count


def read_qrels_tsv(path: Path | str) -> list[Qrel]:
    """Read normalized qrels from TSV."""
    qrels: list[Qrel] = []
    with Path(path).open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f, delimiter="\t")
        for row in reader:
            raw_str = row.get("raw_relevance", "")
            raw_val = int(raw_str) if raw_str not in ("", None) else None
            qrels.append(
                Qrel(
                    query_id=str(row["query_id"]),
                    doc_id=str(row["doc_id"]),
                    relevance=int(row["relevance"]),
                    raw_relevance=raw_val,
                )
            )
    return qrels
