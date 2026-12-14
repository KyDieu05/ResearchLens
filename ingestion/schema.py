"""Define shared document, query, and relevance-judgment data contracts.

Planned public API: typed ``Document``, ``Query``, and ``Qrel`` records used
across ingestion, indexing, retrieval, and evaluation.
"""

from dataclasses import dataclass, field
from typing import Any


@dataclass
class Document:
    """A normalized document in the retrieval corpus."""

    doc_id: str
    text: str
    title: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class Query:
    """A normalized search query."""

    query_id: str
    text: str
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class Qrel:
    """A relevance judgment for a query-document pair."""

    query_id: str
    doc_id: str
    relevance: int


@dataclass
class DatasetBundle:
    """A complete dataset in the common ResearchLens schema."""

    name: str
    documents: list[Document]
    queries: list[Query]
    qrels: list[Qrel]

    def statistics(self) -> dict[str, int]:
        return {
            "documents": len(self.documents),
            "queries": len(self.queries),
            "qrels": len(self.qrels),
            "queries_with_qrels": len(
                {qrel.query_id for qrel in self.qrels}
            ),
            "documents_in_qrels": len(
                {qrel.doc_id for qrel in self.qrels}
            ),
        }


def normalize_id(value: Any) -> str:
    """Preserve source IDs as strings, including numeric IDs with leading zeros."""
    value = str(value).strip()
    return value
