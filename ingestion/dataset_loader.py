"""Unified dataset loaders for Cranfield (ir_datasets) and LitSearch (Hugging Face)."""

from __future__ import annotations

from typing import Any

import ir_datasets
from datasets import load_dataset

from ingestion.schema import Document, Qrel, Query

CONTENT_POLICY = "cranfield-body_litsearch-title-abstract-v1"


MISSING_VALUES = {
    "",
    "none",
    "null",
    "nan",
    "''",
    '""',
}


def clean_text(value: Any) -> str:
    """
    Convert a source value into clean text.

    Missing values become an empty string.
    Other values are converted to strings and stripped.
    """
    if value is None:
        return ""

    if not isinstance(value, str):
        value = str(value)

    value = value.strip()

    if value.lower() in MISSING_VALUES:
        return ""

    return value


def join_text_fields(*values: Any) -> str:
    """Join non-empty text fields with a newline."""
    return "\n".join(text for value in values if (text := clean_text(value)))


def load_cranfield_raw(dataset_id: str = "cranfield") -> tuple[list[Document], list[Query], list[Qrel], dict[str, Any]]:
    """Load Cranfield via ir_datasets and normalize into unified schema objects."""
    ds = ir_datasets.load(dataset_id)

    docs: list[Document] = []
    for d in ds.docs_iter():
        title = clean_text(d.title)
        body = clean_text(d.text)
        docs.append(
            Document(
                doc_id=str(d.doc_id),
                title=title,
                text=body,
                metadata={
                    "author": getattr(d, "author", "") or "",
                    "bib": getattr(d, "bib", "") or "",
                },
            )
        )

    queries = [
        Query(query_id=str(q.query_id), text=(q.text or "").strip())
        for q in ds.queries_iter()
    ]
    qrels = [
        Qrel(
            query_id=str(r.query_id),
            doc_id=str(r.doc_id),
            relevance=int(r.relevance),
            raw_relevance=int(r.relevance),
        )
        for r in ds.qrels_iter()
    ]

    source_info = {
        "loader": "ir_datasets",
        "ir_datasets_version": getattr(ir_datasets, "__version__", "unknown"),
        "dataset_id": dataset_id,
        "qrels_defs": {str(k): v for k, v in ds.qrels_defs().items()},
        "content_policy": CONTENT_POLICY,
        "text_field_policy": "body (.W)",
    }
    return docs, queries, qrels, source_info


def load_litsearch_raw(
    dataset_id: str = "princeton-nlp/LitSearch",
    revision: str = "9573fb284a1026c998df47024b888a163f0f0e25",
    corpus_config: str = "corpus_clean",
    query_config: str = "query",
    split: str = "full",
) -> tuple[list[Document], list[Query], list[Qrel], dict[str, Any]]:
    """Load LitSearch from Hugging Face at pinned revision and normalize."""
    corpus_ds = load_dataset(dataset_id, corpus_config, split=split, revision=revision)
    query_ds = load_dataset(dataset_id, query_config, split=split, revision=revision)

    docs: list[Document] = []
    abstract_present_count = 0
    for row in corpus_ds.select_columns(["corpusid", "title", "abstract"]):
        title = clean_text(row.get("title"))
        abstract = clean_text(row.get("abstract"))
        abstract_present_count += bool(abstract)
        docs.append(Document(
            doc_id=str(row["corpusid"]),
            title=title,
            text=join_text_fields(title, abstract),
            metadata={"abstract": abstract},
        ))

    queries: list[Query] = []
    qrels: list[Qrel] = []
    for idx, row in enumerate(query_ds):
        qid = str(idx)
        queries.append(
            Query(
                query_id=qid,
                text=(row.get("query") or "").strip(),
                metadata={
                    "query_set": row.get("query_set"),
                    "specificity": row.get("specificity"),
                    "quality": row.get("quality"),
                },
            )
        )
        for cid in row.get("corpusids") or []:
            qrels.append(
                Qrel(
                    query_id=qid,
                    doc_id=str(cid),
                    relevance=1,
                    raw_relevance=1,
                )
            )

    source_info = {
        "loader": "huggingface_datasets",
        "dataset_id": dataset_id,
        "revision": revision,
        "corpus_config": corpus_config,
        "query_config": query_config,
        "split": split,
        "content_policy": CONTENT_POLICY,
        "text_field_policy": "title + abstract",
        "abstract_present_count": abstract_present_count,
        "missing_abstract_count": len(docs) - abstract_present_count,
    }
    return docs, queries, qrels, source_info
