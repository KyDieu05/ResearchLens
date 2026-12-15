"""Unified dataset loaders for Cranfield (ir_datasets) and LitSearch (Hugging Face)."""

from __future__ import annotations

from typing import Any

from datasets import load_dataset
import ir_datasets

from ingestion.schema import Document, Qrel, Query


def _strip_leading_title(title: str, body: str) -> str:
    """Remove duplicate leading title from body text when both normalize cleanly."""
    t_norm = " ".join(title.split())
    b_norm = " ".join(body.split())
    if t_norm and b_norm.startswith(t_norm):
        return b_norm[len(t_norm) :].strip()
    return body


def load_cranfield_raw(dataset_id: str = "cranfield") -> tuple[list[Document], list[Query], list[Qrel], dict[str, Any]]:
    """Load Cranfield via ir_datasets and normalize into unified schema objects."""
    ds = ir_datasets.load(dataset_id)

    docs: list[Document] = []
    title_stripped_count = 0
    for d in ds.docs_iter():
        title = (d.title or "").strip()
        raw_text = (d.text or "").strip()
        cleaned_body = _strip_leading_title(title, raw_text)
        if cleaned_body != raw_text:
            title_stripped_count += 1
        docs.append(
            Document(
                doc_id=str(d.doc_id),
                title=title,
                text=cleaned_body,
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
        "title_prefix_stripped_from_text_count": title_stripped_count,
    }
    return docs, queries, qrels, source_info


def load_litsearch_raw(
    dataset_id: str = "princeton-nlp/LitSearch",
    revision: str = "9573fb284a1026c998df47024b888a163f0f0e25",
    corpus_config: str = "corpus_clean",
    query_config: str = "query",
    split: str = "full",
    full_paper_fallback_chars: int = 2500,
) -> tuple[list[Document], list[Query], list[Qrel], dict[str, Any]]:
    """Load LitSearch from Hugging Face at pinned revision and normalize."""
    corpus_ds = load_dataset(dataset_id, corpus_config, split=split, revision=revision)
    query_ds = load_dataset(dataset_id, query_config, split=split, revision=revision)

    docs: list[Document] = []
    abstract_present_count = 0
    fallback_full_paper_count = 0
    still_empty_text_count = 0

    for row in corpus_ds:
        doc_id = str(row["corpusid"])
        title = (row.get("title") or "").strip()
        abstract = (row.get("abstract") or "").strip()
        if abstract:
            body = abstract
            abstract_present_count += 1
            used_fallback = False
        else:
            full_paper = (row.get("full_paper") or "").strip()
            if full_paper:
                body = _strip_leading_title(title, full_paper[:full_paper_fallback_chars])
                fallback_full_paper_count += 1
                used_fallback = True
            else:
                body = ""
                still_empty_text_count += 1
                used_fallback = False

        docs.append(
            Document(
                doc_id=doc_id,
                title=title,
                text=body,
                metadata={
                    "used_full_paper_fallback": used_fallback,
                },
            )
        )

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
        "text_field_policy": (
            f"title + abstract; if abstract empty, fallback to first {full_paper_fallback_chars} chars of full_paper"
        ),
        "abstract_present_count": abstract_present_count,
        "fallback_full_paper_count": fallback_full_paper_count,
        "empty_text_count": still_empty_text_count,
    }
    return docs, queries, qrels, source_info
