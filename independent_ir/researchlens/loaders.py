import os

import ir_datasets
from datasets import load_dataset

from .schema import Document, Query, Qrel

EMPTY_DOC_ALLOWED = True
LITSEARCH_REVISION = "9573fb284a1026c998df47024b888a163f0f0e25"


def load_cranfield():
    ds = ir_datasets.load("cranfield")
    docs = [Document(d.doc_id, d.title, d.text) for d in ds.docs_iter()]
    queries = [Query(q.query_id, q.text) for q in ds.queries_iter()]
    qrels = [Qrel(q.query_id, q.doc_id, q.relevance) for q in ds.qrels_iter()]
    return docs, queries, qrels


def load_litsearch():
    corpus = load_dataset("princeton-nlp/LitSearch", "corpus_clean", split="full", revision=LITSEARCH_REVISION)
    corpus = corpus.select_columns(["corpusid", "title", "abstract"])
    query_ds = load_dataset("princeton-nlp/LitSearch", "query", split="full", revision=LITSEARCH_REVISION)
    docs = [Document(str(row["corpusid"]), row["title"], row["abstract"])
            for row in corpus]
    queries = [Query(str(i), row["query"]) for i, row in enumerate(query_ds)]
    qrels = []
    for i, row in enumerate(query_ds):
        for doc_id in row["corpusids"]:
            qrels.append(Qrel(str(i), str(doc_id), 1))
    return docs, queries, qrels


LOADERS = {"cranfield": load_cranfield, "litsearch": load_litsearch}


def load(dataset_name):
    if dataset_name not in LOADERS:
        raise ValueError(f"unknown dataset: {dataset_name}")
    docs, queries, qrels = LOADERS[dataset_name]()
    _validate(dataset_name, docs, queries, qrels)
    return docs, queries, qrels


EXPECTED_COUNTS = {
    "cranfield": (1400, 225, 1837),
    "litsearch": (64183, 597, 639),
}


def _validate(dataset_name, docs, queries, qrels):
    n_docs, n_queries, n_qrels = EXPECTED_COUNTS[dataset_name]
    if not (len(docs) == n_docs and len(queries) == n_queries and len(qrels) == n_qrels):
        raise RuntimeError(
            f"{dataset_name}: expected docs={n_docs}, queries={n_queries}, "
            f"qrels={n_qrels}; got docs={len(docs)}, queries={len(queries)}, "
            f"qrels={len(qrels)}"
        )

    doc_ids = {d.doc_id for d in docs}
    query_ids = {q.query_id for q in queries}
    missing_docs = {r.doc_id for r in qrels} - doc_ids
    missing_queries = {r.query_id for r in qrels} - query_ids
    if missing_docs:
        raise RuntimeError(f"{dataset_name}: qrels reference unknown doc_ids: {sorted(missing_docs)[:10]}")
    if missing_queries:
        raise RuntimeError(f"{dataset_name}: qrels reference unknown query_ids: {sorted(missing_queries)[:10]}")
    dup_qrel = len(qrels) != len({(r.query_id, r.doc_id) for r in qrels})
    if dup_qrel:
        raise RuntimeError(f"{dataset_name}: duplicate (query_id, doc_id) pairs in qrels")
