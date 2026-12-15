"""Unit tests for ingestion schema and dataset validation."""

from pathlib import Path

from ingestion.data_validator import validate_and_normalize, write_manifest
from ingestion.schema import (
    Document,
    Qrel,
    Query,
    read_documents_jsonl,
    read_qrels_tsv,
    read_queries_jsonl,
    write_documents_jsonl,
    write_qrels_tsv,
    write_queries_jsonl,
)


def test_schema_roundtrip(tmp_path: Path) -> None:
    docs = [Document(doc_id="1", title="Title A", text="Body text A", metadata={"k": 1})]
    queries = [Query(query_id="q1", text="body text", metadata={"src": "unit"})]
    qrels = [Qrel(query_id="q1", doc_id="1", relevance=2, raw_relevance=2)]

    d_path = tmp_path / "docs.jsonl"
    q_path = tmp_path / "queries.jsonl"
    r_path = tmp_path / "qrels.tsv"

    assert write_documents_jsonl(docs, d_path) == 1
    assert write_queries_jsonl(queries, q_path) == 1
    assert write_qrels_tsv(qrels, r_path) == 1

    assert read_documents_jsonl(d_path) == docs
    assert read_queries_jsonl(q_path) == queries
    assert read_qrels_tsv(r_path) == qrels


def test_validation_reports_duplicates_orphans_and_empty_fields(tmp_path: Path) -> None:
    docs = [
        Document(doc_id="1", title="Alpha", text="First document"),
        Document(doc_id="1", title="Dup", text="Duplicate doc ID"),
        Document(doc_id="2", title="", text=""),
    ]
    queries = [
        Query(query_id="q1", text="alpha"),
        Query(query_id="q1", text="dup query"),
        Query(query_id="q2", text=""),
    ]
    qrels = [
        Qrel(query_id="q1", doc_id="1", relevance=1, raw_relevance=1),
        Qrel(query_id="q1", doc_id="1", relevance=3, raw_relevance=3),
        Qrel(query_id="q_missing", doc_id="1", relevance=1, raw_relevance=1),
        Qrel(query_id="q1", doc_id="d_missing", relevance=1, raw_relevance=1),
    ]

    clean_docs, clean_queries, clean_qrels, report = validate_and_normalize(
        "synthetic",
        docs,
        queries,
        qrels,
        expected_counts={"documents": 3, "queries": 2, "qrels": 4},
    )

    assert [d.doc_id for d in clean_docs] == ["1", "2"]
    assert [q.query_id for q in clean_queries] == ["q1", "q2"]
    assert len(clean_qrels) == 1
    assert clean_qrels[0].relevance == 1
    assert report.duplicate_doc_ids == ["1"]
    assert report.duplicate_query_ids == ["q1"]
    assert report.duplicate_qrels == [("q1", "1")]
    assert report.orphan_qrel_queries == ["q_missing"]
    assert report.orphan_qrel_docs == ["d_missing"]
    assert report.empty_doc_fields["empty_both"] == 1
    assert report.empty_query_texts == 1
    assert "documents" in report.count_discrepancies
    assert "qrels" in report.count_discrepancies

    p = tmp_path / "docs.jsonl"
    write_documents_jsonl(clean_docs, p)
    manifest = write_manifest(
        tmp_path / "manifest.json",
        "synthetic",
        {"revision": "test"},
        {"documents": p},
        report,
    )
    assert "documents" in manifest["checksums_sha256"]


def test_litsearch_indexes_title_and_abstract_only(monkeypatch) -> None:
    from datasets import Dataset
    from ingestion import dataset_loader

    corpus = Dataset.from_list([
        {"corpusid": "0001", "title": "Example", "abstract": "Summary", "full_paper": "Ignored"},
        {"corpusid": "0002", "title": "Title only", "abstract": "null", "full_paper": "Ignored"},
        {"corpusid": "0003", "title": "", "abstract": None, "full_paper": "Ignored"},
    ])
    queries = Dataset.from_list([{"query": "example", "corpusids": ["0001", "0003"]}])

    def load_dataset(_name, config, **_kwargs):
        return corpus if config == "corpus_clean" else queries

    monkeypatch.setattr(dataset_loader, "load_dataset", load_dataset)
    docs, _, qrels, source = dataset_loader.load_litsearch_raw()
    assert [doc.doc_id for doc in docs] == ["0001", "0002", "0003"]
    assert [doc.text for doc in docs] == ["Example\nSummary", "Title only", ""]
    assert [qrel.doc_id for qrel in qrels] == ["0001", "0003"]
    assert source["missing_abstract_count"] == 2
