"""Tests for validated T1 token artifact generation."""

import csv
import json

import pytest

import scripts.generate_document_tokens as generator


def _write_inputs(dataset_dir, documents, terms, total_tokens):
    vocabulary_dir = dataset_dir / "vocabulary" / "T1"
    vocabulary_dir.mkdir(parents=True)
    dataset_dir.mkdir(parents=True, exist_ok=True)
    (dataset_dir / "manifest.json").write_text(
        json.dumps({
            "dataset_name": "sample",
            "statistics": {"num_documents": len(documents)},
        }),
        encoding="utf-8",
    )
    with (dataset_dir / "documents.jsonl").open(
        "w", encoding="utf-8", newline=""
    ) as file:
        for doc_id, text in documents:
            file.write(json.dumps({"doc_id": doc_id, "text": text}) + "\n")
    (vocabulary_dir / "vocabulary.json").write_text(
        json.dumps({
            "dataset_name": "sample",
            "configuration_name": "T1",
            "vocabulary_size": len(terms),
            "terms": sorted(terms),
        }),
        encoding="utf-8",
    )
    with (vocabulary_dir / "term_statistics.csv").open(
        "w", encoding="utf-8", newline=""
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=["term", "tf", "selected_T1"],
            lineterminator="\n",
        )
        writer.writeheader()
        for term in sorted(terms):
            writer.writerow({
                "term": term,
                "tf": total_tokens if len(terms) == 1 else 1,
                "selected_T1": "true",
            })


def test_generates_token_artifact_preserving_ids_order_and_empty_docs(
    tmp_path,
    monkeypatch,
) -> None:
    dataset_dir = tmp_path / "sample"
    documents = [("0001", "first"), ("0002", ""), ("0003", "last")]
    _write_inputs(dataset_dir, documents, {"first", "last"}, 2)
    monkeypatch.setattr(
        generator,
        "preprocess_text",
        lambda text: [text] if text else [],
    )

    result = generator.generate_dataset_tokens("sample", dataset_dir)
    output_path = dataset_dir / "document_tokens" / "T1.jsonl"
    rows = [
        json.loads(line)
        for line in output_path.read_text(encoding="utf-8").splitlines()
    ]

    assert [row["doc_id"] for row in rows] == ["0001", "0002", "0003"]
    assert rows == [
        {"doc_id": "0001", "tokens": ["first"]},
        {"doc_id": "0002", "tokens": []},
        {"doc_id": "0003", "tokens": ["last"]},
    ]
    assert result["total_tokens"] == 2
    assert result["empty_documents"] == 1
    assert result["out_of_vocabulary_terms"] == 0


def test_rejects_vocabulary_mismatch_without_replacing_existing_output(
    tmp_path,
    monkeypatch,
) -> None:
    dataset_dir = tmp_path / "sample"
    _write_inputs(dataset_dir, [("D1", "term")], {"term"}, 2)
    monkeypatch.setattr(generator, "preprocess_text", lambda text: ["term"])
    output_path = dataset_dir / "document_tokens" / "T1.jsonl"
    output_path.parent.mkdir(parents=True)
    output_path.write_text("existing\n", encoding="utf-8")

    with pytest.raises(ValueError, match="persisted T1 statistics"):
        generator.generate_dataset_tokens("sample", dataset_dir)

    assert output_path.read_text(encoding="utf-8") == "existing\n"
    assert not output_path.with_suffix(".jsonl.tmp").exists()
