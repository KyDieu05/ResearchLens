"""Round-trip and corruption tests for persisted indexes."""

import json
import math

import pytest

from indexing.index_storage import INDEX_FORMAT_VERSION, load_index, save_index
from indexing.inverted_index import InvertedIndex
from indexing.positional_index import PositionalIndex
from indexing.postings import Posting
from preprocessing.vocabulary import _write_document_tokens_atomic

DOCUMENT_TOKENS = {
    "D1": ["machine", "learn", "machine", "model"],
    "D2": ["machine", "neural", "network"],
    "D3": ["learn", "model", "neural"],
    "D4": ["deep", "learn", "network"],
    "D5": [],
}


def _assert_same_index(left: InvertedIndex, right: InvertedIndex) -> None:
    assert right.inverted_index == left.inverted_index
    assert right.term_frequencies == left.term_frequencies
    assert right.document_lengths == left.document_lengths
    assert right.document_count == left.document_count
    assert right.vocabulary_size == left.vocabulary_size
    assert right.total_terms == left.total_terms
    assert right.average_document_length == left.average_document_length


@pytest.mark.parametrize(
    ("index_class", "index_type"),
    [(InvertedIndex, "II"), (PositionalIndex, "PII")],
)
def test_index_round_trip_and_persisted_statistics(
    tmp_path,
    index_class,
    index_type,
) -> None:
    index = index_class()
    index.build(DOCUMENT_TOKENS)
    output_dir = tmp_path / index_type
    save_index(
        index,
        output_dir,
        {
            "dataset": "synthetic",
            "term_selection": "T1",
            "index_type": index_type,
        },
    )

    restored = load_index(output_dir)
    _assert_same_index(index, restored)
    assert restored.document_lengths["D5"] == 0
    assert restored.metadata is not None
    assert restored.metadata["index_format_version"] == INDEX_FORMAT_VERSION
    assert restored.metadata["idf_formula"] == (
        "log((N + 1) / (DF + 1)) + 1"
    )
    assert restored.metadata["dataset"] == "synthetic"
    assert restored.metadata["term_selection"] == "T1"
    assert restored.metadata["index_type"] == index_type
    assert restored.metadata["total_terms"] == 13
    assert restored.metadata["average_document_length"] == 2.6

    term_stats = json.loads(
        (output_dir / "term_stats.json").read_text(encoding="utf-8")
    )
    machine_stats = next(row for row in term_stats if row["term"] == "machine")
    assert machine_stats["df"] == 2
    assert machine_stats["total_tf"] == 3
    assert machine_stats["idf"] == math.log(6 / 3) + 1
    assert restored.get_tf("machine", "D1") == 2
    assert restored.get_df("machine") == 2

    document_stats = json.loads(
        (output_dir / "document_stats.json").read_text(encoding="utf-8")
    )
    assert {"doc_id": "D5", "doc_length": 0, "is_empty": True} in document_stats

    posting_rows = [
        json.loads(line)
        for line in (output_dir / "postings.jsonl").read_text(
            encoding="utf-8"
        ).splitlines()
    ]
    machine = next(
        row
        for row in posting_rows
        if row["term"] == "machine" and row["doc_id"] == "D1"
    )
    if index_type == "PII":
        assert machine == {
            "term": "machine",
            "doc_id": "D1",
            "tf": 2,
            "positions": [0, 2],
        }
    else:
        assert machine == {"term": "machine", "doc_id": "D1", "tf": 2}


def test_load_rejects_corrupted_postings(tmp_path) -> None:
    index = InvertedIndex()
    index.build({"D1": ["term"]})
    save_index(
        index,
        tmp_path,
        {"dataset": "synthetic", "term_selection": "T1", "index_type": "II"},
    )
    (tmp_path / "postings.jsonl").write_text("{invalid}\n", encoding="utf-8")

    with pytest.raises(ValueError, match="Invalid JSON"):
        load_index(tmp_path)


def test_load_rejects_inconsistent_statistics_and_version(tmp_path) -> None:
    index = InvertedIndex()
    index.build({"D1": ["term"]})
    save_index(
        index,
        tmp_path,
        {"dataset": "synthetic", "term_selection": "T1", "index_type": "II"},
    )
    stats_path = tmp_path / "term_stats.json"
    rows = json.loads(stats_path.read_text(encoding="utf-8"))
    rows[0]["total_tf"] = 2
    stats_path.write_text(json.dumps(rows), encoding="utf-8")

    with pytest.raises(ValueError, match="inconsistent statistics"):
        load_index(tmp_path)

    metadata_path = tmp_path / "metadata.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    metadata["index_format_version"] = "999"
    metadata_path.write_text(json.dumps(metadata), encoding="utf-8")
    with pytest.raises(ValueError, match="unsupported index format version"):
        load_index(tmp_path)


def test_load_rejects_missing_artifact(tmp_path) -> None:
    with pytest.raises(FileNotFoundError, match="Required index file"):
        load_index(tmp_path)


def test_t2_metadata_requires_parameters(tmp_path) -> None:
    index = InvertedIndex()
    index.build({"D1": ["term"]})
    with pytest.raises(ValueError, match="t2_parameters"):
        save_index(
            index,
            tmp_path,
            {
                "dataset": "synthetic",
                "term_selection": "T2",
                "index_type": "II",
            },
        )


def test_index_storage_preserves_filtered_positional_offsets(tmp_path) -> None:
    index = PositionalIndex()
    index.build(
        {"D1": ["keep", "remove", "keep"]},
        vocabulary={"keep"},
    )
    save_index(
        index,
        tmp_path,
        {
            "dataset": "synthetic",
            "term_selection": "T2",
            "index_type": "PII",
            "t2_parameters": {"min_df": 1, "max_df_ratio": 0.85},
        },
    )

    restored = load_index(tmp_path)
    assert restored.get_postings("keep") == [Posting("D1", 2, [0, 2])]
    assert restored.document_lengths == {"D1": 2}


def test_document_token_artifact_is_streaming_jsonl(tmp_path) -> None:
    path = tmp_path / "document_tokens.jsonl"
    _write_document_tokens_atomic(
        {"D1": ["one", "two"], "D2": []},
        path,
    )

    assert [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
    ] == [
        {"doc_id": "D1", "tokens": ["one", "two"]},
        {"doc_id": "D2", "tokens": []},
    ]
