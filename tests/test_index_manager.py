"""Focused manager build, filtering, and round-trip tests."""

import json

import pytest

from indexing.index_manager import IndexManager
from indexing.index_storage import load_index
from indexing.postings import Posting


TOKENS = [
    ("0001", ["keep", "remove", "keep"]),
    ("D2", []),
    ("D3", ["remove", "other"]),
]
T1_TERMS = ["keep", "other", "remove"]
T2_TERMS = ["remove"]


def _write_dataset(processed_dir, duplicate_ids=False) -> None:
    dataset_dir = processed_dir / "sample"
    token_dir = dataset_dir / "document_tokens"
    token_dir.mkdir(parents=True)
    rows = list(TOKENS)
    if duplicate_ids:
        rows.append(("0001", ["keep"]))
    with (token_dir / "T1.jsonl").open(
        "w", encoding="utf-8", newline=""
    ) as file:
        for doc_id, tokens in rows:
            file.write(json.dumps({"doc_id": doc_id, "tokens": tokens}) + "\n")

    for selection, terms in (("T1", T1_TERMS), ("T2", T2_TERMS)):
        vocabulary_dir = dataset_dir / "vocabulary" / selection
        vocabulary_dir.mkdir(parents=True)
        vocabulary = {
            "dataset_name": "sample",
            "configuration_name": selection,
            "vocabulary_size": len(terms),
            "terms": terms,
        }
        if selection == "T2":
            vocabulary["t2_parameters"] = {
                "min_df": 2,
                "max_df_ratio": 0.85,
            }
        (vocabulary_dir / "vocabulary.json").write_text(
            json.dumps(vocabulary),
            encoding="utf-8",
        )


@pytest.mark.parametrize(
    ("selection", "index_type"),
    [
        ("T1", "II"),
        ("T1", "PII"),
        ("T2", "II"),
        ("T2", "PII"),
    ],
)
def test_manager_builds_saves_reloads_and_validates(
    tmp_path,
    selection,
    index_type,
) -> None:
    processed_dir = tmp_path / "processed"
    index_dir = tmp_path / "indexes"
    _write_dataset(processed_dir)
    manager = IndexManager(processed_dir, index_dir)

    result = manager.build_index("sample", selection, index_type)
    restored = load_index(index_dir / "sample" / f"{selection}-{index_type}")

    assert result["validation"] == "passed"
    assert result["document_count"] == 3
    assert result["empty_document_count"] == 1
    assert restored.document_lengths["0001"] == (1 if selection == "T2" else 3)
    assert restored.document_lengths["D2"] == 0
    if selection == "T1":
        assert restored.total_terms == 5
        assert restored.vocabulary_size == 3
        assert result["total_postings"] == 4
    else:
        assert restored.total_terms == 2
        assert restored.vocabulary_size == 1
        assert result["total_postings"] == 2

    if index_type == "PII":
        if selection == "T2":
            assert restored.get_postings("remove") == [
                Posting("0001", 1, [1]),
                Posting("D3", 1, [0]),
            ]
        else:
            assert restored.get_postings("keep") == [
                Posting("0001", 2, [0, 2]),
            ]
    else:
        term = "remove" if selection == "T2" else "keep"
        assert restored.get_postings(term) == (
            [Posting("0001", 1), Posting("D3", 1)]
            if selection == "T2"
            else [Posting("0001", 2)]
        )


def test_manager_rejects_duplicate_document_ids(tmp_path) -> None:
    processed_dir = tmp_path / "processed"
    _write_dataset(processed_dir, duplicate_ids=True)
    manager = IndexManager(processed_dir, tmp_path / "indexes")

    with pytest.raises(ValueError, match="duplicate document ID"):
        manager.build_index("sample", "T1", "II")


def test_manager_rejects_malformed_token_artifact(tmp_path) -> None:
    processed_dir = tmp_path / "processed"
    _write_dataset(processed_dir)
    token_path = (
        processed_dir / "sample" / "document_tokens" / "T1.jsonl"
    )
    token_path.write_text('{"doc_id":"0001","tokens":[3]}\n', encoding="utf-8")
    manager = IndexManager(processed_dir, tmp_path / "indexes")

    with pytest.raises(ValueError, match="tokens must be a string array"):
        manager.build_index("sample", "T1", "II")


def test_manager_load_rejects_corrupted_saved_artifact(tmp_path) -> None:
    processed_dir = tmp_path / "processed"
    index_dir = tmp_path / "indexes"
    _write_dataset(processed_dir)
    manager = IndexManager(processed_dir, index_dir)
    manager.build_index("sample", "T1", "II")
    postings_path = (
        index_dir / "sample" / "T1-II" / "postings.jsonl"
    )
    postings_path.write_text("{bad json}\n", encoding="utf-8")

    with pytest.raises(ValueError, match="Invalid JSON"):
        manager.load_index("sample", "T1-II")
